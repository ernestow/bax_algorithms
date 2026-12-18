"""Reference-B joint beam reconstruction using FP64 PyTorch tensors.

Experimental qualification API. No SciPy fallback or independent-fit substitution.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

EPS = 1e-6


@dataclass(frozen=True)
class FitDiagnostics:
    success: bool
    message: str
    nit: int
    nfev: int
    fun: float
    parameters: Tensor
    gradient: Tensor


def _check(value: Tensor, name: str, device=None) -> None:
    if not isinstance(value, Tensor) or value.dtype != torch.float64:
        raise TypeError(f"{name} must be an FP64 tensor")
    if device is not None and value.device != device:
        raise ValueError(f"{name} must be on {device}")


def quad_transport(k: Tensor, q_len: float, thin_lens: bool = False) -> Tensor:
    """Same thick/thin-lens equations and stabilization as Reference B."""
    _check(k, "k")
    one = torch.ones_like(k)
    zero = torch.zeros_like(k)
    if thin_lens:
        c, s, cp, sp = one, zero, -k * q_len, one
    else:
        root = k.abs().sqrt() + EPS
        phase = root * q_len
        pos, neg, drift = k > 0, k < 0, k == 0
        c = phase.cos() * pos + phase.cosh() * neg + one * drift
        s = (
            root.reciprocal() * phase.sin() * pos
            + root.reciprocal() * phase.sinh() * neg
            + q_len * one * drift
        )
        cp = -root * phase.sin() * pos + root * phase.sinh() * neg + zero * drift
        sp = c
    return torch.stack((torch.stack((c, s), -1), torch.stack((cp, sp), -1)), -2)


def design_matrix(rmat: Tensor) -> Tensor:
    _check(rmat, "rmat")
    c, s = rmat[..., 0, 0], rmat[..., 0, 1]
    return torch.stack((c.square(), 2.0 * c * s, s.square()), -1)


def beam_matrix(params: Tensor) -> Tensor:
    _check(params, "parameters")
    a, b, c = params.unbind(-1)
    return torch.stack((a.square(), a * b * c, b.square()), -1)


def joint_loss(params: Tensor, amat: Tensor, y: Tensor) -> Tensor:
    """Preserve Reference B's nansum and sqrt autograd, including invalid gradients."""
    _check(params, "parameters")
    _check(amat, "design matrix", params.device)
    _check(y, "measurements", params.device)
    sigma = beam_matrix(params.reshape(*y.shape[:-2], 3)).unsqueeze(-1)
    return ((amat @ sigma).sqrt() - y.sqrt()).abs().nansum()


def initial_parameters(amat: Tensor, y: Tensor) -> Tensor:
    _check(amat, "design matrix")
    _check(y, "measurements", amat.device)
    # NumPy pinv default rcond is 1e-15; do not use torch's dimension-dependent default.
    initial = torch.linalg.pinv(amat, atol=0.0, rtol=1e-15) @ y
    a = initial[..., 0, 0].clamp_min(EPS).sqrt()
    b = initial[..., 2, 0].clamp_min(EPS).sqrt()
    c = (initial[..., 1, 0] / (a * b)).clamp(-1 + EPS, 1 - EPS)
    return torch.stack((a, b, c), -1).flatten()


def fit_bounds(x: Tensor) -> tuple[Tensor, Tensor]:
    lo, hi = torch.full_like(x, -torch.inf), torch.full_like(x, torch.inf)
    lo[2::3], hi[2::3] = -1 + EPS, 1 - EPS
    return lo, hi


def beam_outputs(params: Tensor, rmat: Tensor, y: Tensor, twiss_design=None) -> dict:
    sigma = beam_matrix(params.reshape(*y.shape[:-2], 3))
    emit = (sigma[..., 0:1] * sigma[..., 2:3] - sigma[..., 1:2].square()).sqrt()
    twiss = torch.stack((sigma[..., 0], -sigma[..., 1], sigma[..., 2]), -1) / emit
    c, s, cp, sp = rmat[..., 0, 0], rmat[..., 0, 1], rmat[..., 1, 0], rmat[..., 1, 1]
    transport = torch.stack(
        (
            torch.stack((c.square(), -2 * c * s, s.square()), -1),
            torch.stack((-c * cp, c * sp + cp * s, -s * sp), -1),
            torch.stack((cp.square(), -2 * cp * sp, sp.square()), -1),
        ),
        -2,
    )
    screen = (transport @ twiss.unsqueeze(-2).unsqueeze(-1)).squeeze(-1)
    bmag = None
    if twiss_design is not None:
        bb, ab = screen[..., 0], screen[..., 1]
        bl, al = twiss_design[..., 0], twiss_design[..., 1]
        bmag = 0.5 * (bl / bb + bb / bl + bb * bl * (ab / bb - al / bl).square())
    return dict(beam_matrix=sigma, emittance=emit, twiss_at_screen=screen, bmag=bmag)


def compute_emit_bmag_native(
    y: Tensor,
    rmat: Tensor,
    twiss_design=None,
    *,
    maxiter=20,
    ftol=2.220446049250313e-9,
    gtol=1e-5,
    maxls=20,
) -> dict:
    """One joint solve, returning Reference B outputs plus explicit fit diagnostics.

    A nonfinite starting point aborts the entire fit and returns the starting
    parameters, including NaNs. This intentionally preserves legacy crop behavior.
    """
    from torch_numerics.lbfgsb_compatible import minimize_lbfgsb_compatible

    _check(y, "measurements")
    _check(rmat, "rmat", y.device)
    if twiss_design is not None:
        _check(twiss_design, "design Twiss", y.device)
    if y.ndim < 2 or y.shape[-1] != 1 or y.shape[-2] < 3 or not y.numel():
        raise ValueError("Expected nonempty (..., measurements >= 3, 1)")
    if rmat.shape[-3:] != (y.shape[-2], 2, 2):
        raise ValueError("Transport must have shape (..., measurements, 2, 2)")
    if torch.broadcast_shapes(rmat.shape[:-3], y.shape[:-2]) != y.shape[:-2]:
        raise ValueError("Transport batch must broadcast to measurement batch")
    if maxiter < 1 or maxls < 1 or min(ftol, gtol) < 0:
        raise ValueError("Invalid solver options")
    # Reconstruction is not differentiable through the optimizer; avoid keeping GP graphs.
    y, rmat = y.detach(), rmat.detach()
    twiss_design = None if twiss_design is None else twiss_design.detach()
    amat = design_matrix(rmat)
    x0 = initial_parameters(amat, y)
    lo, hi = fit_bounds(x0)

    def objective(x):
        return joint_loss(x, amat, y)

    if not bool(torch.isfinite(x0).all()):
        with torch.enable_grad():
            x = x0.detach().requires_grad_(True)
            f = objective(x)
            (grad,) = torch.autograd.grad(f, x)
        diag = FitDiagnostics(
            False, "NONFINITE_INITIAL_POINT", 0, 1, float(f.detach()), x0, grad.detach()
        )
    else:
        result = minimize_lbfgsb_compatible(
            objective,
            x0,
            lo,
            hi,
            maxiter=maxiter,
            maxls=maxls,
            history_size=10,
            ftol=ftol,
            gtol=gtol,
        )
        diag = FitDiagnostics(
            result.success,
            result.message,
            result.nit,
            result.nfev,
            result.fun,
            result.x,
            result.grad,
        )
    rv = beam_outputs(diag.parameters, rmat, y, twiss_design)
    rv["fit"] = diag
    return rv


def compute_emit_bmag_quad_scan_native(
    k: Tensor,
    y: Tensor,
    q_len: float,
    rmat: Tensor,
    twiss_design=None,
    *,
    thin_lens=False,
    **solver_options,
) -> dict:
    _check(k, "k")
    _check(y, "measurements", k.device)
    _check(rmat, "rmat", k.device)
    total = rmat.unsqueeze(-3) @ quad_transport(k, q_len, thin_lens)
    design = None if twiss_design is None else twiss_design.unsqueeze(-2)
    return compute_emit_bmag_native(y.unsqueeze(-1), total, design, **solver_options)
