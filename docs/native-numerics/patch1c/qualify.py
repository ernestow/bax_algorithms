"""Fixed-point, convergence, legacy invalid and captured-batch qualification.

Run with frozen Reference B and the r2 compatible library candidate on PYTHONPATH.
This is a stop-and-review gate, not an independent benchmark campaign.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.optimize import minimize

from bax_algorithms import emittance as reference
from bax_algorithms import native_reconstruction as native

TIGHT = dict(maxiter=5000, ftol=1e-13, gtol=1e-10)
CAPPED = dict(maxiter=20, ftol=2.220446049250313e-9, gtol=1e-5)


def fixture():
    """Frozen manufactured truth: 11 drifts, two scans, seed 2718, 0.3% noise."""
    q = np.linspace(-2, 2, 11, dtype=np.float64)
    r = np.zeros((2, 11, 2, 2), dtype=np.float64)
    r[..., 0, 0] = r[..., 1, 1] = 1
    r[..., 0, 1] = q
    sigma = np.array([[2.0, 0.3, 1.0], [1.0, 0.1, 2.0]], dtype=np.float64)
    a = np.stack(
        (r[..., 0, 0] ** 2, 2 * r[..., 0, 0] * r[..., 0, 1], r[..., 0, 1] ** 2), -1
    )
    y = a @ sigma[..., None]
    y *= 1 + np.random.default_rng(2718).normal(0, 0.003, y.shape)
    return y, r, sigma


def scipy_fit(y, r, twiss, options):
    capture = {}

    def wrapped(fun, x0, *args, **kwargs):
        capture.update(fun=fun, jac=kwargs["jac"], x0=x0.copy())
        kwargs["options"] = options.copy()
        result = minimize(fun, x0, *args, **kwargs)
        capture["result"] = result
        return result

    with patch.object(reference, "minimize", wrapped):
        rv = reference.compute_emit_bmag(y, r, twiss, options["maxiter"])
    return rv, capture


def verify_final(y, r, x, reported, reference_fun):
    """Independent FP64 physics and objective audit; never mask invalid rows."""
    x = np.asarray(x)
    assert x.dtype == y.dtype == r.dtype == np.float64
    a, b, c = np.moveaxis(x.reshape(*y.shape[:-2], 3), -1, 0)
    sigma = np.stack((a * a, a * b * c, b * b), axis=-1)
    amat = np.stack(
        (r[..., 0, 0] ** 2, 2 * r[..., 0, 0] * r[..., 0, 1], r[..., 0, 1] ** 2), -1
    )
    predicted = amat @ sigma[..., None]
    determinant = sigma[..., 0] * sigma[..., 2] - sigma[..., 1] ** 2
    physical = bool(
        np.isfinite(x).all()
        and np.isfinite(sigma).all()
        and np.all(np.abs(c) <= 1 - 1e-6)
        and np.all(sigma[..., 0] > 0)
        and np.isfinite(determinant).all()
        and np.all(determinant > 0)
        and np.isfinite(predicted).all()
        and np.all(predicted > 0)
        and np.isfinite(y).all()
        and np.all(y > 0)
    )
    closure = float(reference_fun(x))
    independent = (
        float(np.abs(np.sqrt(predicted) - np.sqrt(y)).sum()) if physical else None
    )
    match = bool(
        physical
        and np.isfinite(reported)
        and np.isfinite(closure)
        and np.isclose(closure, reported, rtol=1e-9, atol=1e-12)
        and np.isclose(independent, reported, rtol=1e-9, atol=1e-12)
    )
    return dict(
        parameters=x.tolist(),
        physical=physical,
        closure_loss=closure,
        independent_loss=independent,
        objective_verified=match,
        min_predicted_variance=float(predicted.min()),
        min_determinant=float(determinant.min()),
    )


def directional_loss_match(native_loss, reference_loss):
    return bool(
        np.isfinite(native_loss)
        and np.isfinite(reference_loss)
        and native_loss - reference_loss <= 1e-3 * abs(reference_loss) + 1e-10
    )


def report_fit(y, r, twiss, options, device):
    ref, capture = scipy_fit(y, r, twiss, options)
    ts = [None if a is None else torch.from_numpy(a).to(device) for a in (y, r, twiss)]
    rv = native.compute_emit_bmag_native(*ts, **options)
    f = rv["fit"]
    s = capture["result"]
    values = {
        k: v.detach().cpu().numpy()
        for k, v in rv.items()
        if isinstance(v, torch.Tensor)
    }
    for k, v in values.items():
        assert v.dtype == np.float64 and rv[k].device.type == device
    amat = native.design_matrix(ts[1])
    x0 = native.initial_parameters(amat, ts[0]).cpu().numpy()
    start_match = np.allclose(x0, capture["x0"], rtol=1e-9, atol=1e-12, equal_nan=True)
    # Compare actual Reference B closure and native closure at the same finite point.
    fixed = capture["x0"] * 1.013
    point = torch.from_numpy(fixed).to(device).requires_grad_(True)
    loss = native.joint_loss(point, amat, ts[0])
    (grad,) = torch.autograd.grad(loss, point)
    ref_loss, ref_grad = float(capture["fun"](fixed)), capture["jac"](fixed)
    fixed_match = bool(
        np.isclose(float(loss.detach()), ref_loss, rtol=1e-9, atol=1e-12)
        and np.allclose(grad.detach().cpu().numpy(), ref_grad, rtol=1e-9, atol=1e-12)
    )
    finite = np.isfinite(ref["emittance"])
    emit_match = np.allclose(
        values["emittance"], ref["emittance"], rtol=1e-3, atol=1e-10
    )
    loss_match = np.isclose(f.fun, s.fun, rtol=1e-3, atol=1e-10)
    audit = {}
    if options == TIGHT:
        assert (
            f.parameters.dtype == torch.float64 and f.parameters.device.type == device
        )
        audit = dict(
            reference_final=verify_final(y, r, s.x, s.fun, capture["fun"]),
            native_final=verify_final(
                y, r, f.parameters.cpu().numpy(), f.fun, capture["fun"]
            ),
        )
    return (
        dict(
            device=device,
            options=options,
            reference=dict(
                success=bool(s.success),
                nit=int(s.nit),
                nfev=int(s.nfev),
                fun=float(s.fun),
                message=str(s.message),
            ),
            native=dict(
                success=f.success, nit=f.nit, nfev=f.nfev, fun=f.fun, message=f.message
            ),
            start_match=bool(start_match),
            fixed_match=fixed_match,
            emit_match=bool(emit_match),
            loss_match=bool(loss_match),
            directional_loss_match=directional_loss_match(f.fun, s.fun),
            **audit,
            new_invalid=int((finite & ~np.isfinite(values["emittance"])).sum()),
        ),
        rv,
        ref,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA qualification required")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    with np.load(Path(__file__).with_name("manufactured-input.npz")) as frozen:
        y, r, sigma = frozen["y"], frozen["r"], frozen["sigma"]
    np.savez(args.out / "manufactured-input.npz", y=y, r=r, sigma=sigma)
    captured = (
        Path(__file__).resolve().parents[1]
        / "patch0/evidence/emittance-actual-scan.npz"
    )
    records, failures = [], []
    for device in devices:
        for options in (CAPPED, TIGHT):
            for name, yy, rr in [
                ("joint", y, r),
                ("single0", y[:1], r[:1]),
                ("single1", y[1:], r[1:]),
            ]:
                rec, rv, ref = report_fit(yy, rr, None, options, device)
                rec["case"] = name
                records.append(rec)
                if (
                    not rec["start_match"]
                    or not rec["fixed_match"]
                    or rec["new_invalid"]
                ):
                    failures.append(f"{device}/{name}: fixed point or validity")
                if options is TIGHT:
                    if not (
                        rec["reference"]["success"]
                        and rec["native"]["success"]
                        and rec["emit_match"]
                        and rec["directional_loss_match"]
                        and rec["reference_final"]["objective_verified"]
                        and rec["native_final"]["objective_verified"]
                    ):
                        failures.append(f"{device}/{name}: converged-fit gate")
                    # Independent manufactured truth diagnostic (not a new parity tolerance).
                    truth = np.sqrt(sigma[:, 0] * sigma[:, 2] - sigma[:, 1] ** 2)
                    truth = (
                        truth
                        if name == "joint"
                        else truth[int(name[-1]) : int(name[-1]) + 1]
                    )
                    rec["truth_emittance"] = truth.tolist()
                    rec["native_emittance"] = (
                        rv["emittance"].cpu().numpy().ravel().tolist()
                    )
                    rec["reference_emittance"] = ref["emittance"].ravel().tolist()
        with np.load(captured) as d:
            yy, rr, tt = d["y"], d["r"], d["twiss"]
        rec, rv, ref = report_fit(yy, rr, tt, CAPPED, device)
        rec["case"] = "captured_initial_population"
        records.append(rec)
        repeat = native.compute_emit_bmag_native(
            *[torch.from_numpy(a).to(device) for a in (yy, rr, tt)]
        )
        rec["repeat_match"] = all(
            torch.allclose(rv[k], repeat[k], rtol=1e-9, atol=1e-12, equal_nan=True)
            for k in ("emittance", "beam_matrix", "twiss_at_screen", "bmag")
        )
        if (
            not rec["repeat_match"]
            or not rec["start_match"]
            or not rec["fixed_match"]
            or rec["new_invalid"]
        ):
            failures.append(f"{device}/captured: repeat, fixed point or validity")
        np.savez_compressed(
            args.out / f"captured-{device}.npz",
            **{
                f"native_{k}": rv[k].cpu().numpy()
                for k in ("emittance", "beam_matrix", "twiss_at_screen", "bmag")
            },
            **{
                f"reference_{k}": ref[k]
                for k in ("emittance", "beam_matrix", "twiss_at_screen", "bmag")
            },
        )
    result = dict(
        criterion="C2: directional objective for converged fits only",
        records=records,
        failures=failures,
        pending=[
            "fixed parent/trial replacement gate",
            "separate full workloads",
            "integrated dispatch and HTTP",
        ],
    )
    (args.out / "qualification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
