"""BAX dispatch tests: real numerical solvers, deterministic virtual observables."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from bax_algorithms.emittance import PathwiseMinimizeEmittance, bdes_to_kmod
from bax_algorithms.native_reconstruction import quad_transport
from bax_algorithms.pathwise.optimize import DifferentialEvolution
from bax_algorithms.solenoid_alignment import PathwiseSolenoidAlignment


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return (
        torch.device("cuda", torch.cuda.current_device())
        if request.param == "cuda"
        else torch.device("cpu")
    )


def test_de_dispatch(device):
    bounds = torch.tensor(
        [[-2.0, 4.0, -3.0], [2.0, 6.0, 3.0]], dtype=torch.float64, device=device
    )
    indices = torch.tensor([0, 2], device=device)
    opt = DifferentialEvolution(backend="torch", popsize=5, maxiter=8)

    def objective(paths, x, b):
        assert x.dtype == torch.float64 and x.device == device
        assert x.shape[0] == 2 and x.shape[-1] == 3
        assert (x[..., 1] == 5).all()
        return (x[..., [0, 2]] - 0.25).square().sum(-1, keepdim=True)

    assert DifferentialEvolution().backend == "scipy"
    assert DifferentialEvolution.model_validate(opt.model_dump()).backend == "torch"
    with patch(
        "bax_algorithms.pathwise.optimize.differential_evolution",
        side_effect=AssertionError("fallback"),
    ):
        x = opt.optimize(objective, [], bounds, 2, indices)
        y = opt.optimize(objective, [], bounds, 2, indices)
    assert x.shape == (2, 1, 2) and x.dtype == torch.float64 and x.device == device
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert (
        opt.last_run["backend"] == "torch"
        and opt.last_run["nonfinite_evaluations"] == 0
    )
    assert opt.last_run["device"] == str(device)
    # Exact fixed-input objective layout, independent of the DE RNG.
    pop = torch.arange(20, dtype=torch.float64, device=device).reshape(4, 5) / 10
    ref = opt._wrap_virtual_objective(objective, [], bounds, 2, indices)(
        pop.cpu().numpy()
    )
    got = opt._tensor_scores(pop, objective, [], bounds, 2, indices)
    np.testing.assert_array_equal(got.cpu().numpy(), ref)
    with pytest.raises(NotImplementedError):
        DifferentialEvolution(backend="torch", polish=True).optimize(
            objective, [], bounds, 2, indices
        )
    with pytest.raises(ValueError, match="float64"):
        opt.optimize(objective, [], bounds.float(), 2, indices)
    with pytest.raises(RuntimeError, match="NO_FINITE_SCORE"):
        opt.optimize(lambda p, x, b: x[..., 0] * float("nan"), [], bounds, 2, indices)


def test_solenoid_dispatch(device):
    bounds = torch.tensor(
        [[-2.0, -1.0, -2.0], [2.0, 1.0, 2.0]], dtype=torch.float64, device=device
    )
    paths = [
        lambda x: (x[..., 0] - 0.3) * x[..., 1],
        lambda x: (x[..., 2] + 0.2) * x[..., 1],
    ]
    algo = PathwiseSolenoidAlignment(
        x_key="x",
        y_key="y",
        observable_names_ordered=["x", "y"],
        meas_dim=1,
        n_samples=2,
        optimizer=DifferentialEvolution(backend="torch", popsize=5, maxiter=10),
    )
    with patch(
        "bax_algorithms.pathwise.optimize.differential_evolution",
        side_effect=AssertionError("fallback"),
    ):
        x = algo.optimize_samples_funcs_list(paths, bounds)
    assert x.shape == (2, 1, 2) and x.dtype == torch.float64 and x.device == device
    assert algo.optimizer.last_run["nonfinite_evaluations"] == 0
    assert algo.optimizer.last_run["fun"] < 1.0


@pytest.mark.parametrize("use_bmag", [False, True])
def test_emittance_dispatch(device, use_bmag):
    bounds = torch.tensor(
        [[-1.0, -3.0], [1.0, 3.0]], dtype=torch.float64, device=device
    )
    kw = dict(
        x_key="x",
        y_key="y",
        observable_names_ordered=["x", "y"],
        energy=1e8,
        q_len=0.1,
        meas_dim=1,
        n_samples=2,
        n_steps_measurement_param=11,
        use_bmag=use_bmag,
        thin_lens=False,
        crop_scans=False,
    )
    ref = PathwiseMinimizeEmittance(**kw)
    native = PathwiseMinimizeEmittance(**kw, reconstruction_backend="torch")
    assert ref.reconstruction_backend == "scipy"
    assert (
        PathwiseMinimizeEmittance.model_validate(
            native.model_dump(exclude={"class_path"})
        ).reconstruction_backend
        == "torch"
    )

    def path(x, sign):
        k = sign * bdes_to_kmod(kw["energy"], kw["q_len"], x[..., 1])
        r = x.new_tensor([[1.0, 1.0], [0.0, 1.0]]) @ quad_transport(k, kw["q_len"])
        c, s = r[..., 0, 0], r[..., 0, 1]
        return (
            2 * c.square() + 0.2 * c * s + (1.0 + 0.1 * x[..., 0].square()) * s.square()
        ).sqrt()

    paths = [lambda x: path(x, 1), lambda x: path(x, -1)]
    x = bounds.new_tensor([[[-0.2, 0.0], [0.4, 0.0]], [[0.1, 0.0], [-0.3, 0.0]]])
    expected = ref.perform_virtual_measurement(paths, x, bounds)
    with patch(
        "bax_algorithms.emittance.compute_emit_bmag_quad_scan",
        side_effect=AssertionError("fallback"),
    ):
        actual = native.perform_virtual_measurement(paths, x, bounds)
    for key in ("objective", "emittance_x", "emittance_y", "bmag_x", "bmag_y"):
        a, b = getattr(actual, key), getattr(expected, key)
        assert (
            a.dtype == torch.float64 and a.device == device and torch.isfinite(a).all()
        )
        torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-10)
    assert (
        native.last_reconstruction["message"]
        in (
            "ITERATION_LIMIT",
            "RELATIVE_FUNCTION_REDUCTION",
            "PROJECTED_GRADIENT_CONVERGED",
        )
        or native.last_reconstruction["success"]
    )
    native.optimizer = DifferentialEvolution(backend="torch", popsize=3, maxiter=1)
    with (
        patch(
            "bax_algorithms.emittance.compute_emit_bmag_quad_scan",
            side_effect=AssertionError("fallback"),
        ),
        patch(
            "bax_algorithms.pathwise.optimize.differential_evolution",
            side_effect=AssertionError("fallback"),
        ),
    ):
        best = native.optimize_samples_funcs_list(paths, bounds)
    assert (
        best.shape == (2, 1, 1)
        and best.device == device
        and best.dtype == torch.float64
    )
    assert native.optimizer.last_run["nonfinite_evaluations"] == 0
    with pytest.raises(ValueError, match="float64"):
        PathwiseMinimizeEmittance(
            **kw,
            reconstruction_backend="torch",
            rmat_x=torch.eye(2, dtype=torch.float32),
        )
