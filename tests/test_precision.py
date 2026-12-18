import numpy as np
import pytest
import torch
from bax_algorithms.emittance import (
    PathwiseMinimizeEmittance,
    compute_emit_bmag_quad_scan,
)
from bax_algorithms.pathwise.sampling import draw_poly_kernel_prior_paths
from gpytorch.kernels import PolynomialKernel


def algorithm(**kwargs):
    return PathwiseMinimizeEmittance(
        x_key="x", observable_names_ordered=["x"], **kwargs
    )


def test_defaults_and_serialization():
    a = algorithm(rmat_x=[[1.0, 2.20000000001], [0.0, 1.0]])
    for name in ("rmat_x", "rmat_y", "twiss0_x", "twiss0_y"):
        assert getattr(a, name).dtype == torch.float64
    assert a.rmat_x[0, 1].item() == 2.20000000001
    assert algorithm(rmat_x=a.model_dump()["rmat_x"]).rmat_x.equal(a.rmat_x)
    with pytest.warns(UserWarning, match="loses source precision"):
        compat = algorithm(rmat_x=torch.eye(2, dtype=torch.float32))
    assert compat.rmat_x.dtype == torch.float64
    with pytest.raises(ValueError, match="float64"):
        algorithm(rmat_x=torch.eye(2, dtype=torch.float16))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_scan_and_polynomial(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    a = algorithm()
    x = torch.tensor([[0.123456789123]], dtype=torch.float64, device=device)
    bounds = torch.tensor(
        [[-1.0, -1.0], [1.0, 1.0]], dtype=torch.float64, device=device
    )
    scan = a.get_meas_scan_inputs(x, bounds)
    assert scan.dtype == torch.float64 and scan.device == x.device
    assert torch.equal(scan[:, 1], x.flatten().expand(len(scan)))
    with pytest.raises(ValueError, match="float64"):
        a.get_meas_scan_inputs(x.float(), bounds)
    kernel = PolynomialKernel(power=2).to(device=device, dtype=torch.float64)
    paths = draw_poly_kernel_prior_paths(kernel, 3)
    assert paths(x).dtype == torch.float64
    with pytest.raises(ValueError, match="float64"):
        paths(x.float())


def test_numpy_guard():
    with pytest.raises(ValueError, match="float64"):
        compute_emit_bmag_quad_scan(
            np.ones(5, dtype=np.float32), np.ones(5), 0.1, np.eye(2)
        )


def test_keyword_forwarding(monkeypatch):
    from types import SimpleNamespace

    def measurement(self, model, x, bounds, tkwargs=None, n_samples=None):
        assert tkwargs is None and n_samples == 7
        return SimpleNamespace(objective=42)

    monkeypatch.setattr(
        PathwiseMinimizeEmittance, "perform_virtual_measurement", measurement
    )
    assert algorithm().evaluate_virtual_objective(None, None, None, 7) == 42
