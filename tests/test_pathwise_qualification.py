"""Reference B sampler checks on fixed FP64 models, not optimizer parity."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from botorch.models import SingleTaskGP
from gpytorch.kernels import MaternKernel, PolynomialKernel, RBFKernel, ScaleKernel

from bax_algorithms.emittance import PathwiseMinimizeEmittance
from bax_algorithms.pathwise.sampling import draw_observable_paths


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        if os.getenv("REQUIRE_PHASE8_CUDA") == "1":
            pytest.fail("CUDA is required for Phase 8 qualification")
        pytest.skip("CUDA unavailable")
    return torch.device(request.param)


def make_model(device, kind):
    t = dict(dtype=torch.float64, device=device)
    x = torch.tensor([[0.1, 0.1], [0.2, 0.8], [0.8, 0.2], [0.9, 0.9]], **t)
    y = torch.tensor([[0.4], [0.1], [0.8], [0.7]], **t)
    if kind == "product":
        kernel = ScaleKernel(
            MaternKernel(nu=2.5, active_dims=[0])
            * PolynomialKernel(power=2, active_dims=[1])
        ).to(**t)
        kernel.base_kernel.kernels[0].lengthscale = 0.55
        kernel.base_kernel.kernels[1].offset = 0.8
    elif kind == "matern":
        kernel = MaternKernel(nu=2.5, ard_num_dims=2).to(**t)
        kernel.lengthscale = 0.55
    elif kind == "scaled_rbf":
        kernel = ScaleKernel(RBFKernel(ard_num_dims=2)).to(**t)
        kernel.base_kernel.lengthscale = 0.55
    else:
        kernel = RBFKernel(ard_num_dims=2).to(**t)
        kernel.lengthscale = 0.55
    if isinstance(kernel, ScaleKernel):
        kernel.outputscale = 1.0
    model = SingleTaskGP(x, y, covar_module=kernel, outcome_transform=None).to(**t)
    model.likelihood.noise = 0.15
    return model.eval()


def points(device):
    return torch.tensor(
        [[0.35, 0.3], [0.6, 0.7], [0.45, 0.85]], dtype=torch.float64, device=device
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_per_observable_dispatch(device, reverse):
    from botorch.models import ModelListGP

    rbf, product = make_model(device, "rbf"), make_model(device, "product")
    models = [product, rbf] if reverse else [rbf, product]
    algo = PathwiseMinimizeEmittance(
        x_key="x", y_key="y", observable_names_ordered=["x", "y"], n_samples=3
    )
    x = points(device)
    paths = algo.draw_sample_functions_list(ModelListGP(*models))
    assert len(paths) == 2
    for path in paths:
        shared = path(x)
        paired = path(x.expand(3, -1, -1))
        assert shared.shape == (3, 3)
        assert shared.dtype == torch.float64 and shared.device == x.device
        torch.testing.assert_close(shared, paired, rtol=1e-9, atol=1e-12)
        with pytest.raises(ValueError, match="float64"):
            path(x.float())


def test_unsupported_product_rejected(device):
    model = make_model(device, "product")
    model.covar_module = ScaleKernel(
        RBFKernel(active_dims=[0]) * PolynomialKernel(power=2, active_dims=[1])
    ).to(device=device, dtype=torch.float64)
    with pytest.raises(ValueError, match="Matern x polynomial"):
        draw_observable_paths(model, 2)


@pytest.mark.parametrize("kind", ["rbf", "scaled_rbf", "matern", "product"])
def test_posterior_moments(device, kind):
    # Predetermined screening tolerances: sampling uncertainty plus a feature
    # approximation allowance; these are NOT the C1 solver parity tolerances.
    torch.manual_seed(42017)
    model = make_model(device, kind)
    x = points(device)
    with torch.no_grad():
        posterior = model.posterior(x)
        mean = posterior.mean.squeeze(-1)
        cov = posterior.mvn.covariance_matrix
        std = cov.diag().sqrt()
        draws = torch.cat([draw_observable_paths(model, 128)(x) for _ in range(8)])
        assert draws.shape == (1024, 3)
        assert draws.dtype == torch.float64 and draws.device == x.device
        assert torch.isfinite(draws).all()
        empirical_mean = draws.mean(dim=0)
        empirical_cov = torch.cov(draws.T)
        mean_error = ((empirical_mean - mean).abs() / std).max()
        cov_error = torch.linalg.norm(empirical_cov - cov) / torch.linalg.norm(cov)
        variance_ratio = empirical_cov.diag() / cov.diag()
    evidence = os.getenv("PHASE8_EVIDENCE")
    if evidence:
        np.savez(
            Path(evidence) / f"posterior-{kind}-{device.type}.npz",
            x=x.cpu().numpy(),
            draws=draws.cpu().numpy(),
            mean=mean.cpu().numpy(),
            covariance=cov.cpu().numpy(),
            empirical_mean=empirical_mean.cpu().numpy(),
            empirical_covariance=empirical_cov.cpu().numpy(),
        )
    print(
        kind,
        device,
        "normalized mean error",
        mean_error.item(),
        "relative covariance error",
        cov_error.item(),
        "variance ratio",
        variance_ratio.tolist(),
    )
    assert mean_error <= 0.15 + 6 / np.sqrt(1024)
    assert cov_error <= (0.40 if kind == "product" else 0.30)
    assert ((variance_ratio >= 0.60) & (variance_ratio <= 1.40)).all()
