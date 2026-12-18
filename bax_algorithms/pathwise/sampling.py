import copy
import math

import gpytorch
import torch
from bax_algorithms.precision import require_fp64, require_fp64_module
from botorch.models.gp_regression import SingleTaskGP
from botorch.sampling.pathwise.prior_samplers import draw_kernel_feature_paths
from gpytorch.kernels import (
    MaternKernel,
    PolynomialKernel,
    ProductKernel,
    RBFKernel,
    ScaleKernel,
)
from botorch.sampling.pathwise.posterior_samplers import draw_matheron_paths


def draw_observable_paths(model, n_samples):
    """Select a sampler for this observable, not the first model in a list.

    The custom product sampler is the existing approximate Matern x polynomial
    construction. Unsupported covariance compositions fail explicitly.
    """
    train_x = require_fp64(model.train_inputs[0], "GP training inputs")
    require_fp64(model.train_targets, "GP training targets")
    require_fp64_module(model, "GP model")
    kernel = model.covar_module
    base = kernel.base_kernel if isinstance(kernel, ScaleKernel) else kernel
    if isinstance(base, (RBFKernel, MaternKernel)):
        paths = draw_matheron_paths(model, sample_shape=torch.Size([n_samples]))
        require_fp64_module(paths, "Matheron paths")
    elif isinstance(kernel, ScaleKernel) and isinstance(base, ProductKernel):
        factors = list(base.kernels)
        matern = [k for k in factors if isinstance(k, MaternKernel)]
        poly = [k for k in factors if isinstance(k, PolynomialKernel)]
        if len(factors) != 2 or len(matern) != 1 or len(poly) != 1:
            raise ValueError("Expected a scaled Matern x polynomial product kernel")
        md, pd = matern[0].active_dims, poly[0].active_dims
        if (
            md is None
            or pd is None
            or pd.numel() != 1
            or sorted(md.tolist() + pd.tolist()) != list(range(train_x.shape[-1]))
        ):
            raise ValueError(
                "Product kernel requires disjoint active dimensions covering the input"
            )
        paths = draw_product_kernel_post_paths(model, n_samples=n_samples)
    else:
        raise ValueError(
            f"Unsupported emittance pathwise kernel: {type(kernel).__name__}"
        )

    def checked_paths(xs):
        require_fp64(xs, "pathwise inputs")
        if xs.device != train_x.device:
            raise ValueError("Pathwise inputs and GP must be on the same device")
        return require_fp64(paths(xs), "pathwise output")

    checked_paths.n_samples = n_samples
    return checked_paths


def draw_poly_kernel_prior_paths(
    poly_kernel, n_samples
):  # poly_kernel is a scaled polynomial kernel
    c = require_fp64(poly_kernel.offset, "polynomial offset")
    degree = poly_kernel.power
    ws = torch.randn(size=[n_samples, 1, degree + 1], device=c.device, dtype=c.dtype)

    def paths(xs):
        require_fp64(xs, "polynomial inputs")
        if (
            len(xs.shape) == 2 and xs.shape[1] == 1
        ):  # xs must be n_samples x npoints x 1 dim
            xs = xs.repeat(n_samples, 1, 1)  # duplicate over batch (sample) dim

        coeffs = [math.comb(degree, i) for i in range(degree + 1)]
        X = torch.concat(
            [
                (coeff * c.pow(i)).sqrt() * xs.pow(degree - i)
                for i, coeff in enumerate(coeffs)
            ],
            dim=2,
        )
        W = ws.repeat(1, xs.shape[1], 1)  # ws is n_samples x 1 x 3 dim

        phis = W * X
        return torch.sum(phis, dim=-1)  # result tensor is shape n_samples x npoints

    return paths


def draw_product_kernel_prior_paths(model, n_samples):
    require_fp64(model.train_inputs[0], "GP training inputs")
    ndim = model.train_inputs[0].shape[1]
    matern_idx = next(
        i
        for i, k in enumerate(model.covar_module.base_kernel.kernels)
        if isinstance(k, MaternKernel)
    )
    matern_covar_module = copy.deepcopy(
        model.covar_module.base_kernel.kernels[matern_idx]
    )  # expects ProductKernel (Matern x Polynomial)
    matern_dims = copy.copy(
        model.covar_module.base_kernel.kernels[matern_idx].active_dims
    )
    # add assert matern
    matern_covar_module.active_dims = torch.arange(
        len(matern_dims), device=model.train_inputs[0].device
    )
    matern_covar_module = gpytorch.kernels.ScaleKernel(matern_covar_module).to(
        model.train_inputs[0]
    )
    matern_covar_module.outputscale = copy.copy(model.covar_module.outputscale.detach())

    mean_module = gpytorch.means.ZeroMean().to(model.train_inputs[0])

    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(model.train_inputs[0])
    likelihood.noise = copy.copy(model.likelihood.noise.detach()) + 1.0e-6

    outcome_transform = None
    input_transform = None

    # build zero-mean (ndim-1)-dimensional GP called matern_model
    # with kernel matched to the Matern component of the passed model

    matern_model = SingleTaskGP(
        train_X=torch.tensor(
            [[0.0] * (ndim - 1)],
            device=model.train_inputs[0].device,
            dtype=model.train_inputs[0].dtype,
        ),  # add index specification
        train_Y=torch.zeros(
            (1, 1),
            device=model.train_inputs[0].device,
            dtype=model.train_inputs[0].dtype,
        ),
        likelihood=likelihood,
        mean_module=mean_module,
        covar_module=matern_covar_module,
        outcome_transform=outcome_transform,
        input_transform=input_transform,
    )

    matern_prior_paths = draw_kernel_feature_paths(
        model=matern_model, sample_shape=torch.Size([n_samples]), num_features=2048
    )

    require_fp64_module(matern_prior_paths, "Matern features")

    poly_prior_paths = [
        draw_poly_kernel_prior_paths(k, n_samples)
        for k in model.covar_module.base_kernel.kernels
        if not isinstance(k, MaternKernel)
    ]
    poly_dims = [
        k.active_dims
        for k in model.covar_module.base_kernel.kernels
        if not isinstance(k, MaternKernel)
    ]

    def product_kernel_prior_paths(xs):
        require_fp64(xs, "product inputs")
        xs_matern = torch.index_select(xs, dim=-1, index=matern_dims)
        xs_poly = [torch.index_select(xs, dim=-1, index=dims) for dims in poly_dims]
        ys_poly = 1.0
        for i in range(len(poly_prior_paths)):
            ys_poly *= poly_prior_paths[i](xs_poly[i])
        return matern_prior_paths(xs_matern).reshape(n_samples, -1) * ys_poly

    return product_kernel_prior_paths


def draw_product_kernel_post_paths(model, n_samples, cpu=True):
    product_kernel_prior_paths = draw_product_kernel_prior_paths(
        model, n_samples=n_samples
    )

    train_x = model.train_inputs[0]

    train_y = model.train_targets.reshape(-1, 1)

    train_y = train_y - model.mean_module(train_x).reshape(train_y.shape)

    Knn = model.covar_module(train_x, train_x)

    sigma = torch.sqrt(model.likelihood.noise[0])

    K = Knn + sigma**2 * torch.eye(Knn.shape[0], device=Knn.device, dtype=Knn.dtype)

    prior_residual = train_y.repeat(n_samples, 1, 1).reshape(
        n_samples, -1
    ) - product_kernel_prior_paths(train_x)
    prior_residual -= sigma * torch.randn_like(prior_residual)

    Lnn = torch.linalg.cholesky(K.to_dense())
    batched_lnn = torch.stack([Lnn] * n_samples)
    batched_lnnt = torch.stack([Lnn.T] * n_samples)

    vbar = torch.linalg.solve(batched_lnn, prior_residual)
    v = torch.linalg.solve(batched_lnnt, vbar)
    v = v.reshape(-1, 1)

    v = v.reshape(n_samples, -1, 1)
    v_t = v.transpose(1, 2)

    def post_paths(xs):
        if getattr(model, "input_transform", None) is not None:
            xs = model.input_transform(xs)

        K_update = model.covar_module(train_x, xs.to(train_x))

        update = torch.matmul(v_t, K_update)
        update = update.reshape(n_samples, -1)

        prior = product_kernel_prior_paths(xs)

        post = prior + update + model.mean_module(xs)
        if getattr(model, "outcome_transform", None) is not None:
            post = model.outcome_transform.untransform(post)[0]

        return post

    post_paths.n_samples = n_samples

    return post_paths


def draw_linear_product_kernel_prior_paths(model, n_samples):
    outputscale = copy.copy(model.covar_module.outputscale.detach())
    kernels = []
    dims = []

    for i in range(len(model.covar_module.base_kernel.kernels)):
        lin_kernel = copy.deepcopy(model.covar_module.base_kernel.kernels[i])
        kernels += [lin_kernel]
        dims += [lin_kernel.active_dims]

    lin_prior_paths = [
        draw_poly_kernel_prior_paths(kernel, n_samples) for kernel in kernels
    ]

    def linear_product_kernel_prior_paths(xs):
        require_fp64(xs, "linear product inputs")
        ys_lin = []
        for i in range(len(lin_prior_paths)):
            xs_lin = torch.index_select(xs, dim=-1, index=dims[i])
            ys_lin += [lin_prior_paths[i](xs_lin)]
        output = 1.0
        for ys in ys_lin:
            output *= ys
        return outputscale.sqrt() * output

    return linear_product_kernel_prior_paths


def draw_linear_product_kernel_post_paths(model, n_samples, cpu=True):
    linear_product_kernel_prior_paths = draw_linear_product_kernel_prior_paths(
        model, n_samples=n_samples
    )

    train_x = model.train_inputs[0]

    train_y = model.train_targets.reshape(-1, 1)

    train_y = train_y - model.mean_module(train_x).reshape(train_y.shape)

    Knn = model.covar_module(train_x, train_x)

    sigma = torch.sqrt(model.likelihood.noise[0])

    K = Knn + sigma**2 * torch.eye(Knn.shape[0], device=Knn.device, dtype=Knn.dtype)

    prior_residual = train_y.repeat(n_samples, 1, 1).reshape(
        n_samples, -1
    ) - linear_product_kernel_prior_paths(train_x)
    prior_residual -= sigma * torch.randn_like(prior_residual)

    Lnn = torch.linalg.cholesky(K.to_dense())
    batched_lnn = torch.stack([Lnn] * n_samples)
    batched_lnnt = torch.stack([Lnn.T] * n_samples)

    vbar = torch.linalg.solve(batched_lnn, prior_residual)
    v = torch.linalg.solve(batched_lnnt, vbar)
    v = v.reshape(-1, 1)

    v = v.reshape(n_samples, -1, 1)
    v_t = v.transpose(1, 2)

    def post_paths(xs):
        if getattr(model, "input_transform", None) is not None:
            xs = model.input_transform(xs)

        K_update = model.covar_module(train_x, xs.to(train_x))

        update = torch.matmul(v_t, K_update)
        update = update.reshape(n_samples, -1)

        prior = linear_product_kernel_prior_paths(xs)

        post = prior + update + model.mean_module(xs)
        if getattr(model, "outcome_transform", None) is not None:
            post = model.outcome_transform.untransform(post)[0]

        return post

    post_paths.n_samples = n_samples

    return post_paths


def compare_sampling_methods(
    model, domain, scan_dim, n_samples_per_batch=100, n_batches=100, verbose=False
):
    from matplotlib import pyplot as plt

    ndim = model.train_inputs[0].shape[-1]
    tkwargs = dict(dtype=torch.float64, device=model.train_inputs[0].device)
    xs_1d_scan = torch.zeros(100, ndim, **tkwargs)

    xlin = torch.linspace(*domain[scan_dim], 100, **tkwargs)

    xs_1d_scan[:, scan_dim] = xlin

    all_pathwise_samples = torch.empty((0, 100), **tkwargs)
    all_standard_samples = torch.empty((0, 100), **tkwargs)

    for i in range(n_batches):
        if verbose:
            print("batch", i)

        # pathwise sampling
        post_paths = draw_product_kernel_post_paths(
            #         post_paths = draw_linear_product_kernel_post_paths(
            model,
            n_samples=n_samples_per_batch,
        )

        pathwise_samples = post_paths(xs_1d_scan).detach()

        # standard sampling
        p = model.posterior(xs_1d_scan)
        s = p.rsample(torch.Size([n_samples_per_batch]))
        standard_samples = s.reshape(n_samples_per_batch, -1).detach()

        # cat results
        all_pathwise_samples = torch.cat(
            (all_pathwise_samples, pathwise_samples), dim=0
        )
        all_standard_samples = torch.cat(
            (all_standard_samples, standard_samples), dim=0
        )

    fig, ax = plt.subplots(1)

    ax.fill_between(
        xlin.squeeze().cpu(),
        torch.quantile(all_standard_samples, 0.025, dim=0).cpu(),
        torch.quantile(all_standard_samples, 0.975, dim=0).cpu(),
        color="C0",
        alpha=0.3,
        label="Built-in Posterior Sampling 95% CI",
    )
    ax.plot(
        xlin.squeeze().cpu(),
        torch.mean(all_standard_samples, dim=0).cpu(),
        color="C0",
        linewidth=5,
        label="Built-in Posterior Mean",
    )

    ax.plot(
        xlin.squeeze().cpu(),
        torch.quantile(all_pathwise_samples, 0.975, dim=0).cpu(),
        c="k",
        linestyle="--",
        label="Pathwise Posterior Sampling 95% CI",
    )
    ax.plot(
        xlin.squeeze().cpu(),
        torch.quantile(all_pathwise_samples, 0.025, dim=0).cpu(),
        c="k",
        linestyle="--",
    )

    ax.plot(
        xlin.squeeze().cpu(),
        torch.mean(all_pathwise_samples, dim=0).cpu(),
        color="k",
        label="Pathwise Sampling Posterior Mean",
    )

    # ax.scatter(x_obs, y_obs, c='k', label='Observations')
    ax.legend(loc="upper center")

    ax.set_ylabel("Output")
    ax.set_title("Product Kernel Posterior Sampling Comparison")

    scan_param = "$x_{{{0}}}$".format(str(scan_dim))

    xlabel = scan_param

    ax.set_xlabel(xlabel)
    textstr = r"$ndim=%d$" % (int(xs_1d_scan.shape[1]),)

    # these are matplotlib.patch.Patch properties
    props = dict(boxstyle="round", facecolor="wheat", alpha=0.5)

    # place a text box in upper left in axes coords
    ax.text(
        0.95,
        0.05,
        textstr,
        transform=ax.transAxes,
        fontsize=14,
        verticalalignment="bottom",
        horizontalalignment="right",
        bbox=props,
    )

    plt.tight_layout()
    plt.show()
    plt.close()
