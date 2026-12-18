from abc import ABC, abstractmethod
from typing import List, Literal
from collections.abc import Callable
from torch import Tensor
from xopt.pydantic import XoptBaseModel
from pydantic import Field, PrivateAttr
import torch
from bax_algorithms.precision import require_fp64
import numpy as np
import time
from scipy.optimize import differential_evolution


class VirtualOptimizer(XoptBaseModel, ABC):
    minimize: bool = Field(
        True,
        description="Whether to minimize (True) or maximize (False) the virtual objective",
    )
    verbose: bool = Field(
        False, description="Whether to print diagnostics during optimization."
    )

    @abstractmethod
    def optimize(
        self,
        virtual_objective: Callable,
        sample_functions_list: List[Callable],
        bounds: Tensor,
        n_samples: int,
        optimization_indeces: Tensor = None,
    ) -> Tensor:
        """
        Minimizes virtual objective sample functions and returns optimal inputs.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    @abstractmethod
    def _wrap_virtual_objective(
        self,
        virtual_objective: Callable,
        sample_functions_list: list[Callable],
        bounds: Tensor,
        n_samples: int,
        optimization_indeces: Tensor,
    ) -> Callable:
        """
        Wraps virtual objective function so inputs/outputs are suitable for optimization method.
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    @abstractmethod
    def _get_virtual_optimization_bounds(
        self, bounds: Tensor, n_samples: int, optimization_indeces: Tensor
    ) -> Tensor:
        """
        Get bounds for virtual optimization (may not be the same as bounds passed to optimizer).
        """
        raise NotImplementedError("This method should be implemented in subclasses.")

    def _get_target_function(
        self,
        virtual_objective: Callable,
        sample_functions_list: list[Callable],
        bounds: Tensor,
        n_samples: int,
        optimization_indeces: Tensor,
    ) -> Callable:
        """
        Multiply virtual objective by -1 if not in minimization mode (to maximize instead).
        """
        wrapped_virtual_objective = self._wrap_virtual_objective(
            virtual_objective,
            sample_functions_list,
            bounds,
            n_samples,
            optimization_indeces,
        )

        def target_function(x):
            if not self.minimize:
                return -1.0 * wrapped_virtual_objective(x)
            else:
                return wrapped_virtual_objective(x)

        return target_function


class DifferentialEvolution(VirtualOptimizer):
    backend: Literal["scipy", "torch"] = Field(
        "scipy", description="Opt-in native FP64 DE on the bounds device."
    )
    _last_run: dict | None = PrivateAttr(default=None)

    @property
    def last_run(self) -> dict | None:
        """Scalar diagnostics from the most recent optimization; not configuration."""
        return None if self._last_run is None else self._last_run.copy()

    popsize: int = Field(
        15,
        description="Number of points sampled in each generation of evolutionary algorithm.",
    )
    maxiter: int = Field(
        100, description="Max number of generations in the evolutionary algorithm."
    )
    polish: bool = Field(
        False,
        description="Whether to use gradient-based optimization after evolution to further optimize result.",
    )

    def optimize(
        self,
        virtual_objective: Callable,
        sample_functions_list: List[Callable],
        bounds: Tensor,
        n_samples: int,
        optimization_indeces: Tensor = None,
    ) -> Tensor:
        require_fp64(bounds, "DE bounds")
        self._last_run = None
        if self.verbose:
            start = time.time()
            print("Beginning BAX virtual optimization.")
        if self.backend == "torch":
            from torch_numerics.de_compatible import minimize_de_compatible

            if self.polish:
                raise NotImplementedError("Native DE does not support polishing")
            selected = (
                bounds
                if optimization_indeces is None
                else bounds[:, optimization_indeces]
            )
            lo, hi = selected[0].repeat(n_samples), selected[1].repeat(n_samples)

            def objective(population):
                require_fp64(population, "native DE population")
                if population.device != bounds.device:
                    raise ValueError("Native DE population must match bounds device")
                scores = self._tensor_scores(
                    population.T,
                    virtual_objective,
                    sample_functions_list,
                    bounds,
                    n_samples,
                    optimization_indeces,
                )
                size = population.shape[0]
                if scores.shape not in ((size,), (size, 1)):
                    raise ValueError(
                        f"Unexpected vectorized objective shape: {scores.shape}"
                    )
                scores = scores.reshape(size)
                return scores if self.minimize else -scores

            res = minimize_de_compatible(
                objective,
                (lo, hi),
                popsize=self.popsize,
                maxiter=self.maxiter,
                seed=1,
                polish=self.polish,
                device=bounds.device,
            )
            self._last_run = dict(
                backend="torch",
                device=str(bounds.device),
                dtype=str(res.x.dtype),
                success=res.success,
                message=res.message,
                nit=res.nit,
                nfev=res.nfev,
                vector_calls=res.vector_calls,
                nonfinite_evaluations=res.nonfinite_evaluations,
                fun=res.fun,
            )
            if res.message == "NO_FINITE_SCORE" or not torch.isfinite(res.x).all():
                raise RuntimeError(f"Native DE failed: {self._last_run}")
            require_fp64(res.x, "native DE result")
            if res.x.device != bounds.device:
                raise RuntimeError("Native DE result changed device")
        else:
            target_function = self._get_target_function(
                virtual_objective,
                sample_functions_list,
                bounds,
                n_samples,
                optimization_indeces,
            )
            de_bounds = self._get_virtual_optimization_bounds(
                bounds, n_samples, optimization_indeces
            )
            res = differential_evolution(
                target_function,
                bounds=de_bounds,
                vectorized=True,
                polish=self.polish,
                popsize=self.popsize,
                maxiter=self.maxiter,
                seed=1,
            )
            self._last_run = dict(
                backend="scipy",
                device="cpu",
                dtype=str(res.x.dtype),
                success=bool(res.success),
                message=str(res.message),
                nit=int(res.nit),
                nfev=int(res.nfev),
                fun=float(res.fun),
            )
        if self.verbose:
            print("BAX virtual optimization took:", time.time() - start, "seconds.")

        if optimization_indeces is not None:
            ndim = len(optimization_indeces)
        else:
            ndim = bounds.shape[-1]

        best_x = torch.as_tensor(
            res.x, device=bounds.device, dtype=bounds.dtype
        ).reshape(n_samples, 1, ndim)

        return best_x

    def _wrap_virtual_objective(
        self,
        virtual_objective: Callable,
        sample_functions_list: List[Callable],
        bounds: Tensor,
        n_samples: int,
        optimization_indeces: Tensor,
    ) -> Callable:
        def wrapped_virtual_objective(x):
            x = torch.as_tensor(x, device=bounds.device, dtype=bounds.dtype)
            return (
                self._tensor_scores(
                    x,
                    virtual_objective,
                    sample_functions_list,
                    bounds,
                    n_samples,
                    optimization_indeces,
                )
                .cpu()
                .numpy()
            )

        return wrapped_virtual_objective

    @staticmethod
    def _tensor_scores(
        x,
        virtual_objective,
        sample_functions_list,
        bounds,
        n_samples,
        optimization_indeces,
    ):
        # SciPy layout (sample*tuning dimension, population). Native DE transposes
        # its (population, dimension) tensor once, without a host array conversion.
        dim = x.shape[0] // n_samples
        x = x.reshape(n_samples, dim, -1).swapaxes(1, 2)
        if optimization_indeces is not None:
            x_p = bounds.mean(dim=0).repeat(*x.shape[:-1], 1)
            x_p[..., optimization_indeces] = x
        else:
            x_p = x
        res = virtual_objective(sample_functions_list, x_p, bounds)
        require_fp64(res, "virtual objective")
        if res.device != bounds.device:
            raise ValueError("Virtual objective must match bounds device")
        return res.sum(dim=0).detach()

    def _get_virtual_optimization_bounds(
        self, bounds: Tensor, n_samples: int, optimization_indeces: Tensor
    ) -> Tensor:
        """
        Get bounds for virtual optimization (may not be the same as bounds passed to optimizer).
        """
        if optimization_indeces is not None:
            return np.tile(
                bounds[..., optimization_indeces].detach().cpu().numpy().T,
                (n_samples, 1),
            )
        else:
            return np.tile(bounds.detach().cpu().numpy().T, (n_samples, 1))
