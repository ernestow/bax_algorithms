"""Private authenticated loopback server, recording actual native execution."""

import argparse
from functools import wraps
import json
from pathlib import Path

import torch
import uvicorn
import torch_numerics
from torch_numerics.adapters.botorch import NativeCandidateGenerator
from bax_algorithms.emittance import EmittanceAlgorithm
from bax_algorithms.pathwise.optimize import DifferentialEvolution
from xopt.generators.bayesian.models import native


def install(device, event_path):
    def record(kind, tensor, **details):
        assert tensor.dtype == torch.float64 and tensor.device.type == device
        assert torch.isfinite(tensor).all()
        with event_path.open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        kind=kind,
                        device=str(tensor.device),
                        dtype=str(tensor.dtype),
                        **details,
                    )
                )
                + "\n"
            )

    solver = torch_numerics.minimize_lbfgsb

    @wraps(solver)
    def solve(objective, x0, *args, **kwargs):
        record("native_gp_solver", x0)
        return solver(objective, x0, *args, **kwargs)

    candidate = NativeCandidateGenerator.__call__

    @wraps(candidate)
    def acquire(self, initial_conditions, *args, **kwargs):
        record("native_acquisition", initial_conditions)
        return candidate(self, initial_conditions, *args, **kwargs)

    gp = native.fit_native_gp

    @wraps(gp)
    def fit_gp(*args, **kwargs):
        result = gp(*args, **kwargs)
        mll = args[0] if args else kwargs["mll"]
        record(
            "gp_result",
            next(mll.parameters()),
            status=result.status.name,
            message=result.message,
        )
        return result

    de = DifferentialEvolution.optimize

    @wraps(de)
    def optimize(self, *args, **kwargs):
        value = de(self, *args, **kwargs)
        if self.backend == "torch":
            assert self.last_run["backend"] == "torch"
            assert self.last_run["nonfinite_evaluations"] == 0
            record("native_de", value)
        return value

    reconstruct = EmittanceAlgorithm.evaluate_posterior_emittance

    @wraps(reconstruct)
    def fit(self, *args, **kwargs):
        value = reconstruct(self, *args, **kwargs)
        if self.reconstruction_backend == "torch":
            fit_record = self.last_reconstruction
            assert fit_record["success"] or fit_record["message"] == "ITERATION_LIMIT"
            for v in value:
                record("native_reconstruction", v)
            assert (value[0] > 0).all()
        return value

    torch_numerics.minimize_lbfgsb = solve
    NativeCandidateGenerator.__call__ = acquire
    native.fit_native_gp = fit_gp
    DifferentialEvolution.optimize = optimize
    EmittanceAlgorithm.evaluate_posterior_emittance = fit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "cuda"])
    parser.add_argument("port", type=int)
    parser.add_argument("record", type=Path)
    a = parser.parse_args()
    install(a.device, a.record)
    uvicorn.run(
        "xopt.generators.remote.cloudpickle_server:app",
        host="127.0.0.1",
        port=a.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
