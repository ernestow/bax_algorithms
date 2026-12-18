"""Separate exploratory fixed-budget DE comparison, not a performance benchmark."""

# SciPy best1bin/dithering/LHS/early stop vs native rand/1/bin/uniform/fixed budget.
import json
import os
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import differential_evolution
from torch_numerics.de import minimize_de

out = Path(os.environ["PHASE8_EVIDENCE"])
for dim in (3, 4):
    center = np.linspace(-0.3, 0.3, dim)

    def f(x):
        return ((x - center[:, None]) ** 2).sum(axis=0)

    for seed in (1, 17, 2718):
        r = differential_evolution(
            f,
            [(-1, 1)] * dim,
            vectorized=True,
            polish=False,
            popsize=15,
            maxiter=10,
            seed=seed,
        )
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            c = torch.tensor(center, dtype=torch.float64, device=device)
            t = minimize_de(
                lambda x: ((x - c) ** 2).sum(-1),
                (-1.0, 1.0),
                dimensions=dim,
                population_size=15 * dim,
                generations=10,
                seed=seed,
                device=device,
            )
            with (out / "de-gap.jsonl").open("a") as h:
                h.write(
                    json.dumps(
                        dict(
                            dim=dim,
                            seed=seed,
                            device=device,
                            scipy_fun=float(r.fun),
                            scipy_nit=int(r.nit),
                            scipy_vector_calls=int(r.nfev),
                            native_fun=t.fun,
                            native_nit=t.nit,
                            native_candidate_evals=t.nfev,
                        )
                    )
                    + "\n"
                )
