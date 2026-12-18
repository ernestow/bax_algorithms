"""Audit actual BAX dispatch and capture all reference DE runs in adaptive steps."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import torch

from bax_algorithms.emittance import EmittanceAlgorithm
from bax_algorithms.pathwise.optimize import DifferentialEvolution
from bax_algorithms.pathwise import optimize as opt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "patch1c"))
from selection import capture, compare, normalize_scores, promote  # noqa: E402


class StepAudit:
    def __init__(self, out, name, de, reconstruction, device, capture=False):
        self.out = Path(out)
        self.name, self.de, self.reconstruction, self.device = (
            name,
            de,
            reconstruction,
            device,
        )
        self.capture = capture
        self.steps = []
        self.capture_count = 0

    def _solenoid_capture(self, folder, fn):
        """Reference scores, repeated fixed objective and actual native selection on both devices."""
        from torch_numerics.de_compatible import _select

        folder.mkdir(parents=True)
        original = opt.differential_evolution
        calls, states = [], []

        def de(fun, *args, **kwargs):
            assert kwargs["vectorized"] and not kwargs["polish"]

            def objective(x):
                raw = fun(x)
                r = normalize_scores(raw, x.shape[1])
                n = normalize_scores(fun(x), x.shape[1])
                np.testing.assert_allclose(r, n, rtol=1e-9, atol=1e-12)
                calls.append((x.copy(), r.copy(), n.copy()))
                return raw

            def callback(intermediate_result):
                states.append(
                    (
                        intermediate_result.population.T.copy(),
                        intermediate_result.population_energies.copy(),
                    )
                )

            return original(objective, *args, **dict(kwargs, callback=callback))

        with patch.object(opt, "differential_evolution", de):
            result = fn()
        assert len(calls) == len(states) + 1 and states
        reports = []
        for device in ("cpu", "cuda"):
            px, pr, pn = promote(*calls[0])
            for i, ((x, r, n), (sx, sr)) in enumerate(
                zip(calls[1:], states, strict=True), 1
            ):
                report, accept = compare(pr, r, pn, n)
                # Native slot replacement/promotion on the same historical scores.
                ts = [
                    torch.from_numpy(a).to(device)
                    for a in (px.T.copy(), pn, x.T.copy(), n)
                ]
                selected_x, selected_scores = _select(*ts)
                nx, _, nn = promote(
                    np.where((n <= pn)[None, :], x, px),
                    np.where(n <= pn, n, pn),
                    np.where(n <= pn, n, pn),
                )
                np.testing.assert_array_equal(selected_x.cpu().numpy(), nx.T)
                np.testing.assert_array_equal(selected_scores.cpu().numpy(), nn)
                np.savez_compressed(
                    folder / f"{device}-{i:03d}.npz",
                    parent_x=px,
                    trial_x=x,
                    parent_reference=pr,
                    trial_reference=r,
                    parent_native=pn,
                    trial_native=n,
                )
                px, pr, pn = promote(
                    np.where(accept[None, :], x, px),
                    np.where(accept, r, pr),
                    np.where(accept, n, pn),
                )
                np.testing.assert_allclose(px, sx, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(pr, sr, rtol=1e-12, atol=1e-12)
                reports.append(dict(device=device, generation=i, **report))
        (folder / "selection.json").write_text(json.dumps(reports, indent=2) + "\n")
        assert all(r["passed"] for r in reports), "Solenoid fixed selection gate failed"
        return result

    def step(self, X):
        algo = X.generator.algorithm
        assert algo.optimizer.backend == self.de
        if self.name == "emittance":
            assert algo.reconstruction_backend == self.reconstruction
        original_opt = DifferentialEvolution.optimize
        original_fit = EmittanceAlgorithm.evaluate_posterior_emittance
        de_records, fit_records = [], []

        def optimize(optimizer, *args, **kwargs):
            def run():
                return original_opt(optimizer, *args, **kwargs)

            if self.capture and optimizer is algo.optimizer:
                folder = (
                    self.out / "reference-trajectories" / f"de-{self.capture_count:04d}"
                )
                self.capture_count += 1
                if self.name == "emittance":
                    result = []
                    capture(
                        folder, SimpleNamespace(step=lambda: result.append(run())), algo
                    )
                    value = result[0]
                else:
                    value = self._solenoid_capture(folder, run)
            else:
                value = run()
            if optimizer is algo.optimizer:
                record = optimizer.last_run
                assert record and record["backend"] == self.de
                assert value.dtype == torch.float64 and value.device.type == self.device
                assert torch.isfinite(value).all() and np.isfinite(record["fun"])
                if self.de == "torch":
                    assert record["nonfinite_evaluations"] == 0
                    assert torch.device(record["device"]).type == self.device
                de_records.append(record)
            return value

        def fit(algorithm, *args, **kwargs):
            value = original_fit(algorithm, *args, **kwargs)
            if algorithm is algo:
                for v in value:
                    assert v.dtype == torch.float64 and v.device.type == self.device
                    assert torch.isfinite(v).all()
                assert (value[0] > 0).all()
                if self.reconstruction == "torch":
                    record = algorithm.last_reconstruction
                    assert record and torch.device(record["device"]).type == self.device
                    assert record["success"] or record["message"] == "ITERATION_LIMIT"
                    fit_records.append(record)
            return value

        before = len(X.data)
        with (
            patch.object(DifferentialEvolution, "optimize", optimize),
            patch.object(EmittanceAlgorithm, "evaluate_posterior_emittance", fit),
        ):
            X.step()
        assert len(X.data) == before + 1
        assert len(de_records) == algo.n_batch
        if self.name == "emittance" and self.reconstruction == "torch":
            assert len(fit_records) > len(de_records)
        for key in (
            "best_inputs",
            "best_objective",
            "input_execution_paths",
            "output_execution_paths",
        ):
            v = X.generator.algorithm_results[key]
            assert (
                v.dtype == torch.float64
                and v.device.type == self.device
                and torch.isfinite(v).all()
            ), key
        self.steps.append(
            dict(step=len(self.steps) + 1, de=de_records, fits=fit_records)
        )
        (self.out / "steps.json").write_text(
            json.dumps(self.steps, indent=2, allow_nan=False) + "\n"
        )
        X.data.to_csv(self.out / "observations.csv", index=False)

    def finish(self, X, recommendation, truth_score):
        expected = 15 if self.name == "solenoid_alignment" else 10
        initial = 3 if self.name == "solenoid_alignment" else 10
        assert len(self.steps) == expected and len(X.data) == expected + initial
        if "xopt_error" in X.data:
            assert not X.data.xopt_error.fillna(False).astype(bool).any()
        assert all(np.isfinite(float(v)) for v in recommendation.values())
        assert np.isfinite(truth_score) and truth_score >= 0
        if self.capture:
            assert self.capture_count == expected * X.generator.algorithm.n_batch
        (self.out / "result.json").write_text(
            json.dumps(
                dict(
                    steps=expected,
                    observations=len(X.data),
                    capture_count=self.capture_count,
                    recommendation=recommendation,
                    truth_score=truth_score,
                ),
                indent=2,
            )
            + "\n"
        )
