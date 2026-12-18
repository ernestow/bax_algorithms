"""Pure score/selection checks; independent of GPU and GP dependencies."""

import unittest
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.optimize import differential_evolution
from selection import capture, compare, normalize_scores, promote, score


class SelectionTests(unittest.TestCase):
    def test_normalize_scores(self):
        expected = np.arange(45, dtype=np.float64)
        for raw in (expected, expected[:, None]):
            np.testing.assert_array_equal(normalize_scores(raw, 45), expected)
        for bad in (
            expected[None, :],
            expected[:, None, None],
            expected.astype(np.float32),
            expected[:-1],
        ):
            with self.assertRaises(ValueError):
                normalize_scores(bad, 45)

    def test_capture_column_scores(self):
        # Exercise the actual capture wrapper, not just the selection math.
        # Fake only BAX physics; SciPy performs real vectorized DE and callbacks.
        em = ModuleType("bax_algorithms.emittance")
        opt = ModuleType("bax_algorithms.pathwise.optimize")
        bax = ModuleType("bax_algorithms")
        pathwise = ModuleType("bax_algorithms.pathwise")
        bax.emittance, bax.pathwise = em, pathwise
        pathwise.optimize = opt
        opt.differential_evolution = differential_evolution
        modules = {
            "bax_algorithms": bax,
            "bax_algorithms.emittance": em,
            "bax_algorithms.pathwise": pathwise,
            "bax_algorithms.pathwise.optimize": opt,
        }

        def scan(
            k,
            beamsize_squared,
            q_len,
            rmat,
            twiss_design,
            thin_lens=False,
            maxiter=None,
        ):
            emit = beamsize_squared[..., :1].copy()
            return dict(
                emittance=emit,
                beam_matrix=emit.copy(),
                twiss_at_screen=emit.copy(),
                bmag=emit.copy(),
            )

        em.compute_emit_bmag_quad_scan = scan
        algo = SimpleNamespace(
            x_key="x",
            y_key="y",
            use_bmag=False,
            crop_scans=False,
            n_samples=1,
            maxiter_fit=20,
            optimizer=SimpleNamespace(minimize=True, polish=False),
        )

        def objective(x):
            pop = x.shape[1]
            y = np.broadcast_to(
                (1 + ((x - 0.3) ** 2).sum(axis=0))[None, :, None], (2, pop, 3)
            ).copy()
            k = np.ones_like(y)
            r = np.ones((2, pop, 2, 2), dtype=np.float64)
            twiss = np.ones((2, pop, 1, 2), dtype=np.float64)
            rv = em.compute_emit_bmag_quad_scan(k, y, 0.1, r, twiss, maxiter=20)
            return score(rv["emittance"], 1)[:, None]

        def step():
            return opt.differential_evolution(
                objective,
                [(-2.0, 2.0)] * 3,
                vectorized=True,
                polish=False,
                maxiter=3,
                seed=1,
            )

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, modules):
            out = Path(tmp) / "capture"
            capture(out, SimpleNamespace(step=step), algo)
            meta = json.loads((out / "metadata.json").read_text())
            self.assertGreaterEqual(meta["calls"], 2)
            for i in range(meta["calls"]):
                with np.load(out / f"call-{i:03d}.npz") as data:
                    self.assertEqual(data["raw_scores"].shape, (45, 1))
                    np.testing.assert_array_equal(
                        data["raw_scores"][:, 0], data["scores"]
                    )
                    x, r = data["x"], data["scores"]
                if i == 0:
                    px, pr, pn = promote(x, r, r.copy())
                else:
                    report, accept = compare(pr, r, pn, r)
                    self.assertTrue(report["passed"])
                    px, pr, pn = promote(
                        np.where(accept[None, :], x, px),
                        np.where(accept, r, pr),
                        np.where(accept, r, pn),
                    )
                    with np.load(out / f"state-{i:03d}.npz") as state:
                        np.testing.assert_allclose(
                            px, state["x"], rtol=1e-12, atol=1e-12
                        )
                        np.testing.assert_allclose(
                            pr, state["scores"], rtol=1e-12, atol=1e-12
                        )
            with np.load(out / "final.npz") as final:
                np.testing.assert_allclose(px[:, 0], final["x"])
                self.assertEqual(pr[0], final["score"])

    def test_ties_and_regret(self):
        p = np.array([1.0, 2.0, 3.0, 4.0])
        t = np.array([1.0000001, 1.0, 4.0, 3.0])
        report, accepted = compare(p, t, p.copy(), t.copy())
        self.assertTrue(report["passed"])
        self.assertEqual(report["ties"], 1)
        self.assertEqual(report["outside_ties"], 3)
        self.assertEqual(report["reference_best_relative_regret"], 0.0)
        np.testing.assert_array_equal(accepted, [False, True, False, True])
        bad = t.copy()
        bad[1] = np.nan
        self.assertFalse(compare(p, t, p, bad)[0]["passed"])
        self.assertEqual(compare(p, t, p, bad)[0]["new_invalid"], 1)
        self.assertFalse(compare(p, p, p, p)[0]["passed"])

    def test_reference_best_regret(self):
        p = np.array([3.0, 4.0])
        t = np.array([1.0, 2.0])
        report, _ = compare(p, t, p, np.array([2.0, 1.0]))
        self.assertEqual(report["agreement_fraction"], 1.0)
        self.assertEqual(report["reference_best_relative_regret"], 1.0)
        self.assertFalse(report["passed"])

    def test_promotion_carries_native_score(self):
        x = np.array([[10.0, 20.0, 30.0]])
        xx, r, n = promote(x, np.array([3.0, 1.0, 2.0]), np.array([30.0, 10.0, 20.0]))
        np.testing.assert_array_equal(xx, [[20.0, 10.0, 30.0]])
        np.testing.assert_array_equal(r, [1.0, 3.0, 2.0])
        np.testing.assert_array_equal(n, [10.0, 30.0, 20.0])

    def test_score(self):
        emit = np.array(
            [[[1.0], [4.0]], [[9.0], [16.0]], [[4.0], [9.0]], [[16.0], [25.0]]]
        )
        np.testing.assert_array_equal(score(emit, 2), [14.0, 26.0])

    def test_actual_scipy_trajectory(self):
        calls, states = [], []

        def objective(x):
            # A batch-coupled objective: parent scores must be retained.
            y = ((x - 0.3) ** 2).sum(axis=0) + 0.02 * x.mean() ** 2
            calls.append((x.copy(), y.copy()))
            return y

        def callback(intermediate_result):
            states.append(
                (
                    intermediate_result.population.T.copy(),
                    intermediate_result.population_energies.copy(),
                )
            )

        result = differential_evolution(
            objective,
            [(-2.0, 2.0)] * 3,
            vectorized=True,
            updating="deferred",
            polish=False,
            maxiter=4,
            seed=1,
            callback=callback,
        )
        px, pr, pn = promote(*calls[0], calls[0][1].copy())
        for (x, r), (sx, sr) in zip(calls[1:], states, strict=True):
            rep, accept = compare(pr, r, pn, r)
            self.assertTrue(rep["passed"])
            px, pr, pn = promote(
                np.where(accept[None, :], x, px),
                np.where(accept, r, pr),
                np.where(accept, r, pn),
            )
            np.testing.assert_allclose(px, sx, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(pr, sr, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(px[:, 0], result.x)
        self.assertEqual(pr[0], result.fun)


if __name__ == "__main__":
    unittest.main()
