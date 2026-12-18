"""Fixed Reference B DE trajectory: capture first, hash, then replay CPU/CUDA.

Only the two-plane, emittance-only example is supported by this gate.
The reference trajectory supplies parent identities; native counterfactual
choices do not feed back into subsequent generations.
"""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def normalize_scores(raw, population_size):
    """Normalize only the singleton axis accepted by SciPy's vectorized DE."""
    scores = np.asarray(raw)
    if scores.dtype != np.float64 or scores.shape not in (
        (population_size,),
        (population_size, 1),
    ):
        raise ValueError(
            f"Expected FP64 scores ({population_size},) or "
            f"({population_size}, 1); got {scores.shape}, {scores.dtype}"
        )
    return scores.reshape(population_size)


def capture(out, X, algo):
    """Capture the first DE run of the existing notebook's one X.step()."""
    from bax_algorithms import emittance as em
    from bax_algorithms.pathwise import optimize as opt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    assert algo.x_key and algo.y_key and not algo.use_bmag and not algo.crop_scans
    assert algo.optimizer.minimize and not algo.optimizer.polish
    assert algo.maxiter_fit == 20
    n_samples = algo.n_samples
    original_de = opt.differential_evolution
    original_scan = em.compute_emit_bmag_quad_scan
    count = 0
    active = False
    calls = []
    states = []

    def scan(
        k,
        beamsize_squared,
        q_len,
        rmat,
        twiss_design=None,
        thin_lens=False,
        maxiter=None,
    ):
        rv = original_scan(
            k,
            beamsize_squared,
            q_len,
            rmat,
            twiss_design,
            thin_lens=thin_lens,
            maxiter=maxiter,
        )
        if active:
            assert maxiter == 20 and twiss_design is not None
            assert all(
                v.dtype == np.float64 for v in (k, beamsize_squared, rmat, twiss_design)
            )
            assert not calls, "Expected one joint scan per vectorized objective call"
            calls.append(
                dict(
                    k=k.copy(),
                    y=beamsize_squared.copy(),
                    r=rmat.copy(),
                    twiss=twiss_design.copy(),
                    q_len=np.float64(q_len),
                    thin_lens=bool(thin_lens),
                    maxiter=int(maxiter),
                    **{
                        f"reference_{key}": rv[key].copy()
                        for key in (
                            "emittance",
                            "beam_matrix",
                            "twiss_at_screen",
                            "bmag",
                        )
                    },
                )
            )
        return rv

    def de(fun, *args, **kwargs):
        nonlocal count, active
        assert count == 0, "Expected exactly one DE run in this example step"
        assert (
            kwargs["vectorized"]
            and not kwargs["polish"]
            and kwargs.get("callback") is None
        )
        assert kwargs.get("workers", 1) == 1 and kwargs.get("updating", "deferred") in (
            "deferred",
            "immediate",
        )
        assert kwargs.get("strategy", "best1bin") == "best1bin"

        def objective(x):
            nonlocal active, count
            assert x.ndim == 2 and x.dtype == np.float64
            calls.clear()
            active = True
            try:
                raw_scores = fun(x)
            finally:
                active = False
            if len(calls) != 1:
                raise AssertionError(
                    f"Expected one joint scan; got {len(calls)} "
                    f"for input shape {x.shape}"
                )
            scores = normalize_scores(raw_scores, x.shape[1])
            np.testing.assert_allclose(
                score(calls[0]["reference_emittance"], n_samples),
                scores,
                rtol=1e-9,
                atol=1e-12,
                equal_nan=True,
            )
            print(
                f"Capture call {count}: x={x.shape}, raw={np.shape(raw_scores)}, "
                f"canonical={scores.shape}, joint_scans={len(calls)}",
                flush=True,
            )
            np.savez_compressed(
                out / f"call-{count:03d}.npz",
                x=x.copy(),
                raw_scores=np.asarray(raw_scores).copy(),
                scores=scores.copy(),
                **calls[0],
            )
            count += 1
            return raw_scores

        def callback(intermediate_result):
            # SciPy callback exposes actual promoted physical population and retained energies.
            state = dict(
                x=intermediate_result.population.T.copy(),
                scores=intermediate_result.population_energies.copy(),
            )
            states.append(state)
            np.savez_compressed(out / f"state-{len(states):03d}.npz", **state)

        result = original_de(objective, *args, **dict(kwargs, callback=callback))
        assert count == result.nit + 1 == len(states) + 1 and result.nit >= 1
        np.savez_compressed(out / "final.npz", x=result.x, score=result.fun)
        save_json(
            out / "metadata.json",
            dict(
                n_samples=n_samples,
                calls=count,
                generations=int(result.nit),
                nfev=int(result.nfev),
                seed=kwargs.get("seed"),
                use_bmag=False,
                planes=2,
                note="Reference B actual notebook DE run; fixed posterior draws, no native feedback",
            ),
        )
        return result

    with (
        patch.object(em, "compute_emit_bmag_quad_scan", scan),
        patch.object(opt, "differential_evolution", de),
    ):
        X.step()
    assert count >= 2
    manifest = {f.name: digest(f) for f in sorted(out.iterdir()) if f.is_file()}
    save_json(out / "frozen-manifest.json", manifest)
    print(f"Frozen {count} reference objective calls before native replay")


def score(emittance, n_samples):
    """Exact two-plane, use_bmag=False objective reduction in BAX wrapper."""
    assert (
        emittance.ndim == 3
        and emittance.shape[0] == 2 * n_samples
        and emittance.shape[-1] == 1
    )
    assert emittance.dtype == np.float64
    return np.sqrt(emittance[:n_samples] * emittance[n_samples:]).sum(axis=0).ravel()


def promote(x, ref, native):
    """Reference best promoted to slot zero; carry both historical score arrays."""
    best = int(np.argmin(ref))
    order = np.arange(len(ref))
    order[[0, best]] = order[[best, 0]]
    return x[:, order], ref[order], native[order]


def compare(parent_ref, trial_ref, parent_native, trial_native):
    """One fixed parent/trial decision; do not recompute retained parent energies."""
    arrays = (parent_ref, trial_ref, parent_native, trial_native)
    assert all(a.dtype == np.float64 and a.shape == parent_ref.shape for a in arrays)
    ref_valid = np.isfinite(parent_ref) & np.isfinite(trial_ref)
    native_valid = np.isfinite(parent_native) & np.isfinite(trial_native)
    new_invalid = int(
        (np.isfinite(parent_ref) & ~np.isfinite(parent_native)).sum()
        + (np.isfinite(trial_ref) & ~np.isfinite(trial_native)).sum()
    )
    tie = ref_valid & (
        np.abs(parent_ref - trial_ref)
        <= 1e-6 * np.maximum(np.maximum(abs(parent_ref), abs(trial_ref)), 1e-12)
    )
    outside = ref_valid & ~tie
    ra = trial_ref <= parent_ref
    na = trial_native <= parent_native
    agreement = int((outside & native_valid & (ra == na)).sum())
    total = int(outside.sum())
    # Conservative: nonfinite scores make this population unqualified, not silently dropped.
    valid = bool(ref_valid.all() and native_valid.all())
    ref_best = native_best_ref = regret = None
    best_match = False
    if valid:
        ref_best = float(np.where(ra, trial_ref, parent_ref).min())
        native_scores = np.where(na, trial_native, parent_native)
        selected_ref = np.where(na, trial_ref, parent_ref)
        native_best_ref = float(selected_ref[np.argmin(native_scores)])
        regret = (native_best_ref - ref_best) / abs(ref_best) if ref_best != 0 else None
        best_match = native_best_ref - ref_best <= 0.01 * abs(ref_best)
    fraction = agreement / total if total else None
    report = dict(
        population=int(parent_ref.size),
        ties=int(tie.sum()),
        outside_ties=total,
        reference_accepts=int(ra.sum()),
        native_accepts=int(na.sum()),
        agreements=agreement,
        agreement_fraction=fraction,
        disagreement_slots=np.flatnonzero(
            outside & ((ra != na) | ~native_valid)
        ).tolist(),
        reference_invalid=int((~ref_valid).sum()),
        native_invalid=int((~native_valid).sum()),
        reference_invalid_fraction=float((~ref_valid).mean()),
        native_invalid_fraction=float((~native_valid).mean()),
        new_invalid=new_invalid,
        reference_best=ref_best,
        native_best_reference_score=native_best_ref,
        reference_best_relative_regret=regret,
        reference_best_match=bool(best_match),
        passed=bool(
            valid and total and fraction >= 0.95 and best_match and not new_invalid
        ),
    )
    return report, ra


def replay(frozen, out):
    import torch
    from bax_algorithms.native_reconstruction import compute_emit_bmag_quad_scan_native

    frozen, out = Path(frozen), Path(out)
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((frozen / "frozen-manifest.json").read_text())
    assert set(manifest) == {
        f.name for f in frozen.iterdir() if f.name != "frozen-manifest.json"
    }
    assert all(digest(frozen / name) == h for name, h in manifest.items())
    meta = json.loads((frozen / "metadata.json").read_text())
    assert (
        meta["planes"] == 2
        and not meta["use_bmag"]
        and meta["calls"] == meta["generations"] + 1
    )
    assert torch.cuda.is_available(), "CUDA required"
    reports, failures = [], []
    for device in ("cpu", "cuda"):
        for i in range(meta["calls"]):
            with np.load(frozen / f"call-{i:03d}.npz") as z:
                data = {k: z[k] for k in z.files}
            x, ref = data["x"], data["scores"]
            assert x.dtype == ref.dtype == np.float64
            np.testing.assert_array_equal(
                normalize_scores(data["raw_scores"], x.shape[1]), ref
            )
            assert data["maxiter"] == 20
            np.testing.assert_allclose(
                score(data["reference_emittance"], meta["n_samples"]),
                ref,
                rtol=1e-9,
                atol=1e-12,
                equal_nan=True,
            )
            ts = [
                torch.from_numpy(data[k]).to(device) for k in ("k", "y", "r", "twiss")
            ]
            args = (ts[0], ts[1], float(data["q_len"]), ts[2], ts[3])
            kwargs = dict(thin_lens=bool(data["thin_lens"]), maxiter=20)
            a = compute_emit_bmag_quad_scan_native(*args, **kwargs)
            b = compute_emit_bmag_quad_scan_native(*args, **kwargs)
            keys = ("emittance", "beam_matrix", "twiss_at_screen", "bmag")
            values = {}
            repeat = True
            invalid = 0
            for key in keys:
                assert a[key].dtype == b[key].dtype == torch.float64
                assert a[key].device.type == b[key].device.type == device
                repeat &= bool(
                    torch.allclose(
                        a[key], b[key], rtol=1e-9, atol=1e-12, equal_nan=True
                    )
                )
                values[key] = a[key].detach().cpu().numpy()
                invalid += int(
                    (
                        np.isfinite(data["reference_" + key])
                        & ~np.isfinite(values[key])
                    ).sum()
                )
            invalid += int(
                ((data["reference_emittance"] > 0) & (values["emittance"] <= 0)).sum()
            )
            native = score(values["emittance"], meta["n_samples"])
            # Verify objective repeatability as well as the physics arrays.
            repeat &= bool(
                np.allclose(
                    native,
                    score(b["emittance"].cpu().numpy(), meta["n_samples"]),
                    rtol=1e-9,
                    atol=1e-12,
                    equal_nan=True,
                )
            )
            fit = a["fit"]
            acceptable_status = fit.success or fit.message == "ITERATION_LIMIT"
            delta = native - ref
            finite = np.isfinite(delta)
            report = dict(
                device=device,
                call=i,
                repeat_match=repeat,
                new_invalid_physics=invalid,
                fit=dict(
                    success=fit.success,
                    message=fit.message,
                    nit=fit.nit,
                    nfev=fit.nfev,
                    loss=fit.fun if np.isfinite(fit.fun) else None,
                ),
                objective_delta_quantiles=np.quantile(
                    delta[finite], [0, 0.25, 0.5, 0.75, 1]
                ).tolist()
                if finite.any()
                else None,
            )
            if (
                not repeat
                or invalid
                or not acceptable_status
                or not np.isfinite(native).all()
                or not np.isfinite(ref).all()
            ):
                failures.append(f"{device}/call{i}: validity, status or repeatability")
            np.savez_compressed(
                out / f"{device}-call-{i:03d}.npz",
                native_scores=native,
                reference_scores=ref,
                x=x,
                **values,
            )
            if i == 0:
                px, pr, pn = promote(x, ref, native)
            else:
                comparison, accept = compare(pr, ref, pn, native)
                report["selection"] = comparison
                np.savez_compressed(
                    out / f"{device}-decision-{i:03d}.npz",
                    parent_x=px,
                    trial_x=x,
                    parent_reference=pr,
                    trial_reference=ref,
                    parent_native=pn,
                    trial_native=native,
                )
                if not comparison["passed"]:
                    failures.append(
                        f"{device}/generation{i}: replacement or reference-best gate"
                    )
                px, pr, pn = promote(
                    np.where(accept[None, :], x, px),
                    np.where(accept, ref, pr),
                    np.where(accept, native, pn),
                )
                with np.load(frozen / f"state-{i:03d}.npz") as state:
                    np.testing.assert_allclose(px, state["x"], rtol=1e-12, atol=1e-12)
                    np.testing.assert_allclose(
                        pr, state["scores"], rtol=1e-12, atol=1e-12
                    )
            reports.append(report)
            print(device, i, report, flush=True)
        with np.load(frozen / "final.npz") as final:
            np.testing.assert_allclose(px[:, 0], final["x"], rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(pr[0], final["score"], rtol=1e-12, atol=1e-12)
    assert all(digest(frozen / name) == h for name, h in manifest.items())
    save_json(
        out / "selection.json",
        dict(
            records=reports,
            failures=failures,
            pending=["separate full workloads", "integrated dispatch and HTTP"],
        ),
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frozen", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.frozen, args.out)
