"""Exploratory reference capture; no acceptance thresholds or production edits."""

import json
import os
import time
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr, kendalltau
from bax_algorithms import emittance as em
from bax_algorithms.pathwise import optimize as opt

OUT = Path(os.environ["PHASE8_EVIDENCE"])


def record(name, value):
    with (OUT / (name + ".jsonl")).open("a") as f:
        f.write(json.dumps(value, default=str) + "\n")


def install(label):
    original_de, original_fit = opt.differential_evolution, em.minimize
    original_compute = em.compute_emit_bmag
    counter = [0]

    def fit(*a, **kw):
        t = time.perf_counter()
        r = original_fit(*a, **kw)
        record(
            label + "-fits",
            dict(
                nit=int(r.nit),
                nfev=int(r.nfev),
                success=bool(r.success),
                message=str(r.message),
                seconds=time.perf_counter() - t,
                finite=bool(np.isfinite(r.x).all()),
            ),
        )
        return r

    def de(fun, *a, **kw):
        counter[0] += 1
        run = counter[0]
        calls = [0]
        captured = []

        def wrapped(x):
            y = fun(x)
            calls[0] += 1
            np.savez_compressed(
                OUT / f"{label}-de-{run:03}-{calls[0]:03}.npz", x=x, y=y
            )
            if len(captured) < 2:
                captured.append((x.copy(), np.asarray(y).copy()))
            return y

        t = time.perf_counter()
        r = original_de(wrapped, *a, **kw)
        record(
            label + "-de",
            dict(
                run=run,
                nit=int(r.nit),
                nfev=int(r.nfev),
                fun=float(r.fun),
                success=bool(r.success),
                message=str(r.message),
                seconds=time.perf_counter() - t,
                options={k: str(v) for k, v in kw.items()},
                calls=calls[0],
            ),
        )
        if label == "emittance" and run == 1:

            def independent(y, r, twiss_design=None, maxiter=None):
                shape = y.shape[:-2]
                n = int(np.prod(shape))
                ys = y.reshape(n, *y.shape[-2:])
                rs = np.broadcast_to(r, (*shape, *r.shape[-3:])).reshape(
                    n, *r.shape[-3:]
                )
                ts = (
                    None
                    if twiss_design is None
                    else np.broadcast_to(
                        twiss_design, (*shape, *twiss_design.shape[-2:])
                    ).reshape(n, *twiss_design.shape[-2:])
                )
                results = [
                    original_compute(
                        ys[i : i + 1],
                        rs[i : i + 1],
                        None if ts is None else ts[i : i + 1],
                        maxiter,
                    )
                    for i in range(n)
                ]
                return {
                    k: None
                    if results[0][k] is None
                    else np.concatenate([v[k] for v in results]).reshape(
                        *shape, *results[0][k].shape[1:]
                    )
                    for k in results[0]
                }

            em.compute_emit_bmag = independent
            try:
                for i, (x, y) in enumerate(captured):
                    z = np.asarray(fun(x))
                    np.savez_compressed(
                        OUT / f"{label}-objective-replay-{i}.npz",
                        x=x,
                        joint=y,
                        independent=z,
                    )
                    assert y.shape == z.shape, (y.shape, z.shape)
                    y, z = y.reshape(-1), z.reshape(-1)
                    assert y.size == x.shape[1], (y.shape, x.shape)
                    mask = np.isfinite(y) & np.isfinite(z)
                    a, b = y[mask], z[mask]
                    ia = np.flatnonzero(mask)
                    k = min(5, len(a))
                    order_a = ia[np.argsort(a)[:k]]
                    order_b = ia[np.argsort(b)[:k]]
                    record(
                        "objective-ranking",
                        dict(
                            call=i,
                            finite=int(mask.sum()),
                            total=int(y.size),
                            spearman=float(spearmanr(a, b).statistic)
                            if k > 1
                            else None,
                            kendall=float(kendalltau(a, b).statistic)
                            if k > 1
                            else None,
                            top5_overlap=len(set(order_a) & set(order_b)),
                            winner_joint=int(order_a[0]) if k else None,
                            winner_independent=int(order_b[0]) if k else None,
                            regret=float(z[order_a[0]] - z[order_b[0]]) if k else None,
                        ),
                    )
            finally:
                em.compute_emit_bmag = compute
        return r

    def compute(y, r, *a, **kw):
        # Capture first actual DE reconstruction batch, without altering inputs.
        if counter[0] and not (OUT / f"{label}-actual-scan.npz").exists():
            np.savez_compressed(
                OUT / f"{label}-actual-scan.npz",
                y=y,
                r=r,
                twiss=a[0] if a and a[0] is not None else np.array([]),
                maxiter=a[1] if len(a) > 1 and a[1] is not None else -1,
            )
        return original_compute(y, r, *a, **kw)

    em.minimize = fit
    opt.differential_evolution = de
    em.compute_emit_bmag = compute


def coupling():
    rng = np.random.default_rng(2718)
    q = np.linspace(-2, 2, 11)
    r = np.zeros((11, 2, 2))
    r[:, 0, 0] = 1
    r[:, 0, 1] = q
    r[:, 1, 1] = 1
    A = np.stack([np.ones_like(q), 2 * q, q * q], axis=-1)
    y = (A @ np.array([2.0, 0.3, 1.0]))[:, None] * (1 + rng.normal(0, 0.03, (11, 1)))
    good = (A @ np.array([1.0, 0.1, 2.0]))[:, None] * (1 + rng.normal(0, 0.03, (11, 1)))
    bad_r = r.copy()
    bad_r[:, 0, 1] *= 1e-4
    bad = good.copy()
    crop = good.copy()
    crop[:3] = np.nan
    for name, ys, rs in [
        ("alone", [y], [r]),
        ("well", [y, good], [r, r]),
        ("ill", [y, bad], [r, bad_r]),
        ("cropped", [y, crop], [r, r]),
    ]:
        for limit in [20, 500]:
            try:
                v = em.compute_emit_bmag(np.stack(ys), np.stack(rs), maxiter=limit)
                record(
                    "coupling",
                    dict(
                        case=name,
                        maxiter=limit,
                        emittance=v["emittance"].tolist(),
                        beam_matrix=v["beam_matrix"].tolist(),
                        finite=bool(np.isfinite(v["emittance"]).all()),
                    ),
                )
            except Exception as e:
                record("coupling", dict(case=name, maxiter=limit, error=repr(e)))


def actual():
    p = OUT / "emittance-actual-scan.npz"
    if not p.exists():
        raise RuntimeError("No actual emittance DE scan captured")
    d = np.load(p)
    y, r = d["y"], d["r"]
    shape = y.shape[:-2]
    n = int(np.prod(shape))
    y = y.reshape(n, *y.shape[-2:])
    r = np.broadcast_to(r, (*shape, *r.shape[-3:])).reshape(n, *r.shape[-3:])
    limit = int(d["maxiter"])
    limit = 20 if limit < 0 else limit
    joint = em.compute_emit_bmag(y, r, maxiter=limit)["emittance"].ravel()
    single = np.array(
        [
            em.compute_emit_bmag(y[i : i + 1], r[i : i + 1], maxiter=limit)[
                "emittance"
            ].item()
            for i in range(n)
        ]
    )
    np.savez_compressed(OUT / "actual-coupling.npz", joint=joint, single=single)
    mask = np.isfinite(joint) & np.isfinite(single)
    a, b = joint[mask], single[mask]
    record(
        "actual-coupling",
        dict(
            n=n,
            finite=int(mask.sum()),
            spearman=float(spearmanr(a, b).statistic) if len(a) > 1 else None,
            kendall=float(kendalltau(a, b).statistic) if len(a) > 1 else None,
            max_abs=float(np.max(abs(a - b))) if len(a) else None,
        ),
    )


if __name__ == "__main__":
    install("synthetic")
    coupling()
    actual()
