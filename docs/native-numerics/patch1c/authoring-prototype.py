import numpy as np
import math
from scipy.optimize import minimize
from _wolfe import search
from pathlib import Path
import sys

root = Path(sys.argv[1])  # BAX docs/native-numerics/patch1c
with np.load(root / "manufactured-input.npz") as d:
    Y, R, S = d["y"], d["r"], d["sigma"]


def problem(y, r):
    A = np.stack(
        (r[..., 0, 0] ** 2, 2 * r[..., 0, 0] * r[..., 0, 1], r[..., 0, 1] ** 2), axis=-1
    )
    xinit = np.linalg.pinv(A, rcond=1e-15) @ y
    a = np.sqrt(np.maximum(xinit[..., 0, 0], 1e-6))
    b = np.sqrt(np.maximum(xinit[..., 2, 0], 1e-6))
    c = np.clip(xinit[..., 1, 0] / (a * b), -1 + 1e-6, 1 - 1e-6)
    x = np.stack((a, b, c), -1).ravel()
    lo = np.full_like(x, -np.inf)
    hi = np.full_like(x, np.inf)
    lo[2::3] = -1 + 1e-6
    hi[2::3] = 1 - 1e-6

    def evaluate(x):
        a, b, c = np.moveaxis(x.reshape(*y.shape[:-2], 3), -1, 0)
        sigma = np.stack((a * a, a * b * c, b * b), -1)[..., None]
        z = np.sqrt(A @ sigma)
        res = z - np.sqrt(y)
        f = np.nansum(abs(res))
        d = (np.swapaxes(A, -1, -2) @ (np.sign(res) / (2 * z)))[..., 0]
        da, dc, db = np.moveaxis(d, -1, 0)
        g = np.stack(
            (2 * a * da + b * c * dc, 2 * b * db + a * c * dc, a * b * dc), -1
        ).ravel()
        return float(f), g

    return x, lo, hi, evaluate


def solver(
    x,
    lower_bound,
    u,
    evaluate,
    mode="more",
    maxiter=5000,
    ftol=1e-13,
    gtol=1e-10,
    maxls=20,
):
    pairs = []
    calls = 0

    def ev(z):
        nonlocal calls
        calls += 1
        return evaluate(z)

    f, g = ev(x)
    for n in range(maxiter + 1):
        pg = np.max(abs(x - np.clip(x - g, lower_bound, u)))
        if pg <= gtol:
            return f, n, calls, "PG", x
        if n == maxiter:
            return f, n, calls, "LIMIT", x

        def direction():
            theta = (
                pairs[-1][1].dot(pairs[-1][1]) / pairs[-1][0].dot(pairs[-1][1])
                if pairs
                else 1.0
            )
            cols = []
            signs = []

            def B(v):
                if not cols:
                    return theta * v
                W = np.stack(cols, axis=1)
                D = np.array(signs)
                return theta * v + W @ (D * (W.T @ v))

            for s, y in pairs:
                bs = B(s)
                sb = s.dot(bs)
                sy = s.dot(y)
                if sb > 0 and sy > 0:
                    cols.extend((bs / math.sqrt(sb), y / math.sqrt(sy)))
                    signs.extend((-1.0, 1.0))
            d = -g.copy()
            d = np.where(((x <= lower_bound) & (d < 0)) | ((x >= u) & (d > 0)), 0.0, d)
            inf = np.full_like(x, np.inf)
            safe = np.where(d != 0, d, 1.0)
            t = np.where(
                d > 0, (u - x) / safe, np.where(d < 0, (lower_bound - x) / safe, inf)
            )
            z = np.zeros_like(x)
            old = 0.0
            for endpoint in np.unique(t[np.isfinite(t)]).tolist() + [np.inf]:
                if not (d != 0).any():
                    break
                slope = d.dot(g + B(z))
                curvature = d.dot(B(d))
                if slope >= 0:
                    break
                delta = max(0.0, -slope / curvature) if curvature > 0 else np.inf
                if delta <= endpoint - old and np.isfinite(delta):
                    z = z + delta * d
                    break
                if not np.isfinite(endpoint):
                    break
                z = z + (endpoint - old) * d
                d = np.where(t <= endpoint, 0.0, d)
                old = endpoint
            xc = np.clip(x + z, lower_bound, u)
            free = (xc > lower_bound) & (xc < u)
            r = (g + B(xc - x))[free]
            du = -r / theta
            if r.size and cols:
                W = np.stack(cols, axis=1)[free]
                D = np.diag(signs)
                H = D + W.T @ W / theta
                try:
                    du = du + W @ np.linalg.solve(H, W.T @ r) / (theta * theta)
                except np.linalg.LinAlgError:
                    du = -r / theta
            psub = np.zeros_like(x)
            psub[free] = du

            def cap(base, p):
                safe = np.where(p != 0, p, 1.0)
                return max(
                    0.0,
                    np.min(
                        np.where(
                            p > 0,
                            (u - base) / safe,
                            np.where(p < 0, (lower_bound - base) / safe, inf),
                        )
                    ),
                )

            xb = np.clip(xc + min(1.0, cap(xc, psub)) * psub, lower_bound, u)
            if "proj" in mode:
                projected = np.clip(xc + psub, lower_bound, u)
                if g.dot(projected - x) < 0:
                    xb = projected
            p = xb - x
            if not np.isfinite(p).all() or g.dot(p) >= 0:
                p = xc - x
            if g.dot(p) >= 0:
                p = np.clip(x - g, lower_bound, u) - x
            return p, cap(x, p)

        accepted = False
        for attempt in range(2):
            p, cap = direction()
            slope = g.dot(p)
            if slope >= 0 or cap <= 0:
                break
            if mode == "old":
                alpha = min(1.0, cap)
                for _ in range(maxls):
                    t = np.clip(x + alpha * p, lower_bound, u)
                    s = t - x
                    if not (s != 0).any() or g.dot(s) >= 0:
                        break
                    fn, gn = ev(t)
                    if (
                        np.isfinite(fn)
                        and np.isfinite(gn).all()
                        and fn <= f + 1e-4 * g.dot(s)
                    ):
                        accepted = True
                        break
                    alpha *= 0.5
            else:
                cap = min(cap, 1e10)
                if n == 0:
                    cap = min(1.0, cap)
                alpha = min(1.0, cap)
                if n == 0:
                    alpha = min(alpha, 1.0 / np.linalg.norm(p))

                def fn_eval(alpha):
                    nonlocal t, s, fn, gn
                    t = np.clip(x + alpha * p, lower_bound, u)
                    s = t - x
                    fn, gn = ev(t)
                    return fn, gn.dot(p)

                t = s = fn = gn = None
                alpha, reason = search(fn_eval, f, slope, alpha, cap, maxls)
                accepted = alpha is not None and fn <= f + 1e-3 * g.dot(s)
            if accepted:
                break
            if not pairs or mode == "old":
                break
            pairs = []
        if not accepted:
            return f, n, calls, "FAIL", x
        y = gn - g
        sy = s.dot(y)
        if sy > max(1e-12 * np.linalg.norm(s) * np.linalg.norm(y), 0):
            pairs = (pairs + [(s, y)])[-10:]
        previous = f
        x, f, g = t, fn, gn
        if previous - f <= ftol * max(1.0, abs(previous), abs(f)):
            return f, n + 1, calls, "FTOL", x


if __name__ == "__main__":
    for name, y, r in [
        ("joint", Y, R),
        ("single0", Y[:1], R[:1]),
        ("single1", Y[1:], R[1:]),
    ]:
        x, lower_bound, u, ev = problem(y, r)
        sc = minimize(
            ev,
            x,
            jac=True,
            bounds=list(zip(lower_bound, u)),
            method="L-BFGS-B",
            options=dict(maxiter=5000, ftol=1e-13, gtol=1e-10),
        )
        print(name, "SCIPY", sc.fun, sc.nit, sc.nfev, sc.success)
        for mode in ["old", "more", "moreproj"]:
            f, n, c, st, z = solver(x, lower_bound, u, ev, mode)
            print(
                mode,
                f,
                n,
                c,
                st,
                "emit",
                np.prod(z.reshape(-1, 3)[:, :2], axis=1) * np.sqrt(1 - z[2::3] ** 2),
            )

if __name__ == "__main__":
    with np.load(root.parent / "patch0/evidence/emittance-actual-scan.npz") as d:
        y, r = d["y"], d["r"]
    x, lower_bound, u, ev = problem(y, r)
    print(
        "captured:",
        solver(
            x,
            lower_bound,
            u,
            ev,
            mode="moreproj",
            maxiter=20,
            gtol=1e-5,
            ftol=2.220446049250313e-9,
        )[:4],
    )
