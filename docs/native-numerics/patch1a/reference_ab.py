"""Replay identical captured scans in A and B, using one Xopt/SciPy environment.

Run in isolated processes with the respective source roots on PYTHONPATH.
No historical Reference A environment is modified.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def run(source, scan, output):
    import torch
    import scipy
    import xopt
    import bax_algorithms.emittance as emittance

    assert Path(emittance.__file__).resolve().is_relative_to(source.resolve())
    torch.set_default_dtype(torch.float32)
    torch.manual_seed(3)
    np.random.seed(3)
    data = np.load(scan, allow_pickle=False)
    fit = []
    minimize = emittance.minimize

    def capture(*args, **kwargs):
        result = minimize(*args, **kwargs)
        fit.append(
            dict(
                success=bool(result.success),
                status=int(result.status),
                nit=int(result.nit),
                loss=float(result.fun),
                message=str(result.message),
            )
        )
        return result

    emittance.minimize = capture
    values = emittance.compute_emit_bmag(
        data["y"], data["r"], data["twiss"], maxiter=int(data["maxiter"])
    )
    np.savez(output.with_suffix(".npz"), **values)
    alg = emittance.PathwiseMinimizeEmittance(
        x_key="x", observable_names_ordered=["x"], n_steps_measurement_param=11
    )
    x = torch.tensor([[0.123456789123]], dtype=torch.float64)
    bounds = torch.tensor(
        [[-0.234567890123, -1.0], [0.987654321987, 1.0]], dtype=torch.float64
    )
    scan_values = alg.get_meas_scan_inputs(x, bounds)
    output.write_text(
        json.dumps(
            {
                "source": str(emittance.__file__),
                "xopt": str(xopt.__file__),
                "torch": torch.__version__,
                "scipy": scipy.__version__,
                "numpy": np.__version__,
                "fits": fit,
                "defaults": {
                    name: str(getattr(alg, name).dtype)
                    for name in ("rmat_x", "rmat_y", "twiss0_x", "twiss0_y")
                },
                "scan_dtype": str(scan_values.dtype),
                "scan": scan_values.detach().tolist(),
                "expected_grid": torch.linspace(
                    bounds[0, 0], bounds[1, 0], 11, dtype=torch.float64
                ).tolist(),
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def compare(a, b, report):
    ja, jb = [json.loads(p.read_text()) for p in (a, b)]
    va, vb = [np.load(p.with_suffix(".npz"), allow_pickle=False) for p in (a, b)]
    assert ja["xopt"] == jb["xopt"]
    for package in ("torch", "scipy", "numpy"):
        assert ja[package] == jb[package]
    errors = {}
    assert va.files == vb.files
    for key in va.files:
        aa, bb = va[key], vb[key]
        assert aa.shape == bb.shape and bb.dtype == np.float64
        np.testing.assert_array_equal(np.isnan(aa), np.isnan(bb))
        np.testing.assert_allclose(aa, bb, rtol=1e-9, atol=1e-12, equal_nan=True)
        finite = np.isfinite(aa) & np.isfinite(bb)
        errors[key] = (
            float(np.max(np.abs(aa[finite] - bb[finite]))) if finite.any() else None
        )
    assert len(ja["fits"]) == len(jb["fits"]) == 1
    for key in ("success", "status", "nit"):
        assert ja["fits"][0][key] == jb["fits"][0][key]
    np.testing.assert_allclose(
        ja["fits"][0]["loss"], jb["fits"][0]["loss"], rtol=1e-9, atol=1e-12
    )
    assert set(jb["defaults"].values()) == {"torch.float64"}
    assert jb["scan_dtype"] == "torch.float64"
    expected = np.asarray(jb["expected_grid"])
    err_a = float(np.max(np.abs(np.asarray(ja["scan"])[:, 0] - expected)))
    err_b = float(np.max(np.abs(np.asarray(jb["scan"])[:, 0] - expected)))
    assert err_b == 0.0
    report.write_text(
        json.dumps(
            {
                "scope": "fixed captured joint scan, same runtime; not full historical A/B notebook parity",
                "reconstruction_max_abs_difference": errors,
                "scan_grid_max_abs_error_A": err_a,
                "scan_grid_max_abs_error_B": err_b,
                "fits_A": ja["fits"],
                "fits_B": jb["fits"],
                "pass": True,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    for arg in ("source", "scan", "output"):
        p.add_argument(arg, type=Path)
    p = sub.add_parser("compare")
    for arg in ("a", "b", "report"):
        p.add_argument(arg, type=Path)
    args = parser.parse_args()
    if args.cmd == "run":
        run(args.source, args.scan, args.output)
    else:
        compare(args.a, args.b, args.report)
