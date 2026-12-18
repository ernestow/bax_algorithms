"""Run complete CPU notebooks and full CUDA adaptive workloads, without recapture of r4."""

import argparse
import hashlib
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def prepare(root, name, de, reconstruction, device, out, integrated=False):
    nb = nbformat.read(root / "examples" / f"{name}.ipynb", as_version=4)
    # CPU retains every original cell. CUDA retains setup, every adaptive step,
    # mean predictions and results; plotting is CPU-only in the frozen Xopt.
    plots = {
        "solenoid_alignment": {12, 13, 14, 15, 16, 19, 20, 21, 22, 23},
        "emittance": {21, 22, 26, 27, 28},
    }[name]
    config = 7 if name == "solenoid_alignment" else 17
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        cell.outputs = []
        cell.execution_count = None
        s = cell.source
        if i == config:
            assert "DifferentialEvolution(minimize=True, maxiter=10," in s
            s = s.replace(
                "DifferentialEvolution(minimize=True, maxiter=10,",
                f"DifferentialEvolution(backend={de!r}, minimize=True, maxiter=10,",
            )
            if name == "emittance":
                assert "algo = PathwiseMinimizeEmittance(**algo_kwargs)" in s
                s = s.replace(
                    "algo = PathwiseMinimizeEmittance(**algo_kwargs)",
                    f"algo = PathwiseMinimizeEmittance(reconstruction_backend={reconstruction!r}, **algo_kwargs)",
                )
                assert "use_cuda=False," in s
                s = s.replace("use_cuda=False,", f"use_cuda={device == 'cuda'},")
            else:
                assert "algorithm=algo," in s
                s = s.replace(
                    "algorithm=algo,",
                    f"algorithm=algo,\n    use_cuda={device == 'cuda'},",
                )
            if integrated:
                # Phase 7 native acquisition does not support max_time. Explicitly
                # use its default iteration budget; not a timing comparison.
                s = s.replace(
                    "generator.gp_constructor.use_low_noise_prior = True",
                    "generator.gp_constructor.use_low_noise_prior = True\n"
                    "from xopt.numerical_optimizer import NativeLBFGSOptimizer\n"
                    'generator.gp_constructor.train_method = "native_lbfgs"\n'
                    "generator.numerical_optimizer = NativeLBFGSOptimizer(n_restarts=10)",
                )
            s += (
                f"\nimport sys\nsys.path.insert(0, {str(root / 'docs/native-numerics/patch2')!r})\n"
                f"from workload_checks import StepAudit\naudit = StepAudit({str(out)!r}, {name!r}, {de!r}, "
                f"{reconstruction!r}, {device!r}, capture={device == 'cpu' and de == 'scipy' and reconstruction == 'scipy' and not integrated})\n"
            )
        if "mean_optimizer = DifferentialEvolution(" in s:
            s = s.replace(
                "mean_optimizer = DifferentialEvolution(",
                f"mean_optimizer = DifferentialEvolution(backend={de!r}, ",
            )
        s = s.replace("X.step()", "audit.step(X)")
        cell.source = s
    if device == "cuda":
        # These are generated workload copies, not claimed as original full notebooks.
        nb.cells = [c for i, c in enumerate(nb.cells) if i not in plots]
    if name == "emittance":
        truth = (
            "truth_x = torch.tensor([[x_tuning_dict.get(v, 0.0) for v in vocs.variable_names]], dtype=torch.float64)\n"
            "truth_score = float(eval_true_emittance(truth_x, use_bmag=use_bmag)[0])"
        )
    else:
        truth = (
            "truth_scan = [compute_final_beam_position(x_tuning_dict | {'solenoid_field': float(q)}) "
            "for q in np.linspace(*variables[meas_param], algo.n_steps_measurement_param)]\n"
            "truth_score = float(sum(np.std([row[key] for row in truth_scan], ddof=1) "
            "for key in ('final_beam_x','final_beam_y')))"
        )
    nb.cells.append(
        nbformat.v4.new_code_cell(
            truth + "\naudit.finish(X, x_tuning_dict, truth_score)"
        )
    )
    for c in nb.cells:
        if c.cell_type == "code":
            compile(c.source, "<notebook>", "exec")
    return nb


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("kernel")
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument(
        "--stage", choices=["solenoid", "emittance", "integrated"], required=True
    )
    a = p.parse_args()
    root, out = a.root.resolve(), a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.stage == "solenoid":
        name, modes = "solenoid_alignment", [("scipy", "scipy"), ("torch", "scipy")]
    elif a.stage == "emittance":
        name, modes = (
            "emittance",
            [
                ("scipy", "scipy"),
                ("scipy", "torch"),
                ("torch", "scipy"),
                ("torch", "torch"),
            ],
        )
    else:
        name, modes = "emittance", [("torch", "torch")]
    results = []
    for device in ("cpu", "cuda"):
        for de, recon in modes:
            label = f"{name}-{device}-{de}-{recon}"
            folder = out / label
            folder.mkdir(exist_ok=False)
            nb = prepare(root, name, de, recon, device, folder, a.stage == "integrated")
            nbformat.write(nb, folder / "input.ipynb")
            report = dict(
                label=label,
                device=device,
                de=de,
                reconstruction=recon,
                full_original_cells=device == "cpu",
                integrated=a.stage == "integrated",
                original_sha256=hashlib.sha256(
                    (root / "examples" / f"{name}.ipynb").read_bytes()
                ).hexdigest(),
            )
            if a.prepare_only:
                report["status"] = "prepared"
            else:
                try:
                    print("EXECUTE", label, flush=True)
                    NotebookClient(
                        nb,
                        timeout=7200,
                        kernel_name=a.kernel,
                        resources={"metadata": {"path": str(folder)}},
                    ).execute()
                    report["status"] = "passed"
                except Exception as exc:
                    report.update(status="failed", error=str(exc))
                    print("FAILED", label, str(exc), flush=True)
                finally:
                    nbformat.write(nb, folder / "executed.ipynb")
            results.append(report)
            (out / "workloads.json").write_text(json.dumps(results, indent=2) + "\n")
    if any(r["status"] == "failed" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
