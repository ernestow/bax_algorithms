"""Run full ten-step BAX workloads against separate authenticated CPU/CUDA servers."""

import argparse
import json
import os
import re
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import nbformat
from nbclient import NotebookClient
import requests


def prepare(root, device, folder):
    # Reuse the qualified original authenticated example; do not depend on
    # personal endpoints or tokens. Remove local diagnostic/plotting cells.
    p = root / "examples/http_generator_emittance_gpu_authenticated.ipynb"
    nb = nbformat.read(p, as_version=4)
    setup = []
    configured = {"n_obs_init": 0, "n_iter": 0}
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        s = c.source
        # The historical HTTP demonstration intentionally used n_iter=1.
        # Qualification always runs ten initial measurements and ten
        # adaptive steps, without rewriting the source example notebook.
        for key in configured:
            s, changed = re.subn(rf"(?m)^{key}[ \t]*=[ \t]*\d+\b", f"{key} = 10", s)
            configured[key] += changed
        if "X.random_evaluate(n_obs_init)" in s:
            setup.append(c)
            break
        if "numerical_optimizer = LBFGSOptimizer(" in s:
            s = s.replace(
                "numerical_optimizer = LBFGSOptimizer(n_restarts=10, max_time=2)",
                "from xopt.numerical_optimizer import NativeLBFGSOptimizer\n"
                "numerical_optimizer = NativeLBFGSOptimizer(n_restarts=10)",
            )
        if "algo = PathwiseMinimizeEmittance(**algo_kwargs)" in s:
            s = s.replace(
                "DifferentialEvolution(minimize=True, maxiter=10,",
                "DifferentialEvolution(backend='torch', minimize=True, maxiter=10,",
            )
            s = s.replace(
                "algo = PathwiseMinimizeEmittance(**algo_kwargs)",
                "algo = PathwiseMinimizeEmittance(reconstruction_backend='torch', **algo_kwargs)",
            )
            s = s.replace("use_cuda=True,", f"use_cuda={device == 'cuda'},")
            s = s.replace(
                "generator.gp_constructor.use_low_noise_prior = True",
                "generator.gp_constructor.use_low_noise_prior = True\n"
                "generator.gp_constructor.train_method = 'native_lbfgs'",
            )
            s += "\nassert algo.optimizer.backend == 'torch' and algo.reconstruction_backend == 'torch'\n"
            s += "assert generator.gp_constructor.train_method == 'native_lbfgs'\n"
            s += "assert generator.numerical_optimizer.name == 'native_LBFGS'\n"
        c.source = s
        setup.append(c)
    assert setup and "X.random_evaluate(n_obs_init)" in setup[-1].source
    assert configured == {"n_obs_init": 1, "n_iter": 1}, configured
    # CPU client, even when the backend is on GPU. Execute all adaptive steps.
    setup.append(
        nbformat.v4.new_code_cell(
            "assert not torch.cuda.is_available()\n"
            "assert n_obs_init == 10 and n_iter == 10\n"
            "for i in range(n_iter):\n"
            "    before = len(X.data)\n"
            "    X.step()\n"
            "    assert len(X.data) == before + 1\n"
            f"    X.data.to_csv({str(folder / 'observations.csv')!r}, index=False)\n"
            "    print('PASS remote adaptive step', i+1)\n"
            "assert len(X.data) == 20\n"
            "assert not X.data['xopt_error'].fillna(False).astype(bool).any()\n"
            "snapshot = X.generator.pull()\n"
            "assert snapshot.model is not None and snapshot.algorithm.optimizer.backend == 'torch'\n"
            "assert snapshot.algorithm.reconstruction_backend == 'torch'\n"
            "assert snapshot.gp_constructor.train_method == 'native_lbfgs'\n"
            "assert snapshot.numerical_optimizer.name == 'native_LBFGS'\n"
            "for p in snapshot.model.parameters():\n"
            "    assert p.dtype == torch.float64 and p.device.type == 'cpu' and torch.isfinite(p).all()\n"
            "for key in ('best_inputs','best_objective','input_execution_paths','output_execution_paths'):\n"
            "    t = snapshot.algorithm_results[key]\n"
            "    assert t.dtype == torch.float64 and t.device.type == 'cpu' and torch.isfinite(t).all()\n"
            "snapshot.use_cuda = False\n"
            "from bax_algorithms.utils import get_bax_mean_prediction, tuning_input_tensor_to_dict\n"
            "mean_optimizer = DifferentialEvolution(backend='torch', minimize=True, popsize=100, maxiter=100, verbose=True)\n"
            "x_tuning = get_bax_mean_prediction(snapshot, mean_optimizer)\n"
            "assert x_tuning.dtype == torch.float64 and torch.isfinite(x_tuning).all()\n"
            "recommendation = tuning_input_tensor_to_dict(snapshot, x_tuning)\n"
            "truth_x = torch.tensor([[recommendation.get(v, 0.0) for v in vocs.variable_names]], dtype=torch.float64)\n"
            "truth_score = float(eval_true_emittance(truth_x, use_bmag=use_bmag)[0])\n"
            "assert np.isfinite(truth_score) and truth_score >= 0\n"
            "import json\n"
            f"Path({str(folder / 'result.json')!r}).write_text(json.dumps(dict(steps=10, observations=20, recommendation=recommendation, truth_score=truth_score), allow_nan=False))\n"
            "X.generator.finalize()\n"
        )
    )
    nb.cells = setup
    for c in nb.cells:
        c.outputs = []
        c.execution_count = None
        compile(c.source, "<http notebook>", "exec")
    return nb


def run(root, out, kernel, device):
    folder = out / device
    folder.mkdir(parents=True)
    nb = prepare(root, device, folder)
    nbformat.write(nb, folder / "input.ipynb")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    token = secrets.token_urlsafe(32)
    env = os.environ.copy()
    env["XOPT_HTTP_GENERATOR_TOKEN"] = token
    with tempfile.TemporaryDirectory(prefix="phase8-http-") as tmp:
        path = Path(tmp) / "token"
        path.write_text(token)
        path.chmod(0o600)
        with (folder / "server.log").open("w") as log:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("server_probe.py")),
                    device,
                    str(port),
                    str(folder / "server-events.jsonl"),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                session = requests.Session()
                session.trust_env = False
                for _ in range(120):
                    assert proc.poll() is None, "Backend exited; inspect server.log"
                    try:
                        if session.get(url + "/openapi.json", timeout=1).ok:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("Backend readiness timed out")
                auth_url = url + "/sessions/nonexistent-phase8/state"
                for headers in ({}, {"Authorization": "Bearer invalid"}):
                    assert (
                        session.get(auth_url, headers=headers, timeout=5).status_code
                        == 401
                    )
                # A valid token must pass authentication, exposing only 404
                # for the nonexistent session.
                assert (
                    session.get(
                        auth_url,
                        headers={"Authorization": "Bearer " + token},
                        timeout=5,
                    ).status_code
                    == 404
                )
                with patch.dict(
                    os.environ,
                    {
                        "XOPT_REMOTE_URL": url,
                        "XOPT_TOKEN_FILE": str(path),
                        "CUDA_VISIBLE_DEVICES": "",
                        "NO_PROXY": "127.0.0.1,localhost",
                    },
                ):
                    try:
                        NotebookClient(
                            nb,
                            kernel_name=kernel,
                            timeout=3600,
                            resources={"metadata": {"path": str(folder)}},
                        ).execute()
                    finally:
                        nbformat.write(nb, folder / "executed.ipynb")
                events = [
                    json.loads(s)
                    for s in (folder / "server-events.jsonl").read_text().splitlines()
                ]
                counts = {
                    kind: sum(e["kind"] == kind for e in events)
                    for kind in (
                        "native_gp_solver",
                        "native_acquisition",
                        "native_de",
                        "native_reconstruction",
                    )
                }
                assert all(n >= 10 for n in counts.values()), counts
                assert all(
                    e["device"].split(":")[0] == device
                    and e["dtype"] == "torch.float64"
                    for e in events
                )
                (folder / "server-summary.json").write_text(
                    json.dumps(counts, indent=2) + "\n"
                )
                print("PASS authenticated HTTP", device, counts, flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("kernel")
    a = p.parse_args()
    for device in ("cpu", "cuda"):
        run(a.root.resolve(), a.out.resolve(), a.kernel, device)
