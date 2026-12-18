# Reproduce and review native BAX integration

## 1. Select the qualified environment and repository revisions

The three repository roots are configurable; these are examples from the Fedora qualification. Use an existing environment rather than reinstalling packages. Use a clean disposable qualification worktree for a historical replay. Do not apply the historical correction a second time on the current worktrees after documentation closeout.

```bash
conda activate xopt-numerics-dev
export XOPT="$HOME/controls/Xopt/xopt-native-numerics"
export BAX="$HOME/controls/bax_algorithms"
export NUM="$HOME/controls/torch-numerics-phase8-lbfgsb-compatible"
export PYTHONPATH="$BAX:$XOPT:$NUM"
export PYTHONNOUSERSITE=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pip check
for repo in "$XOPT" "$BAX" "$NUM"; do
    git -C "$repo" rev-parse HEAD
    git -C "$repo" branch --show-current
    git -C "$repo" status --short
    git -C "$repo" remote -v
done
python - <<'PY'
import inspect, torch, scipy, numpy, botorch, gpytorch, xopt, bax_algorithms, torch_numerics
for m in (xopt, bax_algorithms, torch_numerics):
    print(m.__name__, inspect.getfile(m))
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
print(numpy.__version__, scipy.__version__, botorch.__version__, gpytorch.__version__)
PY
```

Compare HEAD, imports and versions with ACCEPTANCE.md and the preserved environment logs. Do not use a GPU-unavailable environment for CUDA qualification. Ensure the private workstation and local kernel/server bindings are isolated; use the isolated loopback HTTP helper and do not export production credentials. Archive evidence in Downloads, not repository source paths.

## 2. Restore the original replay input

The original correction archive phase8-patch2-r2.tgz contains xopt/docs/native-numerics/phase8-gp-recovery/observations.csv. Its exact SHA-256 is 1b5db0ac46e51945c061a3d50feeaff82bca28816807bf857580c7a6a11a1c02. The closeout installer restores only this exact CSV and validates 11 finite rows of x0, x1, xrms_sq and yrms_sq. It will refuse a substitute. The Git ignore rules may hide CSV files; inspect git check-ignore and later explicitly stage this one file only if review permits. The required original package stays on the workstation. Do not substitute later observations or invent data.

For reproduction on a future qualified snapshot, preserve the original library and solver revisions and execute the original recovery package's apply-and-test.sh in a disposable starting worktree following RECOVERY.md. For the HTTP recovery package, use its resume.sh only with the prior archive and original candidate hashes; its preflight intentionally rejects subsequent documentation edits. Keep the immutable source/evidence archives and manifest verification logs.

## 3. Existing scientific tests and integration runners

The following are reproducibility commands, not a request to repeat the passed gates now. Use a new evidence directory and a private local Jupyter kernelspec. Maintain exact settings, FP64 and all adaptive steps.

```bash
OUT=$(mktemp -d "$HOME/Downloads/phase8-reproduction-XXXXXX")
KROOT=$(mktemp -d)
export JUPYTER_PATH="$KROOT/share/jupyter"
python -m ipykernel install --prefix "$KROOT" --name phase8-repro
export REQUIRE_NATIVE_NUMERICS=1
(
    cd "$XOPT" &&
    python -m pytest -o addopts='' -ra --junitxml="$OUT/recovery.xml" \
        xopt/tests/generators/bayesian/test_native_trial_recovery.py &&
    python -m pytest -o addopts='' -ra --junitxml="$OUT/xopt-regression.xml"
)
(
    cd "$BAX" &&
    python -m pytest -ra --junitxml="$OUT/bax-regression.xml" &&
    env -u SMOKE_TEST python docs/native-numerics/patch2/qualify_integrated.py \
        "$BAX" "$OUT/integrated" phase8-repro &&
    env -u SMOKE_TEST python docs/native-numerics/patch2/qualify_http.py \
        "$BAX" "$OUT/http" phase8-repro
)
```

The workstations' immutable original Patch 2 and R2 scripts define the complete frozen solenoid/emittance fixed-population gates, targeted test selection and exact source verification. Use those scripts for full historical reproduction rather than inventing a replacement gate. See the BAX patch2 README and RECOVERY.md, and the original acceptance evidence, for the 95%/1% selection criteria. Preserving CPU visualization and all CUDA adaptive steps is mandatory. HTTP probes bind fresh local ports and check authenticated requests, snapshots and actually executed solver boundaries; this is not a deployment qualification.

To reproduce the captured GP observation diagnostic after restoring the CSV, run these commands from Xopt. The baseline replay must use the uncorrected qualified baseline adapter in a separate worktree; do not label a new patched run as baseline. Check JSON status for both devices and inspect NLL, including the first model limitation in ACCEPTANCE.md.

```bash
(
    cd "$XOPT" &&
    D=docs/native-numerics/phase8-gp-recovery &&
    python "$D/replay_gp.py" scipy "$D/observations.csv" "$OUT/captured-scipy.json" &&
    python "$D/replay_gp.py" native "$D/observations.csv" "$OUT/captured-native.json"
)
```

## 4. Remaining local notebook gate (run now, after closeout application)

The current Xopt test-notebooks.yml discovers all non-hidden notebooks and uses SMOKE_TEST=True, timeout 600 s per cell. It invokes scripts/test_http_notebook.py for three HTTP examples with isolated authenticated loopback services. The local runner executes the same full discovery set (51 at the reviewed snapshot) serially on a disposable source copy, without uv sync / dependency installation, preserving per-notebook logs and executed notebooks. Its outer watchdog permits 3600 s per notebook. This is complete notebook **coverage in CI-equivalent smoke mode**, distinct from full-budget Phase 8 scientific workload qualification already recorded. Existing benchmarking demonstration notebooks are executed only as part of the required suite, not to start a new performance study.

```bash
python "$XOPT/docs/native-numerics/phase8-gp-recovery/run_notebooks.py" \
    --xopt "$XOPT" --bax "$BAX" --numerics "$NUM" --out "$HOME/Downloads"
```

Run from the qualified environment in tmux if desired. Review notebook-status.tsv, logs, executed notebooks and SHA256SUMS in the generated evidence folder. The verification stage also runs read-only Ruff checks (modified Python and notebook files). A failure, timeout, missing result, or skip blocks progression. The runner is new and has been statically checked but not run against the Fedora scientific environment in this closeout. Do not claim a pass from syntax checks. Re-run only failed items after diagnosis; do not change acceptance criteria. Inspect archives for secrets before uploading.

## 5. Review and CI sequencing

After the notebook run, record the exact evidence digest and result in ACCEPTANCE.md. Review warning dispositions and acknowledge that Model 1 NLL is not SciPy-equivalent. Review git diff and git status in each worktree. Check ignored observations.csv, explicitly stage only that exact file when intentional, and inspect all staged changes before commit. Do not commit generated logs, secrets, installed kernels or temporary notebooks. No automatic commits or pushes.

After local acceptance and local commits, identify the private numerical repository and personal Xopt fork from git remote -v and verify each target with gh repo view --repo OWNER/REPO. Confirm the repo/branch and user authorization before pushing. The captured numerical workflow ci-infrastructure.yml checks runner infrastructure only: it is NOT scientific numerical CI. Confirm or implement appropriate native regression/notebook CI in the private repository before treating it as a gate. Use gh workflow list --repo OWNER/REPO, gh run list --repo OWNER/REPO --branch BRANCH --commit SHA and gh run view RUN_ID --repo OWNER/REPO to inspect actual coverage and exact commit checks. No upstream operations.

Ordering: local qualification → private native repository scientific CI → personal Xopt fork CI (lint, tests, notebook suite and required jobs) → explicit Ernest authorization → any upstream PR/CI. Do not dispatch upstream workflows as a diagnostic. Lack of CUDA runners does not establish CUDA CI qualification; retain qualified local CUDA evidence and document CI device scope. No S3DF/Kubernetes deployment without separate qualification.
