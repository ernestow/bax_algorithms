# Engineering review — native Xopt/BAX numerical routing

## Architecture

```mermaid
flowchart TD
  C["Xopt client / Jupyter notebook"] -->|"local or authenticated loopback HTTP"| G["Xopt BAX generator"]
  G --> GP["GP fitting: StandardModelConstructor"]
  GP --> POST["Posterior paths"]
  POST --> DE["BAX virtual optimization: DifferentialEvolution"]
  DE --> SCAN["Virtual beam scan / emittance reconstruction"]
  SCAN --> DE
  DE --> PATHS["Selected virtual execution paths"]
  PATHS --> ACQ["Xopt information-gain acquisition optimization"]
  ACQ --> C
  GP -. "opt-in native L-BFGS-B" .-> N["Pinned torch_numerics FP64"]
  DE -. "opt-in native DE" .-> N
  SCAN -. "opt-in joint reconstruction" .-> N
  ACQ -. "opt-in native optimization" .-> N
  N --> CPU["CPU"]
  N --> CUDA["CUDA"]
```

The client obtains the next setting; the server owns numerical execution for a remote session. CUDA availability on the client is not necessary. The server returns CPU-safe model/results for snapshot inspection. A local mean recommendation computed after the snapshot is diagnostic, not evidence of server execution.

## Review order and invariants

| Area | Files | Verify |
|---|---|---|
| GP fitting configuration and error propagation | Xopt xopt/generators/bayesian/models/standard.py | Native fitting is opt-in; exhausted retries raise ModelFittingError; SciPy and Adam branches are unchanged. |
| GP trial recovery | Xopt xopt/generators/bayesian/models/native.py | Only typed numerical trial exceptions after finite start become +inf; no fabricated gradients or hidden failures; exact state restored when failure occurs. Independent batches reject the whole unknown-row trial. |
| Optimizer contract | Xopt test_native_fitting_contract.py and test_native_trial_recovery.py under xopt/tests/generators/bayesian | CPU/CUDA deterministic recovery, unrelated exceptions, failure and rollback; separate shared-parameter scientific test verifies final objective and train/eval mode. |
| DE dispatch | BAX bax_algorithms/pathwise/optimize.py | SciPy default; explicit native route; fixed coordinates at midpoint and sample/population layout; polarity preserved; FP64/device checks; no silent fallback; unsupported polishing rejected; NO_FINITE_SCORE fails. |
| Reconstruction dispatch | BAX bax_algorithms/emittance.py | SciPy default; native group and iteration budget retained; transport/Twiss FP64 checked; returned emittance/BMAG FP64 and device; last_reconstruction diagnostics expose iteration limit or failure. |
| Scientific parity | BAX tests/test_native_dispatch.py and patch0/patch1 reference evidence | Same virtual observations, existing fixture tolerances, known-input scientific validation; exact DE trajectories need not match across RNGs. |
| Remote execution | BAX patch2/qualify_http.py, server_probe.py | Authenticated loopback with independent CPU/CUDA server, 10 steps / 20 observations, native device/dtype boundary probes, CPU-safe snapshot. |
| Frozen native library | torch_numerics/lbfgsb_compatible.py and lbfgsb.py in compatibility worktree | No implementation or tolerance changes; verify exact frozen revision and hashes. |

### Numerical status interpretation

A rejected trial is not a failed scientific fit; a finite result or iteration limit is not automatically a converged fit. In the BAX reconstruction dispatch, non-iteration-limit unsuccessful statuses produce a runtime warning and the legacy invalid/crop-output conventions remain. Do not equate this behavior to GP's hard failure policy. Review the status and scientific gates together. The native DE result must be finite; an all-invalid population raises. The captured replay first model's NLL improvement is not equivalence against SciPy; final acceptance must acknowledge this explicitly.

No new numerical code or parameter changes are part of the closeout package. The one notebook edit is explanatory markdown only. The ignored original BAX authoring-tests.log was not captured in the source review; it is historical authoring evidence, not a substitute for the actual Fedora test logs. The installer checks its frozen hash if present and never rewrites it.

See ACCEPTANCE.md, WARNING_INVENTORY.tsv and RUNBOOK.md for evidence, warning dispositions and the next qualification step.
