# Patch 1C — current qualification (r3 / C2)

**Status:** r2 safeguarded native L-BFGS-B converged on all six tightened Fedora cases; one original symmetric loss gate failed. C2 is approved, amended execution and fixed parent/trial selection are pending. Production BAX still uses SciPy. No numerical-library or Xopt source changes in r3.

Read [ACCEPTANCE_C2.md](ACCEPTANCE_C2.md) for the exact amendment, evidence and selection design. [LINE_SEARCH_REMEDIATION.md](LINE_SEARCH_REMEDIATION.md) is the historical r2 solver change. The original r1 guide, notebook, r2 README, qualification source, and failed r2 evidence are preserved in `evidence/`. `authoring-cpu.json` and `authoring-prototype.*` are historical experiments, not current qualification results.

## Reproduction runbook

Use the r3 package runner with `xopt-numerics-dev` active. It verifies the pinned Reference B, Xopt, original frozen library and clean r2 candidate, the exact r2 installed files, and the original evidence hashes. It installs only the explicit documentation and qualification changes. It does not install dependencies, change solver code, commit, or push. The only tracked BAX edit is the appended C2 clause in `docs/native-numerics/patch0/PARITY.md`. The original numerical repository and its staged documentation remain untouched.

The runner executes the amended `qualify.py` on CPU/CUDA, the updated teaching notebook, and pure selection tests. After those pass, `capture_notebook.py` runs the existing Reference B emittance example setup through initial observations and one `X.step()`, recording one reference DE trajectory. `selection.py` replays the frozen raw inputs on CPU/CUDA and compares all captured generations. This is intentionally a targeted capture, not a full notebook regression. The original complete example notebooks are untouched and still required for final qualification. Every result is archived in Downloads, including failures. The capture and replay are separate processes; the manifest is checked before and after replay. The reference-only capture does not import or select native reconstruction.

For a repeat, rerun the same package command; exact already-installed r3 files are accepted, and a new evidence directory is created. Do not rerun a failed gate merely to select a favorable result. Investigate the preserved failure. No new performance benchmarks, no tolerance changes beyond C2, and no GitHub operations. Full separate workloads, integrated four-backend dispatch, original full notebooks, regression and HTTP qualification are still pending.

The repository ignores `*.log`; the package verifies those files explicitly, including the prior prototype log. At final reviewed commit, include the intended evidence logs explicitly (e.g. `git add -f -- <specific log path>`), not by changing the global ignore policy.

## r3 capture-only resume — 2026-12-16

Fedora r3 passed all 14 C2 reconstruction cases (six tightened fits), five selection unit tests, lint, and the teaching notebook. The subsequent capture stopped before saving its first objective batch: the wrapper expected `(P,)` but BAX returns `(P, 1)` (also recorded in the historical Patch 0 `emittance-de-001-001.npz`, `y.shape=(45,1)`). SciPy internally squeezes this axis. The combined assertion did not print either shape, so the actual failed call is not directly observed; the source and historical evidence support this diagnosis.

The resume normalizes only these two FP64 shapes for the frozen score array, records the raw array, independently checks the score reduction at capture, and returns the original raw result to SciPy. The one-joint-scan requirement and all scientific thresholds remain unchanged. Two additional tests cover invalid shape/dtype rejection and the actual capture wrapper with a simulated BAX objective and real SciPy callbacks. The complete original r3 evidence archive is verified and included unchanged in the resume evidence. Run the capture-only resume package; do not rerun the passed reconstruction or teaching notebook. No production source, solver, C2 contract or Word teaching content changes are needed for this instrumentation correction. The final capture and selection gate remain pending until Fedora succeeds.

## r4 — active-bound remediation (current candidate)

The corrected r3 capture succeeded; all 11 frozen batches exist, but selection failed (CPU 4/10, CUDA 7/10 populations passed). See [ACTIVE_BOUND_REMEDIATION.md](ACTIVE_BOUND_REMEDIATION.md) for the exact numerical defect, independent evidence audit and local results. The r4 solver preserves exact reached bounds rather than reconstituting them from rounded displacements. The authoring CPU replay passed 450/450 decisions and all ten generation gates. Fedora CPU/CUDA remains pending. Use the r4 runner in `xopt-numerics-dev`; it reuses the existing frozen capture, requalifies the changed solver, and archives results even if a gate fails. Earlier sections describe historical r3 runs, not the current candidate. No acceptance changes or production dispatch changes.

## Accepted r4 checkpoint — 2026-12-16

C2 reconstruction and fixed parent/trial selection passed on CPU and CUDA.

Qualified numerical-library revision: 91a6f493daadf6ce07eddc80315868b55de86904

See [PHASE8_PATCH1C_R4_ACCEPTANCE_REVIEW.md](PHASE8_PATCH1C_R4_ACCEPTANCE_REVIEW.md) for the independent acceptance review.
The passing Fedora evidence and original r4 delivery are archived
under evidence/.

This checkpoint supersedes the pending qualification status above.
Full workload, integrated dispatch and HTTP qualification remain open.
