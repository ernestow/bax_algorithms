# Phase 8 — Patch 0: Verification of Review Corrections

**Date:** 2026-12-14
**Scope:** BAX `feature/native-numerics` @ `08dca88` ("docs(phase8): resolve Patch 0 independent review findings"), compared with the reviewed revision `051d923`; directory `docs/native-numerics/patch0/`
**Original review:** `PHASE8_PATCH0_REVIEW_2026-12-14.md`, preserved in the repository as `REVIEW.md`
**Method:** Read-only. No repositories, worktrees or Conda environments were modified. No notebooks, tests or measurements were run. `analyze.analyze()` was executed in memory only; nothing was written.

## Verdict

**ACCEPTED. No blocking issues remain.** One condition (C1): amend the converged-fit gate in `PARITY.md` before Patch 1 coding starts.

## Verification performed

| Check | Result |
|---|---|
| Commit scope | `git diff 051d923 08dca88` touches only `docs/native-numerics/patch0/` (12 files) |
| Original evidence unchanged | `evidence/` and `evidence-source.txt` are byte-identical to `051d923` |
| Analysis reproducibility | `analyze()` output on the saved arrays matches the committed `analysis.json` exactly: joint 4, independent 17, disagree 19/45, promotion slot 7 |
| Promotion logic | Slot 0 ↔ argmin swap is applied by physical slot to both the joint and the independent arrays. This matches SciPy 1.18 deferred-mode selection. |
| README findings table | Every value matches the values recomputed in the original review |
| Word guide / `PARITY.md` / README / `REVIEW.md` | Mutually consistent; `REVIEW.md` preserves the original report |
| `RESOLUTION.md` mapping | Every finding maps to a real change or an explicitly stated deferral (T6 repeatability and the 2×2 control, both moved to Patch 1) |
| Reproduction tooling | Detached-worktree recipe correct; both repositories pinned by full SHA; failed preconditions now print readable messages; unused `step` variable removed |

## Blocking issues from the original review

| ID | Status | Basis |
|---|---|---|
| **B1** Interpretation of the evidence | **Resolved** | The README and guide now state all of the following: 11/11 joint fits cut off at 20 iterations; coupling and budget confounded; tolerance coupling at convergence (−0.57% / −0.15%); the ill-posed scan's own estimate is not contamination; the cropped case is a whole-batch `ABNORMAL` returning the pinv starting point; 19/45 is counterfactual; joint kept "for reference compatibility, not correctness". |
| **B2** Parity acceptance for the truncated fit | **Resolved, with condition C1** | `PARITY.md` has the right structure: identical mathematics (loss, `nansum` masking, bounds, initialization, `maxiter`); fixed-point loss/gradient checks; converged-fit comparison against Reference B; DE-decision gates for the truncated production case; no 20th-iterate matching; thresholds frozen before coding; stop and review on failure. |
| **B3** Failure-handling policy | **Resolved** | Legacy-compatible mode reproduces the reference outputs (whole-batch abort, returned starting point) and exposes the true failure/limit status in diagnostics. A failed fit is never labelled converged, and there is no silent fallback. The improved mode is planned separately, must be reviewed first, and is never enabled silently. This is suitable for Patch 1. |
| **B4** Reproduction instructions | **Resolved (not rerun)** | `measurement/README.md` gives exact detached-worktree and `conda run` commands. `run.sh` checks full SHAs and clean trees. |

## Condition before Patch 1 coding

### C1 — the converged-fit gate (rtol 1e-3) can fail for the wrong reason
- **Where:** `PARITY.md`, "Converged fits" bullet.
- **Evidence:** In `synthetic-fits.jsonl` and `coupling.jsonl`, SciPy's default relative-reduction stopping rule moves a "converged" target emittance by 0.57% when only a neighboring scan changes. That is five times the proposed rtol of 1e-3.
- **Impact:** Two L-BFGS-B implementations stopping on default criteria can legitimately disagree by more than 1e-3. The gate would compare where each solver *stopped*, not the *optimum*, which leads to spurious failures or chance passes.
- **Required amendment:**
  1. Run both solvers with tightened stopping criteria (very small ftol/gtol, large maxiter) for this gate only.
  2. Compare on the same scan set: single scans, or an identical batch composition.
  3. Use known-solution cases with small fixed noise, not noise-free data. On noise-free data the L1 loss has a kink at the exact solution, so L-BFGS-B tends to end `ABNORMAL` rather than converge.
- Keep rtol 1e-3 / atol 1e-10 under these conditions. Freeze the amendment before coding.

## Observations that don't block

1. **Truncated production gates are appropriate as stop-and-review gates** (≥ 95% replacement agreement outside ties; selected best within 1%). Caveats:
   - The tie band, 1e-6 × max(|parent|, |trial|, 1e-12), is far tighter than the expected native-vs-SciPy objective difference after 20 iterations. Near-ties will count as disagreements.
   - With 45 candidates, 95% allows only 2 disagreements per population.

   Record the distribution of per-candidate objective differences in Patch 1 so that a failure can be diagnosed. Do not change the threshold after seeing results.
2. **The fixed-point loss/gradient tolerance (rtol 1e-9, atol 1e-12) is appropriate for FP64**, given order-unity units in the notebook workloads. Testing the non-smooth and invalid cases separately by explicit behavior is correct.
3. **The repeatability gate** (two joint evaluations with frozen samples before any parity comparison) is appropriate.
4. **Status wording:** `README.md:30` already says "independent review accepted with corrections", while `RESOLUTION.md:6` says "reviewer approval pending". Align them after this verification.
5. **Recipe wording:** `measurement/README.md:5` says the worktree path "must not already exist", but the recipe creates it with `mktemp -d`. The commands work, because `git worktree add` accepts an empty directory. Reword to "must be new and empty".

## Decision

Patch 0 is accepted. Proceed to Patch 1 software development after the C1 amendment is recorded in `PARITY.md`. Observations 4 and 5 can be fixed alongside that edit.
