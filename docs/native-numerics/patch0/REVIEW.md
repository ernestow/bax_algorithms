# Phase 8 — Patch 0: Independent Engineering Review

**Date:** 2026-12-14
**Scope:** BAX `feature/native-numerics` @ `051d923` (documentation-only on top of `60892fac`), directory `docs/native-numerics/patch0/`
**Evidence:** `~/Downloads/phase8-patch0-evidence-20261214-203303.tgz`
**Method:** Read-only. No repositories, worktrees or Conda environments were modified. No BAX code, notebooks or tests were run. The archive was extracted to a temporary directory, compared and then deleted. All statistics below were recomputed with `python3 -I` from the committed `.npz`/`.jsonl` arrays.

Severity: **Blocking** (resolve before Patch 1 coding) · **Major** · **Minor** · **Nit**.
Type: **Defect** (confirmed against code or evidence) · **Concern** (a risk; not proven to be wrong) · **Recommendation**.

---

## 1. Overall assessment

**Verdict: ACCEPT as a measurement-only delivery, WITH CORRECTIONS. Four items must be resolved before Patch 1 coding starts.**

**What is solid:**
- **Scope.** `git diff 60892fa 051d923` touches only `docs/native-numerics/patch0/` (93 files). There are no changes to `bax_algorithms/`, `tests/` or `examples/`.
- **Archive integrity.** The archive SHA-256 is `ad1cbaa0…113e`, which matches `evidence-source.txt`.
- **Committed evidence.** The 82 committed evidence files are byte-identical to the archive. The only difference is `kernel/`, which is omitted as the README says.
- **Execution provenance.** `run.log:3` shows execution from the pinned source trees, not the installed wheels. `pip-freeze.txt` contains no `torch_numerics`. `notebook-status.json` reports `{"failed": []}`.
- **Traceability.** Every number in the README traces exactly to the evidence:
  - the synthetic coupling values;
  - the 270-pair Spearman −0.4880, max |Δ| 1214.43;
  - the ranking Spearman −0.2283/+0.2298, top-5 overlap 1/1, winners 7/44 and 29/14;
  - the 19/45 figure in `analysis.json`.
- **Replay alignment.** The replay's stored `x` and joint `y` equal the DE-time captures bit-for-bit. The Revision 1 flatten fix introduced no misalignment.

**What needs correction:** the *interpretation* of the evidence. The data is stronger than the README says in some places and weaker in others:
- **It hides the main confound.** Every joint fit used by DE stopped at the 20-iteration limit, while the independent replay fits mostly converged. So the joint-vs-independent comparison mixes coupling with a difference in iteration budget (T1).
- **It misreads the cropped case.** The joint fit failed at iteration 0. The reported "cropped 1.362213" is the unoptimized pinv starting guess, not a coupled fit (T3).
- **It undersells convergence and the 19/45 result:**
  - The synthetic fits *did* converge, which is why the 20 and 500 limits give identical results (T2).
  - The 19/45 replacement disagreement *can* be verified against SciPy's selection logic (T5).

**Does the evidence support preserving joint reconstruction?** Yes, as a **reference-parity** decision: changing it measurably changes DE selection. No, as a **correctness** decision: the evidence shows the joint estimator is truncated, depends on the other candidates in the batch, and fails as a whole when one scan is bad. The README should say this explicitly. Patch 1 acceptance criteria must also be designed around it (B1–B2).

---

## 2. Technical findings

### T1 — Major · Defect (interpretation) — the joint fits are truncated; the replay mixes coupling with iteration budget
- **Where:**
  - `evidence/emittance-fits.jsonl`, lines 1–11;
  - `measure.py:35-43`;
  - `README.md:9`.
- **Evidence:**
  - All 11 DE-time joint fits report `"STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT"`, `nit=20`. Each is one L-BFGS-B problem over 270 scans × 3 parameters = 810 parameters, with `maxiter_fit=20`.
  - The 541 subsequent independent replay fits split as follows: 395 converged (FACTR), 144 hit the limit, 2 ended `ABNORMAL`.
  - On the captured 270-scan batch (`actual-coupling.npz`):
    - joint median emittance is 0.73, independent median is 87.5;
    - median relative difference is 88%, and the 90th percentile is 99.9%.
  - Objective ranges differ in the same way: joint 7.2–50.3 vs independent 186–739 (call 0).
- **Impact:** The Spearman −0.49 and the ranking reversals are mostly caused by *20 shared iterations over 810 parameters* versus *about 20 iterations per 3 parameters*. They are not mainly caused by coupling through the shared loss. The README never states that the reference joint fit is unconverged.
- **Resolution:**
  - State the truncation in the README and the Word guide.
  - Optionally, run a 2×2 control on the saved `emittance-actual-scan.npz`: {joint, independent} × {maxiter 20, converged}. It needs no notebooks or DE; it is a few seconds of fits on saved arrays. This separates the budget effect from the coupling effect.

### T2 — Minor · Defect (the documentation understates its own evidence) — the synthetic fits did converge
- **Where:**
  - `README.md:9` ("Same results at iteration limits 20 and 500 do not establish convergence");
  - `measurement/README.md:5, 12`;
  - `evidence/synthetic-fits.jsonl`, lines 1–6.
- **Evidence:** The `alone`, `well` and `ill` cases all ended with `CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH` at `nit` 6, 16 and 7, under both limits. The 20-iteration cap never bound, so identical results are expected.
- **Impact:**
  - The coupling still shows up **at convergence**:
    - the target moves from 1.374540 to 1.366663 (−0.57%) with a well-conditioned neighbor;
    - it moves to 1.372510 (−0.15%) with an ill-conditioned neighbor.
  - This is tolerance coupling: the relative-F stopping test is applied to the *summed* loss, so one scan's stopping point depends on the others.
  - This is the cleanest coupling evidence in Patch 0, and the README does not draw it out.
- **Also clarify:** `14121.29` is the ill-posed scan's *own* estimate (its R12 is scaled by 1e-4, so it carries almost no focusing information). That value is not neighbor contamination; only the −0.15% shift of the target is.
- **Resolution:** Reword along these lines: "Converged at nit 6/16/7; joint coupling persists at convergence through the shared stopping criterion."

### T3 — Major · Defect — the cropped case is a whole-batch failure, not a coupled fit
- **Where:**
  - `evidence/synthetic-fits.jsonl`, lines 7–8;
  - `coupling.jsonl`, lines 7–8;
  - `README.md:9`;
  - upstream `emittance.py:287` (pinv initial guess), `:306` (`minimize`), `:314` (`res.x` used without checking `res.success`).
- **Evidence:**
  - Both cropped fits end `ABNORMAL` at `nit=0`, `nfev=22`, with nonfinite `x`.
  - The NaN rows produce a NaN pinv initial guess for the cropped scan, and the line search aborts for the *entire* joint problem.
  - The healthy scan's "1.362213" is therefore its unoptimized pinv starting point.
  - `success=False` is never surfaced to DE.
- **Impact:**
  - One cropped scan silently disables the fit for every scan in the batch (270 in the notebook workload).
  - This confirms the pinv-NaN defect suspected earlier.
  - The native implementation must either reproduce this behavior explicitly or fix it as a documented, intentional change. Silent divergence would violate the project's no-silent-change rule.
- **Resolution:**
  - Correct the README wording.
  - Record the decision on crop/NaN handling and on propagating fit status before Patch 1 (see B3).

### T4 — Major · Concern — the reference objective depends on the population
- **Where:**
  - `README.md:12` ("without changing joint semantics");
  - upstream `emittance.py:251-257` (one `nansum` over the whole batch).
- **Evidence:**
  - A candidate's emittance depends on the other 44 candidates and on the posterior samples in the same batch (T1, T2).
  - In SciPy's deferred mode, parents carry energies computed in an earlier batch, and trials are scored in a new batch. So each replacement decision compares values produced by two differently coupled estimators.
  - 19 of 45 generation-1 decisions flip when coupling is removed (T5).
- **Impact:** This is a property of the reference, not a Patch 0 defect, but it decides what "preserve joint semantics" means. The objective is not a function of the candidate alone, so the DE literature's assumptions do not hold.
- **Recommendation:** Document it as a known reference behavior and raise it with the BAX owner. Do not try to "fix" it inside the parity path.

### T5 — Minor · Defect (overly conservative caveat) — the 19/45 replacement disagreement can be verified
- **Where:**
  - `README.md:9`;
  - `measurement/README.md:9` ("not verified parent/trial");
  - `analyze.py:14`;
  - `analysis.json` (`paired_comparison`).
- **Evidence:**
  - In SciPy 1.18.1 (`bax-reference-a`, `_differentialevolution.py:1222, 1423-1440, 1679-1722`), deferred mode evaluates the initial population in slot order. It then performs **one** swap, slot 0 ↔ argmin, before the first selection. Selection is `trial_i <= parent_i` (`_accept_trial`).
  - Applying that swap (slot 0 ↔ slot 7) reproduces exactly joint accepts 4, independent accepts 17, **disagree 19/45**.
- **Impact:**
  - The figure is real. It means: with the trial vectors held fixed, 19 generation-1 replacement decisions change.
  - It is still counterfactual for the independent objective. Under that objective the best member would differ, and best1bin would generate different trials.
  - `analyze.py` gets the right answer only because neither slot 0 nor slot 7 changes the count; it does not apply the swap.
  - The README omits the 19/45 figure even though `analysis.json` reports it.
- **Resolution:**
  - Apply the swap in `analyze.py`.
  - Report 19/45 in the README and the guide with the counterfactual caveat.
  - Remove "exact parent/trial replacement replay" from the known limitations, or narrow it to "multi-generation".

### T6 — Minor · Concern — no repeated joint control
- **Where:** `measure.py:30, 43`; `README.md:9` (which acknowledges this).
- **Evidence:** The replay's `joint` values are the DE-time values; they are never re-evaluated. Their alignment is verified (bit-equal `x`/`y`), but their repeatability is not.
- **Resolution:** In Patch 1, evaluate `fun(x)` twice through the joint path before the independent replay. This is cheap and should be a precondition for any parity tolerance.

### T7 — Minor · Recommendation — the FP32 contamination is observable in the existing evidence but not reported
- **Where:**
  - `evidence/emittance-actual-scan.npz`;
  - upstream `emittance.py ~482-497` (FP32 `Tensor` defaults);
  - `README.md:6`.
- **Evidence:** In the captured actual-scan inputs:
  - 100% of `twiss_design` values are exactly representable in FP32;
  - 6.8% of `rmat` values are;
  - 0% of beam-size values are.
- **Impact:** This is consistent with the FP32-default defect: Twiss values pass through FP32 before reaching the FP64 fit. It gives Patch 1 a concrete, measurable "before" state for the FP64 correction (Reference B).
- **Resolution:** Record it in the README. Add a dtype/representability check to the Patch 1 FP64 qualification.

### T8 — Nit · Defect — `actual()` drops the Twiss design
- **Where:** `measure.py:77-78`.
- **Evidence:** `twiss` is saved but never passed to `compute_emit_bmag`.
- **Impact:** Emittance is unaffected, because the fit does not use the Twiss design. BMAG is not compared.
- **Resolution:** Document that BMAG is not covered, or pass `twiss`.

### T9 — Nit · Maintainability — `notebooks.py` and `run.sh` are fragile
- **Where:** `notebooks.py:7`; `run.sh:12-13`.
- **Evidence:**
  - `notebooks.py:7`: the `step` values (24 and 9) are unused, and the setup cell indices are hard-coded.
  - `run.sh:12-13`: under `set -e`, a failed precondition `test` exits with only `status 1` and no message. The Xopt pin uses an 8-character prefix, while BAX uses the full SHA.
- **Resolution:**
  - Remove `step`, or assert on cell content.
  - Print the failing precondition.
  - Pin Xopt by the full SHA `3f3dc0954fc9a9906f2ea9cf196eefd9d7817072`.

### T10 — Nit · Concern — the `de_gap.py` comparison is not like-for-like
- **Where:** `measurement/de_gap.py:30-33`.
- **Evidence:**
  - The SciPy side uses `best1bin`, dithering, Latin-hypercube initialization and `tol=0.01` early stopping.
  - The native side uses `rand/1/bin` with uniform initialization and a fixed budget.
  - The script is correctly labelled as unexecuted and not evidence. `DEResult.fun` is a `float`, so the JSON write is valid.
- **Resolution:** Add a comment naming the algorithm differences, so no future reader treats the gap as numerical error.

### Architecture and reuse (A)
- **A1 — Recommendation.** The joint fit is a single 810-parameter L-BFGS-B problem.
  - On CUDA, only the objective/gradient benefits. The L-BFGS-B two-loop recursion on 810 parameters is cheap and largely serial.
  - `torch_numerics.minimize_batched` already provides independent per-problem convergence in one batched call. That is the natural CPU/CUDA design, and it removes the T3/T4 contamination.
  - Keep it as an *explicit, non-default* mode planned for after parity. The Word guide's "Independent solvers remain experimental" implies an implementation that does not exist; reword it to "planned, not implemented".
- **A2 — Concern (plan drift; raised again).** The agreed plan put the DE library extension and the new library freeze **early in Patch 1**. `README.md:12` and the Word guide place the "SciPy-compatible DE mode" entirely in Patch 2. If that is intentional, record the decision and its rationale. Otherwise, restore the agreed order.
- **A3 — Concern.** Reference A is pinned to Xopt `3f3dc095`, but native work will use the Phase 7 Xopt `f60d025d`. The agreed plan called for the same Xopt revision across environments. The choice is defensible for an "unmodified upstream" reference, because the default SciPy path is numerically unchanged. Still, the README should state the rationale, and the Patch 2 four-way matrix must run every leg on one Xopt revision.
- **A4 — Concern.** The reference loss is `nansum(|sqrt(A·σ) − sqrt(y)|)` (`emittance.py:255-256`):
  - it is non-smooth (L1);
  - unphysical predictions (`A·σ < 0` → NaN) are silently dropped from the loss.
  A native port must reproduce the `nansum` masking exactly. Otherwise, parity differences will appear precisely on degenerate candidates.

---

## 3. Documentation inconsistencies

| # | Sev. | Type | Location | Issue | Resolution |
|---|---|---|---|---|---|
| D1 | **Major** | Defect | `measurement/run.sh:4,12`; `README.md:6`; `measurement/README.md:5` | The default `BAX_SOURCE=~/controls/bax_algorithms` is now at `051d923`, so `run.sh:12` fails the `60892fac` check. The scripts exist only in `051d923`. The README says "use the original clean pinned checkouts" but gives no command, so another developer cannot reproduce the run as documented. | Document the exact commands: `git -C ~/controls/bax_algorithms worktree add /tmp/bax-60892fa 60892fac…`, then `BAX_SOURCE=/tmp/bax-60892fa XOPT_SOURCE=<clean 3f3dc095> bash docs/native-numerics/patch0/measurement/run.sh`, run from the `051d923` tree in `bax-reference-a`. |
| D2 | Minor | Defect | `README.md:6`; guide "Reference" | "CPU and CUDA FP64 smoke passed" has no artifact in the evidence. `run.log` contains only provenance and warnings, and the harness disables CUDA. | Add the smoke output to the evidence or remove the claim. |
| D3 | Minor | Defect (obsolete) | `measurement/README.md:9, 12` | "This package was syntax checked only" and "Re-run on Fedora; no claim of end-to-end validation" predate the successful `203303` run. | Update to the executed status. |
| D4 | Minor | Defect | `README.md:9`; `measurement/README.md:5, 12` | Misinterpretations of the evidence (T1, T2, T3, T5): truncation is omitted, convergence is understated, the cropped case is misread and 19/45 is omitted. | Correct as described in T1–T5. |
| D5 | Minor | Defect | Guide diagram "Shared L-BFGS-B → emittance"; guide Patch 1 box | The diagram omits the 20-iteration truncation and the whole-batch failure mode. The Patch 1 box omits the DE library work (A2). "Independent solvers remain experimental" implies an existing implementation (A1). | Annotate the diagram; align it with the agreed plan. |
| D6 | Minor | Defect | `ranking.png`; `analyze.py` | `analyze.py` does not produce `ranking.png`; no committed script generates the figure. | Add the plotting code to `analyze.py`. |
| D7 | Minor | Duplication | `README.md` vs `measurement/README.md` (Revision 1 section) | The same numbers appear in both files, to different precision. | Keep the numbers in one place (`analysis.json` plus the README) and reference them elsewhere. |
| D8 | Nit | Readability | `README.md` | Each section is one dense paragraph, and completed work is mixed with proposals. | Split each section into "Done / Observed / Decided / Deferred" lists, and give the findings as a table with the source file for each value. |

**Checks that passed:**
- The environment name (`bax-reference-a`) and the package versions match `pip-freeze.txt` and `run.log`.
- The revisions are correct.
- Limitations are stated.
- No performance claims are made, which is appropriate: the timing fields include `.npz` I/O.
- Completed work and proposed work are separated at the section level.

---

## 4. Recommended corrections (priority order)

1. **Rewrite the "Findings" paragraph** (T1–T3, T5):
   - the joint fit is truncated at 20 iterations in all 11 DE calls;
   - the synthetic fits converged, and coupling persists at convergence (−0.57% / −0.15%);
   - the cropped case is a whole-batch `ABNORMAL` failure at iteration 0;
   - 19/45 is a verified generation-1 replacement disagreement, given the fixed trials.
2. **Restate the joint-reconstruction decision.** Preserve it as the *reference-parity mode*, and state explicitly that it is a truncated, population-coupled estimator. Name `minimize_batched` independent fitting as the planned explicit alternative.
3. **Fix the reproduction instructions** (D1). Pin Xopt by its full SHA and make precondition failures print a message (T9).
4. **Add the evidence for or remove the CUDA smoke claim** (D2). Update the obsolete sentences (D3).
5. **Make `analyze.py` apply SciPy's slot-0 promotion and generate `ranking.png`** (T5, D6).
6. **Optional but high-value, and cheap:** run the 2×2 budget-vs-coupling control on the saved actual-scan arrays (T1), and add a repeated-joint determinism check (T6). Neither needs notebooks or DE runs.
7. **Record the decisions on plan order and Xopt revision** (A2, A3). Reword the guide (A1, D5).

---

## 5. Blocking issues before native implementation

| ID | Issue | Why it blocks | Exit criterion |
|---|---|---|---|
| **B1** | The interpretation of the joint-reconstruction evidence is incomplete or incorrect (T1, T2, T3). | Patch 1's central design decision rests on it. As written, the README supports a *correctness* reading that the evidence does not support. | README and guide corrected per §4 items 1–2. |
| **B2** | Patch 1 parity acceptance is undefined for a **truncated** joint fit (T1, T4, A4). | A native L-BFGS-B will not reproduce SciPy's 20th iterate on an 810-parameter, non-smooth L1 problem: line search and floating-point summation order differ. An objective-level tolerance against Reference A is not a well-posed target. | Before coding, freeze acceptance criteria that define parity as follows: (a) identical loss, `nansum` masking, parameterization, bounds and `maxiter`; (b) agreement of *converged* joint fits within a stated tolerance; (c) agreement of DE-level outcomes (replacement agreement and best-candidate tie band) for the truncated production setting. |
| **B3** | There is no decision on NaN/crop and fit-failure behavior (T3). | Under the no-silent-change rule, the native path must either reproduce whole-batch failure with an ignored `success` flag, or change it intentionally with documentation. That choice shapes the joint-fit API. | Decision recorded (reproduce in the parity mode; fix behind an explicit option or in independent mode), together with the expected status propagation. |
| **B4** | Reproduction is broken as documented (D1). | Reference A must be regenerated by another developer for the Reference B (FP64) comparison in Patch 1. | Exact worktree commands documented and tested by a dry read. |

Not blocking (recommended): T5–T10, A1–A3 and D2–D8.

---

## Appendix — values recomputed in this review

| Quantity | Source | Value |
|---|---|---|
| Archive SHA-256 | `sha256sum` | `ad1cbaa0ea3f1f73ce9271ba4c5413d6ad1a1e60962f0be697158b49e542113e` (matches) |
| Committed vs archive | `diff -rq` | identical, except `kernel/` (omitted as documented) |
| DE-time joint fits at `maxiter` | `emittance-fits.jsonl` 1–11 | 11/11 at `nit=20` |
| Replay independent fits | `emittance-fits.jsonl` 12–552 | 395 converged / 144 at limit / 2 ABNORMAL |
| Synthetic fits | `synthetic-fits.jsonl` | alone/well/ill converged at nit 6/16/7; cropped ABNORMAL at nit 0 |
| Joint vs single emittance (270 scans) | `actual-coupling.npz` | median 0.73 vs 87.5; median relative difference 0.88 |
| Generation-1 replacement disagreement, with SciPy promotion applied | `emittance-objective-replay-{0,1}.npz` | joint 4, independent 17, disagree 19/45 |
| FP32-exact fraction (twiss / rmat / y) | `emittance-actual-scan.npz` | 1.00 / 0.068 / 0.00 |
| Provenance | `run.log:3`; `pip-freeze.txt` | pinned source paths; no `torch_numerics` |
