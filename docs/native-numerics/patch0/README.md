# Phase 8 / Patch 0 — reviewed engineering closeout

**Status:** measurement complete; independent review and focused verification accepted; C1 amendment recorded. Native implementation and qualification remain pending. No production source changes.

## Reference and reproducibility
BAX v0.1.6 `60892fac149177529457093b5bb77fc984f7d421`; Xopt `3f3dc0954fc9a9906f2ea9cf196eefd9d7817072`. Fedora, `bax-reference-a`, Python 3.12.15, torch 2.14.1+cu130, NumPy 2.5.3, SciPy 1.18.1, BoTorch 0.18.1, GPyTorch 1.15.2. The harness disables CUDA; no CUDA qualification is claimed. Pinned source imports and absence of torch_numerics were verified. Default FP32 behavior is preserved in Reference A. Both shortened notebooks completed after the Revision 1 shape repair. Full original notebooks are required in final qualification. Evidence is unchanged; machine-specific kernel directory omitted.

See [measurement instructions](measurement/README.md) for exact detached-worktree commands. Run `python analyze.py` in this directory using the reference environment to regenerate analysis.json and ranking.png from saved arrays only.

## Observed findings
| Observation | Result | Evidence |
|---|---|---|
| DE workload | 1 emittance call (45 candidates, 3 dimensions); 5 solenoid calls (60 candidates, 4 dimensions); each 10 generations, 11 vector calls, seed 1, no polish | *-de.jsonl |
| Joint production fits | 11/11 hit 20 iterations; 270 scans × 3 = 810 parameters | emittance-fits.jsonl |
| Independent diagnostic fits | 395 converged, 144 capped, 2 abnormal (541 total) | emittance-fits.jsonl |
| Actual scan replay | 270 pairs; medians 0.73 joint vs 87.5 independent; Spearman −0.4880; max absolute difference 1214.43 | actual-coupling.npz |
| Synthetic converged fits | target alone 1.374540; well neighbor 1.366663 (−0.57%); ill neighbor 1.372510 (−0.15%); nit 6/16/7 at both caps | synthetic-fits.jsonl, coupling.jsonl |
| Cropped scan | ABNORMAL at iteration 0; healthy target 1.362213 is unoptimized pinv start, not a converged result | synthetic-fits.jsonl |
| DE ranking | Spearman −0.2283/+0.2298; top-five overlap 1/5 each | analysis.json |
| Fixed-trial replacement | 4 joint accepts, 17 independent accepts, 19/45 disagreements after original SciPy slot promotion | analysis.json |
| FP32-exact inputs | Twiss 100%, rmat 6.8%, beam sizes 0%; consistent with precision loss, not proof by itself | emittance-actual-scan.npz |

The actual replay confounds coupling and convergence budget; their relative contributions are not quantified. Synthetic solver termination demonstrates tolerance coupling even when SciPy reports convergence, not exact mathematical optimality. The ill-conditioned scan's own estimate (14121.29) is not target contamination. One cropped scan can abort the entire joint fit; legacy BAX ignores success. The reference objective depends on population composition, and deferred DE compares energies from different batches. Fixed-trial replacement is counterfactual: independent best1bin would generate different trials. Repeated joint control and multi-generation replay remain pending. BMAG is not compared. No physical superiority or performance claim.

## Decisions and next work
Preserve joint reconstruction as a reference-compatibility mode, not as proof of scientific correctness. Accelerate physics/objective/gradient on CPU/CUDA. SciPy remains default; explicit native selection; no silent fallback. Strict FP64. See [parity contract](PARITY.md) for frozen acceptance gates and failure policy. Independent batched reconstruction using minimize_batched is planned, not implemented.

Patch 1: FP64 corrections and Reference B; extend DE library (best1bin, dithering, Latin hypercube, deferred updates, convergence, population multiplier), qualify and freeze it while preserving existing mode; then native physics and joint reconstruction. Patch 2: integrate native DE in solenoid then emittance, four backend combinations, full notebooks/regression/lint and HTTP provenance. Reference A uses unmodified Xopt; integration uses Phase 7 Xopt `f60d025d5ae105f03611b444d66ffdf3e97530f3`. All four matrix legs must use the same integration revision; verify default SciPy path before comparison. No new environments or pushes. Shared library relocation deferred.

## Review record
See REVIEW.md, RESOLUTION.md and VERIFICATION.md. Optional 2×2 budget control and repeated joint evaluation belong to targeted Patch 1 qualification, not another Patch 0 campaign. TorchScript and kernel transport warnings remain recorded.
