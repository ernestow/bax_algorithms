# Patch 1C-r4 — exact active-bound handling

## Root cause and scope

The frozen r3-resume run captured all 11 objective calls, then failed 9 of 20 per-generation/device gates. Independent recalculation of the archived decision arrays gives CPU 418/450 and CUDA 427/450 replacement agreements; CPU reference-best regret exceeds 1% in generations 6–8. The capture and historical-parent bookkeeping are not the source of these discrepancies.

The FP64 generalized Cauchy path in `lbfgsb_compatible.py` accumulated a displacement, then reconstructed `xc = x + z`. A coordinate whose breakpoint had been reached could round one representable value inside its bound. The subsequent strict free-variable test then included it in the reduced Hessian solve. A second occurrence of the same cancellation was reconstructing the already projected target as `x + 1*p` during the line search. Example: `x=-0.5`, `upper=0.999999`; FP64 `x + (upper-x)` equals `0.9999989999999999`, not `upper`. This is a discrete active-set classification error, not a meaningful change in the physical bound.

The fix explicitly tracks reached breakpoints, sets those coordinates to the exact bound, and uses the already projected target for an accepted unit step. It does not snap arbitrary near-bound coordinates or introduce a tolerance. It preserves the projected-gradient fallback target too. The regression tests independently solve a three-dimensional BFGS quadratic with one active constraint and test both upper and lower bound cancellation. No loss, gradient, precision, iteration cap, line-search constants, C2 criterion, DE policy or BAX/Xopt production dispatch changes.

## Evidence

Input snapshot SHA-256: `bc15bc36ef5e69675d3b1d6b50fc0950720f6623bee66af8e1d9891134654c33`. Original failed evidence SHA-256: `ed459647bf589991ec8d22b349ae834ad3a8b1087afbe7068435539679be5ddd`. All 13 outer snapshot checks and 74 archived evidence checks verified. The original 11-call frozen manifest is unchanged (`1a4a3b352f6b7cd810c3c8145cfd57900f271432cf15d085a4d31984c03cdff6`).

| Result | Original local CPU | Corrected local CPU |
|---|---:|---:|
| Replacement agreement | 413/450 | 450/450 |
| Per-generation gates passed | 4/10 | 10/10 |
| Maximum absolute score error, call 0 | 17.1897414 | 0.00005343 |
| Maximum absolute score error, call 5 | 36.2955815 | 0.00029017 |
| Maximum absolute score error, call 6 | 18.5113419 | 0.00001281 |

The corrected CPU replay uses all 11 exact frozen batches, repeats each fit, reports no new invalid physics, preserves reference population states, and passes all ten reference-best tests with zero regret. All seven local C2 cases pass. Eight targeted library tests pass, four CUDA tests are skipped locally. A broader local legacy-library test attempt had two missing-module errors (`study`, `lbfgsb` legacy tree), because the snapshot intentionally omitted unrelated source. These are not numerical test failures; the complete Fedora repo is available for final regression. The original local and Fedora results are not interchangeable.

Authoring runtime: Python 3.13, torch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0. The reference physics functions were executed from the exact uploaded source without unrelated GP imports. No CUDA available. The pinned Fedora run (torch 2.14.1, NumPy 2.5.3, SciPy 1.18.1) is authoritative. Residual score differences remain (e.g. call 2 approximately 0.03 absolute locally); no claim of bitwise equivalence or general scientific noninferiority.

## Qualification and next step

Run the r4 package runner once. It verifies the original evidence and source preimages, updates only the isolated candidate and documentation, runs targeted library and BAX tests, requalifies C2 because solver code changed, executes the teaching notebook, and replays the original frozen selection arrays on CPU and CUDA. No GP retraining, capture, performance benchmark, automatic commit or push. All gates are attempted after successful preflight; failures are preserved. The 95% per-generation agreement and 1% reference-best regret requirements remain unchanged. The original failed r3 archive is copied unchanged into the new evidence. Separate full workloads and integrated four-backend BAX/Xopt/HTTP qualification remain pending.
