# Phase 8 — Patch 1C-r4 acceptance review

**Fedora qualification date:** 2026-12-16  
**Disposition:** C2 reconstruction and fixed parent/trial selection gates accepted. Separate full workloads and integrated BAX/Xopt/HTTP qualification remain open.

## Evidence and provenance

- Fedora evidence: `phase8-patch1c-r4-evidence-20261216-214726-tNqqV7.tgz`
- Evidence SHA-256: `3cc66f523ed9fa3352782df3a984f1ce5ee609c457eb7d54e55472ea99730e5b`
- Applied r4 package SHA-256: `8e82216a8b2ca542dd9fc45f5613bd5c5cf69ca5ef4cd5d4335a3197de58162b`
- Preserved failed r3 evidence SHA-256: `ed459647bf589991ec8d22b349ae834ad3a8b1087afbe7068435539679be5ddd`
- Frozen manifest SHA-256: `1a4a3b352f6b7cd810c3c8145cfd57900f271432cf15d085a4d31984c03cdff6`
- Corrected `torch_numerics/lbfgsb_compatible.py` package SHA-256: `dd86571b1c05e7726fa3ec8d50640ba3df4bee57642419abcc1b484be54d7bac`
- Runtime reported by Fedora: Python 3.12.15, PyTorch 2.14.1+cu130, NumPy 2.5.3, SciPy 1.18.1, NVIDIA RTX PRO 2000 Blackwell Generation Laptop GPU.

All 86 current archive manifest entries and all 74 nested prior evidence entries were verified. All 23 frozen input files and the frozen manifest match the prior archive byte-for-byte. The runner verified source preimages/postimages and preserved the original numerical repository's staged changes. No commit or push was performed.

## Qualification disposition

| Gate | Result |
|---|---|
| Targeted lint | PASS |
| Numerical library tests | 12/12 |
| BAX native reconstruction tests | 2/2 |
| Selection instrumentation tests | 7/7 |
| C2 reconstruction cases | 14/14 |
| Tightened convergence subset | 6/6 |
| Teaching notebook | 5 executed code cells, no error outputs |
| Fixed selection | 20/20 device/generation gates |
| Runner return code | 0 |

The approved C2 directional objective criterion remains limited to converged fits. Both solvers report success for the six tightened cases; all recorded independent physical and objective checks pass. The CPU joint case retains its original symmetric loss mismatch (native loss is lower), which is accepted under C2, not erased. The production 20-iteration budget is unchanged. All 22 replay fits report iteration limit, not convergence; repeatability is reported as passed by the Fedora runner.

## Independent array-level review

The archived emittance arrays were used to recalculate the two-plane, three-posterior-sample BAX score: sum over samples of sqrt(emittance_x * emittance_y). Archived reference and native scores were verified against that calculation. Historical parent scores were propagated from their original objective calls, with reference-best promotion into slot zero; all saved reference population states and final best were checked. Each native selection was evaluated on the same reference parent/trial identities, without evolving a separate native trajectory.

| Metric | CPU | CUDA |
|---|---:|---:|
| Original Fedora r3 replacement agreement | 418/450 | 427/450 |
| Corrected r4 replacement agreement | 450/450 | 450/450 |
| Per-generation gates | 10/10 | 10/10 |
| Reference-best regret (maximum) | 0 | 0 |
| Candidate scores | 495 | 495 |
| Beam scans in archived first-pass outputs | 2970 | 2970 |
| Maximum absolute objective-score error | 0.03535514274367557 | 0.037093775470481205 |
| Maximum relative objective-score error | 0.0911262% | 0.0956068% |
| Median relative objective-score error | 0.00000984541% | 0.00000947745% |
| New invalid physics outputs | 0 | 0 |

All archived native and reference physics arrays in the 22 replay calls are finite FP64; native emittances are positive. The independently recalculated decisions agree in all 900 comparisons, with zero ties. Reference accepted-trial counts per generation: 33, 1, 0, 2, 4, 4, 1, 0, 24, 0. The final reference-best score is 0.6926137108924663 on both devices. The frozen requirements remain at least 95% agreement outside ties per population and at most 1% reference-best regret.

## Root-cause closure and limitations

The r4 active-bound correction preserves exact reached bounds in the generalized Cauchy point and uses the projected target for a unit line-search step. It does not introduce arbitrary near-bound snapping, change precision, alter the scientific objective or relax selection thresholds. The previously failed fixed selection gate is resolved on the pinned Fedora hardware.

This review independently recalculates archived scores and selection decisions and checks C2 records, but does not rerun the GPU or independently recompute every recorded gradient or repeat fit. The results are specific to the frozen emittance trajectory and do not establish bitwise equivalence, statistical noninferiority, universal solver equivalence, independent native DE trajectory equivalence or full production readiness. The captured replay uses `use_bmag=False`. Full workload and other dispatch paths remain to be exercised. The runner performed targeted, not complete repository-wide regression.

## Next integration checkpoint

Freeze the exact qualified r4 source and preserve both failed and passing evidence, along with this review, in the existing repositories. No further numerical solver changes are indicated by this evidence. Integrate explicit opt-in native reconstruction and DE backends, preserving SciPy defaults and the existing Xopt revision. Qualify solenoid first and then emittance using the four backend combinations: SciPy/SciPy, SciPy/native reconstruction, native DE/SciPy reconstruction, and fully native. Verify FP64, device placement, status, actual backend provenance, scientific results and HTTP dispatch. Execute complete original notebooks, full regression and lint; synchronize the illustrated Word guide, teaching notebooks and runbooks. Hosted CI and upstream PRs remain subject to the agreed approval sequence.
