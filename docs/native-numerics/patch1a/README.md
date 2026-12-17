# Patch 1A / 1A.1 — Reference B candidate

Baseline: BAX 6addcdf15b9723e09703f2c4f754e144b789991a; Xopt f60d025d5ae105f03611b444d66ffdf3e97530f3. Historical Reference A (BAX v0.1.6, Xopt HTTP baseline) remains unchanged. No native solver changes. The frozen Patch 0 parity contract remains authoritative.

## Qualification so far

Original Patch 1A on Fedora: 5 focused tests and 17 regression tests passed. Precision, full emittance (10 steps), and full solenoid alignment (10 + 5 steps) notebooks completed after installing the optional Cheetah 0.8.5 simulation dependency. Archive: `phase8-patch1a-evidence-20261215-080029.tgz`, SHA-256 `9d00a0c8ef3afaa683c54dea13af76cbbc7c1e3b1953514bc479f00e20ee2641`. These results precede 1A.1 and do not establish its acceptance.

## Corrections

Transport and Twiss defaults, scan grids, polynomial features and observable boundaries use FP64. Direct FP32 transport/Twiss configuration tensors on the current SciPy path are warned about and converted for backward compatibility; conversion cannot restore rounded digits. Lists and strings retain source precision. Other precision guards remain strict. Native-mode configuration validation must reject FP32 before conversion when the native configuration is introduced in 1C.

Patch 1A.1 additionally selects the pathwise sampler per observable: RBF, scaled RBF and Matern use BoTorch Matheron sampling; the existing scaled Matern-times-polynomial approximate path sampler remains in use for the custom emittance kernel. Unsupported products are rejected explicitly. Floating model state, feature/path state and emittance path output are checked without casting. Product sampling is not an exact Gaussian-process draw; it is a product of independent random features followed by the existing posterior update. The moment tests are screening checks, not proof of distributional equivalence.

The solenoid notebook now constructs Cheetah inputs in FP64, checks registered floating lattice state, beam coordinates, energy and tracking output, and uses a fixed seed. Its full workload is retained. See [Cheetah qualification](CHEETAH.md) and the illustrated Word guides.

## Focused qualification

Use the 1A.1 package in the existing `xopt-numerics-dev` environment. It verifies expected source revisions and file hashes, checks package and import provenance, replays the captured 270-scan joint fit (same arrays, same SciPy/Xopt environment; original BAX source exported separately), runs the full regression including new CPU/CUDA mixed-kernel and posterior moment tests, and executes the affected full local notebooks. This A/B replay isolates the BAX source changes; it does not replace the original Reference A evidence or reproduce the complete historical optimization trajectory. Fit status is recorded, including the existing iteration cap. The grid and default precision measurements are diagnostic; the B grid must be exact for the FP64 construction. The joint replay checks unchanged deterministic reconstruction at rtol=1e-9, atol=1e-12. A separate C1 native convergence and DE decision qualification is still required in 1C and integrated acceptance.

Posterior screening: 1024 samples in eight batches of 128, fixed seed, analytic posterior on the same three points; maximum normalized mean error <= 0.15 + 6/sqrt(1024), relative covariance Frobenius error <= 0.30 (0.40 for the non-Gaussian approximate product), marginal variance ratio in [0.60, 1.40]. These are prospective engineering smoke gates, allowing Monte Carlo and finite-feature error, not calibrated statistical noninferiority criteria. Save raw draws/analytic moments for review; stop on failure rather than tuning limits.

No automatic commit or push. Review actual results before freezing B. No Xopt, numerical library, runtime dependency, Reference A environment, or HTTP deployment changes. HTTP notebooks remain final integration gates.
