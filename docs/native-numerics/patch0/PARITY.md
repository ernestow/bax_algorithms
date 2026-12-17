# Patch 1 parity contract — review accepted; C1 amendment frozen

These engineering gates are frozen before native coding following independent verification; they are not demonstrated scientific tolerances. Do not relax after seeing native results without a documented new review.

- Mathematical: identical parameterization, bounds, L1 summed loss, NaN masking (including negative predictions), initialization and maxiter=20 in legacy-compatible mode. FP64 inputs/intermediates/outputs; no TF32 or fallback. On finite differentiable fixed points compare loss and gradients with rtol=1e-9, atol=1e-12 in the same units; test nonsmooth and invalid cases separately by explicit behavior, not gradient equality.
- Converged fits: compare against corrected SciPy Reference B on well-conditioned known-solution cases with small fixed noise (not noise-free data), using identical single scans or identical batch composition and both solvers reporting convergence. For this gate only, use tightened ftol/gtol and a large maxiter for both solvers; proposed qualification settings are ftol=1e-13, gtol=1e-10, maxiter=5000, with equivalent native stopping semantics verified and recorded. Freeze scan inputs, noise seed and amplitude before testing; record actual stopping settings and status. Production maxiter=20 is unchanged; emittance and objective rtol=1e-3, atol=1e-10 in identical units. Degenerate/nonidentifiable cases report separately; do not claim parameter equivalence. Verify physical validity and known truth independently.
- Truncated production: do not require matching the 20th iterate. On fixed parent/trial arrays with identical posterior draws and correct slot promotion, require at least 95% replacement agreement outside ties, and native selected best within 1% of reference best when scored by the same reference objective on the same fixed batch. Tie band: 1e-6 times max(abs(parent), abs(trial), 1e-12). Report ties, counts, invalid rates and disagreements; require no new invalid results on valid cases. Apply per captured population and confirm on separate full workloads; no claim of statistical noninferiority from one population. If gates fail, stop and review rather than silently change thresholds. Record the distribution of per-candidate objective differences; the reviewer accepted these as stop-and-review gates, not demonstrated equivalence.
- Repeat joint evaluation twice with frozen samples; require reproducibility within fixed-point tolerances before parity comparisons. Targeted 2×2 joint/independent × capped/converged control in Patch 1. Record status, iterations and objective for each fit.
- Legacy-compatible native mode: preserve reference NaN/crop output semantics (including whole-batch abort and returned starting point where applicable), but expose explicit failure/limit status in diagnostics; do not label failed fit converged. No silent fallback. Improved mode is planned separately: validate finite rows, require identifiable fit, propagate per-scan status and reject invalid candidates explicitly; scientific policy and penalty must be reviewed before implementation. Do not silently enable improved mode.
- Reference B corrects FP64 intentionally; record changes against A and verify actual dtype plus source precision (FP32-exact fraction is diagnostic only). All four backend combinations use one Xopt revision and same inputs. Full original notebooks, regression, lint and HTTP dispatch provenance are final gates.

## C2 amendment — approved by Ernest Williams, 2026-12-16

For the **converged-fit objective only**, supersede the symmetric objective
comparison above with `L_native - L_ref <= 1e-3 * abs(L_ref) + 1e-10`.
The reference is the original corrected SciPy Reference B fit from the frozen
initialization, not a restarted fit or a selected best result. Both solvers must
report convergence; symmetric emittance tolerance and all other gates remain
unchanged. Record the original symmetric result as well as the directional result.
Independently verify finite FP64 final parameters, bounds, positive-definite
beam covariance, positive finite predicted variances, and the actual Reference B
closure and independently calculated loss at the final parameters. The same
checks apply to the reference. Use fixed-point rtol=1e-9, atol=1e-12 for objective
verification. No smoothing, fallback, changed iteration cap or changed fixtures.

Rationale and preserved failure evidence: see ../patch1c/ACCEPTANCE_C2.md.
This is deterministic numerical noninferiority, not a statistical claim or proof
of global optimality. The fixed parent/trial and separate full workload gates
retain their original 95%, 1%, tie band, validity and repeatability requirements.
