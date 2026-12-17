# C2 — directional converged-fit objective acceptance

**Decision:** Ernest Williams approved the directional criterion on 2026-12-16 after reviewing the Fedora r2 results and independent objective diagnostic. This is a documented post-result amendment, not a claim that the original symmetric gate passed. `../patch0/PARITY.md` retains the original text and adds the superseding clause.

## Evidence and rationale

The frozen r2 candidate is `53230e36d9b5dab962c1a4a084f8ad8e972d7671`. The original reference is BAX `f70c7dd9ba1e62b649ea61ac9a0ad281e452a527`, Xopt `f60d025d5ae105f03611b444d66ffdf3e97530f3`. Fedora used PyTorch 2.14.1+cu130, NumPy 2.5.3, SciPy 1.18.1. All six tightened native fits converged; the original CPU joint loss comparison failed. No scientific code is changed by this amendment.

| Joint tightened fit | Loss | Relative to original SciPy |
|---|---:|---:|
| Original SciPy | 0.043134217422179155 | 0 |
| Native CPU | 0.043037601196565745 | -0.223990% |
| Native CUDA | 0.043145712144238235 | +0.026649% |
| SciPy restarted from native CPU | 0.04299405234608766 | -0.324952% |

The reference closure and independent NumPy calculation confirmed the reported loss; positive-definite covariance and positive predicted variance were confirmed for all diagnostic solutions. SciPy's restart improves on its original result, so the original successful termination is not a global-optimum certificate. The L1 objective has kinks; different floating-point trajectories can terminate at different points. The restart is diagnostic only and is **not** the new reference or a production fallback.

## Exact change

Only for tightened converged fits, require `native_loss - reference_loss <= 1e-3 * abs(reference_loss) + 1e-10`. Keep the old symmetric `loss_match` flag in JSON. Both solvers must report success, symmetric emittance agreement is unchanged, and all initialization, fixed-point, FP64, invalid-result and repeatability gates remain. Independently audit final parameters of both solvers: finite FP64, correlation bounds, positive-definite covariance, finite positive predicted variance and agreement of reported, Reference B closure and independent loss (rtol=1e-9, atol=1e-12). A lower loss cannot excuse invalid physics or failed convergence. No statistical inference or global optimality claim is made. Production maxiter=20, objective, native solver, and frozen data remain unchanged.

The archived r2 JSON would satisfy the directional inequality in all six cases; the new code must actually run the amended gate and independent final audits on Fedora. Preserve the original r2 failed JSON, nested library qualification, and restart log in `evidence/` (archive SHA256 e23b68929b3fbcc12a9ecc2033ad262be06a0511c3ee86b701996d894f3428c1). Original r1 evidence remains in Downloads; original authoring CPU JSON and r1 teaching files are retained. No retroactive edits to historical results.

## Fixed parent/trial gate

The original Patch 0 data includes only the initial raw reconstruction batch. New paired raw scan arrays are needed. Capture the first actual DE invocation in the Reference B emittance notebook's one-step setup with its original settings (both planes, use_bmag=False, crop_scans=False, seed=1, maxiter_fit=20). Record every vectorized objective call's coordinates, raw quad strengths, squared beam sizes, downstream transport, design Twiss, and reference outputs/scores. Capture SciPy callback states and final best. Hash the complete capture before any native evaluation. The capture is from the simulator notebook, not live beam time and not the historical Patch 0 posterior draw. The same captured arrays are replayed on CPU and CUDA, twice per batch, using the native quad transport and joint reconstruction. No resampling, no independent fit substitution, no performance timing campaign.

The score is the sum over posterior samples of sqrt(emittance_x * emittance_y). Check the reconstructed reference scores against the actual BAX wrapper. For each generation use the actual Reference B parent identities and their retained historical reference and native scores; compare reference and native trial<=parent decisions. Promote the reference best to slot zero and carry both score arrays with it. Verify the reconstructed state against the actual SciPy callback population and energies. For the counterfactual native-selected best, score the selected candidate by its recorded reference score from the same evaluation batch, not by recomputing a different batch. Native decisions never feed back into the fixed reference trajectory.

For every generation and device: >=95% replacement agreement outside the original reference tie band, <=1% reference-best regret, no new invalid outputs, repeatability within fixed-point tolerances. Record all decisions and differences, ties and invalid counts. This gate conservatively stops on nonfinite scores or no non-tied comparisons rather than claiming a pass on missing evidence. A capped iteration-limit status is allowed; line-search failure is not treated as convergence. This is a fixed-trajectory counterfactual, not an independently evolved native DE run. Separate full workloads and integrated dispatch/HTTP remain pending. If any gate fails, retain evidence and stop for review.
