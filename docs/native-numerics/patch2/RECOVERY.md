# Patch 2 — GP invalid-trial correction

The first Patch 2 evidence archive is immutable:
phase8-patch2-evidence-20261216-220108-hEcNDT.tgz, SHA-256
d6c590bff7810857a6d1da91abac20f436b4b2c68b16dca3c036d212b86c645c.
All 2,330 manifest entries were independently verified. Lint, 8 dispatch
tests, 41 regression tests, teaching notebook, 4 solenoid and 8 emittance
workload configurations and the full fixed-reference replay passed.
9,000/9,000 fixed selection decisions agreed. Integrated CPU passed;
integrated CUDA failed during the next GP fit after the first adaptive
step. HTTP was not run. This is not a completed Phase 8 qualification.

The correction is in Xopt (see its docs/native-numerics/phase8-gp-recovery).
No BAX production source, scientific criteria or numerical-library source
changes relative to Patch 2. The prior BAX gates exercise the unmodified
BAX code with SciPy GP fitting; their evidence is retained for review.
Re-run the integrated CPU and CUDA workloads with all ten adaptive steps
against the corrected Xopt. Native fitting errors cannot be hidden by
returning an untrained model. Re-execute the integrated CPU notebook even
though it previously passed, because its GP adapter changes.

The HTTP gate uses fresh, isolated authenticated loopback cloudpickle
servers on CPU and CUDA, with CUDA hidden from the client kernel. It checks
missing and invalid credentials (401), valid credentials for a nonexistent
session (404), ten adaptive steps, 20 observations, actual server native GP
fitting, acquisition, DE and reconstruction inputs/results in FP64 on the
requested device, and CPU-safe model/algorithm-result retrieval. The client
also computes a local diagnostic mean recommendation from the snapshot;
this may retrain locally and must not be interpreted as server execution.
These are workload copies, not complete original visualization notebooks.
Loopback results are not cross-host/Kubernetes or S3DF deployment qualification.
The cloudpickle endpoint executes trusted serialized Python and must not be
exposed to untrusted clients. Tokens are generated transiently and not archived.

Run the downloaded correction script in xopt-numerics-dev. The existing
frozen numerical revision 91a6f493daadf6ce07eddc80315868b55de86904 is unchanged;
the Xopt candidate starts from f60d025d5ae105f03611b444d66ffdf3e97530f3 and
BAX from 1f1e87d191897271c9f24c9abfa46ffdcbbab0fb with the exact Patch 2 changes.
The script verifies the prior archive and all source hashes, logs each gate,
does not install packages or commit/push, and archives evidence on failure.
Review new results before freezing commits. The Xopt full notebook suite
and fork CI remain required before an upstream proposal.

## HTTP qualification resume (2026-12-16)

Patch 2-R2 completed the captured observation diagnostic, 16 recovery tests,
173 targeted Xopt tests, and the integrated native CPU and CUDA workloads.
The CPU HTTP notebook then stopped before its first adaptive step at the
planned ten-step budget assertion: the original demonstration notebook sets
`n_iter = 1`. The runner now sets both `n_obs_init` and `n_iter` to 10 in
the generated qualification copy, checking each assignment occurs exactly
once. The original demo notebook, all numerical code, all acceptance
limits and all completed evidence are preserved. The same runtime budget,
actual server execution, FP64, authentication and CPU snapshot checks remain
mandatory. The resumed script runs only the pending HTTP CPU/CUDA workloads,
Xopt regression suite, CPU-only client checks and native GP notebook. The
previous evidence archive SHA-256 is
`e94274302ede3a569eb9d5dd96b24811742bf190a17452da17e268f13261255b`.
The fresh captured-data baseline did not reproduce the original error; the
new explicit fault-injection cases did exercise and pass error recovery.
Do not claim the exact triggering raw hyperparameter vector is established.

## Completed HTTP recovery (2026-12-17)

The resumed archive (SHA-256 84cd1a8efe87c830c20b95f7a22be420b6e477f8b78862bc8d13854b86aaec8a) passed all ten gates, including both authenticated ten-step CPU/CUDA workloads, 1,046 Xopt regression tests, the two CPU-only client tests and the native GP notebook. All recorded event dtypes were FP64 and devices matched. The complete Xopt notebook suite and CI remain outstanding. See [ACCEPTANCE.md](ACCEPTANCE.md).
