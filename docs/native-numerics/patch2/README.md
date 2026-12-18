# Patch 2 — opt-in BAX numerical dispatch

Starting revisions: BAX `1f1e87d191897271c9f24c9abfa46ffdcbbab0fb`, numerical library `91a6f493daadf6ce07eddc80315868b55de86904`, Xopt `f60d025d5ae105f03611b444d66ffdf3e97530f3`. The initial candidate did not change Xopt or the numerical library. The subsequent correction changed Xopt GP trial recovery only; the numerical-library revision remains frozen. The r4 acceptance evidence remains immutable.

```python
optimizer = DifferentialEvolution(backend="torch", maxiter=10)
algorithm = PathwiseMinimizeEmittance(
    reconstruction_backend="torch", optimizer=optimizer, **physics_options
)
# Construct all physics tensors directly in FP64. Set generator.use_cuda=True
# to use CUDA, or False for CPU. Do not change precision after construction.
```

SciPy is the default for both fields. Native DE accepts FP64 population tensors on the bounds device, transposes to the existing sample-major BAX layout, inserts measurement-coordinate midpoints, sums over posterior samples and returns one score per population member. It does not call SciPy DE or copy population arrays to NumPy. Native reconstruction uses the existing joint scan grouping, maxiter_fit=20, FP64 tensors, legacy crop behavior and qualified r4 solver. Scalar diagnostics are available through `optimizer.last_run` and `algorithm.last_reconstruction`; iteration limits are not convergence. Native DE's nonfinite-score policy is the qualified +infinity policy; an entirely invalid population raises. No fallback. Native configurations reject FP32 transport/Twiss tensors at construction; do not switch a previously upcast legacy configuration to native mode.

## Qualification order

1. Exact source and commit preflight; targeted dispatch tests and full BAX regression.
2. Solenoid: SciPy and native DE on CPU and CUDA. The CPU reference captures every adaptive DE run, repeats the objective on the same posterior paths, and checks native selection on both devices using the captured scores. This does not establish cross-device GP sampling equivalence.
3. Emittance: four DE/reconstruction combinations on each device. CPU runs retain all original notebook cells; CUDA workload copies retain every adaptive step and both mean predictions but omit plotting cells because the frozen plotting code uses NumPy on CPU tensors. All original CPU notebook cells remain required. Reference CPU adaptive runs capture raw scans using the existing Patch 1C instrumentation. Replay each captured trajectory on CPU and CUDA using the unchanged 95%/1% gates and repeatability checks. Native DE uses a different RNG stream, so independent adaptive trajectories are not required to match coordinates. Save final recommendations, observations and dispatch diagnostics for independent scientific review.
4. Integrated native Xopt GP fitting/acquisition configuration, using the existing Phase 7 opt-in classes; native acquisition does not support max_time, so use its default iteration budget, not a performance comparison. HTTP remains a separate gate requiring the actual backend and authenticated endpoint. No upstream PR or CI dispatch.

The runner stops progression if a preceding stage fails, preserves all logs and partial notebook outputs, and attempts all configurations within a workload stage. Full workload evidence can be large. No exploratory performance benchmarks or r4 recapture. The newly captured full reference workload is required by the existing parity contract, not a repeat of the original one-step capture.

## Authoring limitations

Local CPU tests used actual BAX source and qualified numerical library, PyTorch 2.10, SciPy 1.17, NumPy 2.3.5, Pydantic 2.13, and import shims for unavailable Xopt/BoTorch/GPyTorch. Four CPU dispatch cases passed, four CUDA cases skipped. All 14 generated workload notebook variants were prepared and syntax-checked, not executed locally. These are historical authoring limitations, not Fedora results. The Fedora qualification evidence is recorded below and in ACCEPTANCE.md. Full local Xopt notebook qualification and final acceptance remain pending.

## Subsequent correction

The first qualification exposed an Xopt GP trial exception, not a BAX solver
failure. See [RECOVERY.md](RECOVERY.md) for the approved Phase 7 correction,
retained evidence, updated gates and authenticated CPU/CUDA HTTP plan.
The initial statement of no Xopt changes applies to the first Patch 2
candidate only.

## Qualification closeout (2026-12-17)

The preserved integrated CPU/CUDA and authenticated HTTP gates passed. See [scientific acceptance](ACCEPTANCE.md), [warning inventory](WARNING_INVENTORY.tsv), and the [reproducibility runbook](RUNBOOK.md), and [architecture and code review](REVIEW.md). This is not deployment approval.
