# Patch 1C-r2 — separate compatible line search

## Disposition

The first full Fedora execution of 1C-r1 (evidence SHA-256
b1955f40ee366279932c21daf720a6e7c0423c8337c9eed4330fa594d4c519ba)
passed all fixed-point, initialization, device and invalid-behavior checks,
but failed all six tightened convergence gates. The original solver returned
LINE_SEARCH_FAILED, not convergence. Do not reclassify that evidence.

The correction adds an opt-in library implementation with generalized Cauchy
point and compact BFGS model, projection of the reduced subspace solution,
normalized first step, safeguarded More–Thuente cubic interpolation, sufficient
decrease/curvature tests, bounded step expansion, and one curvature-history
restart if a search fails. A bracket/feasible-bound warning can accept an
evaluated positive sufficient-decrease step; it does not itself terminate the
outer solver successfully. No new objective, smoothing, independent fit, SciPy
runtime call, precision reduction or new stopping tolerance is introduced.
The iteration count and all function evaluations are reported. The maximum
line-search evaluations applies per attempt; a history restart may retry once.

BAX's experimental standalone reconstruction now selects this implementation
explicitly. Its production SciPy path remains unchanged. Original Phase 7 and
Patch 1B implementation files and golden data remain byte-identical. The
new library candidate is qualified using the existing de-benchmark environment
and committed only on a separate local branch before use by BAX. The original
worktree, staged documentation, Xopt, and both existing frozen revisions are
untouched. No pushes are performed.

## Authoring results and limitations

The authoring environment contains NumPy 2.3.5 and SciPy 1.17.0 but no PyTorch.
An analytical FP64 NumPy reproduction of the exact frozen fixture and compact
BFGS equations reproduced the old failures (including nfev and nit). The
new scalar line search itself passed all three standalone contract tests.
The prototype produced the following results:

| Case | r1 loss | r2 prototype loss | Fedora SciPy 1.18.1 reference |
| --- | ---: | ---: | ---: |
| Joint noisy | 0.0431817091 | 0.0431375154 | 0.0431342174 |
| Scan 0 | 0.0191603983 | 0.0187731343 | 0.0187731371 |
| Scan 1 | 0.0243201182 | 0.0243282457 | 0.0243282457 |
| Captured 810 parameters, 20 iterations | 130563.809464 | 126263.569645 | 126263.569710 |

The prototype reports relative function reduction on all three tightened
fits and iteration limit on the captured fit. For the captured case the new
prototype and Fedora SciPy run each used 27 evaluations. However the local
SciPy 1.17.0 analytical joint fit reached 0.0430432162, outside the unchanged
1e-3 relative gate against the prototype. Nonsmooth optimization can be
sensitive to arithmetic and stopping paths. These are diagnostic comparisons,
not actual PyTorch acceptance and not a replacement for the pinned runtime.
The included analytical prototype is an authoring diagnostic only; it is not
used by BAX or the qualification gate. Reproduce from the package directory
with PYTHONPATH=numerics/torch_numerics python authoring-prototype.py
/path/to/bax_algorithms/docs/native-numerics/patch1c.

## Acceptance

Run the package application script with xopt-numerics-dev active. It checks
the complete r1 manifest and the pinned original numerical and Reference B
source, then qualifies the library candidate (CPU/CUDA tests, 28 frozen golden
cases, the previous captured DE replay). It commits the candidate only after
those checks. Then the original qualify.py run is repeated unmodified in
xopt-numerics-dev using the same frozen fixture, all 14 cases and the same
criteria. The gate must genuinely pass on CPU and CUDA. The teaching notebook
is rerun and saved. Evidence is archived on success or failure. The prior
r1 evidence and original authoring JSON are preserved. No BAX commit is made
automatically.

A passing focused gate is necessary but does not establish the still-open
fixed parent/trial replacements, reference-best regret, separate full
workloads or integrated dispatch/HTTP gates. Those need the paired actual
Reference B inputs and integration, not the one captured initial population.
No performance or scientific equivalence claim is made until those gates pass.
