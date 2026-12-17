# Reference B acceptance

Date: 2026-12-16

## Qualification results

- Regression: 31 passed, zero failures or skips.
- Local notebooks: 3/3 passed.
- Posterior moment tests: 8/8 passed.
- CPU and CUDA FP64 numerical tests passed.
- Cheetah CPU FP64 tracking validated.
- Captured workload: 270 joint beam reconstructions.
- Reference A/B reconstruction arrays: exact match.
- Reference B repeated reconstruction: exact match.
- Beam matrix, emittance, Twiss and BMAG: FP64.
- Qualification archive and internal checksums verified.

## Scientific limitations

Both reference reconstructions reached the existing
20-iteration limit without convergence.

The A/B comparison covers a fixed captured workload,
not complete historical notebook equivalence.

CUDA product-kernel relative covariance error: 21.59%.
The product-kernel sampler remains approximate.
Use identical frozen posterior draws for native
optimizer parity comparisons.

Cheetah remains an optional simulation dependency.
CPU tracking was qualified; CUDA tracking was not
demonstrated by this notebook.

## Acceptance

Accept Reference B as the corrected SciPy baseline
for subsequent native numerical implementation.

The frozen Patch 0 scientific parity contract remains
unchanged. Native DE, native reconstruction and
integrated HTTP qualification remain future gates.

## Provenance

BAX parent:
6addcdf15b9723e09703f2c4f754e144b789991a

Xopt:
f60d025d5ae105f03611b444d66ffdf3e97530f3

Evidence SHA256:
306d139953a8bfc45129dbdda90fc871859d7910a3ee37481d6aaaff33394357
