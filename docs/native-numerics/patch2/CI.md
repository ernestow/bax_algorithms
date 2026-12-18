# BAX CI Qualification

## Public compatibility CI

The public BAX workflow retains its Python 3.11, 3.12,
and 3.13 compatibility matrix.

The two native numerical integration test modules are
executed separately in private CI because their numerical
dependency is private and supports Python 3.12.

Public compatibility CI alone does not establish native
numerical integration qualification.

## Private native integration CI

Private CI must install the frozen numerical implementation
and the exact qualified BAX revision, then execute the full
BAX test suite, including both native test modules.

No mathematical acceptance criteria, tolerances, or
numerical algorithms are changed by this CI separation.

Both public compatibility CI and private native integration
CI are required qualification gates.

CUDA qualification remains supported by the separately
recorded workstation evidence.

## Notebook evidence

Source notebooks must pass the repository's notebook
output-clearing and formatting checks.

Archived historical evidence files are excluded from
formatting hooks to preserve their original scientific
results and provenance.

Original committed notebooks were additionally archived
with SHA256 verification before this CI repair.
