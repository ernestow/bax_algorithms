# Patch 1C qualification erratum — revision 1

Date: 2026-12-16

The original package retained the Patch 1A checksum for
`bax_algorithms/precision.py`. Patch 1A.1 added the
`require_fp64_module` guard. The first Fedora execution stopped
at the reference manifest before copying any implementation files.

The frozen Reference B commit is unchanged:
`f70c7dd9ba1e62b649ea61ac9a0ad281e452a527`.
The operator verified that the working-tree file and the committed
Git blob were byte-identical.

- Original stale SHA256: `ebdc0cd4c389cd4c6cf5be934910072f0dee8de6188c125f981a57ed008e9be1`
- Correct frozen SHA256: `e1ce1c2d6a3e14c55a99cb269a9af7d61ce3e2dfd873b65678faa37253b74019`

Revision 1 updates the reference manifest and its enclosing checksum,
adds this erratum to the delivery manifest, and retains the original
installer, implementation, tests, fixtures, notebooks and scientific
acceptance criteria byte-for-byte. The original archive remains unchanged.

The known native L-BFGS-B convergence blocker remains open; this is a
provenance correction, not a numerical fix or qualification acceptance.
