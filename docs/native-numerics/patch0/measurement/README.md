# Reproduce the exploratory capture

Revision 1 completed on Fedora; see ../README.md for results. The original diagnostic scalar conversion bug was fixed by validating matching shapes and candidate count before flattening. No production changes. One optimization step per notebook; not full validation. CUDA disabled. No BMAG comparison. The original evidence remains unchanged.

Run from the development checkout using the existing reference environment. The detached worktree path must not already exist; the Xopt checkout must be clean at the full pinned SHA (the harness checks both). These commands are for optional reproduction, not required for review closeout.

```bash
(
  set -e
  cd "$HOME/controls/bax_algorithms"
  ref=$(mktemp -d "${TMPDIR:-/tmp}/bax-reference-a.XXXXXX")
  git worktree add --detach "$ref" 60892fac149177529457093b5bb77fc984f7d421
  BAX_SOURCE="$ref" XOPT_SOURCE="$HOME/controls/Xopt/http-generator-complete" \
    conda run --no-capture-output -n bax-reference-a bash docs/native-numerics/patch0/measurement/run.sh
  git worktree remove "$ref"
)
```
If execution fails, the worktree remains for inspection; remove it with `git worktree remove <path>` after checking status. Evidence goes to Downloads. No new Conda environment. The scripts use pinned notebook setup cell indices; changing source revisions requires review.

`de_gap.py` is an unexecuted exploratory helper in the separate de-benchmark environment, not evidence or like-for-like parity: SciPy best1bin/dithering/Latin hypercube/early stopping differs from native rand/1/bin/uniform/fixed budget. No additional run required.
