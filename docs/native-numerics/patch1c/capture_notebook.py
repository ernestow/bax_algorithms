"""One controlled Reference B capture, not full notebook qualification."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("out", type=Path)
p.add_argument("kernel")
a = p.parse_args()
root, out = a.root.resolve(), a.out.resolve()
nb = nbformat.read(root / "examples/emittance.ipynb", as_version=4)
assert "X.random_evaluate(n_obs_init)" in nb.cells[19].source
assert "algo = PathwiseMinimizeEmittance" in nb.cells[17].source
# Retain every original setup cell through the initial random observations.
nb.cells = nb.cells[:20]
nb.cells.append(
    nbformat.v4.new_code_cell(
        f"import sys\nsys.path.insert(0, {str(root / 'docs/native-numerics/patch1c')!r})\n"
        f"from selection import capture\ncapture({str(out / 'frozen-selection')!r}, X, algo)"
    )
)
try:
    NotebookClient(
        nb,
        timeout=1800,
        kernel_name=a.kernel,
        resources={"metadata": {"path": str(root / "examples")}},
    ).execute()
finally:
    nbformat.write(nb, out / "reference-capture-executed.ipynb")
