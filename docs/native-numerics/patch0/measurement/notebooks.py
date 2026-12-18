import os
import json
import traceback
from pathlib import Path
import nbformat
from nbclient import NotebookClient

out = Path(os.environ["PHASE8_EVIDENCE"])
source = Path(os.environ["BAX_SOURCE"])
here = Path(__file__).resolve().parent
failed = []
for name, setup in [("emittance", 19), ("solenoid_alignment", 8)]:
    nb = nbformat.read(source / "examples" / f"{name}.ipynb", as_version=4)
    # Execute setup and one actual optimization step; omit visualization/mean optimization.
    cells = nb.cells[: setup + 1]
    cell = nbformat.v4.new_code_cell("X.step()")
    intro = nbformat.v4.new_code_cell(
        f'import sys, random, numpy as np, torch, importlib.util\nsys.path.insert(0,{str(here)!r})\nassert importlib.util.find_spec("torch_numerics") is None\nrandom.seed(2718); np.random.seed(2718); torch.manual_seed(2718)\nfrom measure import install\ninstall({name!r})'
    )
    nb.cells = [intro] + cells + [cell]
    try:
        NotebookClient(
            nb,
            timeout=1800,
            kernel_name="phase8-reference",
            resources={"metadata": {"path": str(source / "examples")}},
        ).execute()
    except Exception:
        failed.append(name)
        (out / f"{name}-error.txt").write_text(traceback.format_exc())
    finally:
        nbformat.write(nb, out / f"{name}-executed.ipynb")
(out / "notebook-status.json").write_text(json.dumps({"failed": failed}))
if failed:
    raise RuntimeError(f"Notebook failures: {failed}")
