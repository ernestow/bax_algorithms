"""Re-execute the unchanged complete integrated workload with actual route probes."""

import argparse
import json
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from workloads import prepare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("kernel")
    a = parser.parse_args()
    root, out = a.root.resolve(), a.out.resolve()
    for device in ("cpu", "cuda"):
        folder = out / f"emittance-{device}-torch-torch"
        folder.mkdir(parents=True)
        nb = prepare(root, "emittance", "torch", "torch", device, folder, True)
        events = folder / "native-events.jsonl"
        nb.cells.insert(
            0,
            nbformat.v4.new_code_cell(
                "import sys\n"
                f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
                "from pathlib import Path\n"
                "from server_probe import install\n"
                f"install({device!r}, Path({str(events)!r}))\n"
            ),
        )
        nbformat.write(nb, folder / "input.ipynb")
        try:
            NotebookClient(
                nb,
                timeout=3600,
                kernel_name=a.kernel,
                resources={"metadata": {"path": str(folder)}},
            ).execute()
        finally:
            nbformat.write(nb, folder / "executed.ipynb")
        result = json.loads((folder / "result.json").read_text())
        assert result["steps"] == 10 and result["observations"] == 20
        records = [json.loads(s) for s in events.read_text().splitlines()]
        counts = {
            key: sum(r["kind"] == key for r in records)
            for key in (
                "native_gp_solver",
                "native_acquisition",
                "native_de",
                "native_reconstruction",
            )
        }
        assert all(n >= 10 for n in counts.values()), counts
        assert all(
            r["device"].split(":")[0] == device and r["dtype"] == "torch.float64"
            for r in records
        )
        (folder / "native-summary.json").write_text(json.dumps(counts, indent=2) + "\n")
        print("PASS integrated", device, counts, flush=True)


if __name__ == "__main__":
    main()
