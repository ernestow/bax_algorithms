#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BAX_SOURCE=${BAX_SOURCE:-$HOME/controls/bax_algorithms}
XOPT_SOURCE=${XOPT_SOURCE:-$HOME/controls/Xopt/http-generator-complete}
export BAX_SOURCE
export PHASE8_EVIDENCE="$HOME/Downloads/phase8-patch0-evidence-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$PHASE8_EVIDENCE"
trap 'rc=$?; tar -czf "$PHASE8_EVIDENCE.tgz" -C "$(dirname "$PHASE8_EVIDENCE")" "$(basename "$PHASE8_EVIDENCE")"; echo "Evidence: $PHASE8_EVIDENCE.tgz (status $rc)"' EXIT
exec > >(tee "$PHASE8_EVIDENCE/run.log") 2>&1
for repo in "$BAX_SOURCE" "$XOPT_SOURCE"; do
    test -z "$(git -C "$repo" status --porcelain)" || { echo "Dirty reference: $repo"; false; }
done
test "$(git -C "$BAX_SOURCE" rev-parse HEAD)" = 60892fac149177529457093b5bb77fc984f7d421 || { echo "Wrong BAX reference: $BAX_SOURCE"; false; }
test "$(git -C "$XOPT_SOURCE" rev-parse HEAD)" = 3f3dc0954fc9a9906f2ea9cf196eefd9d7817072 || { echo "Wrong Xopt reference: $XOPT_SOURCE"; false; }
export PYTHONPATH="$BAX_SOURCE:$XOPT_SOURCE"
export CUDA_VISIBLE_DEVICES='' MPLBACKEND=Agg
python - <<'PY'
import importlib.util, sys, torch, scipy, numpy, botorch, xopt, bax_algorithms
assert importlib.util.find_spec('torch_numerics') is None, 'Use isolated reference environment without torch_numerics'
print(sys.executable, torch.__version__, scipy.__version__, numpy.__version__, botorch.__version__, xopt.__file__, bax_algorithms.__file__)
PY
python -m pip freeze > "$PHASE8_EVIDENCE/pip-freeze.txt"
python -m ipykernel install --prefix "$PHASE8_EVIDENCE/kernel" --name phase8-reference
export JUPYTER_PATH="$PHASE8_EVIDENCE/kernel/share/jupyter"
# Run synthetic characterization even if notebook dependencies are missing.
python -c 'import sys; sys.path.insert(0,sys.argv[1]); from measure import install,coupling; install("synthetic"); coupling()' "$HERE"
python "$HERE/notebooks.py"
python -c 'import sys; sys.path.insert(0,sys.argv[1]); from measure import actual; actual()' "$HERE"
