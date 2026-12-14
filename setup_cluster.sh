#!/usr/bin/env bash
#
# One-time setup on an Alliance cluster. Run on a LOGIN node, from the repository:
#   bash setup_cluster.sh        # venv at ~/venvs/semfo
set -euo pipefail

VENV="${SEMFO_VENV:-$HOME/venvs/semfo}"
PYTHON_MODULE="${SEMFO_PYTHON_MODULE:-python/3.11}"
cd "$(dirname "$0")"

if command -v module >/dev/null 2>&1; then module load "$PYTHON_MODULE"; fi
if [[ ! -d "$VENV" ]]; then
    if command -v virtualenv >/dev/null 2>&1; then virtualenv --no-download "$VENV"; else python3 -m venv "$VENV"; fi
fi
source "$VENV/bin/activate"
# Alliance's own wheels first, PyPI otherwise.
pip install --no-index -r requirements.txt || pip install -r requirements.txt

python main.py --method mfeaii --benchmark ci_hs --fes-per-task 1000 --exp-name _setup_check --overwrite
rm -rf results/_setup_check
echo "[setup] SEMFO works. venv: $VENV"
