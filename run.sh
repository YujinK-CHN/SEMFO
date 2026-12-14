#!/usr/bin/env bash
#
# Local launcher: the seeds of one round (one method, one configuration, one
# benchmark -> results/<exp-name>/, see main.py). Another method or
# configuration is another round: run it again with another --exp-name.
#
# Four knobs, because only these change between runs of a suite:
#
#   --method      cea | mfea | mfeaii | semfo | semfo_canonical   (one per round)
#   --benchmark   ci_hs ... ni_ls | shift_none ... shift_large   (semfo/benchmarks.py)
#   --seeds       comma-separated seeds
#   --exp-name    results/<exp-name>/
#
# Everything else lives in config.py's defaults. Any unrecognised flag is
# passed through to main.py unchanged, so a one-off override still works:
#   bash run.sh --method semfo --seeds 0 --pop-size 50 --tau 0.3
#
# Usage:
#   bash run.sh --method semfo --benchmark ci_hs --seeds 0,1,2 --exp-name check
#   bash run.sh --method semfo --seeds 0-29 --exp-name general_performance --run-mode parallel

set -euo pipefail

# ───────────────────────── the knobs ────────────────────────────────
METHOD=""
BENCHMARK="ci_hs"
SEEDS="0"
EXP_NAME="check"

# ───────────────────────── run control ──────────────────────────────
RUN_MODE="sequential"      # sequential | parallel
PYTHON="${PYTHON:-python}"
PASSTHROUGH=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --method)     METHOD="$2"; shift 2 ;;
        --benchmark)  BENCHMARK="$2"; shift 2 ;;
        --seeds)      SEEDS="$2"; shift 2 ;;
        --exp-name)   EXP_NAME="$2"; shift 2 ;;
        --run-mode)   RUN_MODE="$2"; shift 2 ;;
        *)            PASSTHROUGH+=("$1"); shift ;;
    esac
done

if [[ -z "$METHOD" ]]; then
    echo "Missing --method." >&2
    exit 1
fi

cd "$(dirname "$0")"

# Expand "0-29" style ranges alongside plain comma lists.
SEED_LIST=()
IFS=',' read -ra PARTS <<< "$SEEDS"
for part in "${PARTS[@]}"; do
    if [[ "$part" == *-* ]]; then
        lo="${part%-*}"; hi="${part#*-}"
        for ((s = lo; s <= hi; s++)); do SEED_LIST+=("$s"); done
    else
        SEED_LIST+=("$part")
    fi
done

pids=()
for seed in "${SEED_LIST[@]}"; do
    cmd=("$PYTHON" main.py --method "$METHOD" --benchmark "$BENCHMARK"
         --seed "$seed" --exp-name "$EXP_NAME" "${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}")
    echo ">> ${cmd[*]}"
    if [[ "$RUN_MODE" == "parallel" ]]; then
        log_dir="results/$EXP_NAME/logs"; mkdir -p "$log_dir"
        "${cmd[@]}" > "$log_dir/seed${seed}.log" 2>&1 &
        pids+=($!)
    else
        "${cmd[@]}"
    fi
done

status=0
for pid in "${pids[@]+"${pids[@]}"}"; do
    wait "$pid" || status=1
done
exit $status
