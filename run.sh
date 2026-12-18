#!/usr/bin/env bash
#
# Run every combination of methods, benchmarks and seeds, --jobs at a time.
# Finished runs are skipped, so after an interruption run the same command again.
#
#   --method      comma-separated: cea,mfea,mfeaii,semfo
#   --benchmark   comma-separated names (semfo/benchmarks.py), or a group:
#                 cec17 (9 problems) | cod (COD-0 ... COD-4) | shift_extra (3 extra distances) | all
#   --seeds       e.g. 0-29 or 0,1,2
#   --exp-name    results go to results/<exp-name>/<method>/<benchmark>/seed<N>.csv
#   --jobs        runs at the same time (default 1; each uses one CPU core)
#
# Any other flag goes to main.py unchanged, for every run:
#   bash run.sh --method cea,mfea --benchmark cec17 --seeds 0-29 --exp-name main --jobs 8
#   bash run.sh --method semfo --benchmark shift_0 --seeds 0 --exp-name try --type-mutation 0.01

set -euo pipefail

CEC17=ci_hs,ci_ms,ci_ls,pi_hs,pi_ms,pi_ls,ni_hs,ni_ms,ni_ls
COD=shift_0,shift_0002,shift_001,shift_005,shift_03     # COD-0 ... COD-4
SHIFT_EXTRA=shift_0005,shift_002,shift_015

METHODS="" BENCHMARKS="all" SEEDS="0" EXP_NAME="check" JOBS=1
PYTHON="${PYTHON:-python}"
PASS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --method)     METHODS="$2"; shift 2 ;;
        --benchmark)  BENCHMARKS="$2"; shift 2 ;;
        --seeds)      SEEDS="$2"; shift 2 ;;
        --exp-name)   EXP_NAME="$2"; shift 2 ;;
        --jobs)       JOBS="$2"; shift 2 ;;
        *)            PASS+=("$1"); shift ;;
    esac
done
[[ -n "$METHODS" ]] || { echo "Missing --method." >&2; exit 1; }
case "$BENCHMARKS" in
    cec17) BENCHMARKS="$CEC17" ;;
    cod)   BENCHMARKS="$COD" ;;
    shift_extra) BENCHMARKS="$SHIFT_EXTRA" ;;
    all)   BENCHMARKS="$CEC17,$COD" ;;
esac

SEED_LIST=()
for part in ${SEEDS//,/ }; do
    if [[ "$part" == *-* ]]; then SEED_LIST+=($(seq "${part%-*}" "${part#*-}")); else SEED_LIST+=("$part"); fi
done

cd "$(dirname "$0")"
# One core per run: parallelism comes from --jobs, not from NumPy's threads.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

for m in ${METHODS//,/ }; do
    for b in ${BENCHMARKS//,/ }; do
        for s in "${SEED_LIST[@]}"; do
            echo "--method $m --benchmark $b --seed $s --exp-name $EXP_NAME/$m/$b"
        done
    done
done | xargs -P "$JOBS" -L 1 "$PYTHON" main.py --skip-finished "${PASS[@]+"${PASS[@]}"}" \
    && echo "[run] all runs finished" \
    || { echo "[run] some runs FAILED (see above); run the same command again to retry them" >&2; exit 1; }
