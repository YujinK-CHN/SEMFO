#!/usr/bin/env bash
#
# Submit to Slurm (Alliance clusters): one job per method. Each job runs all its
# benchmarks and seeds through run.sh, --cpus at a time, instead of submitting
# hundreds of jobs that last seconds (Rorqual asks for jobs of at least 1 hour).
#
#   bash submit.sh --account def-xxx --method cea,mfea,mfeaii --benchmark all \
#       --seeds 0-29 --exp-name main
#
# If a job hits its time limit, submit the same command again: finished runs
# are skipped. Slurm options (everything else goes to run.sh):
#   --account   required            --time  default 3:00:00
#   --cpus      default 32          --mem   default 24G
#   --exclude   nodes to avoid      --dry-run  print the job scripts only
set -euo pipefail

REPO="$(cd "$(dirname "$0")" && pwd)"
VENV="${SEMFO_VENV:-$HOME/venvs/semfo}"
PYTHON_MODULE="${SEMFO_PYTHON_MODULE:-python/3.11}"
ACCOUNT="" TIME="3:00:00" CPUS=32 MEM=24G EXCLUDE="" DRY_RUN=0 METHODS="" EXP_NAME=""
PASS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --account)  ACCOUNT="$2"; shift 2 ;;
        --time)     TIME="$2"; shift 2 ;;
        --cpus)     CPUS="$2"; shift 2 ;;
        --mem)      MEM="$2"; shift 2 ;;
        --exclude)  EXCLUDE="$2"; shift 2 ;;
        --dry-run)  DRY_RUN=1; shift ;;
        --method)   METHODS="$2"; shift 2 ;;
        --exp-name) EXP_NAME="$2"; shift 2 ;;
        --jobs)     echo "Use --cpus instead of --jobs." >&2; exit 1 ;;
        *)          PASS+=("$1"); shift ;;
    esac
done
[[ -n "$METHODS" && -n "$EXP_NAME" && -n "$ACCOUNT" ]] || {
    echo "Needs --account, --method and --exp-name." >&2; exit 1; }
[[ -f "$VENV/bin/activate" || $DRY_RUN -eq 1 ]] || { echo "No venv at $VENV: run setup_cluster.sh first." >&2; exit 1; }

LOGS="$REPO/results/$EXP_NAME/slurm"
mkdir -p "$LOGS"
for m in ${METHODS//,/ }; do
    JOB="$LOGS/$m.sbatch"
    {
        echo "#!/bin/bash"
        echo "#SBATCH --account=$ACCOUNT"
        echo "#SBATCH --job-name=semfo_$m"
        echo "#SBATCH --cpus-per-task=$CPUS"
        echo "#SBATCH --mem=$MEM"
        echo "#SBATCH --time=$TIME"
        echo "#SBATCH --output=$LOGS/$m-%j.out"
        [[ -z "$EXCLUDE" ]] || echo "#SBATCH --exclude=$EXCLUDE"
        echo "module load $PYTHON_MODULE"
        printf 'source %q\n' "$VENV/bin/activate"
        printf 'cd %q\n' "$REPO"
        echo 'echo "commit $(git rev-parse --short HEAD) on $(hostname), started $(date)"'
        printf 'bash run.sh --method %q --exp-name %q --jobs %q' "$m" "$EXP_NAME" "$CPUS"
        printf ' %q' "${PASS[@]+"${PASS[@]}"}"
        printf '\nstatus=$?\necho "finished $(date)"\nexit $status\n'
    } > "$JOB"
    if [[ $DRY_RUN -eq 1 ]]; then echo "--- $JOB"; cat "$JOB"; else sbatch "$JOB"; fi
done
[[ $DRY_RUN -eq 1 ]] || echo "[submit] watch with: squeue -u \$USER     logs: $LOGS"
