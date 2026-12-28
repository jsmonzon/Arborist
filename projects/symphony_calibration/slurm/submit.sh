#!/bin/bash
# Submit stage 1 or 2 as one SLURM array: ./slurm/submit.sh 1   (or 2)
# At most MAX_RUNNING tasks run at once (default 100).
set -euo pipefail
STAGE=${1:?usage: submit.sh <stage 1|2>}
MAX_RUNNING=${MAX_RUNNING:-100}
cd "$(dirname "$0")/.."
mkdir -p logs
N=$(python run_grid.py --stage "$STAGE" --count)
echo "stage $STAGE: $N tasks"
sbatch --job-name="symcal-s$STAGE" --export=ALL,STAGE="$STAGE" \
       --array=0-$((N - 1))%"$MAX_RUNNING" slurm/stage_grid.sbatch
