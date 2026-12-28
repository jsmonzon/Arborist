#!/bin/bash
#SBATCH --job-name=symcal
#SBATCH --partition=day
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=3G
#SBATCH --output=logs/%x_%A_%a.out
# One (grid point, host) task per array element. Submit with submit.sh, which
# sets STAGE and the array size; finished tasks are skipped, so resubmitting
# the same array only runs what is missing.
source "$SLURM_SUBMIT_DIR/slurm/common.sh"   # submit from projects/symphony_calibration
python run_grid.py --stage "$STAGE" --task "$SLURM_ARRAY_TASK_ID" --ncpus "$SLURM_CPUS_PER_TASK"
