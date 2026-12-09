#!/bin/bash
#SBATCH --job-name=symcal-s0
#SBATCH --partition=day
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --output=logs/%x_%j.out
# Stage 0: download the Symphony-MW halo catalogues (if needed) and measure the targets.
# Needs SYMPHONY_USER and SYMPHONY_PASSWORD in the environment for the download:
#   cd projects/symphony_calibration && mkdir -p logs && sbatch --export=ALL slurm/stage0_targets.sbatch
source "$SLURM_SUBMIT_DIR/slurm/common.sh"   # submit from projects/symphony_calibration
if [ ! -d "$SYMPHONY_DATA_DIR/SymphonyMilkyWay" ]; then
    python download_symphony.py
fi
python extract_targets.py
