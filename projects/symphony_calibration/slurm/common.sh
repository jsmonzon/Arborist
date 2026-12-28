# Sourced by every job script. Edit these for your account on McCleary.
module purge
module load miniconda
conda activate arborist                      # an env with `pip install -e ~/Arborist` and symlib

export SYMPHONY_DATA_DIR=${SYMPHONY_DATA_DIR:-$HOME/palmer_scratch/symphony}
export SYMCAL_OUTPUT_DIR=${SYMCAL_OUTPUT_DIR:-$HOME/palmer_scratch/symphony_calibration}
export OMP_NUM_THREADS=1                     # worker processes are pinned to one numba thread anyway
cd "$SLURM_SUBMIT_DIR"                       # projects/symphony_calibration (sbatch copies job scripts elsewhere)
