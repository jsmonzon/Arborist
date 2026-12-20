#!/bin/bash
#SBATCH --job-name=arb-cluster
#SBATCH --partition=day
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --output=logs/%x_%j.out
# One Arborist tree: Mvir = 1.8e15 Msun/h at z0 = 0.439 (Bolshoi-Planck
# cosmology), leaf mass = disruption floor = 1e-6 Mvir = 1.8e9 Msun/h.
# Expected (extrapolated from test runs at 1e-3 .. 3e-5 of Mvir):
# ~1.6e5 subhalos, ~20-30 min, ~12-15 GB peak memory, ~2-3 GB of output.
# Time and memory are padded ~10x and ~3x for a first run at this resolution;
# trim them once the first run's *_run.json reports the real numbers.
#
# Submit from this directory:
#   cd ~/Arborist/projects/cluster_single_tree && mkdir -p logs && sbatch run_cluster_tree.sbatch
# If it runs out of time during evolution, resubmit the same command: the
# grown tree is checkpointed and is reloaded instead of regrown.

module purge
module load miniconda
conda activate arborist          # env from environment.yml + `pip install -e ~/Arborist`

export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
OUTDIR=${OUTDIR:-$HOME/palmer_scratch/arborist_cluster}
mkdir -p "$OUTDIR"

python -c "import arborist, sys; print('arborist from', arborist.__file__); sys.exit(0)"
python run_cluster_tree.py --outdir "$OUTDIR" \
    --mvir 1.8e15 --z0 0.439 --psi 1e-6 --cosmology bolshoip --seed 20261220
