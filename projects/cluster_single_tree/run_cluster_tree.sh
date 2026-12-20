#!/bin/bash
# Run the single cluster tree on a plain compute node (no SLURM), in the
# background, so it survives logging out:
#
#   cd ~/Arborist/projects/cluster_single_tree && ./run_cluster_tree.sh
#   tail -f "$OUTDIR"/run_*.log        # watch progress
#
# One tree uses one core. Expected: ~1.6e5 subhalos, ~20 min, ~12 GB peak
# memory, ~2-3 GB of output (see README.md). If it dies, just run it again.
set -euo pipefail
# Host: Mvir = 1.8e15 Msun/h (= 2.65e15 Msun; NOT the 1.8e15 Msun of SatGen's
# cluster_lens/cluster_2), default Arborist physics (mergers on, merger_crit=-2).
SAVE_MOVIES=${SAVE_MOVIES:-true}   # accretion + surface-density movies (adds roughly 0.5-1 h at 1e-6)
OUTDIR=${OUTDIR:-/netb/vdbosch/jsm99/data/cluster_lens/cluster_3}
ENV=${ENV:-arborist}
cd "$(dirname "$0")"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV"
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1   # one tree = one core

mkdir -p "$OUTDIR"
python -c "import arborist; print('arborist from', arborist.__file__)"
echo "free memory: $(free -g | awk '/^Mem:/{print $7}') GB available (need ~12-15 GB)"
echo "free disk in $OUTDIR: $(df -h "$OUTDIR" | awk 'NR==2{print $4}') (need ~3-4 GB)"

MOVIE_FLAG=""
if [ "$SAVE_MOVIES" = true ]; then
    MOVIE_FLAG="--movies"
    python -c "import matplotlib, imageio, imageio_ffmpeg" 2>/dev/null \
        || echo "WARNING: movies need: pip install matplotlib imageio imageio-ffmpeg (else .gif or skipped)"
fi

LOG="$OUTDIR/run_$(date +%Y%m%d_%H%M%S).log"
nohup python run_cluster_tree.py --outdir "$OUTDIR" \
    --mvir 1.8e15 --z0 0.439 --psi 1e-6 --cosmology bolshoip --physics default \
    --seed 20261220 $MOVIE_FLAG \
    > "$LOG" 2>&1 &
echo "started PID $! ; log: $LOG"
