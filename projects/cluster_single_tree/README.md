# Single cluster-mass tree at 1e-6 resolution

One Arborist tree for a cluster host: Mvir = 1.8e15 Msun/h (= 2.65e15 Msun,
i.e. more massive than SatGen's cluster_2, which was 1.8e15 Msun) at z0 = 0.439 in
the Bolshoi-Planck cosmology (h=0.678, Om0=0.307, Ob0=0.048, sigma8=0.823,
ns=0.96). Leaf mass = disruption floor = 1e-6 Mvir = 1.8e9 Msun/h.
Default Arborist physics (`PhysicsConfig()`: mergers on at merger_crit = -2,
children released when their host terminates).

    cd ~/Arborist/projects/cluster_single_tree
    python run_cluster_tree.py --outdir /tmp/test --psi 1e-3   # ~10 s smoke test
    ./run_cluster_tree.sh                                      # background run (nohup), no SLURM needed

Outputs (in $OUTDIR, default /netb/vdbosch/jsm99/data/cluster_lens/cluster_3),
plus a `run_<timestamp>.log` there:

- `*_z0.439.h5`: flat snapshot of every subhalo in the host at z0, one
  array per column (host-frame `position`, `r`, `outside_rvir`,
  `bound_mass`, `peak_mass`, rmax/Vmax, order, accretion properties,
  artificial-disruption flag). Loads in well under a second. Start here.
  Schema: `arborist.io.hdf5.save_snapshot`.
- `*_evolved.h5`: the full evolved tree (one group per subhalo, full
  histories). Slow to read in full at this resolution. Schema:
  `arborist.io.hdf5`.
- `*_run.json`: settings, seeds, git hash, timings, peak memory, counts.
- `*_accretion.mp4`, `*_surface_density.mp4`: with `--movies` (on by
  default in `run_cluster_tree.sh`; set `SAVE_MOVIES=false` there to skip).
  Made last, after the data are saved, so a movie problem never costs the
  run. Need `pip install matplotlib imageio imageio-ffmpeg`.
- `*_grown.h5`: only with `--checkpoint`.

    import h5py
    with h5py.File("..._z0.439.h5") as f:
        s = {k: v[()] for k, v in f["subhalos"].items()}   # dict of arrays
        rvir = f.attrs["host_rvir_kpc_h"]

To make a snapshot at another redshift from the full tree:
`Tree.load(path).save_snapshot(out, z=0.6)`.

Test runs for this host (2026-12-20, 2-core cloud VM, 1 core):

| psi | subhalos | grow | evolve | save (grown+evolved) | peak RSS | evolved h5 |
|---|---|---|---|---|---|---|
| 1e-3 | 223 | 0.5 s | 1.2 s | 0.5 s | 0.27 GB | 2 MB |
| 3e-4 | 665 | 1.2 s | 1.6 s | 1.5 s | 0.32 GB | 7 MB |
| 1e-4 | 1816 | 3.2 s | 4.0 s | 4.1 s | 0.39 GB | 20 MB |
| 3e-5 | 5841 | 10.4 s | 12.4 s | 12.9 s | 0.63 GB | 65 MB |
| 1e-6 (extrapolated) | ~1.6e5 | ~5 min | ~6 min | ~6 min | ~12 GB | ~2 GB |

`run_cluster_tree.sh` prints the node's free memory and disk before it
starts; the real peak memory ends up in `*_run.json`.
