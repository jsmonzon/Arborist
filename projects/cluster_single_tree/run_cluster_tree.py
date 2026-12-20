#!/usr/bin/env python
"""
Grow and evolve ONE Arborist merger tree for a cluster-mass host.

Default target: Mvir = 1.8e15 Msun/h at z0 = 0.439 in the Bolshoi-Planck
cosmology, with the leaf mass and the disruption floor both at 1e-6 Mvir
(1.8e9 Msun/h).

Writes:

    <outdir>/<tag>_evolved.h5   the full evolved tree (one HDF5 group per
                                subhalo; see arborist.io.hdf5.save_tree)
    <outdir>/<tag>_canopy.h5    the canopy at z0: every subhalo as flat
                                arrays (status, host-frame position, bound
                                and peak mass, rmax/Vmax, accretion
                                properties); load with Canopy.load (see
                                arborist.canopy)
    <outdir>/<tag>_run.json     settings, git hash, timings, peak memory, counts
    <outdir>/<tag>_grown.h5     only with --checkpoint: the tree before
                                evolution, so a rerun skips growth
    <outdir>/<tag>_accretion.mp4         only with --movies: subhalo positions
    <outdir>/<tag>_surface_density.mp4   and projected DM surface density, one
                                frame per evolution step from --movie-start-z
                                (plotting packages come with Arborist)

If the evolved tree already exists, the run only writes a missing
canopy or movie and stops (pass --overwrite to redo everything).

Examples
--------
    # the production run (what run_cluster_tree.sh calls); writes to
    # /netb/vdbosch/jsm99/data/cluster_lens/cluster_3 unless --outdir is given
    python run_cluster_tree.py

    # a quick smoke test of the same pipeline (~seconds)
    python run_cluster_tree.py --outdir /tmp/test --psi 1e-3
"""
import argparse
import json
import logging
import os
import platform
import resource
import sys
import time


DEFAULT_OUTDIR = "/netb/vdbosch/jsm99/data/cluster_lens/cluster_3"

# Flat LCDM parameter sets.
#   bolshoip: Bolshoi-Planck (Klypin et al. 2016, Planck 2013-like)
#   arborist: Arborist's build_cosmology() defaults (SatGen's)
COSMOLOGIES = {
    "bolshoip": dict(h=0.678, Om0=0.307, Ob0=0.048, sigma8=0.823, ns=0.96),
    "arborist": dict(h=0.7, Om0=0.3, Ob0=0.0465, sigma8=0.8, ns=1.0),
}


def peak_rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is KB on Linux, bytes on macOS
    return r / 1e6 if sys.platform != "darwin" else r / 1e9


def movie_paths(outdir, tag):
    return (os.path.join(outdir, tag + "_accretion.mp4"),
            os.path.join(outdir, tag + "_surface_density.mp4"))


def make_movies(tree, outdir, tag, start_z, log, meta):
    """Both movies, each in its own try: a plotting problem (e.g. missing
    ffmpeg) never costs the tree, which is already saved by now."""
    f_acc, f_sd = movie_paths(outdir, tag)
    for name, path, make in (
        ("accretion", f_acc, lambda p: tree.animate_accretion(p, start_z=start_z)),
        ("surface_density", f_sd, lambda p: tree.animate_surface_density(p, start_z=start_z)),
    ):
        log.info("making %s movie from z=%.2f ...", name, start_z)
        t = time.perf_counter()
        try:
            written = make(path)  # .gif instead of .mp4 if imageio has no ffmpeg
            meta[f"t_movie_{name}_s"] = time.perf_counter() - t
            log.info("saved %s (%.0f s)", written, meta[f"t_movie_{name}_s"])
        except Exception as e:  # noqa: BLE001
            meta[f"movie_{name}_error"] = repr(e)
            log.warning("%s movie failed: %r", name, e)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mvir", type=float, default=1.8e15, help="host virial mass at z0 [Msun/h] (default 1.8e15)")
    ap.add_argument("--z0", type=float, default=0.439, help="redshift the host mass is defined at (default 0.439)")
    ap.add_argument("--psi", type=float, default=1e-6,
                    help="leaf mass AND disruption floor, as a fraction of mvir (default 1e-6)")
    ap.add_argument("--seed", type=int, default=20261220, help="tree seed; evolution uses seed+1, AD flags seed+2")
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR,
                    help=f"where the .h5 and .json files go (default {DEFAULT_OUTDIR})")
    ap.add_argument("--physics", choices=["default", "satgen"], default="default",
                    help="PhysicsConfig() or PhysicsConfig.satgen() (default: default)")
    ap.add_argument("--concentration", default="zhao09", choices=["zhao09", "correa15", "ludlow16"])
    ap.add_argument("--cosmology", choices=sorted(COSMOLOGIES), default="bolshoip",
                    help="named parameter set (default bolshoip); --h etc. override single values")
    ap.add_argument("--h", type=float)
    ap.add_argument("--Om0", type=float)
    ap.add_argument("--Ob0", type=float)
    ap.add_argument("--sigma8", type=float)
    ap.add_argument("--ns", type=float)
    ap.add_argument("--checkpoint", action="store_true",
                    help="also save the grown tree, and reuse it if present (growth is cheap, so off by default)")
    ap.add_argument("--movies", action="store_true",
                    help="also make the accretion and surface-density movies (Tree.animate_accretion, "
                         "Tree.animate_surface_density)")
    ap.add_argument("--movie-start-z", type=float, default=3.0, help="first movie frame (default z=3)")
    ap.add_argument("--overwrite", action="store_true", help="redo everything even if outputs exist")
    args = ap.parse_args()

    # Arborist's modules log through their own handler; give this script
    # its own so lines aren't printed twice through the root logger.
    log = logging.getLogger("cluster")
    log.setLevel(logging.INFO)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s [cluster] %(message)s", "%Y-%m-%d %H:%M:%S"))
    log.addHandler(h)
    log.propagate = False

    import numpy as np
    import arborist
    from arborist import PhysicsConfig, ResolutionConfig, build_cosmology, grow_tree
    from arborist.core.tree import Tree

    os.makedirs(args.outdir, exist_ok=True)
    cpars = dict(COSMOLOGIES[args.cosmology])
    for k in cpars:
        if getattr(args, k) is not None:
            cpars[k] = getattr(args, k)
    m_floor = args.psi * args.mvir
    tag = f"cluster_lgM{np.log10(args.mvir):.2f}_z{args.z0:.3f}_lgpsi{np.log10(args.psi):+.1f}_seed{args.seed}"
    f_grown = os.path.join(args.outdir, tag + "_grown.h5")
    f_evolved = os.path.join(args.outdir, tag + "_evolved.h5")
    f_meta = os.path.join(args.outdir, tag + "_run.json")
    f_canopy = os.path.join(args.outdir, tag + "_canopy.h5")

    meta = dict(
        tag=tag, mvir_Msun_h=args.mvir, z0=args.z0, psi=args.psi,
        leaf_mass_Msun_h=m_floor, disruption_mass_Msun_h=m_floor,
        seed=args.seed, evolve_seed=args.seed + 1, ad_seed=args.seed + 2,
        physics=args.physics, concentration=args.concentration,
        cosmology_name=args.cosmology, cosmology=cpars,
        arborist_version=getattr(arborist, "__version__", "unknown"),
        arborist_path=os.path.dirname(arborist.__file__),
        host=platform.node(), python=platform.python_version(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
    )
    try:  # record the exact code version
        import subprocess
        repo = os.path.dirname(os.path.dirname(os.path.dirname(arborist.__file__)))
        meta["arborist_git"] = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                                              capture_output=True, text=True).stdout.strip() or None
    except Exception:
        meta["arborist_git"] = None

    if os.path.exists(f_evolved) and not args.overwrite:
        missing_movies = args.movies and not all(os.path.exists(p) for p in movie_paths(args.outdir, tag))
        if os.path.exists(f_canopy) and not missing_movies:
            log.info("outputs already exist: %s (use --overwrite to redo)", f_evolved)
            return
        log.info("evolved tree exists; making only its missing outputs")
        tree = Tree.load(f_evolved)
        if not os.path.exists(f_canopy):
            tree.canopy().save(f_canopy)
        if missing_movies:
            make_movies(tree, args.outdir, tag, args.movie_start_z, log, meta={})
        return

    log.info("host Mvir=%.3g Msun/h at z0=%.3f; leaf = disruption floor = %.3g Msun/h (psi=%.1e)",
             args.mvir, args.z0, m_floor, args.psi)
    log.info("arborist %s (git %s) at %s", meta["arborist_version"], meta["arborist_git"], meta["arborist_path"])

    cosmo = build_cosmology(**cpars)
    log.info("cosmology %s: %s", args.cosmology, cpars)
    resolution = ResolutionConfig(leaf_mass_resolution=m_floor, disruption_mass_resolution=m_floor)
    physics = PhysicsConfig.satgen() if args.physics == "satgen" else PhysicsConfig()

    # ---- stage 1: grow --------------------------------------------------
    if args.checkpoint and os.path.exists(f_grown) and not args.overwrite:
        log.info("loading grown tree from %s", f_grown)
        t = time.perf_counter()
        tree = Tree.load(f_grown)
        meta["t_load_grown_s"] = time.perf_counter() - t
    else:
        log.info("growing tree ...")
        t = time.perf_counter()
        tree = grow_tree(cosmo, target_mass=args.mvir, resolution=resolution, seed=args.seed,
                         z0=args.z0, concentration=args.concentration)
        meta["t_grow_s"] = time.perf_counter() - t
        log.info("grown: %d subhalos in %.1f s (peak RSS %.1f GB)",
                 len(tree.subhalos), meta["t_grow_s"], peak_rss_gb())
        if args.checkpoint:
            t = time.perf_counter()
            tree.save(f_grown)
            meta["t_save_grown_s"] = time.perf_counter() - t
            log.info("saved %s (%.2f GB)", f_grown, os.path.getsize(f_grown) / 1e9)
    meta["n_subhalos"] = len(tree.subhalos)
    json.dump(meta, open(f_meta, "w"), indent=2)

    # ---- stage 2: evolve ------------------------------------------------
    log.info("evolving %d subhalos ...", len(tree.subhalos))
    t = time.perf_counter()
    tree.evolve(physics=physics, seed=args.seed + 1, ad_seed=args.seed + 2)
    meta["t_evolve_s"] = time.perf_counter() - t
    log.info("evolved in %.1f s (peak RSS %.1f GB)", meta["t_evolve_s"], peak_rss_gb())

    t = time.perf_counter()
    tmp = f_evolved + ".partial"
    tree.save(tmp)
    os.replace(tmp, f_evolved)  # only a complete file ever has the final name
    meta["t_save_evolved_s"] = time.perf_counter() - t
    log.info("saved %s (%.2f GB)", f_evolved, os.path.getsize(f_evolved) / 1e9)

    # ---- the canopy at z0: flat arrays, fast to load --------------------
    t = time.perf_counter()
    canopy = tree.canopy()
    canopy.save(f_canopy)
    meta["t_save_canopy_s"] = time.perf_counter() - t
    meta["n_surviving_z0"] = int((canopy["status"] == "SURVIVING").sum())
    log.info("saved %s (%d subhalos, %d alive at z0)", f_canopy, len(canopy), meta["n_surviving_z0"])

    # ---- small summary --------------------------------------------------
    status = [s.status.name for s in tree.subhalos]
    meta["status_counts"] = {k: status.count(k) for k in sorted(set(status))}
    meta["evolve_counts"] = {str(k): v for k, v in (getattr(tree, "evolve_counts", None) or {}).items()}
    meta["peak_rss_GB"] = peak_rss_gb()
    json.dump(meta, open(f_meta, "w"), indent=2)

    # ---- optional movies (after everything else is safely on disk) ------
    if args.movies:
        make_movies(tree, args.outdir, tag, args.movie_start_z, log, meta)
        json.dump(meta, open(f_meta, "w"), indent=2)
    log.info("done: %s", meta["status_counts"])


if __name__ == "__main__":
    main()
