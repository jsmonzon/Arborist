#!/usr/bin/env python3
"""
Download the 45 Symphony Milky Way hosts and their EDEN (embedded-disc) reruns.

Files are unpacked into the layout symlib expects:

    <out>/SymphonyMilkyWay/Halo023/...
    <out>/EDEN_MilkyWay_8K/Halo023/...

so afterwards  symlib.get_host_directory(<out>, "SymphonyMilkyWay", "Halo023")
just works. Only the Python standard library is needed (3.8+); symlib is used by
--check if it is installed.

Setup (once). Put your Symphony login in ~/.netrc on the cluster, one line:

    machine s3df.slac.stanford.edu login YOUR_USER password YOUR_PASSWORD

then  chmod 600 ~/.netrc

Usage
-----
    python download_symphony_mw.py --dry-run             # list files + space, fetch nothing
    python download_symphony_mw.py                       # halo catalogues
    python download_symphony_mw.py --check               # is everything there and readable?
    python download_symphony_mw.py --data halos trees    # add the merger trees

Rerunning is safe: finished files are skipped and partial ones resume.
"""
import argparse
import base64
import json
import netrc
import os
import shutil
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://s3df.slac.stanford.edu/data/kipac/symphony/"
OUT = "/netb/vdbosch/jsm99/data/symphony"

SYMPHONY = "SymphonyMilkyWay"
EDEN = "EDEN_MilkyWay_8K"
DATASETS = ["halos", "trees", "particles", "full_snapshots"]

# The server has no EDEN trees or snapshots (one empty trees tar aside).
AVAILABLE = {SYMPHONY: DATASETS, EDEN: ["halos", "particles"]}

HOSTS = """023 088 119 188 247 268 270 288 327 349 364 374 414 415 416
           440 460 469 490 530 558 567 570 606 628 641 675 718 738 749
           797 800 825 829 852 878 881 925 926 937 939 967 9749 9829 990""".split()

# EDEN reruns with a 2.5x heavier disc (nine hosts), only fetched with --eden-m.
EDEN_M = "119 364 416 460 530 675 800 829 852".split()

CHUNK = 4 * 1024 * 1024
MARGIN = 1.05          # require 5% more free space than strictly needed
_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


def gb(n):
    return f"{n / 1e9:.2f} GB"


# ---------------------------------------------------------------- server access

class Server:
    def __init__(self, url):
        self.url = url.rstrip("/") + "/"
        host = urllib.parse.urlparse(url).hostname
        try:
            login = netrc.netrc().authenticators(host)
        except FileNotFoundError:
            login = None
        except netrc.NetrcParseError as err:
            sys.exit(f"Could not read ~/.netrc: {err}")
        if login is None:
            sys.exit(f"No login for {host} in ~/.netrc. See the top of this script.")
        token = f"{login[0]}:{login[2]}".encode()
        self._auth = "Basic " + base64.b64encode(token).decode()

    def open(self, name, method="GET", start=0):
        req = urllib.request.Request(self.url + name, method=method)
        # "unredirected": the login is never forwarded to another host
        req.add_unredirected_header("Authorization", self._auth)
        if start:
            req.add_header("Range", f"bytes={start}-")
        return urllib.request.urlopen(req, timeout=120)

    def size(self, name, retries=5):
        """Size in bytes, or None if the file is not on the server."""
        for attempt in range(retries + 1):
            try:
                with self.open(name, method="HEAD") as r:
                    return int(r.headers["Content-Length"])
            except urllib.error.HTTPError as err:
                if err.code == 401:
                    sys.exit("The server rejected your login (401). Check ~/.netrc.")
                if err.code == 404:
                    return None
                problem = err
            except OSError as err:
                problem = err
            if attempt < retries:
                time.sleep(min(60, 5 * 2 ** attempt))
        sys.exit(f"Cannot reach the server ({problem}).\n"
                 "If this is a compute node, it may have no outbound internet; "
                 "try a login node.")


# ------------------------------------------------------------ one file at a time

class Job:
    def __init__(self, out, suite, halo, dataset):
        self.suite, self.halo, self.dataset = suite, halo, dataset
        self.name = f"{suite}_{halo}_{dataset}.tar"
        self.out = out
        self.tar = out / "_tars" / self.name
        self.part = out / "_tars" / (self.name + ".part")
        self.marker = out / "_done" / (self.name + ".json")
        self.size = None

    def done(self):
        """Unpacked earlier, from a file of the size the server has now."""
        try:
            return json.loads(self.marker.read_text())["size"] == self.size
        except (OSError, ValueError, KeyError):
            return False

    def on_disk(self):
        for f in (self.tar, self.part):
            if f.exists():
                return min(f.stat().st_size, self.size)
        return 0


def download(server, job, retries):
    if job.tar.exists() and job.tar.stat().st_size == job.size:
        return
    failures = 0
    while True:
        have = job.part.stat().st_size if job.part.exists() else 0
        if have > job.size:            # stale partial from an older version
            job.part.unlink()
            have = 0
        if have == job.size:
            break
        problem = "connection closed early"
        try:
            with server.open(job.name, start=have) as r:
                # 206 = resuming; 200 = server sent the whole file, so start over
                mode = "ab" if (have and r.status == 206) else "wb"
                with open(job.part, mode) as f:
                    shutil.copyfileobj(r, f, CHUNK)
        except OSError as err:         # includes HTTPError, URLError, timeouts
            problem = err
        except Exception as err:       # e.g. http.client.IncompleteRead
            problem = repr(err)
        now = job.part.stat().st_size if job.part.exists() else 0
        if now == job.size:
            break
        failures = 1 if now > have else failures + 1   # progress resets the count
        if failures > retries:
            raise RuntimeError(f"gave up at {gb(now)} of {gb(job.size)}: {problem}")
        wait = min(300, 5 * 2 ** failures)
        log(f"  {job.name}: {problem}; retrying in {wait} s from {gb(now)}")
        time.sleep(wait)
    job.part.replace(job.tar)


def unpack(job, keep_tar):
    root = f"{job.suite}/{job.halo}"
    parents = {job.suite, root}
    with tarfile.open(job.tar) as tar:
        members = tar.getmembers()     # reads every header, so a bad tar fails here
        for m in members:
            path = os.path.normpath(m.name)
            inside = path in parents or path.startswith(root + "/")
            if not inside or not (m.isfile() or m.isdir()):
                raise RuntimeError(f"unexpected entry '{m.name}' in the tar; "
                                   f"nothing unpacked, tar kept at {job.tar}")
        if not any(m.isfile() for m in members):
            raise RuntimeError(f"tar has no files in it, kept at {job.tar}")
        if hasattr(tarfile, "data_filter"):
            tar.extractall(job.out, members=members, filter="data")
        else:
            tar.extractall(job.out, members=members)
    job.marker.write_text(json.dumps({"size": job.size, "n_files": len(members)}))
    if not keep_tar:
        job.tar.unlink()


# ------------------------------------------------------------------- top level

def build_jobs(args, out):
    hosts = args.hosts or HOSTS
    unknown = sorted(set(hosts) - set(HOSTS))
    if unknown:
        sys.exit(f"Not Symphony MW hosts: {' '.join(unknown)}")
    jobs = []
    for dataset in args.data:
        for suite in args.suites:
            if dataset not in AVAILABLE[suite]:
                log(f"note: {suite} has no '{dataset}' on the server, skipping")
                continue
            names = [f"Halo{h}" for h in hosts]
            if suite == EDEN and args.eden_m:
                names += [f"Halo{h}_m" for h in EDEN_M if h in hosts]
            jobs += [Job(out, suite, n, dataset) for n in names]
    return jobs


def run_download(args, out):
    server = Server(args.url)
    jobs = build_jobs(args, out)
    log(f"asking the server for the sizes of {len(jobs)} files")
    with ThreadPoolExecutor(4) as pool:
        for job, size in zip(jobs, pool.map(lambda j: server.size(j.name), jobs)):
            job.size = size

    bad = [j for j in jobs if not j.size]
    good = [j for j in jobs if j.size]
    todo = [j for j in good if not j.done()]

    print()
    for suite in args.suites:
        for dataset in args.data:
            sel = [j for j in good if (j.suite, j.dataset) == (suite, dataset)]
            if sel:
                print(f"  {suite:18s} {dataset:15s} {len(sel):3d} files  "
                      f"{gb(sum(j.size for j in sel)):>10s}")
    print(f"  total {gb(sum(j.size for j in good))}, "
          f"{len(good) - len(todo)} of {len(good)} files already done")
    for j in bad:
        why = "missing from the server" if j.size is None else "EMPTY on the server (0 bytes)"
        print(f"  WARNING {j.name}: {why}, cannot be downloaded")

    # Peak use: every unpacked file, plus the tars that exist at the same time.
    sizes = sorted((j.size for j in todo), reverse=True)
    tars = sum(sizes) if args.keep_tars else sum(sizes[:args.workers])
    need = MARGIN * (sum(sizes) + tars) - sum(j.on_disk() for j in todo)
    probe = out
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    print(f"  peak space still needed {gb(max(need, 0))}, free at {probe}: {gb(free)}\n")

    if args.dry_run:
        return 0
    if need > free:
        sys.exit("Not enough free space. Nothing downloaded.")

    (out / "_tars").mkdir(parents=True, exist_ok=True)
    (out / "_done").mkdir(exist_ok=True)
    count = [0]

    def work(job):
        try:
            t0 = time.time()
            download(server, job, args.retries)
            unpack(job, args.keep_tars)
        except Exception as err:
            log(f"FAILED {job.name}: {err}")
            return job
        with _print_lock:
            count[0] += 1
            n = count[0]
        log(f"[{n}/{len(todo)}] {job.name}  {gb(job.size)} in {time.time() - t0:.0f} s")
        return None

    with ThreadPoolExecutor(args.workers) as pool:
        failed = [j for j in pool.map(work, todo) if j]

    if failed:
        print(f"\n{len(failed)} failed; run the same command again to resume:")
        for j in failed:
            print(f"  {j.name}")
        return 1
    log("all available files are downloaded and unpacked" if not bad else
        f"done, except {len(bad)} file(s) the server does not have (listed above)")
    return 0


def run_check(args, out):
    """Look at each host's catalogue; with symlib, also read it at z = 0."""
    try:
        import numpy as np
        import symlib
    except ImportError:
        symlib = None
        print("symlib not installed here, so only checking that the files exist "
              "(pip install symlib)\n")
    n_bad = 0
    print(f"{'suite':18s} {'host':10s} {'Mvir [Msun]':>12s} {'Rvir [kpc]':>10s} "
          f"{'N_sub(z=0)':>10s}  status")
    for job in build_jobs(argparse.Namespace(**{**vars(args), "data": ["halos"]}), out):
        d = out / job.suite / job.halo
        problems, m, rv, n = [], "", "", ""
        for f in ("subhalos.dat", "tree_header.dat"):
            p = d / "halos" / f
            if not p.exists() or p.stat().st_size == 0:
                problems.append(f"no halos/{f}")
        if not any(p.stat().st_size for p in (d / "halos").glob("cores*.dat")):
            problems.append("no Symfind catalogue (halos/cores*.dat)")
        if symlib and not any(p.startswith("no halos/") for p in problems):
            try:
                r, _ = symlib.read_rockstar(str(d))
                host, subs = r[0, -1], r[1:, -1]
                dist = np.sqrt(np.sum(subs["x"] ** 2, axis=1))
                m, rv = f"{host['m']:.3e}", f"{host['rvir']:.1f}"
                n = str(int(np.sum(subs["ok"] & (dist < host["rvir"]))))
                a = symlib.scale_factors(str(d))[-1]
                if abs(a - 1) > 0.01:
                    problems.append(f"last snapshot is a = {a:.3f}, not 1")
            except Exception as err:
                problems.append(f"symlib could not read it: {err!r}")
        n_bad += bool(problems)
        print(f"{job.suite:18s} {job.halo:10s} {m:>12s} {rv:>10s} {n:>10s}  "
              f"{'; '.join(problems) or 'ok'}")
    print(f"\n{n_bad} host(s) with problems")
    return 1 if n_bad else 0


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=OUT, help=f"base directory (default {OUT})")
    p.add_argument("--data", nargs="+", choices=DATASETS, default=["halos"],
                   help="datasets to fetch (default: halos)")
    p.add_argument("--suites", nargs="+", choices=[SYMPHONY, EDEN],
                   default=[SYMPHONY, EDEN])
    p.add_argument("--hosts", nargs="+", metavar="ID", help="subset, e.g. 023 9749")
    p.add_argument("--eden-m", action="store_true",
                   help="also fetch the nine EDEN HaloXXX_m reruns (2.5x heavier disc)")
    p.add_argument("--workers", type=int, default=2, help="parallel downloads (default 2)")
    p.add_argument("--retries", type=int, default=8,
                   help="consecutive failures without progress before giving up on a file")
    p.add_argument("--keep-tars", action="store_true", help="keep tars (doubles the space)")
    p.add_argument("--dry-run", action="store_true", help="show files and space, then stop")
    p.add_argument("--check", action="store_true", help="check what is on disk, no download")
    p.add_argument("--url", default=URL, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.workers = max(1, args.workers)
    out = Path(args.out).expanduser().resolve()
    return run_check(args, out) if args.check else run_download(args, out)


if __name__ == "__main__":
    sys.exit(main())
