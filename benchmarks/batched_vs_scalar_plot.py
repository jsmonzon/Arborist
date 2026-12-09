"""Plot the batched-vs-scalar comparison written by batched_vs_scalar_run.py."""
import pickle, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
style = os.path.expanduser("~/mnt/SatGen/notebooks/paper1/paper.mplstyle")
if os.path.exists(style): plt.style.use(style)
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
L = lambda lab, r: pickle.load(open(f"local_data/benchmarks/res_8e+11_1_{lab}_{r}.pkl", "rb"))
R = {(l, r): L(l, r) for l in ("old", "scalar", "numpy", "numba") for r in (0, 1) if os.path.exists(f"local_data/benchmarks/res_8e+11_1_{l}_{r}.pkl")}

def diffs(a, b):
    dm, dx, same, rows = [], [], 0, 0
    for i in a["snap"]:
        A, B = a["snap"][i], b["snap"][i]
        same += A["status"] == B["status"]
        n = min(len(A["m"]), len(B["m"])); rows += len(A["m"]) == len(B["m"])
        dm.append(np.max(np.abs(np.log10(A["m"][:n]) - np.log10(B["m"][:n]))))
        r = np.linalg.norm(B["x"][:n], axis=1)
        dx.append(np.median(np.linalg.norm(A["x"][:n] - B["x"][:n], axis=1) / np.maximum(r, 1e-3)))
    return np.array(dm), np.array(dx), same, rows, len(a["snap"])

summary = {}
pairs = [("old", "scalar", 0, "new scalar vs old loop (all exactly 0, drawn at 1e-17)"), ("numpy", "scalar", 0, "batched numpy vs scalar"),
         ("numba", "scalar", 0, "batched numba vs scalar"), ("numba", "scalar", 1, "batched numba vs scalar (releases on)"),
         ("numpy", "scalar", 1, "batched numpy vs scalar (releases on)")]
for a, b, r, lab in pairs:
    if (a, r) not in R or (b, r) not in R: continue
    dm, dx, same, rows, n = diffs(R[(a, r)], R[(b, r)])
    summary[lab.split(" (all")[0]] = dict(n_subhalos=n, same_fate=int(same), same_history_length=int(rows),
                        max_dlogm_median=float(np.median(dm)), max_dlogm_p99=float(np.percentile(dm, 99)),
                        max_dlogm_max=float(dm.max()), dx_over_r_median=float(np.median(dx)),
                        dx_over_r_max=float(dx.max()), counts_equal=R[(a, r)]["counts"] == R[(b, r)]["counts"])
summary["wall_time_s"] = {f"{l} release={r}": round(R[(l, r)]["wall"], 2) for (l, r) in R}
json.dump(summary, open(os.path.expanduser("~/mnt/Arborist/docs/_static/validation/batched_vs_scalar.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
bins = np.logspace(-17, -3, 50)
for (a, b, r, lab), c in zip(pairs[:3], ["0.5", "C0", "C3"]):
    if (a, r) not in R or (b, r) not in R:
        continue  # e.g. the "old" loop, which needs the pre-0.2 evolve.py
    dm, dx, *_ = diffs(R[(a, r)], R[(b, r)])
    ax[0].hist(np.clip(dm, 1e-17, None), bins=bins, histtype="step", lw=2, color=c, label=lab)
    ax[1].hist(np.clip(dx, 1e-17, None), bins=bins, histtype="step", lw=2, color=c, label=lab)
for a in ax[:2]: a.set_xscale("log"); a.set_ylabel("subhalos")
ax[0].set_xlabel(r"max over life $|\Delta \log_{10} m|$")
ax[1].set_xlabel(r"median over life $|\Delta \vec x|/r$")
ax[0].legend(fontsize=8, loc="upper left")
ax[0].axvline(np.log10(1+1e-5), ls=":", c="k"); ax[1].axvline(1e-5, ls=":", c="k")
ax[0].text(np.log10(1+1e-5)*1.3, ax[0].get_ylim()[1]*0.5, "integrator\ntolerance", fontsize=8)
# SHMF at z=0, releases on
for lab, c, ls in [("scalar", "k", "-"), ("numpy", "C0", "--"), ("numba", "C3", ":")]:
    snap = R[(lab, 1)]["snap"]
    m = np.sort([s["m"][-1] for s in snap.values() if s["status"] == "SURVIVING"])[::-1]
    ax[2].step(m, np.arange(1, len(m) + 1), color=c, ls=ls, lw=2, where="post",
               label=f"{lab} ({R[(lab,1)]['wall']:.0f} s)")
ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel(r"$m_{z=0}$ [$M_\odot/h$]"); ax[2].set_ylabel(r"$N(>m)$")
ax[2].legend(fontsize=8, title="integrator (wall time)", title_fontsize=8)
fig.suptitle(r"Batched vs scalar orbit evolution, one $8\times10^{11}\,M_\odot/h$ tree (1545 subhalos)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.expanduser("~/mnt/Arborist/docs/_static/validation/batched_vs_scalar.png"), dpi=150)
