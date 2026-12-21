#!/usr/bin/env python3
"""Cell count as a screening signal -- retrospective test on runs already on disk.

Question: after only ~10-15 s of simulation (cycles 2-3), does the number of
Taylor cells during the bursts tell you which schedules will end up with the
highest conversion at 130 s? If yes, a search can discard most candidates at
about a tenth of the cost of a full run.

Data: the 42 square-wave runs of experiments/mechanism/results/main (stop-length
scans at three viscosities and the stop-level scan), no new simulation.
Compared against the naive alternative: conversion measured over the same early
window.

    python3 experiments/frontier/screening_retro.py
Outputs: results/screening_retro/{screening_retro.csv,.json,.png}
"""
import csv, glob, importlib.util, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("frontier_sweep", os.path.join(HERE, "frontier_sweep.py"))
FS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(FS)
M = FS.M
SRC = os.path.join(M.RESULTS_ROOT, "main", "runs")
OUT = os.path.join(HERE, "results", "screening_retro")


def early_x(run, cfg, case, t_end):
    """Wall-budget conversion over the last whole period ending at t_end."""
    m = M.read_mech(case)
    T = run["period"] if run["stop"] > 0 else cfg["run_s"] + 0.5
    a, b = t_end - 2 * T, t_end
    t = m["t"]
    inflow = M._integral(t, m["inAdv"] + m["inDiff"], a, b)
    wall = M._integral(t, m["wall"], a, b)
    dinv = float(np.interp(b, t, m["inv"]) - np.interp(a, t, m["inv"]))
    return (wall + dinv) / inflow


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for d in sorted(glob.glob(os.path.join(SRC, "*"))):
        rj = os.path.join(d, "run.json")
        if not os.path.isfile(rj) or not os.path.isfile(os.path.join(d, "COMPLETE")):
            continue
        run = json.load(open(rj)); cfg = run.pop("cfg")
        if run.get("kind", "wave") != "wave" or run["exp"] == "e5":
            continue
        res = M.metrics(run, cfg, d)
        nc, t_e = FS.early_cells(run, cfg, d)
        rows.append(dict(tag=run["tag"], exp=run["exp"], nu_tag=run["nu_tag"], stop=run["stop"], w_lo=run["w_lo"],
                         cells_early=nc, t_early=t_e, x_early=early_x(run, cfg, d, t_e),
                         cells_final=res["nvort_burst"], x_final=res["x_budget"]))
    with open(os.path.join(OUT, "screening_retro.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    rep = dict(n_runs=len(rows), groups=[])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    col = {"nu0p7": "#1f77b4", "nu1": "#222222", "nu2": "#c8102e"}
    print(f"{'group':8s} {'n':>3s} {'rho(cells_early)':>17s} {'rho(x_early)':>13s} {'kept':>5s} {'best kept':>9s} "
          f"{'regret':>8s} {'t_early':>8s}")
    for g in sorted({r["nu_tag"] for r in rows}):
        G = [r for r in rows if r["nu_tag"] == g and np.isfinite(r["cells_early"])]
        if len(G) < 4:
            continue
        xf = np.array([r["x_final"] for r in G]); ce = np.array([r["cells_early"] for r in G])
        xe = np.array([r["x_early"] for r in G])
        rho_c, rho_x = FS._spearman(ce, xf), FS._spearman(xe, xf)
        const = [r for r in G if r["stop"] == 0]
        c0 = const[0]["cells_early"] if const else ce.min()
        keep = ce > c0                                   # the screen: keep schedules that ADD cells early
        best_kept = bool(keep[int(np.argmax(xf))])
        regret = float(xf.max() - (xf[keep].max() if keep.any() else xf.min()))
        rep["groups"].append(dict(group=g, n=len(G), spearman_cells_early=rho_c, spearman_x_early=rho_x,
                                  cells_constant=c0, kept=int(keep.sum()), best_survives=best_kept,
                                  regret=regret, t_early_max=float(max(r["t_early"] for r in G)),
                                  mean_x_kept=float(xf[keep].mean()) if keep.any() else None,
                                  mean_x_dropped=float(xf[~keep].mean()) if (~keep).any() else None))
        print(f"{g:8s} {len(G):3d} {rho_c:17.2f} {rho_x:13.2f} {int(keep.sum()):5d} {str(best_kept):>9s} "
              f"{regret:8.4f} {max(r['t_early'] for r in G):8.1f}")
        jit = (np.random.default_rng(0).random(len(G)) - 0.5) * 0.3
        ax[0].plot(ce + jit, xf, "o", color=col.get(g, "grey"), label=M.NU_LAB.get(g, g), alpha=0.8)
        ax[1].plot(xe, xf, "o", color=col.get(g, "grey"), alpha=0.8)
        ax[2].plot([r["cells_early"] for r in G], [r["cells_final"] for r in G], "o", color=col.get(g, "grey"), alpha=0.8)
    ax[0].set_xlabel("Taylor cells during bursts, cycles 2-3 (first ~10-15 s)")
    ax[0].set_ylabel("final conversion (last 26 s of 130 s)")
    ax[0].legend(fontsize=8)
    ax[1].set_xlabel("conversion over the same early window")
    ax[1].set_ylabel("final conversion")
    ax[2].set_xlabel("early cell count"); ax[2].set_ylabel("final cell count")
    for a_ in ax:
        a_.grid(True, alpha=0.3)
    fig.suptitle("Does an early cell count predict final conversion? (42 existing mechanism runs)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "screening_retro.png"), dpi=160)
    json.dump(rep, open(os.path.join(OUT, "screening_retro.json"), "w"), indent=2)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
