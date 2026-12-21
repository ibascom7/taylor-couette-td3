#!/usr/bin/env python3
"""CAMPAIGN 3 -- does the pulsing gain survive a finite-rate wall reaction?

Every other run in the project uses a perfect sink at the catalytic wall
(c = 0: the reaction is infinitely fast, so conversion is limited only by
transport). A real catalyst has a finite surface rate constant k [m/s]:

        D dc/dn = -k c        at the outer wall  (first-order surface reaction)

When k is large against the mass-transfer coefficient the wall behaves like the
perfect sink; when k is small the reaction, not the flow, limits conversion and
stirring harder (or smarter) cannot help. This campaign measures where the
pulsing gain disappears, so the paper can state the range of validity of every
recommendation as a number.

HOW THE BOUNDARY CONDITION IS SET (no coded BC needed). OpenFOAM's `mixed`
condition with refValue = 0, refGradient = 0 gives c_wall = (1 - f) c_cell. The
flux balance D (c_cell - c_wall) / delta = k c_wall is satisfied exactly by

        f = k / (k + D / delta),      delta = wall-face to cell-centre distance.

The wall cells all have the same thickness, so f is one number per k.

RUNS (16): same protocol as Campaign 1 (short reactor, warmed at constant
300 rpm WITH the same wall kinetics, 130 s, score the last 26 s, maxCo 0.9)
    k = 1e-5, 1e-4, 1e-3 m/s and the perfect sink
    x  constant 300 rpm, pulsed mean 300 with 0.25 / 0.5 / 1.0 s stops
Gap Damkohler number Da = k d / D = 6.35, 63.5, 635 (d = gap, D = diffusivity).

OUTPUTS (results/finite_rate/)
  finite_rate_table.csv, finite_rate_report.json, finite_rate.png

USAGE (from taylorCouetteGym/, OpenFOAM on PATH)
    python3 experiments/frontier/finite_rate.py --list
    python3 experiments/frontier/finite_rate.py --smoke
    python3 experiments/frontier/finite_rate.py --resume [--workers N]
    python3 experiments/frontier/finite_rate.py --analyze-only
Carya: sbatch experiments/frontier/run_carya_finite_rate.slurm
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("frontier_sweep", os.path.join(HERE, "frontier_sweep.py"))
FS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FS)
M, F = FS.M, FS.M.F

RESULTS_ROOT = os.path.join(HERE, "results")
K_LEVELS = {"k1e-5": 1e-5, "k1e-4": 1e-4, "k1e-3": 1e-3, "sink": math.inf}
STOPS = [0.0, 0.25, 0.5, 1.0]
MEAN = 300
SMOKE_K = ["k1e-4", "sink"]
SMOKE_STOPS = [0.0, 0.4]

# radial mesh of side_outlet_case_sc1075_graded: 37 cells, last/first = 0.0459982
N_R, GRADING = 37, 0.0459982


def wall_delta():
    """Distance from the outer-wall face to the adjacent cell centre [m]."""
    ratio = GRADING ** (1.0 / (N_R - 1))
    first = M.GAP * (1 - ratio) / (1 - ratio ** N_R)
    return 0.5 * first * GRADING


def value_fraction(k):
    return 1.0 if math.isinf(k) else k / (k + M.D_MOL / wall_delta())


def damkohler(k):
    return math.inf if math.isinf(k) else k * M.GAP / M.D_MOL


def all_runs(smoke=False):
    cfg = M.SMOKE if smoke else M.FULL
    runs = []
    for ktag in (SMOKE_K if smoke else K_LEVELS):
        for stop in (SMOKE_STOPS if smoke else STOPS):
            r = FS.make_run(MEAN, stop, cfg)
            r.update(nu_tag=ktag, ktag=ktag, k=K_LEVELS[ktag], tag=f"{ktag}_{r['tag']}")
            runs.append(r)
    return runs


def kinetics_template(base, tpl_root, ktag, cfg):
    """Copy the compiled base, switch the wall to finite-rate kinetics, warm it."""
    k = K_LEVELS[ktag]
    kbase = os.path.join(tpl_root, f"base_{ktag}")
    if not os.path.isfile(os.path.join(kbase, "COMPILED_OK")):
        if os.path.isdir(kbase):
            shutil.rmtree(kbase)
        shutil.copytree(base, kbase)
        if not math.isinf(k):
            f = value_fraction(k)
            F.foam_set(kbase, "boundaryField.outer_wall",
                       "{ type mixed; refValue uniform 0; refGradient uniform 0; "
                       f"valueFraction uniform {f:.10e}; value uniform 0; }}", "0/c")
    M.NU[ktag] = 1.0                      # nominal viscosity; the key only names the template
    return M.warm_template(kbase, tpl_root, ktag, cfg)


# --------------------------------------------------------------------------- #
def analyze(results_dir, smoke=False):
    cfg = M.SMOKE if smoke else M.FULL
    rows = []
    for run in all_runs(smoke):
        final = os.path.join(results_dir, "runs", run["tag"])
        if os.path.isdir(final):
            res = M.metrics(run, cfg, final)
            if res["complete"]:
                rows.append(res)
    if not rows:
        print("no completed runs yet")
        return
    cols = ["tag", "ktag", "k", "da", "stop", "w_hi", "p_motor", "x_out", "x_budget", "drift", "closure",
            "nvort_burst", "wall_mean", "ok"]
    for r in rows:
        r["da"] = damkohler(r["k"])
    with open(os.path.join(results_dir, "finite_rate_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    sigma = M.SIGMA_DEFAULT
    rep = dict(metric="x_budget", sigma=sigma, wall_delta_m=wall_delta(), levels=[])
    print(f"\n{'wall kinetics':>14s} {'Da':>8s} {'f':>8s} {'X const':>8s} {'X best pulsed':>14s} "
          f"{'stop':>5s} {'gain':>7s} {'gain/X':>7s}  cells c/p")
    for ktag, k in K_LEVELS.items():
        grp = {r["stop"]: r for r in rows if r["ktag"] == ktag}
        if 0.0 not in grp or len(grp) < 2:
            continue
        c = grp[0.0]
        best = max((r for s, r in grp.items() if s > 0), key=lambda r: r["x_budget"])
        gain = best["x_budget"] - c["x_budget"]
        lev = dict(ktag=ktag, k=None if math.isinf(k) else k, da=None if math.isinf(k) else damkohler(k),
                   value_fraction=value_fraction(k), x_const=c["x_budget"], x_best=best["x_budget"],
                   best_stop=best["stop"], gain=gain, rel_gain=gain / c["x_budget"],
                   significant=bool(abs(gain) > 3 * math.sqrt(2) * sigma),
                   cells_const=c["nvort_burst"], cells_pulsed=best["nvort_burst"],
                   by_stop={f"{s:g}": r["x_budget"] for s, r in sorted(grp.items())})
        rep["levels"].append(lev)
        da = "inf" if math.isinf(k) else f"{damkohler(k):.3g}"
        print(f"{ktag:>14s} {da:>8s} {value_fraction(k):8.4f} {c['x_budget']:8.4f} {best['x_budget']:14.4f} "
              f"{best['stop']:5.2f} {gain:+7.4f} {gain / c['x_budget']:+7.1%}  "
              f"{c['nvort_burst']:.0f}/{best['nvort_burst']:.0f}")
    json.dump(rep, open(os.path.join(results_dir, "finite_rate_report.json"), "w"), indent=2)

    L = rep["levels"]
    if not L:
        return
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    finite = [l for l in L if l["da"] is not None]
    sink = [l for l in L if l["da"] is None]
    x_inf = 10 * max([l["da"] for l in finite], default=100.0)
    xs = [l["da"] for l in finite] + [x_inf] * len(sink)
    LL = finite + sink
    ax[0].plot(xs, [l["x_const"] for l in LL], "-o", color="#222222", label="constant 300 rpm")
    ax[0].plot(xs, [l["x_best"] for l in LL], "-s", color="#c8102e", label="pulsed, best stop")
    ax[0].set_ylabel("conversion (wall budget)")
    ax[0].legend(fontsize=8)
    ax[1].plot(xs, [100 * l["rel_gain"] for l in LL], "-s", color="#c8102e")
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set_ylabel("pulsing gain [% of constant]")
    for a_ in ax[:2]:
        a_.set_xscale("log")
        a_.set_xlabel("Damkohler number  k d / D   (rightmost point = perfect sink)")
        a_.grid(True, alpha=0.3)
    for l in L:
        ss = sorted(float(s) for s in l["by_stop"])
        ax[2].plot(ss, [l["by_stop"][f"{s:g}"] - l["x_const"] for s in ss], "-o", label=l["ktag"])
    ax[2].axhline(0, color="grey", lw=0.8)
    ax[2].set_xlabel("stop length [s]")
    ax[2].set_ylabel("conversion - constant")
    ax[2].legend(fontsize=8, title="wall kinetics")
    ax[2].grid(True, alpha=0.3)
    fig.suptitle("Finite-rate wall reaction: where the pulsing gain disappears (short reactor, mean 300 rpm)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "finite_rate.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fast", action="store_true", help="one pressure-velocity pass per step (about 2x faster)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of run tags")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--results_dir", default=None)
    ap.add_argument("--work_root", default=None)
    args = ap.parse_args()

    FS.FAST = args.fast
    FS.use_reactor("short")
    cfg = dict(M.SMOKE if args.smoke else M.FULL)
    results_dir = args.results_dir or os.path.join(RESULTS_ROOT, "smoke_finite_rate" if args.smoke else "finite_rate")
    runs = all_runs(args.smoke)
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        runs = [r for r in runs if r["tag"] in keep]
    if args.list:
        print(f"wall-cell centre distance delta = {wall_delta() * 1e6:.2f} um")
        for r in runs:
            da = damkohler(r["k"])
            print(f"{r['tag']:26s} k {r['k']:8.1e} m/s  Da {da:8.3g}  f {value_fraction(r['k']):.5f}  "
                  f"stop {r['stop']:.2f} s  peak {r['w_hi']:6.1f} rpm")
        print(f"{len(runs)} runs")
        return
    os.makedirs(results_dir, exist_ok=True)
    if args.analyze_only:
        analyze(results_dir, args.smoke)
        return
    for app in ("pimpleFoam", "foamDictionary"):
        if shutil.which(app) is None:
            sys.exit(f"ERROR: {app} not on PATH (source the OpenFOAM bashrc).")

    work_root = args.work_root or results_dir
    tpl_root = os.path.join(work_root, "_templates")
    os.makedirs(tpl_root, exist_ok=True)
    t0 = time.time()
    base = FS.prepare_base(tpl_root)
    print(f"finite-rate wall -> {results_dir}\n  {len(runs)} runs, base compiled ({time.time() - t0:.0f} s)", flush=True)
    ktags = sorted({r["ktag"] for r in runs})
    workers = args.workers or len(runs)
    with ThreadPoolExecutor(max_workers=min(workers, len(ktags))) as ex:      # warm-ups in parallel
        tpls = dict(zip(ktags, ex.map(lambda kt: kinetics_template(base, tpl_root, kt, cfg), ktags)))
    print(f"  templates ready ({(time.time() - t0) / 60:.1f} min)\n", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(M.run_episode, r, cfg, tpls, results_dir, work_root, args.resume) for r in runs]
        for fut in as_completed(futs):
            fut.result()
    print(f"\nall runs done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    analyze(results_dir, args.smoke)


if __name__ == "__main__":
    main()
