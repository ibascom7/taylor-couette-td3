#!/usr/bin/env python3
"""CAMPAIGNS 1 + 2 -- conversion frontier on the SHORT and TALL reactors
(paper draft, Dec 2026). `--reactor short` (default) is Campaign 1, described
below; `--reactor tall` is Campaign 2, described at the end of this docstring.

Question (operator-first): under a power budget or a peak-speed budget, how much
conversion does constant rotation give, how much does brief-stop pulsing give,
and where does pulsing stop helping?

ONE protocol for every number (reuses the mechanism engine as a library, so the
numerics are the clean ones: maxCo 0.9, wall-budget conversion, cell counts):
  * case   side_outlet_case_sc1075_graded (short reactor, Gamma = 6, Sc = 1075)
  * start  warmed: steady state under constant 300 rpm (60 s spin-up, once)
  * run    130 s (5 residence times), one continuous waveform, 0.05 s ramps
  * score  last residence time (26 s; whole periods for pulsed runs)
  * report X_out (outlet), X_budget (wall budget, immune to the outlet-cell jet),
           motor power P, peak speed, Taylor-cell count during bursts

RUNS (47)
  constant   100 150 200 250 300 333 400 500 700 1000 rpm                (10)
  pulsed     4.5 s bursts, full stops of 0.25 / 0.5 / 0.75 / 1.0 s at mean
             100 150 200 300 400 500 700 rpm (burst speed solved for mean) (28)
  replicates constant 300 and pulsed 300 / 0.5 s, mean jittered
             +0.5, -0.5, +1.0 rpm                                          (6)
  from rest  constant 300, 500, 1000 started from rest instead of the
             warmed state: is the constant baseline path-dependent?        (3)

OUTPUTS (results/short/)
  frontier_table.csv     one row per run
  frontier_report.json   per-mean best stop, gain, crossover, noise floor,
                         power saved at matched conversion, screening stats
  frontier.png           conversion vs power and vs peak speed (the paper figure)
  stop_scan.png          conversion vs stop length at each mean speed
  cells.png              Taylor-cell count vs speed; gain vs cells added
  screening.png          EARLY cell count (cycles 2-3) vs final gain: can the
                         cell count screen candidates before conversion settles?

USAGE (from taylorCouetteGym/, OpenFOAM on PATH)
    python3 experiments/frontier/frontier_sweep.py --list
    python3 experiments/frontier/frontier_sweep.py --smoke           # ~15 min pipeline test
    python3 experiments/frontier/frontier_sweep.py --resume          # the real thing
    python3 experiments/frontier/frontier_sweep.py --analyze-only    # any time, partial OK
Options: --only TAG,TAG  --workers N  --work_root DIR  --results_dir DIR
Carya: sbatch experiments/frontier/run_carya_frontier_short.slurm

CAMPAIGN 2 (--reactor tall): the same protocol on the production-height reactor
  * case   the short case with full_tc_grad_case's mesh (Gamma = 30, 16,650
           cells, residence time 130 s): identical numerics, BCs and logging
  * start  warmed: 130 s at constant 300 rpm (once)
  * run    390 s (3 residence times); score the last residence time (130 s)
  * runs   constant 200 300 333 500 700; pulsed 0.5 s stops at mean 200 300 500;
           stops 0.25 and 1.0 s at mean 300 (does the best stop length carry
           over from the short reactor?); one replicate each of constant 300
           and pulsed 300 / 0.5 s                                          (12)
  * cost   days per run, so the work dir must be on persistent disk and the job
           resubmitted with --resume until every run is COMPLETE
Carya: sbatch experiments/frontier/run_carya_frontier_tall.slurm
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
GYM_ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

_M_PATH = os.path.join(GYM_ROOT, "experiments", "mechanism", "mechanism_sweep.py")
_spec = importlib.util.spec_from_file_location("mechanism_sweep", _M_PATH)
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
F = M.F
RPM = M.RPM

RESULTS_ROOT = os.path.join(HERE, "results")
ONSET_RPM = 61.12                       # Taylor-vortex onset (Re_c), Lopez-Guajardo scaling

REP_JITTER = [0.5, -0.5, 1.0]           # rpm, replicate k uses REP_JITTER[k-1]

# One entry per reactor. `cfg` overrides the mechanism engine's protocol dict.
REACTORS = {
    "short": dict(
        label="Short reactor", case="side_outlet_case_sc1075_graded", cfg={},
        const=[100, 150, 200, 250, 300, 333, 400, 500, 700, 1000],
        pulsed=[(m, s) for m in [100, 150, 200, 300, 400, 500, 700] for s in [0.25, 0.5, 0.75, 1.0]],
        rep_points=[(300, 0.0), (300, 0.5)], n_rep=3,
        # every constant speed is also started from rest: above ~400 rpm the warmed (300 rpm)
        # start keeps 4 Taylor cells while a start from rest gives 6 and a higher conversion
        rest=[100, 150, 200, 250, 300, 333, 400, 500, 700, 1000]),
    "tall": dict(
        label="Tall reactor", case="side_outlet_case_sc1075_graded", mesh_from="full_tc_grad_case",
        cfg=dict(episode=390.0, warm=130.0, window=130.0, write=10.0),
        const=[200, 300, 333, 500, 700],
        pulsed=[(200, 0.5), (300, 0.25), (300, 0.5), (300, 1.0), (500, 0.5)],
        rep_points=[(300, 0.0), (300, 0.5)], n_rep=1,
        # constant from rest wherever there is a pulsed comparison (the short reactor showed
        # the warmed start can leave constant rotation with fewer cells above ~400 rpm)
        rest=[200, 300, 500]),
}
REACTOR = "short"                       # set by main() / use_reactor()


CASES = os.path.join(GYM_ROOT, "taylor_couette_mixing", "cases")


def use_reactor(name):
    """Select the reactor (run lists, protocol)."""
    global REACTOR
    REACTOR = name
    M.BASE_CASE = os.path.join(CASES, REACTORS[name]["case"])


def source_case(tpl_root):
    """The case the engine copies. For a reactor with `mesh_from`, this is the
    short case (same numerics, boundary conditions and logging) with the other
    case's blockMeshDict meshed into it, so the two reactors differ ONLY in mesh."""
    R = REACTORS[REACTOR]
    if "mesh_from" not in R:
        return M.BASE_CASE
    src = os.path.join(tpl_root, f"source_{REACTOR}")
    okf = os.path.join(src, "MESH_OK")
    if not os.path.isfile(okf):
        if os.path.isdir(src):
            shutil.rmtree(src)
        shutil.copytree(os.path.join(CASES, R["case"]), src)
        F.clean_run_artifacts(src)
        shutil.copy2(os.path.join(CASES, R["mesh_from"], "system", "blockMeshDict"),
                     os.path.join(src, "system", "blockMeshDict"))
        shutil.rmtree(os.path.join(src, "constant", "polyMesh"), ignore_errors=True)
        with open(os.path.join(src, "log.blockMesh"), "w") as lf:
            rc = subprocess.run(["blockMesh"], cwd=src, stdout=lf, stderr=subprocess.STDOUT).returncode
        if rc != 0 or not os.path.isfile(os.path.join(src, "constant", "polyMesh", "owner")):
            raise RuntimeError(f"blockMesh failed for {REACTOR}; see {src}/log.blockMesh")
        open(okf, "w").write("ok\n")
    M.BASE_CASE = src
    return src


FAST = False                            # set by --fast


def prepare_base(tpl_root):
    """The engine's compiled base, with the optional fast time integration:
    one pressure-velocity pass per step (PISO) instead of two. At maxCo 0.9 this
    is the standard setting and about twice as fast; see README (validation)."""
    base = M.prepare_base(tpl_root)
    F.foam_set(base, "PIMPLE.nOuterCorrectors", "1" if FAST else "2", "system/fvSolution")
    return base


def protocol(smoke=False):
    cfg = dict(M.SMOKE if smoke else M.FULL)
    if not smoke:
        cfg.update(REACTORS[REACTOR]["cfg"])
    return cfg


SMOKE_CONST = [300, 1000]
SMOKE_PULSE = [(300, 0.4), (700, 0.4)]
SMOKE_REST = [300]


# --------------------------------------------------------------------------- #
# Run list
# --------------------------------------------------------------------------- #
def make_run(mean, stop, cfg, rep=0, start="warm"):
    mean_j = float(mean) + (REP_JITTER[rep - 1] if rep else 0.0)
    T = cfg["run_s"] + stop
    w_hi = mean_j if stop == 0 else mean_j * T / cfg["run_s"]
    tag = f"c{int(mean):04d}" if stop == 0 else f"p{int(mean):04d}_s{M.stag(stop)}"
    if start == "rest":
        tag += "_rest"
    if rep:
        tag += f"_r{rep}"
    # nu_tag doubles as the template key inside the mechanism engine
    return dict(exp="f1", nu_tag="nu1" if start == "warm" else "rest", nu_f=1.0, stop=float(stop),
                w_lo=0.0, w_hi=w_hi, mean=mean_j, mean_nom=float(mean), rep=rep, run_s=cfg["run_s"],
                period=T, tag=tag, kind="wave", start=start)


def all_runs(smoke=False):
    cfg = protocol(smoke)
    R = REACTORS[REACTOR]
    if smoke:
        runs = [make_run(m, 0.0, cfg) for m in SMOKE_CONST]
        runs += [make_run(m, s, cfg) for m, s in SMOKE_PULSE]
        runs += [make_run(m, 0.0, cfg, start="rest") for m in SMOKE_REST]
        return runs
    runs = [make_run(m, 0.0, cfg) for m in R["const"]]
    runs += [make_run(m, s, cfg) for m, s in R["pulsed"]]
    runs += [make_run(m, s, cfg, rep=k) for m, s in R["rep_points"] for k in range(1, R["n_rep"] + 1)]
    runs += [make_run(m, 0.0, cfg, start="rest") for m in R["rest"]]
    return runs


def rest_template(base, tpl_root):
    """From-rest template: the compiled base case as is (U = 0, reactor pre-filled
    at the feed concentration)."""
    dst = os.path.join(tpl_root, "rest")
    okf = os.path.join(dst, "WARM_OK.json")
    if os.path.isfile(okf):
        return dst
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    shutil.copytree(base, dst)
    os.remove(os.path.join(dst, "COMPILED_OK"))
    json.dump(dict(start="rest"), open(okf, "w"))
    return dst


# --------------------------------------------------------------------------- #
# Per-run extras: early cell count (screening signal)
# --------------------------------------------------------------------------- #
def early_cells(run, cfg, case):
    """Median Taylor-cell count during the bursts of cycles 2-3 (pulsed) or over
    the same span of time (constant): what an operator could read after ~10-15 s."""
    m = M.read_mech(case)
    if m is None:
        return float("nan"), float("nan")
    t = m["t"]
    T = run["period"] if run["stop"] > 0 else cfg["run_s"] + 0.5
    pts = M.wave_points(run, cfg)
    w_cmd = np.interp(t, [p[0] for p in pts], [p[1] for p in pts])
    # the waveform is phased to END on a period boundary: find the first burst start >= 0
    ep = cfg["episode"]
    t_first = ep - math.floor(ep / T) * T if run["stop"] > 0 else 0.0
    a, b = t_first + T, t_first + 3 * T
    sel = (t >= a) & (t <= b) & (w_cmd >= 0.98 * run["w_hi"] * RPM)
    if sel.sum() < 5:
        return float("nan"), b
    return float(np.median(m["nVort"][sel])), b


def collect(runs, cfg, results_dir):
    rows = []
    for run in runs:
        final = os.path.join(results_dir, "runs", run["tag"])
        if not os.path.isdir(final):
            continue
        res = M.metrics(run, cfg, final)
        res["ncells_early"], res["t_early"] = early_cells(run, cfg, final)
        rows.append(res)
    return rows


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
TABLE_COLS = ["tag", "family", "start", "mean_nom", "mean", "rep", "stop", "period", "duty", "peak_rpm",
              "re_over_rec_peak", "p_motor", "x_out", "x_budget", "x_wallonly", "drift", "closure",
              "ncells", "ncells_early", "esec_left", "wall_mean", "reached_t", "complete", "ok"]


def _spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return float("nan")

    def rank(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for val in np.unique(v):                 # average ties
            idx = v == val
            r[idx] = r[idx].mean()
        return r
    rx, ry = rank(x[ok]), rank(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _interp_cross(xs, ys, y_target):
    """Smallest x where the piecewise-linear curve (xs ascending) first reaches
    y_target; nan if it never does."""
    for i in range(len(xs)):
        if ys[i] >= y_target:
            if i == 0:
                return float(xs[0])
            x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
            return float(x0 + (y_target - y0) * (x1 - x0) / (y1 - y0)) if y1 != y0 else float(x1)
    return float("nan")


def analyze(results_dir, smoke=False):
    cfg = protocol(smoke)
    rows = collect(all_runs(smoke), cfg, results_dir)
    if not rows:
        print("no runs found in", results_dir)
        return
    for r in rows:
        r["family"] = "constant" if r["stop"] == 0 else "pulsed"
        r["duty"] = 1.0 if r["stop"] == 0 else r["run_s"] / r["period"]
        r["peak_rpm"] = r["w_hi"]
        r["re_over_rec_peak"] = r["w_hi"] / ONSET_RPM
        r["ncells"] = r["nvort_burst"]
    with open(os.path.join(results_dir, "frontier_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TABLE_COLS, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["family"], r["start"], r["mean_nom"], r["stop"], r["rep"])):
            w.writerow(r)

    good = [r for r in rows if r["ok"] and r["complete"]]
    KEY = "x_budget"                                   # primary metric (artifact-immune)
    const = sorted([r for r in good if r["family"] == "constant" and r["start"] == "warm" and not r["rep"]],
                   key=lambda r: r["mean_nom"])
    rest = {r["mean_nom"]: r for r in good if r["start"] == "rest"}
    pulsed = [r for r in good if r["family"] == "pulsed" and not r["rep"]]
    cmap = {r["mean_nom"]: r for r in const}

    # ---- noise floor from the jittered replicates
    noise = {}
    for mean, stop in REACTORS[REACTOR]["rep_points"]:
        vals = [r[KEY] for r in good if r["mean_nom"] == mean and r["stop"] == stop]
        if len(vals) >= 3:
            noise[f"mean{mean}_stop{stop:g}"] = dict(n=len(vals), sd=float(np.std(vals, ddof=1)),
                                                     mean=float(np.mean(vals)))
    sigma = max([v["sd"] for v in noise.values()], default=M.SIGMA_DEFAULT)
    sigma = max(sigma, M.SIGMA_FLOOR)

    # ---- per mean speed: best stop, gain over constant at EQUAL MEAN (equal power)
    per_mean, best_rows = [], []
    for mean in sorted({r["mean_nom"] for r in pulsed}):
        cand = sorted([r for r in pulsed if r["mean_nom"] == mean], key=lambda r: r["stop"])
        best = max(cand, key=lambda r: r[KEY])
        c = cmap.get(mean)
        e = dict(mean_rpm=mean, re_over_rec=mean / ONSET_RPM, n_stops=len(cand),
                 best_stop=best["stop"], best_x=best[KEY], best_x_out=best["x_out"],
                 best_peak_rpm=best["w_hi"], best_power=best["p_motor"], best_cells=best["ncells"],
                 const_x=c[KEY] if c else None, const_x_out=c["x_out"] if c else None,
                 const_power=c["p_motor"] if c else None, const_cells=c["ncells"] if c else None,
                 gain=(best[KEY] - c[KEY]) if c else None)
        e["significant"] = bool(c and e["gain"] > 3.0 * math.sqrt(2.0) * sigma)
        per_mean.append(e)
        best_rows.append(best)

    # ---- matched-conversion comparisons against the constant curve
    cp = [r["p_motor"] for r in const]
    cs = [r["mean_nom"] for r in const]
    cx = list(np.maximum.accumulate([r[KEY] for r in const])) if const else []   # best constant so far
    for e, b in zip(per_mean, best_rows):
        e["const_power_to_match"] = _interp_cross(cp, cx, b[KEY]) if const else None
        e["const_speed_to_match"] = _interp_cross(cs, cx, b[KEY]) if const else None
        pm = e["const_power_to_match"]
        e["power_saving_at_matched_x"] = (1.0 - b["p_motor"] / pm) if pm and np.isfinite(pm) else None
        # equal PEAK speed: constant rotation allowed to run at the pulse's burst speed
        e["const_x_at_equal_peak"] = float(np.interp(b["w_hi"], cs, cx)) if const and cs[0] <= b["w_hi"] <= cs[-1] else None
        e["gain_at_equal_peak"] = (b[KEY] - e["const_x_at_equal_peak"]) if e["const_x_at_equal_peak"] is not None else None

    sig = [e for e in per_mean if e["significant"]]
    crossover = dict(lowest_mean_with_gain=min((e["mean_rpm"] for e in sig), default=None),
                     highest_mean_without_gain=max((e["mean_rpm"] for e in per_mean if not e["significant"]),
                                                   default=None))

    # ---- screening: do cells added EARLY (cycles 2-3) predict the final gain?
    scr = []
    for r in pulsed:
        c = cmap.get(r["mean_nom"])
        if not c or not np.isfinite(r["ncells_early"]):
            continue
        scr.append(dict(tag=r["tag"], mean=r["mean_nom"], stop=r["stop"],
                        cells_added_early=r["ncells_early"] - c["ncells"],
                        cells_added_final=r["ncells"] - c["ncells"], gain=r[KEY] - c[KEY]))
    screening = dict(n=len(scr))
    if len(scr) >= 4:
        ce = [s["cells_added_early"] for s in scr]
        g = [s["gain"] for s in scr]
        screening["spearman_early_cells_vs_gain"] = _spearman(ce, g)
        screening["spearman_final_cells_vs_gain"] = _spearman([s["cells_added_final"] for s in scr], g)
        thr = 3.0 * math.sqrt(2.0) * sigma
        pos = [s for s in scr if s["cells_added_early"] > 0]
        neg = [s for s in scr if s["cells_added_early"] <= 0]
        screening["adds_cells_early"] = dict(n=len(pos), n_with_gain=sum(s["gain"] > thr for s in pos),
                                             mean_gain=float(np.mean([s["gain"] for s in pos])) if pos else None)
        screening["no_cells_early"] = dict(n=len(neg), n_with_gain=sum(s["gain"] > thr for s in neg),
                                           mean_gain=float(np.mean([s["gain"] for s in neg])) if neg else None)
        # per mean: is the best stop among the stops with the most early cells?
        hits = 0
        means = sorted({s["mean"] for s in scr})
        for mean in means:
            ss = [s for s in scr if s["mean"] == mean]
            top = max(s["cells_added_early"] for s in ss)
            hits += max(ss, key=lambda s: s["gain"])["cells_added_early"] == top
        screening["best_stop_has_most_early_cells"] = dict(hits=int(hits), of=len(means))

    path = {str(int(m)): dict(warm=cmap[m][KEY], rest=rest[m][KEY], diff=rest[m][KEY] - cmap[m][KEY],
                              cells_warm=cmap[m]["ncells"], cells_rest=rest[m]["ncells"])
            for m in rest if m in cmap}

    report = dict(metric=KEY, protocol=dict(episode=cfg["episode"], warm=cfg["warm"], window=cfg["window"],
                                            run_s=cfg["run_s"], maxCo=M.MAXCO, ramp=M.RAMP),
                  n_runs=len(rows), n_ok=len(good), sigma=sigma, noise=noise,
                  constant=[dict(rpm=r["mean_nom"], x=r[KEY], x_out=r["x_out"], power=r["p_motor"],
                                 cells=r["ncells"], drift=r["drift"]) for r in const],
                  per_mean=per_mean, crossover=crossover, path_dependence=path, screening=screening)
    with open(os.path.join(results_dir, "frontier_report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=lambda o: None if isinstance(o, float) and not np.isfinite(o) else o)

    # ---- console summary
    print(f"\n{len(good)}/{len(rows)} runs OK; noise sd {sigma:.4f} ({KEY})")
    print(f"{'mean':>5} {'Re/Rec':>6} | {'const X':>8} {'cells':>5} | {'best stop':>9} {'X':>7} {'cells':>5} "
          f"{'gain':>7} | {'P pulsed':>8} {'P const to match':>16} {'saving':>7}")
    def fmt(v, spec, width):
        return format(v, spec) if v is not None and np.isfinite(v) else "-".rjust(width)

    for e in per_mean:
        sav = e["power_saving_at_matched_x"]
        print(f"{e['mean_rpm']:5.0f} {e['re_over_rec']:6.1f} | {fmt(e['const_x'], '8.4f', 8)} "
              f"{fmt(e['const_cells'], '5.0f', 5)} | {e['best_stop']:9.2f} {e['best_x']:7.4f} "
              f"{fmt(e['best_cells'], '5.0f', 5)} {fmt(e['gain'], '+7.4f', 7)} | {e['best_power']:8.2f} "
              f"{fmt(e['const_power_to_match'], '16.2f', 16)} "
              f"{fmt(100 * sav if sav is not None else None, '6.0f', 6)}%")
    if screening.get("spearman_early_cells_vs_gain") is not None:
        print(f"screening: Spearman(early cells added, gain) = {screening['spearman_early_cells_vs_gain']:.2f}; "
              f"best stop has most early cells at {screening['best_stop_has_most_early_cells']['hits']}/"
              f"{screening['best_stop_has_most_early_cells']['of']} means")

    make_figures(results_dir, const, pulsed, best_rows, rest, per_mean, scr, sigma, KEY)


C_CONST, C_PULSE, C_FAINT, C_REST = "#333333", "#c8102e", "#e3a0a8", "#2a7fd4"


def make_figures(results_dir, const, pulsed, best_rows, rest, per_mean, scr, sigma, KEY):
    if not const and not pulsed:
        return
    # 1) the frontier
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for a_, xk, xl in ((ax[0], "p_motor", "mean motor power [W]"), (ax[1], "w_hi", "peak rotation speed [rpm]")):
        if const:
            a_.plot([r[xk] for r in const], [r[KEY] for r in const], "-o", color=C_CONST, label="constant rotation")
        if rest:
            rr = [rest[m] for m in sorted(rest)]
            a_.plot([r[xk] for r in rr], [r[KEY] for r in rr], "x", color=C_REST, ms=8, label="constant, started from rest")
        if pulsed:
            a_.plot([r[xk] for r in pulsed], [r[KEY] for r in pulsed], ".", color=C_FAINT, label="pulsed, all stops")
        if best_rows:
            a_.plot([r[xk] for r in best_rows], [r[KEY] for r in best_rows], "-s", color=C_PULSE,
                    label="pulsed, best stop at each mean")
            for r in best_rows:
                a_.annotate(f"{r['stop']:g} s", (r[xk], r[KEY]), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=7, color=C_PULSE)
        a_.set_xlabel(xl)
        a_.set_ylabel("conversion (wall budget)")
        a_.grid(True, alpha=0.3)
    ax[1].set_xscale("log")
    ax[1].axvline(ONSET_RPM, color="grey", ls=":", lw=1)
    ax[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"{REACTORS[REACTOR]['label']}: conversion frontier (warmed start, "
                 f"last residence time, maxCo {M.MAXCO})", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "frontier.png"), dpi=200)
    plt.close(fig)

    # 2) stop scans
    means = sorted({r["mean_nom"] for r in pulsed})
    if means:
        fig, ax = plt.subplots(figsize=(7.5, 5))
        cm = plt.get_cmap("viridis")
        cmap = {r["mean_nom"]: r for r in const}
        for i, mean in enumerate(means):
            col = cm(i / max(1, len(means) - 1))
            cand = sorted([r for r in pulsed if r["mean_nom"] == mean], key=lambda r: r["stop"])
            xs, ys = [r["stop"] for r in cand], [r[KEY] for r in cand]
            if mean in cmap:
                xs, ys = [0.0] + xs, [cmap[mean][KEY]] + ys
            ax.plot(xs, ys, "-o", color=col, label=f"{mean:.0f} rpm mean")
            for r in cand:
                if np.isfinite(r["ncells"]):
                    ax.annotate(f"{r['ncells']:.0f}", (r["stop"], r[KEY]), xytext=(3, 3),
                                textcoords="offset points", fontsize=7, color=col)
        ax.set_xlabel("stop length [s]   (0 = constant rotation; labels = Taylor cells during bursts)")
        ax.set_ylabel("conversion (wall budget)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(results_dir, "stop_scan.png"), dpi=200)
        plt.close(fig)

    # 3) cells
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    if const:
        ax[0].plot([r["mean_nom"] for r in const], [r["ncells"] for r in const], "-o", color=C_CONST, label="constant")
    if best_rows:
        ax[0].plot([r["w_hi"] for r in best_rows], [r["ncells"] for r in best_rows], "s", color=C_PULSE,
                   label="pulsed, best stop (at burst speed)")
    ax[0].set_xlabel("rotation speed [rpm]")
    ax[0].set_ylabel("Taylor cells")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(fontsize=8)
    if scr:
        ax[1].plot([s["cells_added_final"] for s in scr], [s["gain"] for s in scr], "o", color=C_PULSE, alpha=0.7)
        ax[1].axhline(0, color="k", lw=0.8)
        ax[1].axhspan(-3 * math.sqrt(2) * sigma, 3 * math.sqrt(2) * sigma, color="grey", alpha=0.15)
    ax[1].set_xlabel("cells added over constant rotation at the same mean speed")
    ax[1].set_ylabel("conversion gain over constant")
    ax[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "cells.png"), dpi=200)
    plt.close(fig)

    # 4) screening
    if scr:
        fig, ax = plt.subplots(figsize=(6.5, 4.8))
        sc = ax.scatter([s["cells_added_early"] for s in scr], [s["gain"] for s in scr],
                        c=[s["mean"] for s in scr], cmap="viridis", s=45)
        ax.axhline(0, color="k", lw=0.8)
        ax.axhspan(-3 * math.sqrt(2) * sigma, 3 * math.sqrt(2) * sigma, color="grey", alpha=0.15)
        fig.colorbar(sc, label="mean speed [rpm]")
        ax.set_xlabel("cells added in cycles 2-3 (first ~10-15 s)")
        ax.set_ylabel("final conversion gain over constant")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(results_dir, "screening.png"), dpi=200)
        plt.close(fig)
    print(f"figures + tables in {results_dir}")


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reactor", choices=sorted(REACTORS), default="short")
    ap.add_argument("--smoke", action="store_true", help="quick pipeline test (6 s episodes, 5 runs)")
    ap.add_argument("--fast", action="store_true", help="one pressure-velocity pass per step (about 2x faster)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of run tags")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--results_dir", default=None)
    ap.add_argument("--work_root", default=None,
                    help="run the cases here (node-local disk) and copy outputs back to results_dir")
    args = ap.parse_args()

    global FAST
    FAST = args.fast
    use_reactor(args.reactor)
    cfg = protocol(args.smoke)
    results_dir = args.results_dir or os.path.join(
        RESULTS_ROOT, ("smoke_" if args.smoke else "") + args.reactor)
    runs = all_runs(args.smoke)
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        runs = [r for r in runs if r["tag"] in keep]

    if args.list:
        for r in runs:
            a, b = M.score_window(r, cfg)
            print(f"{r['tag']:20s} {r['start']:4s} mean {r['mean']:7.1f}  stop {r['stop']:.2f} s  T {r['period']:.2f} s  "
                  f"peak {r['w_hi']:7.1f} rpm (Re/Rec {r['w_hi'] / ONSET_RPM:4.1f})  window [{a:.2f}, {b:.0f}]")
        print(f"{len(runs)} runs")
        return
    os.makedirs(results_dir, exist_ok=True)
    if args.analyze_only:
        analyze(results_dir, args.smoke)
        return
    for app in ("pimpleFoam", "foamDictionary", "blockMesh"):
        if shutil.which(app) is None:
            sys.exit(f"ERROR: {app} not on PATH (source the OpenFOAM bashrc).")

    print(f"frontier ({args.reactor} reactor) -> {results_dir}\n  {len(runs)} runs x {cfg['episode']:g} s, "
          f"warm {cfg['warm']:g} s, maxCo {M.MAXCO}\n", flush=True)
    work_root = args.work_root or results_dir
    tpl_root = os.path.join(work_root, "_templates")
    os.makedirs(tpl_root, exist_ok=True)
    t0 = time.time()
    source_case(tpl_root)
    base = prepare_base(tpl_root)
    print(f"  base template compiled ({time.time() - t0:.0f} s)", flush=True)
    todo = [r for r in runs if not (args.resume and os.path.isfile(
        os.path.join(results_dir, "runs", r["tag"], "COMPLETE")))]
    tpls = {}
    if any(r["start"] == "warm" for r in todo):
        tpls["nu1"] = M.warm_template(base, tpl_root, "nu1", cfg)
        rec = os.path.join(results_dir, "_templates", "nu1")
        os.makedirs(rec, exist_ok=True)
        for f in ("WARM_OK.json", "log.warmup"):
            src = os.path.join(tpls["nu1"], f)
            if os.path.isfile(src) and os.path.abspath(tpls["nu1"]) != os.path.abspath(rec):
                shutil.copy2(src, os.path.join(rec, f))
    if any(r["start"] == "rest" for r in todo):
        tpls["rest"] = rest_template(base, tpl_root)
    print(f"  templates ready ({(time.time() - t0) / 60:.1f} min)\n", flush=True)

    runs.sort(key=lambda r: -r["w_hi"])              # fastest wall = smallest time step = slowest run first
    workers = args.workers or len(runs)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(M.run_episode, r, cfg, tpls, results_dir, work_root, args.resume) for r in runs]
        for fut in as_completed(futs):
            fut.result()
    print(f"\nall runs done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    analyze(results_dir, args.smoke)


if __name__ == "__main__":
    main()
