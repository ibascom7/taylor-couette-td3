#!/usr/bin/env python3
"""CAMPAIGN 5 -- the Box 1 method applied under Lopez-Guajardo conditions.

Two questions:
  (1) Our short-stop schedule came from a simplified model (short reactor,
      side-outlet slit, Sc 1075, mean 300). Under THEIR conditions (axis-side
      outlet, Sc 1e4, mean 500), where does it land relative to the optimum?
  (2) Does the method find a schedule that beats their proposed best
      (20 % duty, 30 s period)?

THE METHOD, STEP BY STEP (numbers refer to Box 1 of the paper draft)
  1  objective   their criterion: highest conversion at a fixed MEAN speed of
                 500 rpm, peak speed capped at 2500 rpm (their own maximum).
                 Motor power is logged for every run, so the conversion-vs-power
                 picture comes for free.
  2  baseline    constant 500 rpm.
  3  family      square wave, full stops, burst T+ and stop T-.
  4a stop scan   4.5 s bursts with stops 0.2 ... 2.0 s (0.5 to 5 viscous times
                 d^2 / pi^2 nu = 0.38 s).
  4b kick        steady 500, one 0.5 s stop, steady again: how fast do the extra
                 Taylor cells merge back?
  5  BO          Gaussian process (Matern 5/2) + expected improvement over
                 T+ in [1, 8] s, T- in [0, 26] s, peak <= 2500 rpm. The box
                 contains constant rotation, their optimum (6 s on, 24 s off),
                 their worst region (4 s on, 1 s off) and our schedule
                 (4.5 s on, 0.5 s off); all four are evaluated as anchors.
                 Asynchronous: a new point is proposed whenever a worker frees.
  6  cheap model the search runs on the SHORT reactor (26 s residence time)
                 with the axis-side outlet, warmed at constant 500, 130 s per
                 run, scored over the last residence time. The winner is then
                 confirmed on the tall reactor with lg_replica.py --extra.

CAVEAT built into step 6: schedules with a period longer than the short
reactor's 26 s residence time (their optimum has a 30 s period) are not in the
regime the short model was validated for. The tall-reactor confirmation, which
runs their optimum directly, is what settles the comparison.

OUTPUTS (results/lg_method/)
  evaluations.csv        every finished run (append-only; --resume continues)
  method_report.json     optimum, reference schedules, runs-to-optimum, kick
  method_surface.png     GP mean over (T+, T-) with all samples
  method_summary.png     stop scan, convergence, conversion vs power
  CONFIRM.txt            the exact command for the tall-reactor confirmation

USAGE (from taylorCouetteGym/, OpenFOAM on PATH)
    python3 experiments/frontier/lg_method.py --smoke
    python3 experiments/frontier/lg_method.py --resume --workers 44
    python3 experiments/frontier/lg_method.py --analyze-only
Carya: sbatch experiments/frontier/run_carya_lg_method.slurm
"""

import argparse
import csv
import importlib.util
import json
import math
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("lg_replica", os.path.join(HERE, "lg_replica.py"))
LG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LG)
M, F, FS = LG.M, LG.F, LG.FS
RPM = M.RPM

RESULTS_ROOT = os.path.join(HERE, "results")
MEAN = 500.0
PEAK_CAP = 2500.0
T_VISC = M.GAP ** 2 / (math.pi ** 2 * M.NU0)        # 0.38 s
BOX = dict(tp=(1.0, 8.0), tm_max=26.0)
MIN_STOP = 0.1                                       # below this a "stop" is just the two ramps
REFS = {"constant": (4.5, 0.0), "lg_opt_D20_T30": (6.0, 24.0), "lg_min_D80_T5": (4.0, 1.0),
        "ours_4p5_0p5": (4.5, 0.5)}
SCAN_STOPS = [0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0]
KICK_STOP = 0.5
BUDGET = dict(n_init=40, n_bo=60, n_rep=2, top_k=3)
SMOKE_BOX = dict(tp=(0.5, 1.5), tm_max=2.0)
SMOKE_BUDGET = dict(n_init=4, n_bo=2, n_rep=0, top_k=1)
EVAL_COLS = ["ep", "kind", "name", "t_plus", "t_minus", "peak_rpm", "period", "duty", "x_budget", "x_out",
             "p_motor", "r", "cells", "drift", "ok", "wall_h", "tag"]


# --------------------------------------------------------------------------- #
# Search space: u0 linear in T+, u1 = sqrt(T- / tm_max) (resolves short stops)
# --------------------------------------------------------------------------- #
def to_unit(tp, tm):
    lo, hi = BOX["tp"]
    return np.array([(tp - lo) / (hi - lo), math.sqrt(max(tm, 0.0) / BOX["tm_max"])])


def from_unit(u):
    lo, hi = BOX["tp"]
    tp = lo + float(u[0]) * (hi - lo)
    tm = BOX["tm_max"] * float(u[1]) ** 2
    return tp, (0.0 if tm < MIN_STOP else tm)


def feasible(tp, tm):
    return MEAN * (tp + tm) / tp <= PEAK_CAP + 1e-9


def _matern52(A, B, ls):
    d = np.sqrt((((A[:, None, :] - B[None, :, :]) / ls) ** 2).sum(-1))
    s = math.sqrt(5.0) * d
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


_erf = np.vectorize(math.erf)


class GP:
    """Matern-5/2 GP, standardized targets, hyperparameters by grid search on the
    marginal likelihood (numpy only; same model as endgame/a_champion_search.py)."""
    LS_GRID = np.logspace(math.log10(0.05), math.log10(2.0), 9)
    NOISE_GRID = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])

    def __init__(self):
        self.ls, self.noise = np.array([0.3, 0.3]), 1e-2

    def _chol(self, X, yn, ls, noise):
        L = np.linalg.cholesky(_matern52(X, X, ls) + (noise + 1e-8) * np.eye(len(X)))
        return L, np.linalg.solve(L.T, np.linalg.solve(L, yn))

    def fit(self, X, y, refit=True):
        X, y = np.atleast_2d(np.asarray(X, float)), np.asarray(y, float)
        self.ym, self.ys = float(y.mean()), (float(y.std()) if y.std() > 1e-12 else 1.0)
        yn = (y - self.ym) / self.ys
        if refit and len(X) >= 4:
            best = (-np.inf, self.ls, self.noise)
            for l0 in self.LS_GRID:
                for l1 in self.LS_GRID:
                    for nz in self.NOISE_GRID:
                        try:
                            L, al = self._chol(X, yn, np.array([l0, l1]), nz)
                        except np.linalg.LinAlgError:
                            continue
                        v = float(-0.5 * yn @ al - np.log(np.diag(L)).sum())
                        if v > best[0]:
                            best = (v, np.array([l0, l1]), nz)
            _, self.ls, self.noise = best
        self.X = X
        self.L, self.alpha = self._chol(X, yn, self.ls, self.noise)
        return self

    def predict(self, Xs):
        Xs = np.atleast_2d(np.asarray(Xs, float))
        ks = _matern52(Xs, self.X, self.ls)
        v = np.linalg.solve(self.L, ks.T)
        return ks @ self.alpha * self.ys + self.ym, np.sqrt(np.clip(1.0 - (v * v).sum(0), 1e-12, None)) * self.ys

    def noise_sigma(self):
        return math.sqrt(self.noise) * self.ys


def candidates(rng, n_random=6000, n_grid=61):
    g = np.linspace(0.0, 1.0, n_grid)
    c = np.vstack([np.array([[a, b] for a in g for b in g]), rng.random((n_random, 2))])
    # T- = 0 is constant rotation whatever T+ is: it is evaluated once as an anchor, not searched
    keep = [feasible(*from_unit(u)) and from_unit(u)[1] >= MIN_STOP for u in c]
    return c[np.array(keep)]


def propose(done_X, done_y, pending_X, rng, min_dist=0.02):
    """Expected improvement with pending points fantasized at the posterior mean."""
    gp = GP().fit(done_X, done_y)
    X_f = np.array(done_X)
    if len(pending_X):
        mu_p, _ = gp.predict(pending_X)
        X_f = np.vstack([done_X, pending_X])
        gp.fit(X_f, np.concatenate([done_y, mu_p]), refit=False)
    cand = candidates(rng)
    d = np.sqrt(((cand[:, None, :] - X_f[None, :, :]) ** 2).sum(-1)).min(1)
    cand = cand[d > min_dist]
    mu, sd = gp.predict(cand)
    z = (mu - float(np.max(done_y))) / sd
    ei = (mu - np.max(done_y)) * 0.5 * (1 + _erf(z / math.sqrt(2))) + sd * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    return cand[int(np.argmax(ei))]


def initial_design(n_init, rng):
    """Reference schedules + the step-4a stop scan, then space-filling points."""
    pts = [("ref", name, tp, tm) for name, (tp, tm) in REFS.items()]
    pts += [("scan", f"scan_{s:g}", 4.5, s) for s in SCAN_STOPS if not any(abs(s - p[3]) < 1e-9 and p[2] == 4.5 for p in pts)]
    pts = [p for p in pts if BOX["tp"][0] <= p[2] <= BOX["tp"][1] and p[3] <= BOX["tm_max"] and feasible(p[2], p[3])]
    k = 0
    while len(pts) < n_init and k < 100000:
        k += 1
        tp, tm = from_unit(rng.random(2))
        if tm >= MIN_STOP and feasible(tp, tm) and all(np.linalg.norm(to_unit(tp, tm) - to_unit(p[2], p[3])) > 0.08 for p in pts):
            pts.append(("init", "", round(tp, 2), round(tm, 2)))
    return pts[:max(n_init, 1)] if len(pts) > n_init else pts


# --------------------------------------------------------------------------- #
def make_run(ep, tp, tm, jitter=0.0):
    mean = MEAN + jitter
    const = tm < MIN_STOP
    T = 4.5 if const else tp + tm
    return dict(exp="bo", nu_tag="nu1", nu_f=1.0, stop=0.0 if const else float(tm), w_lo=0.0,
                w_hi=mean if const else mean * T / tp, mean=mean, rep=0, run_s=4.5 if const else float(tp),
                period=float(T), tag=f"ep{ep:04d}", kind="wave")


def kick_run(cfg):
    T = cfg["run_s"] + KICK_STOP
    return dict(exp="bo", nu_tag="nu1", nu_f=1.0, stop=0.0, w_lo=0.0, w_hi=MEAN, mean=MEAN, rep=0,
                run_s=cfg["run_s"], period=T, tag="kick", kind="kick", kick_stop=KICK_STOP,
                pulse_w_hi=MEAN * T / cfg["run_s"])


def load_evals(results_dir):
    p = os.path.join(results_dir, "evaluations.csv")
    if not os.path.isfile(p):
        return []
    rows = []
    for r in csv.DictReader(open(p)):
        for k in r:
            if k not in ("kind", "name", "tag", "ok"):
                try:
                    r[k] = float(r[k])
                except ValueError:
                    r[k] = float("nan")
        r["ok"] = r["ok"] == "True"
        r["ep"] = int(r["ep"])
        rows.append(r)
    return rows


def append_eval(results_dir, row, lock):
    p = os.path.join(results_dir, "evaluations.csv")
    with lock:
        new = not os.path.isfile(p)
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=EVAL_COLS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


def evaluate(ep, kind, name, tp, tm, jitter, cfg, tpls, results_dir, work_root, lock):
    run = make_run(ep, tp, tm, jitter)
    # an ep number can be left over from a job that died mid-run with a DIFFERENT point: start clean
    shutil.rmtree(os.path.join(results_dir, "runs", run["tag"]), ignore_errors=True)
    res = M.run_episode(run, cfg, tpls, results_dir, work_root, False)
    row = dict(ep=ep, kind=kind, name=name, t_plus=tp, t_minus=tm, peak_rpm=run["w_hi"], period=run["period"],
               duty=1.0 if run["stop"] == 0 else tp / (tp + tm), x_budget=res["x_budget"], x_out=res["x_out"],
               p_motor=res["p_motor"], r=res["r"], cells=res["nvort_burst"], drift=res["drift"],
               ok=bool(res["ok"]), wall_h=res.get("wall_h", float("nan")), tag=run["tag"])
    append_eval(results_dir, row, lock)
    if os.path.abspath(work_root) != os.path.abspath(results_dir):
        shutil.rmtree(os.path.join(work_root, "runs", run["tag"]), ignore_errors=True)
    return row


def search(args, cfg, budget, results_dir, work_root, tpls):
    rng = np.random.default_rng(args.seed)
    lock = threading.Lock()
    rows = load_evals(results_dir)
    done_key = {(round(r["t_plus"], 3), round(r["t_minus"], 3), r["kind"]) for r in rows}
    next_ep = max([r["ep"] for r in rows], default=-1) + 1
    init = [p for p in initial_design(budget["n_init"], rng)
            if (round(p[2], 3), round(p[3], 3), p[0]) not in done_key]
    n_bo_done = sum(r["kind"] == "bo" for r in rows)
    n_rep_done = sum(r["kind"] == "rep" for r in rows)
    reps = []
    pending = {}
    print(f"  resume: {len(rows)} finished; to do: {len(init)} design points, "
          f"{max(0, budget['n_bo'] - n_bo_done)} BO points", flush=True)

    def ok_xy():
        good = [r for r in rows if r["ok"] and np.isfinite(r["x_budget"]) and r["kind"] != "rep"]
        return (np.array([to_unit(r["t_plus"], r["t_minus"]) for r in good]),
                np.array([r["x_budget"] for r in good]))

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        kick_f = None
        if not os.path.isfile(os.path.join(results_dir, "runs", "kick", "COMPLETE")):
            kick_f = ex.submit(M.run_episode, kick_run(cfg), cfg, tpls, results_dir, work_root, True)
        n_slots = args.workers - (1 if kick_f else 0)
        while True:
            while len(pending) < max(1, n_slots):
                if init:
                    kind, name, tp, tm = init.pop(0)
                    jit = 0.0
                elif n_bo_done + sum(v[0] == "bo" for v in pending.values()) < budget["n_bo"]:
                    X, y = ok_xy()
                    if len(y) < 4:
                        break                       # wait for the design points
                    pend = np.array([to_unit(v[2], v[3]) for v in pending.values()]).reshape(-1, 2)
                    tp, tm = from_unit(propose(X, y, pend, rng))
                    kind, name, tp, tm, jit = "bo", "", round(tp, 3), round(tm, 3), 0.0
                elif not pending and not reps and n_rep_done == 0 and budget["n_rep"] > 0:
                    X, y = ok_xy()
                    mu, _ = GP().fit(X, y).predict(X)
                    good = [r for r in rows if r["ok"] and np.isfinite(r["x_budget"]) and r["kind"] != "rep"]
                    top = [good[i] for i in np.argsort(-mu)[:budget["top_k"]]]
                    reps = [("rep", f"rep_of_ep{t['ep']:04d}", t["t_plus"], t["t_minus"], j)
                            for t in top for j in ([0.5, -0.5, 1.0][:budget["n_rep"]])]
                    n_rep_done = len(reps)
                    continue
                elif reps:
                    kind, name, tp, tm, jit = reps.pop(0)
                else:
                    break
                fut = ex.submit(evaluate, next_ep, kind, name, tp, tm, jit, cfg, tpls, results_dir, work_root, lock)
                pending[fut] = (kind, name, tp, tm)
                next_ep += 1
            if not pending:
                break
            done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in done:
                kind = pending.pop(fut)[0]
                row = fut.result()
                rows.append(row)
                n_bo_done += kind == "bo"
                print(f"  [{kind:4s}] ep{row['ep']:04d} T+ {row['t_plus']:5.2f} T- {row['t_minus']:5.2f} "
                      f"peak {row['peak_rpm']:6.0f}  X {row['x_budget']:.4f}  P {row['p_motor']:.2f} W  "
                      f"ok={row['ok']}  ({len(rows)} done)", flush=True)
        if kick_f:
            kick_f.result()


# --------------------------------------------------------------------------- #
def kick_analysis(results_dir, cfg):
    d = os.path.join(results_dir, "runs", "kick")
    m = M.read_mech(d) if os.path.isdir(d) else None
    if m is None or m["t"][-1] < cfg["episode"] - 1e-6:
        return None
    T = cfg["run_s"] + KICK_STOP
    ts = cfg["episode"] - T * round((cfg["episode"] - cfg["e5_switch"]) / T)
    t, n = m["t"], m["nVort"]
    base = float(np.median(n[(t > ts - 10) & (t < ts - 0.5)]))
    after = t > ts + KICK_STOP + 0.5
    peak = float(np.max(n[after & (t < ts + 8)])) if (after & (t < ts + 8)).any() else base
    above = after & (n > base + 0.5)
    back = float(t[above][-1] - ts) if above.any() else 0.0
    return dict(cells_before=base, cells_peak_after=peak, merge_back_s=back,
                still_elevated_at_end=bool(above.any() and t[above][-1] > cfg["episode"] - 1.0))


def analyze(results_dir, cfg):
    rows = load_evals(results_dir)
    good = [r for r in rows if r["ok"] and np.isfinite(r["x_budget"])]
    if len(good) < 4:
        print(f"only {len(good)} finished runs; nothing to fit yet")
        return
    main_rows = [r for r in good if r["kind"] != "rep"]
    X = np.array([to_unit(r["t_plus"], r["t_minus"]) for r in main_rows])
    y = np.array([r["x_budget"] for r in main_rows])
    gp = GP().fit(X, y)
    cand = candidates(np.random.default_rng(0))
    mu, sd = gp.predict(cand)
    i = int(np.argmax(mu))
    tp_o, tm_o = from_unit(cand[i])
    best_obs = max(main_rows, key=lambda r: r["x_budget"])
    reps = [r for r in good if r["kind"] == "rep"]
    sig = gp.noise_sigma()
    if reps:
        groups = {}
        for r in reps:
            groups.setdefault(r["name"], []).append(r["x_budget"])
        res_ = [v - np.mean(vs) for vs in groups.values() if len(vs) > 1 for v in vs]
        if len(res_) > 1:
            sig = float(np.std(res_, ddof=len(groups)) if len(res_) > len(groups) else np.std(res_))
    refs = {}
    for name, (tp, tm) in REFS.items():
        hit = [r for r in main_rows if abs(r["t_plus"] - tp) < 1e-6 and abs(r["t_minus"] - tm) < 1e-6]
        if hit:
            refs[name] = {k: hit[0][k] for k in ("x_budget", "x_out", "p_motor", "peak_rpm", "cells")}
    order = sorted(main_rows, key=lambda r: r["ep"])
    run_best = np.maximum.accumulate([r["x_budget"] for r in order])
    n_to = int(np.argmax(run_best >= best_obs["x_budget"] - 2 * sig)) + 1
    kick = kick_analysis(results_dir, cfg)
    scan = sorted((r for r in main_rows if abs(r["t_plus"] - 4.5) < 1e-6 and r["t_minus"] <= 2.0 + 1e-9
                   and r["kind"] in ("ref", "scan")), key=lambda r: r["t_minus"])
    rep = dict(
        objective="wall-budget conversion at mean 500 rpm, peak <= 2500 rpm, short axis-outlet model, Sc 1e4",
        n_runs=len(rows), n_ok=len(good), noise_sigma=sig, viscous_time_s=T_VISC,
        gp_optimum=dict(t_plus=tp_o, t_minus=tm_o, x=float(mu[i]), sd=float(sd[i]),
                        peak_rpm=MEAN * (tp_o + tm_o) / tp_o, duty=tp_o / (tp_o + tm_o)),
        best_observed={k: best_obs[k] for k in ("ep", "t_plus", "t_minus", "peak_rpm", "x_budget", "p_motor", "cells")},
        references=refs,
        optimum_minus={n: float(mu[i]) - v["x_budget"] for n, v in refs.items()},
        beats_lg_optimum=bool("lg_opt_D20_T30" in refs and mu[i] - refs["lg_opt_D20_T30"]["x_budget"] > 3 * sig),
        ours_within_noise_of_optimum=bool("ours_4p5_0p5" in refs and mu[i] - refs["ours_4p5_0p5"]["x_budget"] < 3 * sig),
        runs_to_within_2sigma_of_best=n_to,
        optimum_stop_inside_step4_bounds=bool(0.5 * T_VISC <= tm_o <= 5 * T_VISC),
        stop_scan=[dict(stop=r["t_minus"], x=r["x_budget"], cells=r["cells"]) for r in scan],
        kick=kick)
    json.dump(rep, open(os.path.join(results_dir, "method_report.json"), "w"), indent=2, default=float)
    cmd = (f"python3 experiments/frontier/lg_replica.py --resume --work_root experiments/frontier/_work_lg "
           f"--extra bo_opt:{tp_o:.2f}:{tm_o:.2f}")
    if abs(best_obs["t_plus"] - tp_o) + abs(best_obs["t_minus"] - tm_o) > 0.05:
        cmd += f" --extra bo_best_obs:{best_obs['t_plus']:.2f}:{best_obs['t_minus']:.2f}"
    open(os.path.join(results_dir, "CONFIRM.txt"), "w").write(
        "Tall-reactor confirmation of the search result (run from taylorCouetteGym/; on Carya put the\n"
        "same --extra flags on the python line of run_carya_lg_replica.slurm and sbatch it):\n\n" + cmd + "\n")

    print(f"\n{len(good)} runs OK of {len(rows)}; noise sd {sig:.4f}")
    print(f"GP optimum: T+ {tp_o:.2f} s, T- {tm_o:.2f} s (peak {MEAN * (tp_o + tm_o) / tp_o:.0f} rpm) "
          f"X = {mu[i]:.4f} +- {sd[i]:.4f}")
    print(f"best observed: ep{best_obs['ep']:04d} T+ {best_obs['t_plus']:.2f} T- {best_obs['t_minus']:.2f} "
          f"X = {best_obs['x_budget']:.4f}, P = {best_obs['p_motor']:.2f} W")
    for n, v in refs.items():
        print(f"  {n:16s} X = {v['x_budget']:.4f}  P = {v['p_motor']:5.2f} W  peak {v['peak_rpm']:5.0f}  "
              f"optimum - this = {mu[i] - v['x_budget']:+.4f}")
    print(f"beats LG optimum by > 3 sigma: {rep['beats_lg_optimum']};  our 4.5/0.5 schedule within noise of the "
          f"optimum: {rep['ours_within_noise_of_optimum']}")
    if kick:
        print(f"kick: cells {kick['cells_before']:.0f} -> {kick['cells_peak_after']:.0f}, back after {kick['merge_back_s']:.1f} s")
    print("confirmation command written to CONFIRM.txt")

    # ---- figures ----------------------------------------------------------
    lo, hi = BOX["tp"]
    g0, g1 = np.linspace(0, 1, 90), np.linspace(0, 1, 90)
    G = np.array([[a, b] for b in g1 for a in g0])
    mg, _ = gp.predict(G)
    feas = np.array([feasible(*from_unit(u)) for u in G])
    Z = np.where(feas, mg, np.nan).reshape(90, 90)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    cs = ax.contourf(lo + g0 * (hi - lo), g1, Z, 24, cmap="viridis")
    fig.colorbar(cs, label="conversion (GP mean)")
    ax.scatter([r["t_plus"] for r in main_rows], [to_unit(r["t_plus"], r["t_minus"])[1] for r in main_rows],
               c="w", s=12, edgecolors="k", linewidths=0.4)
    mk = {"constant": "o", "lg_opt_D20_T30": "s", "lg_min_D80_T5": "v", "ours_4p5_0p5": "D"}
    for n, (tp, tm) in REFS.items():
        if lo <= tp <= hi and tm <= BOX["tm_max"]:
            ax.plot(tp, to_unit(tp, tm)[1], mk[n], color="#c8102e", ms=9, mec="w", label=n)
    ax.plot(tp_o, to_unit(tp_o, tm_o)[1], "*", color="gold", ms=18, mec="k", label="GP optimum")
    ticks = [t for t in (0, 0.25, 0.5, 1, 2, 4, 8, 16, 26) if t <= BOX["tm_max"]]
    ax.set_yticks([math.sqrt(t / BOX["tm_max"]) for t in ticks])
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.set_xlabel("burst length T+ [s]")
    ax.set_ylabel("stop length T- [s]  (white region: peak would exceed 2500 rpm)")
    ax.set_title("Mean 500 rpm, Lopez-Guajardo conditions, short axis-outlet model", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "method_surface.png"), dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    if scan:
        ax[0].plot([r["t_minus"] for r in scan], [r["x_budget"] for r in scan], "-o", color="#222222")
        ax[0].axvspan(0.5 * T_VISC, 5 * T_VISC, color="#c8102e", alpha=0.08, label="step-4 bounds")
        ax[0].legend(fontsize=8)
    ax[0].set_xlabel("stop length [s] (4.5 s bursts)")
    ax[0].set_ylabel("conversion")
    ax[0].set_title("step 4a: stop scan", fontsize=9)
    ax[1].plot(range(1, len(order) + 1), [r["x_budget"] for r in order], ".", color="#999999")
    ax[1].plot(range(1, len(order) + 1), run_best, "-", color="#c8102e")
    for n, v in refs.items():
        ax[1].axhline(v["x_budget"], ls=":", lw=1, color="k")
        ax[1].text(len(order), v["x_budget"], n, fontsize=6, ha="right", va="bottom")
    ax[1].set_xlabel("run number")
    ax[1].set_ylabel("conversion")
    ax[1].set_title("step 5: search progress", fontsize=9)
    ax[2].scatter([r["p_motor"] for r in main_rows], [r["x_budget"] for r in main_rows], s=14, c="#999999")
    for n, v in refs.items():
        ax[2].plot(v["p_motor"], v["x_budget"], mk[n], color="#c8102e", ms=9, mec="w", label=n)
    ax[2].plot(best_obs["p_motor"], best_obs["x_budget"], "*", color="gold", ms=16, mec="k", label="best found")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("mean motor power [W]")
    ax[2].set_ylabel("conversion")
    ax[2].set_title("every schedule tried: conversion vs power", fontsize=9)
    ax[2].legend(fontsize=7)
    for a_ in ax:
        a_.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "method_summary.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fast", action="store_true", help="one pressure-velocity pass per step (about 2x faster)")
    ap.add_argument("--resume", action="store_true", help="(always on: evaluations.csv is reloaded)")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the design points")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--n_bo", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results_dir", default=None)
    ap.add_argument("--work_root", default=None)
    args = ap.parse_args()

    FS.FAST = args.fast
    M.D_MOL = LG.D_LG
    M.MEAN_RPM = MEAN                           # warm-up speed
    cfg = dict(M.SMOKE if args.smoke else M.FULL)
    budget = dict(SMOKE_BUDGET if args.smoke else BUDGET)
    if args.smoke:
        BOX.update(SMOKE_BOX)
        REFS.clear()
        REFS.update({"constant": (1.0, 0.0), "ours_4p5_0p5": (1.0, 0.4)})
        SCAN_STOPS.clear()
    if args.n_bo is not None:
        budget["n_bo"] = args.n_bo
    args.workers = args.workers or (4 if args.smoke else 44)
    results_dir = args.results_dir or os.path.join(RESULTS_ROOT, "smoke_lg_method" if args.smoke else "lg_method")
    if args.list:
        for kind, name, tp, tm in initial_design(budget["n_init"], np.random.default_rng(args.seed)):
            print(f"{kind:5s} {name:16s} T+ {tp:5.2f} s  T- {tm:5.2f} s  peak {MEAN * (tp + tm) / tp:6.0f} rpm  "
                  f"duty {tp / (tp + tm):.2f}")
        print(f"then {budget['n_bo']} BO points, {budget['top_k']} x {budget['n_rep']} replicates, 1 kick run; "
              f"viscous time {T_VISC:.2f} s")
        return
    os.makedirs(results_dir, exist_ok=True)
    if args.analyze_only:
        analyze(results_dir, cfg)
        return
    for app in ("pimpleFoam", "foamDictionary", "blockMesh", "checkMesh"):
        if shutil.which(app) is None:
            sys.exit(f"ERROR: {app} not on PATH (source the OpenFOAM bashrc).")
    work_root = args.work_root or results_dir
    tpl_root = os.path.join(work_root, "_templates")
    os.makedirs(tpl_root, exist_ok=True)
    t0 = time.time()
    root, base = LG.compiled_base("ax", tpl_root, height="short")
    tpls = {"nu1": M.warm_template(base, root, "nu1", cfg)}
    print(f"Box 1 method under LG conditions -> {results_dir}\n  short axis-outlet model, D = {M.D_MOL:g}, mean "
          f"{MEAN:g} rpm, {cfg['episode']:g} s runs, {args.workers} workers; templates ready "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    search(args, cfg, budget, results_dir, work_root, tpls)
    print(f"\nsearch done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    analyze(results_dir, cfg)


if __name__ == "__main__":
    main()
