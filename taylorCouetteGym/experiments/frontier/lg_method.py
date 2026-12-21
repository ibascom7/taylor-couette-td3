#!/usr/bin/env python3
"""CAMPAIGN 5 -- the Box 1 procedure tested under Lopez-Guajardo conditions.

The procedure was developed on our side-outlet model. This campaign applies it
in a second context, the Lopez-Guajardo (LG) replica: axis-side outlet,
D = 1e-9 (Sc ~ 1e4), mean speed 500 rpm, peak speed capped at their 2500 rpm.
Objective, as in their paper: the highest conversion at that fixed mean speed.

Everything here runs on the SHORTENED LG replica (38.1 mm, 26 s residence time;
warmed at constant 500 rpm, 130 s per run, last residence time scored), which
is the "cheap model" of Box 1. The winner is confirmed on the full-height LG
replica by lg_replica.py --extra (see CONFIRM.txt).

PART A -- the procedure, exactly as Box 1 states it (about 45 runs)
  A1 baseline   constant 500 rpm three times (0, +0.5, -0.5 rpm)
                -> X0, noise sigma, steady cell count
  A2 kick       steady, one full stop of 1.5 t_nu, steady (t_nu = d^2/pi^2 nu
                = 0.38 s) -> does a restart add cells; merge-back time t_m.
                No cells added: repeat with 3 t_nu; still none: STOP, keep
                constant rotation.
  A3 stop scan  stops 0.5, 1, 1.5, 2, 3, 5 t_nu with bursts of t_m / 3
                -> best stop s*. Nothing beats X0 by 3 sigma: STOP.
  A4 box        stop in [s*/2, 2 s*], burst in [t_m/10, t_m/2], peak <= cap
  A5 search     8 space-filling points, then Bayesian optimization (expected
                improvement), until max EI < sigma or 20 guided runs
  A6 replicate  top three, twice each -> the procedure's winner

PART B -- the audit: an unrestricted search that ignores the mechanism
  Reference schedules (LG optimum 6 s on / 24 s off, LG worst region 4 / 1, our
  4.5 / 0.5), 30 space-filling points and 40 Bayesian-optimization points over
  burst 1-8 s, stop 0.1-26 s. Its best is the answer key Part A is marked
  against.

Cell-count screen (Box 1 step 5): every run records its Taylor-cell count in
cycles 2-3. The screen is LOGGED, NOT ENFORCED (no run is killed early); the
report says how many runs it would have abandoned and whether any of them was
a good schedule.

REPORT (method_report.json, printed)
  procedure winner vs audit best     did Box 1 find the optimum?
  runs used by A vs runs B needed    did the mechanism save runs?
  winner and audit best vs LG optimum, vs our 4.5 / 0.5 schedule
  is the audit best inside the A4 box?   screen: abandoned / wrongly abandoned

USAGE (from taylorCouetteGym/, OpenFOAM on PATH)
    python3 experiments/frontier/lg_method.py --smoke
    python3 experiments/frontier/lg_method.py --workers 44
    python3 experiments/frontier/lg_method.py --analyze-only
Carya: sbatch experiments/frontier/run_carya_lg_method.slurm
Restart-safe: evaluations.csv is reloaded and every stage skips what is done.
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
import traceback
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

RESULTS_ROOT = os.path.join(HERE, "results")
MEAN = 500.0
PEAK_CAP = 2500.0
T_VISC = M.GAP ** 2 / (math.pi ** 2 * M.NU0)        # 0.38 s
MIN_STOP = 0.1                                       # below this a "stop" is only the two ramps
JITTER = [0.5, -0.5, 1.0]

P = dict(                                            # the procedure's numbers (Box 1)
    n_base=3, kick_stops=[1.5, 3.0], scan=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
    a_init=8, a_bo=20, n_rep=2, top_k=3,
    b_tp=(1.0, 8.0), b_tm=(MIN_STOP, 26.0), b_init=30, b_bo=40,
    refs={"lg_opt_D20_T30": (6.0, 24.0), "lg_min_D80_T5": (4.0, 1.0), "ours_4p5_0p5": (4.5, 0.5)},
    enforce_decisions=True)
SMOKE_P = dict(
    n_base=2, kick_stops=[1.5], scan=[1.0, 2.0], a_init=3, a_bo=2, n_rep=0, top_k=1,
    b_tp=(0.5, 1.5), b_tm=(MIN_STOP, 2.0), b_init=3, b_bo=2, refs={"ours_4p5_0p5": (1.0, 0.4)},
    enforce_decisions=False)
EVAL_COLS = ["ep", "part", "stage", "name", "t_plus", "t_minus", "jitter", "peak_rpm", "period", "duty",
             "x_budget", "x_out", "p_motor", "r", "cells", "cells_early", "t_early", "drift", "ok", "wall_h", "tag"]


# --------------------------------------------------------------------------- #
# Search boxes and the Gaussian process
# --------------------------------------------------------------------------- #
def feasible(tp, tm):
    return tp > 0 and MEAN * (tp + tm) / tp <= PEAK_CAP + 1e-9


class Box:
    """Unit-square coordinates: linear in burst, sqrt in stop (resolves short stops)."""

    def __init__(self, tp, tm):
        self.tp, self.tm = (float(tp[0]), float(tp[1])), (float(tm[0]), float(tm[1]))

    def to_unit(self, tp, tm):
        a, b = math.sqrt(self.tm[0]), math.sqrt(self.tm[1])
        return np.array([(tp - self.tp[0]) / max(self.tp[1] - self.tp[0], 1e-9),
                         (math.sqrt(max(tm, 0.0)) - a) / max(b - a, 1e-9)])

    def from_unit(self, u):
        a, b = math.sqrt(self.tm[0]), math.sqrt(self.tm[1])
        return (self.tp[0] + float(u[0]) * (self.tp[1] - self.tp[0]), (a + float(u[1]) * (b - a)) ** 2)

    def contains(self, tp, tm):
        return self.tp[0] - 1e-9 <= tp <= self.tp[1] + 1e-9 and self.tm[0] - 1e-9 <= tm <= self.tm[1] + 1e-9

    def candidates(self, rng, n_random=5000, n_grid=51):
        g = np.linspace(0.0, 1.0, n_grid)
        c = np.vstack([np.array([[a, b] for a in g for b in g]), rng.random((n_random, 2))])
        return c[np.array([feasible(*self.from_unit(u)) for u in c])]

    def space_filling(self, n, rng, avoid=()):
        pts, k = [], 0
        while len(pts) < n and k < 200000:
            k += 1
            tp, tm = self.from_unit(rng.random(2))
            tp, tm = round(tp, 2), round(tm, 2)
            u = self.to_unit(tp, tm)
            sep = 0.6 / math.sqrt(max(n, 1)) * (1.0 if k < 100000 else 0.3)
            if feasible(tp, tm) and tm >= MIN_STOP and all(
                    np.linalg.norm(u - self.to_unit(*q)) > sep for q in list(avoid) + pts):
                pts.append((tp, tm))
        return pts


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


def propose(box, done_X, done_y, pending_X, rng, min_dist=0.02):
    """Next point by expected improvement (pending points fantasized at the
    posterior mean). Returns (unit point, max EI) or (None, 0)."""
    gp = GP().fit(done_X, done_y)
    X_f = np.array(done_X)
    if len(pending_X):
        mu_p, _ = gp.predict(pending_X)
        X_f = np.vstack([done_X, pending_X])
        gp.fit(X_f, np.concatenate([done_y, mu_p]), refit=False)
    cand = box.candidates(rng)
    d = np.sqrt(((cand[:, None, :] - X_f[None, :, :]) ** 2).sum(-1)).min(1)
    cand = cand[d > min_dist]
    if not len(cand):
        return None, 0.0
    mu, sd = gp.predict(cand)
    best = float(np.max(done_y))
    z = (mu - best) / sd
    ei = (mu - best) * 0.5 * (1 + _erf(z / math.sqrt(2))) + sd * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    i = int(np.argmax(ei))
    return cand[i], float(ei[i])


# --------------------------------------------------------------------------- #
# Runs
# --------------------------------------------------------------------------- #
class Ctx:
    def __init__(self, cfg, tpls, results_dir, work_root, prm, seed):
        self.cfg, self.tpls, self.results_dir, self.work_root, self.prm = cfg, tpls, results_dir, work_root, prm
        self.lock = threading.Lock()
        self.rows = load_evals(results_dir)
        self.seed = seed
        # runs that were in flight when a previous job was cut off
        self.pending_file = os.path.join(results_dir, "pending.json")
        self.pending = {}
        if os.path.isfile(self.pending_file):
            done = {r["ep"] for r in self.rows}
            self.pending = {int(k): v for k, v in json.load(open(self.pending_file)).items() if int(k) not in done}
        self.next_ep = max([r["ep"] for r in self.rows] + list(self.pending), default=-1) + 1

    def set_pending(self, ep, entry):
        with self.lock:
            if entry is None:
                self.pending.pop(ep, None)
            else:
                self.pending[ep] = entry
            tmp = self.pending_file + ".tmp"
            json.dump(self.pending, open(tmp, "w"))
            os.replace(tmp, self.pending_file)

    def take_ep(self):
        with self.lock:
            ep = self.next_ep
            self.next_ep += 1
            return ep

    def find(self, part, stage, tp, tm, jitter=0.0):
        for r in list(self.rows):
            if (r["part"] == part and r["stage"] == stage and abs(r["t_plus"] - tp) < 1e-6
                    and abs(r["t_minus"] - tm) < 1e-6 and abs(r["jitter"] - jitter) < 1e-6):
                return r
        return None

    def good(self, part, stages):
        return [r for r in list(self.rows) if r["part"] == part and r["stage"] in stages
                and r["ok"] and np.isfinite(r["x_budget"])]


def kick_tag(mult):
    return f"kick_{mult:g}tnu".replace(".", "p")


def make_run(ep, tp, tm, jitter=0.0):
    mean = MEAN + jitter
    const = tm < MIN_STOP
    T = 4.5 if const else tp + tm
    return dict(exp="bo", nu_tag="nu1", nu_f=1.0, stop=0.0 if const else float(tm), w_lo=0.0,
                w_hi=mean if const else mean * T / tp, mean=mean, rep=0, run_s=4.5 if const else float(tp),
                period=float(T), tag=f"ep{ep:04d}", kind="wave")


def kick_run(cfg, stop, tag):
    T = cfg["run_s"] + stop
    return dict(exp="bo", nu_tag="nu1", nu_f=1.0, stop=0.0, w_lo=0.0, w_hi=MEAN, mean=MEAN, rep=0,
                run_s=cfg["run_s"], period=T, tag=tag, kind="kick", kick_stop=stop,
                pulse_w_hi=MEAN * T / cfg["run_s"])


def load_evals(results_dir):
    p = os.path.join(results_dir, "evaluations.csv")
    rows = []
    if os.path.isfile(p):
        for r in csv.DictReader(open(p)):
            for k in r:
                if k not in ("part", "stage", "name", "tag", "ok"):
                    try:
                        r[k] = float(r[k])
                    except ValueError:
                        r[k] = float("nan")
            r["ok"] = r["ok"] == "True"
            r["ep"] = int(r["ep"])
            rows.append(r)
    return rows


def evaluate(ctx, part, stage, name, tp, tm, jitter=0.0, ep=None):
    """One run. ep given = a run that was in flight when the last job was cut
    off: continue it from its last saved time instead of starting again."""
    resumed = ep is not None
    if not resumed:
        ep = ctx.take_ep()
    run = make_run(ep, tp, tm, jitter)
    final = os.path.join(ctx.results_dir, "runs", run["tag"])
    if not resumed:
        shutil.rmtree(final, ignore_errors=True)
        shutil.rmtree(os.path.join(ctx.work_root, "runs", run["tag"]), ignore_errors=True)
        ctx.set_pending(ep, dict(part=part, stage=stage, name=name, t_plus=tp, t_minus=tm, jitter=jitter))
    res = M.run_episode(run, ctx.cfg, ctx.tpls, ctx.results_dir, ctx.work_root, resumed)
    if resumed and not res["ok"]:
        # the cut-off can land mid-save and leave a broken restart point: start this run again
        print(f"  [{part}] ep{ep:04d} could not be continued; starting it again", flush=True)
        shutil.rmtree(final, ignore_errors=True)
        shutil.rmtree(os.path.join(ctx.work_root, "runs", run["tag"]), ignore_errors=True)
        res = M.run_episode(run, ctx.cfg, ctx.tpls, ctx.results_dir, ctx.work_root, False)
    ce, te = FS.early_cells(run, ctx.cfg, final)
    row = dict(ep=ep, part=part, stage=stage, name=name, t_plus=tp, t_minus=tm, jitter=jitter,
               peak_rpm=run["w_hi"], period=run["period"], duty=1.0 if run["stop"] == 0 else tp / (tp + tm),
               x_budget=res["x_budget"], x_out=res["x_out"], p_motor=res["p_motor"], r=res["r"],
               cells=res["nvort_burst"], cells_early=ce, t_early=te, drift=res["drift"], ok=bool(res["ok"]),
               wall_h=res.get("wall_h", float("nan")), tag=run["tag"])
    with ctx.lock:
        p = os.path.join(ctx.results_dir, "evaluations.csv")
        new = not os.path.isfile(p)
        with open(p, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=EVAL_COLS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        ctx.rows.append(row)
    ctx.set_pending(ep, None)
    if os.path.abspath(ctx.work_root) != os.path.abspath(ctx.results_dir):
        shutil.rmtree(os.path.join(ctx.work_root, "runs", run["tag"]), ignore_errors=True)
    print(f"  [{part} {stage:5s}] ep{ep:04d} T+ {tp:5.2f} T- {tm:5.2f} peak {run['w_hi']:6.0f}  "
          f"X {row['x_budget']:.4f}  P {row['p_motor']:.2f} W  cells {row['cells']:.0f}  ok={row['ok']}", flush=True)
    return row


def drain(ctx, ex, part):
    """Finish the runs of this part that a previous job left in flight."""
    todo = [(ep, e) for ep, e in sorted(ctx.pending.items()) if e["part"] == part]
    if todo:
        print(f"  [{part}] continuing {len(todo)} runs left in flight by the previous job", flush=True)
    futs = [ex.submit(evaluate, ctx, part, e["stage"], e["name"], e["t_plus"], e["t_minus"], e["jitter"], ep)
            for ep, e in todo]
    for f in futs:
        f.result()


def run_points(ctx, ex, part, stage, points):
    """Run every (name, tp, tm, jitter) not already in evaluations.csv; wait for all."""
    futs = [ex.submit(evaluate, ctx, part, stage, n, tp, tm, j) for n, tp, tm, j in points
            if ctx.find(part, stage, tp, tm, j) is None]
    for f in futs:
        f.result()


def bo_loop(ctx, ex, part, box, n_bo, workers, fit_stages, ei_stop, tag):
    """Asynchronous Bayesian optimization inside `box`."""
    rng = np.random.default_rng(ctx.seed + (1 if part == "A" else 2) + 100 * len(ctx.good(part, ("bo",))))
    pending = {}
    stopped = False
    while True:
        n_done = len([r for r in list(ctx.rows) if r["part"] == part and r["stage"] == "bo"])
        while not stopped and len(pending) < workers and n_done + len(pending) < n_bo:
            good = ctx.good(part, fit_stages)
            X = np.array([box.to_unit(r["t_plus"], r["t_minus"]) for r in good])
            y = np.array([r["x_budget"] for r in good])
            if len(y) < 3:
                stopped = True
                print(f"  [{tag}] fewer than 3 usable runs; search skipped", flush=True)
                break
            pend = np.array([box.to_unit(v[0], v[1]) for v in pending.values()]).reshape(-1, 2)
            u, ei = propose(box, X, y, pend, rng)
            if u is None or (ei_stop is not None and ei < ei_stop and n_done + len(pending) >= 3):
                stopped = True
                print(f"  [{tag}] search stops after {n_done + len(pending)} guided runs: largest expected "
                      f"improvement {ei:.5f} is below the noise", flush=True)
                break
            tp, tm = box.from_unit(u)
            tp, tm = round(tp, 3), round(tm, 3)
            pending[ex.submit(evaluate, ctx, part, "bo", "", tp, tm, 0.0)] = (tp, tm)
        if not pending:
            return
        done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
        for f in done:
            pending.pop(f)
            f.result()


# --------------------------------------------------------------------------- #
# Part A: the procedure
# --------------------------------------------------------------------------- #
def kick_measure(ctx, tag):
    cfg = ctx.cfg
    d = os.path.join(ctx.results_dir, "runs", tag)
    m = M.read_mech(d) if os.path.isdir(d) else None
    if m is None or m["t"][-1] < cfg["episode"] - 1e-6:
        return None
    run = json.load(open(os.path.join(d, "run.json")))
    T = run["period"]
    ts = cfg["episode"] - T * round((cfg["episode"] - cfg["e5_switch"]) / T)
    t, n = m["t"], m["nVort"]
    pre = (t > max(ts - 10, 0.2 * ts)) & (t < ts - 0.2)
    base = float(np.median(n[pre])) if pre.any() else float(n[0])
    after = t > ts + run["kick_stop"] + 0.5
    early = after & (t < ts + run["kick_stop"] + 8)
    peak = float(np.max(n[early])) if early.any() else base
    above = after & (n > base + 0.5)
    back = float(t[above][-1] - ts) if above.any() else 0.0
    return dict(tag=tag, stop=run["kick_stop"], cells_before=base, cells_peak_after=peak,
                adds_cells=bool(peak > base + 0.5), merge_back_s=back,
                still_elevated_at_end=bool(above.any() and t[above][-1] > cfg["episode"] - 1.0))


def procedure_state(ctx):
    """Everything Part A has decided so far, recomputed from finished runs."""
    prm, st = ctx.prm, dict(stopped=None)
    base = ctx.good("A", ("base",))
    if len(base) < min(2, prm["n_base"]):
        return st
    xs = [r["x_budget"] for r in base]
    st.update(x0=float(np.mean(xs)), sigma=max(float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0, 5e-4),
              cells0=float(np.median([r["cells"] for r in base])),
              cells0_early=float(np.nanmedian([r["cells_early"] for r in base])))
    kicks = [k for k in (kick_measure(ctx, kick_tag(s)) for s in prm["kick_stops"]) if k]
    st["kicks"] = kicks
    if not kicks:
        return st
    adding = [k for k in kicks if k["adds_cells"]]
    if not adding and len(kicks) < len(prm["kick_stops"]):
        return st                                         # the longer kick has not run yet
    if not adding and prm["enforce_decisions"]:
        st["stopped"] = "A2: no restart added Taylor cells -> keep constant rotation"
        return st
    k = adding[0] if adding else kicks[-1]
    t_m = max(k["merge_back_s"], 3.0)                     # floor: cells gone almost at once
    st.update(t_m=t_m, t_m_is_lower_bound=bool(k["still_elevated_at_end"]),
              scan_burst=round(min(max(t_m / 3.0, 1.0), 8.0), 2))
    feas = [s for s in prm["scan"] if feasible(st["scan_burst"], round(s * T_VISC, 3))]
    scan = [ctx.find("A", "scan", st["scan_burst"], round(s * T_VISC, 3)) for s in feas]
    scan = [r for r in scan if r is not None]
    st["scan"] = [dict(stop=r["t_minus"], x=r["x_budget"], cells=r["cells"], ok=r["ok"]) for r in scan]
    if len(scan) < len(feas):
        return st
    ok = [r for r in scan if r["ok"] and np.isfinite(r["x_budget"])]
    if not ok:
        st["stopped"] = "A3: every stop-scan run failed"
        return st
    best = max(ok, key=lambda r: r["x_budget"])
    st.update(s_star=best["t_minus"], scan_gain=best["x_budget"] - st["x0"])
    if st["scan_gain"] <= 3 * st["sigma"] and prm["enforce_decisions"]:
        st["stopped"] = "A3: no stop length beat constant rotation by 3 sigma -> keep constant rotation"
        return st
    tp_lo, tp_hi = max(0.5, t_m / 10.0), min(max(t_m / 2.0, 1.5), 12.0)
    st["box"] = dict(tp=(round(tp_lo, 3), round(tp_hi, 3)),
                     tm=(round(max(st["s_star"] / 2.0, MIN_STOP), 3), round(2.0 * st["s_star"], 3)))
    return st


def ensure_kick(ctx, mult):
    tag = kick_tag(mult)
    if not os.path.isfile(os.path.join(ctx.results_dir, "runs", tag, "COMPLETE")):
        M.run_episode(kick_run(ctx.cfg, mult * T_VISC, tag), ctx.cfg, ctx.tpls, ctx.results_dir, ctx.work_root, True)


def part_a(ctx, workers):
    prm = ctx.prm
    with ThreadPoolExecutor(max_workers=workers) as ex:
        kf = ex.submit(ensure_kick, ctx, prm["kick_stops"][0])          # A2 alongside A1
        drain(ctx, ex, "A")
        run_points(ctx, ex, "A", "base", [("constant", 4.5, 0.0, j) for j in ([0.0] + JITTER)[:prm["n_base"]]])
        kf.result()
        st = procedure_state(ctx)
        if "t_m" not in st and st["stopped"] is None and len(prm["kick_stops"]) > 1:
            ensure_kick(ctx, prm["kick_stops"][1])
            st = procedure_state(ctx)
        if st["stopped"] or "t_m" not in st:
            print(f"  [A] {st['stopped'] or 'kick not measurable; procedure cannot continue'}", flush=True)
            return
        print(f"  [A] baseline X0 = {st['x0']:.4f}, sigma = {st['sigma']:.4f}, cells {st['cells0']:.0f}; "
              f"kick merge-back t_m = {st['t_m']:.1f} s -> scan bursts {st['scan_burst']:.2f} s", flush=True)
        run_points(ctx, ex, "A", "scan", [(f"scan_{s:g}tnu", st["scan_burst"], round(s * T_VISC, 3), 0.0)
                                          for s in prm["scan"] if feasible(st["scan_burst"], round(s * T_VISC, 3))])
        st = procedure_state(ctx)
        if st["stopped"] or "box" not in st:
            print(f"  [A] {st['stopped'] or 'stop scan incomplete'}", flush=True)
            return
        box = Box(st["box"]["tp"], st["box"]["tm"])
        print(f"  [A] best stop s* = {st['s_star']:.2f} s (gain {st['scan_gain']:+.4f}); search box: burst "
              f"{box.tp[0]:.2f}-{box.tp[1]:.2f} s, stop {box.tm[0]:.2f}-{box.tm[1]:.2f} s", flush=True)
        init = box.space_filling(prm["a_init"], np.random.default_rng(ctx.seed + 11))
        run_points(ctx, ex, "A", "init", [("", tp, tm, 0.0) for tp, tm in init])
        bo_loop(ctx, ex, "A", box, prm["a_bo"], workers, ("scan", "init", "bo"), st["sigma"], "A")
        if prm["n_rep"] > 0:
            run_points(ctx, ex, "A", "rep", [(f"rep_of_ep{t['ep']:04d}", t["t_plus"], t["t_minus"], j)
                                             for t in a_top(ctx, box) for j in JITTER[:prm["n_rep"]]])


def a_top(ctx, box):
    """Top schedules of Part A by GP mean. Schedules already replicated stay in
    the list, so a restart does not pick a different top three."""
    good = sorted(ctx.good("A", ("scan", "init", "bo")), key=lambda r: r["ep"])
    if not good:
        return []
    done = {r["name"] for r in list(ctx.rows) if r["part"] == "A" and r["stage"] == "rep"}
    fixed = [r for r in good if f"rep_of_ep{r['ep']:04d}" in done]
    X = np.array([box.to_unit(r["t_plus"], r["t_minus"]) for r in good])
    mu, _ = GP().fit(X, np.array([r["x_budget"] for r in good])).predict(X)
    rest = [good[i] for i in np.argsort(-mu) if good[i] not in fixed]
    return (fixed + rest)[:max(ctx.prm["top_k"], len(fixed))]


def a_winner(ctx, st):
    """Winner = highest mean over the original run and its replicates."""
    if "box" not in st:
        return None
    best = None
    for t in a_top(ctx, Box(st["box"]["tp"], st["box"]["tm"])):
        xs = [t["x_budget"]] + [r["x_budget"] for r in ctx.good("A", ("rep",))
                                if r["name"] == f"rep_of_ep{t['ep']:04d}"]
        c = dict(t_plus=t["t_plus"], t_minus=t["t_minus"], x=float(np.mean(xs)), n=len(xs),
                 sd=float(np.std(xs, ddof=1)) if len(xs) > 1 else float("nan"), p_motor=t["p_motor"],
                 peak_rpm=t["peak_rpm"], cells=t["cells"], ep=t["ep"])
        if best is None or c["x"] > best["x"]:
            best = c
    return best


# --------------------------------------------------------------------------- #
# Part B: the audit
# --------------------------------------------------------------------------- #
def part_b(ctx, workers):
    prm = ctx.prm
    box = Box(prm["b_tp"], prm["b_tm"])
    with ThreadPoolExecutor(max_workers=workers) as ex:
        drain(ctx, ex, "B")
        refs = [(n, tp, tm) for n, (tp, tm) in prm["refs"].items() if feasible(tp, tm)]
        init = box.space_filling(prm["b_init"], np.random.default_rng(ctx.seed + 22),
                                 avoid=[(tp, tm) for _, tp, tm in refs if box.contains(tp, tm)])
        futs = [ex.submit(evaluate, ctx, "B", "ref", n, tp, tm, 0.0) for n, tp, tm in refs
                if ctx.find("B", "ref", tp, tm) is None]
        futs += [ex.submit(evaluate, ctx, "B", "init", "", tp, tm, 0.0) for tp, tm in init
                 if ctx.find("B", "init", tp, tm) is None]
        for f in futs:
            f.result()
        bo_loop(ctx, ex, "B", box, prm["b_bo"], workers, ("ref", "init", "bo"), None, "B")


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def analyze(ctx):
    prm, rd = ctx.prm, ctx.results_dir
    st = procedure_state(ctx)
    if "x0" not in st:
        print("baseline not finished; nothing to report yet")
        return
    sig, x0 = st["sigma"], st["x0"]
    win = a_winner(ctx, st)
    n_a = len([r for r in ctx.rows if r["part"] == "A"]) + len(st.get("kicks", []))
    boxB = Box(prm["b_tp"], prm["b_tm"])
    b_good = sorted(ctx.good("B", ("ref", "init", "bo")), key=lambda r: r["ep"])
    rep = dict(conditions="shortened LG replica: axis-side outlet, D 1e-9, mean 500 rpm, peak <= 2500 rpm",
               viscous_time_s=T_VISC, part_a=dict(state=st, winner=win, runs=n_a), part_b=None, comparison={})
    b_best = gp = None
    if len(b_good) >= 4:
        X = np.array([boxB.to_unit(r["t_plus"], r["t_minus"]) for r in b_good])
        y = np.array([r["x_budget"] for r in b_good])
        gp = GP().fit(X, y)
        cand = boxB.candidates(np.random.default_rng(0))
        mu, sd = gp.predict(cand)
        i = int(np.argmax(mu))
        tp_o, tm_o = boxB.from_unit(cand[i])
        b_best = max(b_good, key=lambda r: r["x_budget"])
        n_to = int(np.argmax(np.maximum.accumulate(y) >= b_best["x_budget"] - 2 * sig)) + 1
        refs = {r["name"]: {k: r[k] for k in ("t_plus", "t_minus", "x_budget", "p_motor", "peak_rpm", "cells")}
                for r in b_good if r["stage"] == "ref"}
        rep["part_b"] = dict(runs=len([r for r in ctx.rows if r["part"] == "B"]), n_ok=len(b_good),
                             gp_optimum=dict(t_plus=tp_o, t_minus=tm_o, x=float(mu[i]), sd=float(sd[i])),
                             best_observed={k: b_best[k] for k in ("ep", "t_plus", "t_minus", "x_budget", "p_motor",
                                                                   "peak_rpm", "cells")},
                             runs_to_within_2sigma_of_best=n_to, references=refs)
        c = rep["comparison"]
        if win:
            c["winner_minus_audit_best"] = win["x"] - b_best["x_budget"]
            c["procedure_found_optimum"] = bool(win["x"] >= b_best["x_budget"] - 3 * sig)
            c["runs_procedure"] = n_a
            c["runs_audit_needed"] = n_to
            c["audit_best_inside_procedure_box"] = bool(
                Box(st["box"]["tp"], st["box"]["tm"]).contains(b_best["t_plus"], b_best["t_minus"]))
            for n, v in refs.items():
                c[f"winner_minus_{n}"] = win["x"] - v["x_budget"]
            if "lg_opt_D20_T30" in refs:
                c["winner_beats_lg_optimum"] = bool(win["x"] - refs["lg_opt_D20_T30"]["x_budget"] > 3 * sig)
        c["audit_best_minus_constant"] = b_best["x_budget"] - x0
        for n, v in refs.items():
            c[f"audit_best_minus_{n}"] = b_best["x_budget"] - v["x_budget"]
    # screen: logged for every square-wave run of both parts
    scr = [r for r in ctx.rows if r["ok"] and r["t_minus"] >= MIN_STOP and np.isfinite(r["cells_early"])
           and np.isfinite(r["x_budget"]) and r["stage"] != "rep"]
    if scr and np.isfinite(st.get("cells0_early", np.nan)):
        drop = [r for r in scr if r["cells_early"] <= st["cells0_early"] + 0.5]
        keep = [r for r in scr if r["cells_early"] > st["cells0_early"] + 0.5]
        top = max(r["x_budget"] for r in scr)
        ep_len = ctx.cfg["episode"]
        rep["screen"] = dict(
            runs=len(scr), would_abandon=len(drop), baseline_cells_early=st["cells0_early"],
            best_abandoned_x=max((r["x_budget"] for r in drop), default=None),
            best_kept_x=max((r["x_budget"] for r in keep), default=None),
            abandons_a_schedule_within_3sigma_of_best=bool(any(r["x_budget"] >= top - 3 * sig for r in drop)),
            sim_time_saved_fraction=float(sum(1 - min(r["t_early"], ep_len) / ep_len for r in drop) / len(scr)))
    json.dump(rep, open(os.path.join(rd, "method_report.json"), "w"), indent=2, default=float)

    print(f"\nPART A (procedure): baseline X0 = {x0:.4f}, sigma = {sig:.4f}, {n_a} runs")
    if st["stopped"]:
        print(f"  procedure stopped: {st['stopped']}")
    if win:
        print(f"  winner: T+ {win['t_plus']:.2f} s, T- {win['t_minus']:.2f} s, peak {win['peak_rpm']:.0f} rpm, "
              f"X = {win['x']:.4f} (n = {win['n']}), gain over constant {win['x'] - x0:+.4f}, P = {win['p_motor']:.2f} W")
    if b_best:
        pb = rep["part_b"]
        print(f"PART B (audit): {pb['n_ok']} runs; best observed T+ {b_best['t_plus']:.2f} T- {b_best['t_minus']:.2f} "
              f"X = {b_best['x_budget']:.4f}; reached within 2 sigma after {pb['runs_to_within_2sigma_of_best']} runs")
        for n, v in pb["references"].items():
            print(f"  {n:16s} X = {v['x_budget']:.4f}  P = {v['p_motor']:5.2f} W  peak {v['peak_rpm']:5.0f}")
        for k, v in rep["comparison"].items():
            print(f"  {k}: {v if isinstance(v, (bool, int)) else f'{v:+.4f}'}")
    if "screen" in rep:
        s_ = rep["screen"]
        print(f"SCREEN: would abandon {s_['would_abandon']} of {s_['runs']} runs; abandons a near-best schedule: "
              f"{s_['abandons_a_schedule_within_3sigma_of_best']}")
    extras = []
    if win:
        extras.append(f"--extra procedure_winner:{win['t_plus']:.2f}:{win['t_minus']:.2f}")
    if b_best and not (win and abs(win["t_plus"] - b_best["t_plus"]) + abs(win["t_minus"] - b_best["t_minus"]) < 0.05):
        extras.append(f"--extra audit_best:{b_best['t_plus']:.2f}:{b_best['t_minus']:.2f}")
    if extras:
        open(os.path.join(rd, "CONFIRM.txt"), "w").write(
            "Full-height confirmation on the LG replica (run from taylorCouetteGym/; on Carya add the\n"
            "same --extra flags to the python line of run_carya_lg_replica.slurm and sbatch it):\n\n"
            "python3 experiments/frontier/lg_replica.py --resume --work_root experiments/frontier/_work_lg "
            + " ".join(extras) + "\n")
        print("confirmation command written to CONFIRM.txt")

    # ---- figure -----------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    a0 = ax[0]

    def yv(tm):
        return boxB.to_unit(boxB.tp[0], tm)[1]

    if gp is not None:
        g = np.linspace(0, 1, 80)
        G = np.array([[a, b] for b in g for a in g])
        mg, _ = gp.predict(G)
        Z = np.where([feasible(*boxB.from_unit(u)) for u in G], mg, np.nan).reshape(80, 80)
        cs = a0.contourf(boxB.tp[0] + g * (boxB.tp[1] - boxB.tp[0]), g, Z, 22, cmap="viridis")
        fig.colorbar(cs, ax=a0, label="conversion (audit GP mean)")
    a0.scatter([r["t_plus"] for r in b_good], [yv(r["t_minus"]) for r in b_good], c="w", s=10,
               edgecolors="k", linewidths=0.4, label="audit runs")
    a_sq = [r for r in ctx.good("A", ("scan", "init", "bo")) if r["t_minus"] >= MIN_STOP]
    a0.scatter([r["t_plus"] for r in a_sq], [yv(r["t_minus"]) for r in a_sq], c="#ff7f0e", s=14, edgecolors="k",
               linewidths=0.4, label="procedure runs")
    if "box" in st:
        b = st["box"]
        a0.plot([b["tp"][0], b["tp"][1], b["tp"][1], b["tp"][0], b["tp"][0]],
                [yv(b["tm"][0]), yv(b["tm"][0]), yv(b["tm"][1]), yv(b["tm"][1]), yv(b["tm"][0])],
                "-", color="#ff7f0e", lw=1.5, label="procedure search box")
    mk = {"lg_opt_D20_T30": "s", "lg_min_D80_T5": "v", "ours_4p5_0p5": "D"}
    for n, (tp, tm) in prm["refs"].items():
        a0.plot(tp, yv(tm), mk.get(n, "o"), color="#c8102e", ms=8, mec="w", label=n)
    if win:
        a0.plot(win["t_plus"], yv(win["t_minus"]), "*", color="gold", ms=17, mec="k", label="procedure winner")
    if b_best:
        a0.plot(b_best["t_plus"], yv(b_best["t_minus"]), "P", color="w", ms=10, mec="k", label="audit best")
    ticks = [t for t in (0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 26) if boxB.tm[0] <= t <= boxB.tm[1]]
    a0.set_yticks([yv(t) for t in ticks])
    a0.set_yticklabels([f"{t:g}" for t in ticks])
    a0.set_xlabel("burst length [s]")
    a0.set_ylabel("stop length [s]")
    a0.legend(fontsize=6, loc="upper left")
    a0.set_title("where each search looked", fontsize=9)
    for part, col, lab in (("A", "#ff7f0e", "procedure (Part A)"), ("B", "#1f77b4", "audit (Part B)")):
        rr = sorted([r for r in ctx.rows if r["part"] == part and r["ok"] and np.isfinite(r["x_budget"])
                     and r["stage"] != "rep"], key=lambda r: r["ep"])
        if rr:
            ax[1].plot(range(1, len(rr) + 1), np.maximum.accumulate([r["x_budget"] for r in rr]), "-", color=col, label=lab)
    ax[1].axhline(x0, ls=":", color="k", lw=1)
    ax[1].set_xlabel("runs used")
    ax[1].set_ylabel("best conversion so far (dotted: constant 500 rpm)")
    ax[1].legend(fontsize=8)
    ax[1].set_title("how fast each search got there", fontsize=9)
    allg = [r for r in ctx.rows if r["ok"] and np.isfinite(r["x_budget"])]
    ax[2].scatter([r["p_motor"] for r in allg], [r["x_budget"] for r in allg], s=12, c="#999999")
    for r in b_good:
        if r["stage"] == "ref":
            ax[2].plot(r["p_motor"], r["x_budget"], mk.get(r["name"], "o"), color="#c8102e", ms=8, mec="w", label=r["name"])
    if win:
        ax[2].plot(win["p_motor"], win["x"], "*", color="gold", ms=16, mec="k", label="procedure winner")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("mean motor power [W]")
    ax[2].set_ylabel("conversion")
    ax[2].legend(fontsize=7)
    ax[2].set_title("every schedule tried", fontsize=9)
    for a_ in ax[1:]:
        a_.grid(True, alpha=0.3)
    fig.suptitle("Box 1 procedure vs unrestricted search, shortened LG replica, mean 500 rpm", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(rd, "method_summary.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--fast", action="store_true", help="one pressure-velocity pass per step (about 2x faster)")
    ap.add_argument("--resume", action="store_true", help="(always on: evaluations.csv is reloaded)")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--part", choices=["A", "B", "both"], default="both")
    ap.add_argument("--workers", type=int, default=None, help="total; Part A gets 10 of them, Part B the rest")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results_dir", default=None)
    ap.add_argument("--work_root", default=None)
    args = ap.parse_args()

    FS.FAST = args.fast
    M.D_MOL = LG.D_LG
    M.MEAN_RPM = MEAN                           # warm-up speed
    cfg = dict(M.SMOKE if args.smoke else M.FULL)
    prm = dict(SMOKE_P if args.smoke else P)
    workers = args.workers or (6 if args.smoke else 44)
    results_dir = args.results_dir or os.path.join(RESULTS_ROOT, "smoke_lg_method" if args.smoke else "lg_method")
    os.makedirs(results_dir, exist_ok=True)
    if args.analyze_only:
        analyze(Ctx(cfg, {}, results_dir, results_dir, prm, args.seed))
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
    ctx = Ctx(cfg, tpls, results_dir, work_root, prm, args.seed)
    both = args.part == "both"
    wa = min(10, max(2, workers // 2)) if both else workers
    wb = max(1, workers - wa) if both else workers
    print(f"Box 1 procedure under LG conditions -> {results_dir}\n  shortened LG replica, D = {M.D_MOL:g}, mean "
          f"{MEAN:g} rpm, {cfg['episode']:g} s runs; {len(ctx.rows)} runs already finished; templates ready "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    errs = []

    def guarded(fn, w):
        try:
            fn(ctx, w)
        except Exception as e:                   # report it and let the other part finish
            traceback.print_exc()
            errs.append(e)

    jobs = ([(part_a, wa)] if args.part in ("A", "both") else []) + ([(part_b, wb)] if args.part in ("B", "both") else [])
    threads = [threading.Thread(target=guarded, args=j) for j in jobs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"\nfinished in {(time.time() - t0) / 3600:.2f} h", flush=True)
    analyze(ctx)
    if errs:
        sys.exit(f"{len(errs)} part(s) raised an error; see the traceback above")


if __name__ == "__main__":
    main()
