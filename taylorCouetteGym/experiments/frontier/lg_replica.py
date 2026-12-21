#!/usr/bin/env python3
"""CAMPAIGN 4 -- Lopez-Guajardo conditions: validate, then apply the method.

Lopez-Guajardo et al. (Chem. Eng. J. 489, 2024, 151174) report that at a mean
speed of 500 rpm a 20 % duty, 30 s period square wave gives 57.2 % conversion
against 42.2 % for constant rotation. Our tall side-outlet reactor ranks those
two schedules the other way round. This campaign removes, one at a time, the
differences between their model and ours that we are able to remove, and then
applies our method (short full stops, stop length scanned) under their
conditions.

WHAT IS MATCHED TO THEIR MODEL (paper + author emails, June 2026)
  geometry      r_i 25.4 mm, r_o 31.75 mm, H 190.5 mm, 2-D axisymmetric
  fluid         nu = 1.0753e-5 m^2/s (rho 930, mu 0.01)
  diffusivity   D = 1e-9 m^2/s  -> Sc ~ 1e4 (the paper's Sc ~ 1e5 is a misprint)
  flow          100 mL/min, c0 = 50, perfect-sink outer wall
  run           320 s from rest (u = 0), waveforms with 0.05 s ramps
  schedules     constant 300 / 500 / 800 rpm; D = 20 %, T = 30 s; D = 80 %, T = 5 s

WHAT CANNOT BE MATCHED FROM THE PAPER (ask the authors, see README)
  * the inlet/outlet manifold dimensions. Their Fig. 2b/8 show the flow leaving
    toward the axis underneath the inner cylinder. Geometry "ax" here models
    that as a radial channel of height d below the cylinder with the outlet at
    r = r_i / 2 and a stationary floor and ceiling. The inlet stays our
    fully developed annular inflow on the top face.
  * their stabilisation (artificial diffusion), which they call "crucial".
  * the initial concentration field and the averaging window of "average
    output conversion". We pre-fill at c0 and report three windows.

GEOMETRIES
  ax   axis-side outlet (the Lopez-Guajardo-like outlet described above)
  so   our 0.42 mm side-outlet slit on the same tall mesh (control: same
       protocol, only the outlet differs)

RUNS (10), all at maxCo 0.9 with the mechanism engine's logging
  ax   constant 300, 500, 800          (their Fig. 5: 0.26, 0.422, 0.64)
  ax   D20 / T30 at mean 500           (their optimum, 0.572)
  ax   D80 / T5  at mean 500           (their worst region, about 0.33)
  ax   4.5 s bursts + 0.25 s and 0.5 s full stops at mean 500   (our method)
  so   constant 500, D20 / T30, D80 / T5

OUTPUTS (results/lg_replica/)
  lg_table.csv, lg_report.json, lg_replica.png

USAGE (from taylorCouetteGym/, OpenFOAM on PATH)
    python3 experiments/frontier/lg_replica.py --list
    python3 experiments/frontier/lg_replica.py --smoke
    python3 experiments/frontier/lg_replica.py --resume --work_root experiments/frontier/_work_lg
    python3 experiments/frontier/lg_replica.py --analyze-only
Carya: sbatch experiments/frontier/run_carya_lg_replica.slurm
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
_spec = importlib.util.spec_from_file_location("frontier_sweep", os.path.join(HERE, "frontier_sweep.py"))
FS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FS)
M, F = FS.M, FS.M.F
RPM = M.RPM

RESULTS_ROOT = os.path.join(HERE, "results")
D_LG = 1e-9
CFG = dict(episode=320.0, warm=0.0, window=130.0, write=10.0)

# geometry (m)
RI, RO = 0.0254, 0.03175
Z_BOT, Z_TOP = -0.01905, 0.17145          # same column as full_tc_grad_case
NR, GRADING = 37, 0.0459982
NZ = 450
H_STUB, NZ_STUB = 0.00635, 15             # outlet channel below the cylinder
R_OUT, NR_STUB = 0.0127, 30               # outlet at r_i / 2

# (label, geometry, mean rpm, burst s, stop s, Lopez-Guajardo value or None)
RUNS = [
    ("c0300", "ax", 300, 0.0, 0.0, 0.26),
    ("c0500", "ax", 500, 0.0, 0.0, 0.422),
    ("c0800", "ax", 800, 0.0, 0.0, 0.64),
    ("lgopt_D20_T30", "ax", 500, 6.0, 24.0, 0.572),
    ("lgmin_D80_T5", "ax", 500, 4.0, 1.0, 0.33),
    ("ours_s0p25", "ax", 500, 4.5, 0.25, None),
    ("ours_s0p50", "ax", 500, 4.5, 0.5, None),
    ("c0500", "so", 500, 0.0, 0.0, 0.422),
    ("lgopt_D20_T30", "so", 500, 6.0, 24.0, 0.572),
    ("lgmin_D80_T5", "so", 500, 4.0, 1.0, 0.33),
]
SMOKE_RUNS = [
    ("c0500", "ax", 500, 0.0, 0.0, None),
    ("pulse", "ax", 500, 1.0, 0.4, None),
    ("c0500", "so", 500, 0.0, 0.0, None),
]


def make_run(label, geom, mean, burst, stop, lg):
    T = (burst + stop) if stop > 0 else 4.5
    w_hi = mean if stop == 0 else mean * T / burst
    return dict(exp="lg", nu_tag=geom, geom=geom, nu_f=1.0, stop=float(stop), w_lo=0.0, w_hi=float(w_hi),
                mean=float(mean), rep=0, run_s=float(burst if stop > 0 else 4.5), period=float(T),
                tag=f"{geom}_{label}", label=label, kind="wave", lg=lg,
                duty=1.0 if stop == 0 else burst / T)


EXTRA = []                                  # (label, geom, mean, burst, stop, None), from --extra


def all_runs(smoke=False):
    return [make_run(*r) for r in (SMOKE_RUNS if smoke else RUNS + EXTRA)]


# --------------------------------------------------------------------------- #
# Mesh for the axis-side outlet
# --------------------------------------------------------------------------- #
def ax_block_mesh(z_top=Z_TOP, nz=NZ):
    ca, sa = math.cos(math.radians(2.5)), math.sin(math.radians(2.5))
    radii = [R_OUT, RI, RO]
    zs = [Z_BOT - H_STUB, Z_BOT, z_top]
    idx, verts = {}, []
    for iz, z in enumerate(zs):
        for ir, r in enumerate(radii):
            if (ir, iz) == (0, 2):          # no block reaches r_out at the top
                continue
            for side, sg in (("m", -1), ("p", +1)):
                idx[(ir, iz, side)] = len(verts)
                verts.append(f"    ({r * ca:.10f} {sg * r * sa:.10f} {z:.10f})")

    def hexa(ir, iz):                       # radial span ir..ir+1, axial span iz..iz+1
        v = [idx[(ir, iz, "m")], idx[(ir + 1, iz, "m")], idx[(ir + 1, iz, "p")], idx[(ir, iz, "p")],
             idx[(ir, iz + 1, "m")], idx[(ir + 1, iz + 1, "m")], idx[(ir + 1, iz + 1, "p")], idx[(ir, iz + 1, "p")]]
        return "hex (" + " ".join(map(str, v)) + ")"

    def rface(ir, iz):                      # cylindrical face at radius ir, axial span iz..iz+1
        return f"({idx[(ir, iz, 'm')]} {idx[(ir, iz, 'p')]} {idx[(ir, iz + 1, 'p')]} {idx[(ir, iz + 1, 'm')]})"

    def zface(ir, iz):                      # horizontal face at level iz, radial span ir..ir+1
        return f"({idx[(ir, iz, 'm')]} {idx[(ir + 1, iz, 'm')]} {idx[(ir + 1, iz, 'p')]} {idx[(ir, iz, 'p')]})"

    def wface(ir, iz, side):                # wedge face
        return (f"({idx[(ir, iz, side)]} {idx[(ir + 1, iz, side)]} "
                f"{idx[(ir + 1, iz + 1, side)]} {idx[(ir, iz + 1, side)]})")

    arcs = [f"    arc {idx[(ir, iz, 'm')]} {idx[(ir, iz, 'p')]} ({r:.10f} 0 {z:.10f})"
            for iz, z in enumerate(zs) for ir, r in enumerate(radii) if (ir, iz) != (0, 2)]
    blocks = [(0, 0), (1, 0), (1, 1)]       # outlet channel, corner under the gap, reactor column
    cells = {(0, 0): f"({NR_STUB} 1 {NZ_STUB}) simpleGrading (1 1 1)",
             (1, 0): f"({NR} 1 {NZ_STUB}) simpleGrading ({GRADING} 1 1)",
             (1, 1): f"({NR} 1 {nz}) simpleGrading ({GRADING} 1 1)"}

    def patch(name, typ, faces):
        return f"    {name}\n    {{\n        type {typ};\n        faces\n        (\n" + \
            "".join(f"            {f}\n" for f in faces) + "        );\n    }\n"

    body = ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class dictionary;\n    object blockMeshDict;\n}\n"
            "// Generated by experiments/frontier/lg_replica.py: tall reactor column plus a radial\n"
            "// outlet channel under the inner cylinder (Lopez-Guajardo-like axis-side outlet).\n"
            "// The outlet patch keeps the name side_outlet so the logging functions find it.\n"
            "convertToMeters 1;\n\nvertices\n(\n" + "\n".join(verts) + "\n);\n\nblocks\n(\n" +
            "".join(f"    {hexa(*b)} {cells[b]}\n" for b in blocks) + ");\n\nedges\n(\n" + "\n".join(arcs) +
            "\n);\n\nboundary\n(\n" +
            patch("inner_wall", "wall", [rface(1, 1)]) +
            patch("outer_wall", "wall", [rface(2, 1)]) +
            patch("side_outlet", "patch", [rface(0, 0)]) +
            patch("inlet", "patch", [zface(1, 2)]) +
            patch("bottom", "wall", [zface(0, 0), zface(1, 0), rface(2, 0), zface(0, 1)]) +
            patch("front", "wedge", [wface(*b, "m") for b in blocks]) +
            patch("back", "wedge", [wface(*b, "p") for b in blocks]) +
            ");\n\nmergePatchPairs\n(\n);\n")
    return body


def source_case(geom, root, height="tall"):
    """Short case (numerics, BCs, logging) + the geometry's mesh. height "short"
    gives the Gamma = 6 search model (38.1 mm column, 90 axial cells)."""
    src = os.path.join(root, "source")
    okf = os.path.join(src, "MESH_OK")
    if os.path.isfile(okf):
        return src
    if os.path.isdir(src):
        shutil.rmtree(src)
    shutil.copytree(os.path.join(FS.CASES, "side_outlet_case_sc1075_graded"), src)
    F.clean_run_artifacts(src)
    bmd = os.path.join(src, "system", "blockMeshDict")
    if geom == "ax" and height == "short":
        open(bmd, "w").write(ax_block_mesh(z_top=Z_BOT + 0.0381, nz=90))
    elif geom == "ax":
        open(bmd, "w").write(ax_block_mesh())
    elif height == "short":
        pass                                    # the short case's own side-outlet mesh
    else:
        shutil.copy2(os.path.join(FS.CASES, "full_tc_grad_case", "system", "blockMeshDict"), bmd)
    rc = 0
    if not (geom != "ax" and height == "short"):
        shutil.rmtree(os.path.join(src, "constant", "polyMesh"), ignore_errors=True)
        with open(os.path.join(src, "log.blockMesh"), "w") as lf:
            rc = subprocess.run(["blockMesh"], cwd=src, stdout=lf, stderr=subprocess.STDOUT).returncode
    with open(os.path.join(src, "log.checkMesh"), "w") as lf:
        rc2 = subprocess.run(["checkMesh"], cwd=src, stdout=lf, stderr=subprocess.STDOUT).returncode
    if rc != 0 or rc2 != 0 or "Mesh OK" not in open(os.path.join(src, "log.checkMesh")).read():
        raise RuntimeError(f"mesh failed for {geom}; see {src}/log.blockMesh, log.checkMesh")
    open(okf, "w").write("ok\n")
    return src


def compiled_base(geom, tpl_root, height="tall"):
    root = os.path.join(tpl_root, geom)
    os.makedirs(root, exist_ok=True)
    M.BASE_CASE = source_case(geom, root, height)   # sequential: prepare_base reads the module global
    return root, FS.prepare_base(root)


def rest_template(geom, tpl_root):
    """Compiled base for this geometry at D = 1e-9, started from rest."""
    root, base = compiled_base(geom, tpl_root)
    dst = os.path.join(root, "rest")
    okf = os.path.join(dst, "WARM_OK.json")
    if not os.path.isfile(okf):
        if os.path.isdir(dst):
            shutil.rmtree(dst)
        shutil.copytree(base, dst)
        os.remove(os.path.join(dst, "COMPILED_OK"))
        json.dump(dict(start="rest", geom=geom, D=M.D_MOL), open(okf, "w"))
    return dst


# --------------------------------------------------------------------------- #
def windows(run, cfg, case):
    """Outlet and wall-budget conversion over three averaging windows."""
    m = M.read_mech(case)
    out = {}
    if m is None:
        return out
    t, ep = m["t"], cfg["episode"]
    T = run["period"]
    n130 = max(1, int(round(cfg["window"] / T))) * T if run["stop"] > 0 else cfg["window"]
    nlast = max(T, 30.0) if run["stop"] > 0 else 30.0
    for name, a in (("all", max(t[0], 0.0)), ("last130", ep - n130), ("last30", ep - nlast)):
        if t[-1] < ep - 1e-6 or a < t[0] - 1e-9:
            continue
        inflow = M._integral(t, m["inAdv"] + m["inDiff"], a, ep)
        wall = M._integral(t, m["wall"], a, ep)
        dinv = float(np.interp(ep, t, m["inv"]) - np.interp(a, t, m["inv"]))
        out[f"xout_{name}"] = M._mean(t, m["xOut"], a, ep)
        out[f"xbud_{name}"] = (wall + dinv) / inflow
        out[f"xwall_{name}"] = wall / inflow
    return out


def short_vs_full(rows, results_dir):
    """Does the shortened LG replica (Campaign 5, lg_method.py) rank schedules the
    way the full-height replica does? Matches axis-outlet, mean-500 schedules by
    burst and stop length."""
    p = os.path.join(os.path.dirname(os.path.abspath(results_dir)), "lg_method", "evaluations.csv")
    if not os.path.isfile(p):
        return None
    short = {}
    for r in csv.DictReader(open(p)):
        try:
            if r["ok"] == "True" and r["stage"] != "rep":
                key = (round(float(r["t_plus"]), 2) if float(r["t_minus"]) > 0 else 0.0, round(float(r["t_minus"]), 2))
                short.setdefault(key, []).append(float(r["x_budget"]))
        except (KeyError, ValueError):
            continue
    pairs = []
    for r in rows:
        if r["geom"] != "ax" or r["mean"] != 500 or "xbud_last130" not in r:
            continue
        key = (round(r["run_s"], 2) if r["stop"] > 0 else 0.0, round(r["stop"], 2))
        if key in short:
            pairs.append(dict(label=r["label"], x_short=float(np.mean(short[key])), x_full=r["xbud_last130"]))
    if len(pairs) < 3:
        return dict(n=len(pairs), pairs=pairs)
    rho = FS._spearman(np.array([q["x_short"] for q in pairs]), np.array([q["x_full"] for q in pairs]))
    best_s = max(pairs, key=lambda q: q["x_short"])["label"]
    best_f = max(pairs, key=lambda q: q["x_full"])["label"]
    print(f"\nshortened vs full LG replica, {len(pairs)} schedules: rank correlation {rho:.2f}; "
          f"best on shortened = {best_s}, best at full height = {best_f}")
    for q in sorted(pairs, key=lambda q: -q["x_full"]):
        print(f"  {q['label']:22s} shortened {q['x_short']:.4f}   full {q['x_full']:.4f}")
    return dict(n=len(pairs), spearman=rho, best_short=best_s, best_full=best_f, same_best=best_s == best_f, pairs=pairs)


def analyze(results_dir, cfg, smoke=False):
    rows = []
    for run in all_runs(smoke):
        final = os.path.join(results_dir, "runs", run["tag"])
        if not os.path.isdir(final):
            continue
        res = M.metrics(run, cfg, final)
        if not res["complete"]:
            print(f"  (incomplete) {run['tag']}: reached t = {res['reached_t']:.1f} s")
            continue
        res.update(windows(run, cfg, final))
        rows.append(res)
    if not rows:
        print("no completed runs yet")
        return
    cols = ["tag", "geom", "label", "mean", "duty", "period", "w_hi", "p_motor", "lg",
            "xout_all", "xout_last130", "xout_last30", "xbud_all", "xbud_last130", "xbud_last30",
            "xwall_last130", "nvort_burst", "closure", "ok"]
    with open(os.path.join(results_dir, "lg_table.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'run':22s} {'peak':>6s} {'P [W]':>6s} {'LG':>6s} | {'outlet X: all':>13s} {'last130':>8s} {'last30':>7s} | "
          f"{'budget X last130':>16s}")
    for r in rows:
        lg = f"{r['lg']:.3f}" if r.get("lg") else "   -"
        print(f"{r['tag']:22s} {r['w_hi']:6.0f} {r['p_motor']:6.2f} {lg:>6s} | {r.get('xout_all', np.nan):13.4f} "
              f"{r.get('xout_last130', np.nan):8.4f} {r.get('xout_last30', np.nan):7.4f} | "
              f"{r.get('xbud_last130', np.nan):16.4f}")
    rep = dict(D=D_LG, episode=cfg["episode"], geometries={})
    for g in ("ax", "so"):
        G = {r["label"]: r for r in rows if r["geom"] == g}
        if "c0500" not in G:
            continue
        e = dict()
        for key in ("xout_all", "xout_last130", "xbud_last130"):
            c = G["c0500"].get(key, np.nan)
            e[key] = {lab: dict(x=r.get(key), minus_constant_500=r.get(key, np.nan) - c)
                      for lab, r in G.items() if r["mean"] == 500}
            order = sorted((lab for lab in e[key]), key=lambda lab: -e[key][lab]["x"])
            e[key]["ranking"] = order
        e["lg_ranking"] = ["lgopt_D20_T30", "c0500", "lgmin_D80_T5"]
        e["reproduces_lg_ranking"] = bool(
            all(l in G for l in e["lg_ranking"])
            and G["lgopt_D20_T30"]["xout_last130"] > G["c0500"]["xout_last130"] > G["lgmin_D80_T5"]["xout_last130"])
        rep["geometries"][g] = e
        print(f"\n[{g}] ranking at mean 500 (outlet, last 130 s): " + " > ".join(e["xout_last130"]["ranking"]) +
              f"   | reproduces LG ranking: {e['reproduces_lg_ranking']}")
    rep["short_vs_full"] = short_vs_full(rows, results_dir)
    json.dump(rep, open(os.path.join(results_dir, "lg_report.json"), "w"), indent=2, default=float)

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    col = {"ax": "#c8102e", "so": "#1f77b4"}
    lab_g = {"ax": "axis-side outlet", "so": "side-outlet slit"}
    for g in ("ax", "so"):
        C = sorted((r for r in rows if r["geom"] == g and r["stop"] == 0), key=lambda r: r["mean"])
        if C:
            ax[0].plot([r["mean"] for r in C], [r["xout_last130"] for r in C], "-o", color=col[g], label=f"ours, {lab_g[g]}")
    ax[0].plot([300, 500, 800], [0.26, 0.422, 0.64], "--k", marker="s", mfc="none", label="Lopez-Guajardo Fig. 5")
    ax[0].set_xlabel("constant speed [rpm]")
    ax[0].set_ylabel("outlet conversion (last 130 s)")
    ax[0].legend(fontsize=8)
    P = [r for r in rows if r["mean"] == 500]
    labs = sorted({r["label"] for r in P}, key=lambda l: [x[0] for x in RUNS + SMOKE_RUNS + EXTRA].index(l))
    xs = np.arange(len(labs))
    for k, g in enumerate(("ax", "so")):
        v = [next((r["xout_last130"] for r in P if r["geom"] == g and r["label"] == l), np.nan) for l in labs]
        ax[1].bar(xs + (k - 1) * 0.27, v, 0.27, color=col[g], label=f"ours, {lab_g[g]}")
    lgv = [next((r["lg"] or np.nan for r in P if r["label"] == l), np.nan) for l in labs]
    ax[1].bar(xs + 0.27, lgv, 0.27, color="#bbbbbb", label="Lopez-Guajardo")
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(labs, rotation=20, fontsize=7)
    ax[1].set_ylabel("outlet conversion (last 130 s)")
    ax[1].set_title("mean 500 rpm", fontsize=9)
    ax[1].legend(fontsize=7)
    for r in P:
        if r["geom"] != "ax":
            continue
        m = M.read_mech(os.path.join(results_dir, "runs", r["tag"]))
        n = max(1, int(round(r["period"] / 0.02))) if r["stop"] > 0 else 50
        y = np.convolve(m["xOut"], np.ones(n) / n, mode="same")
        ax[2].plot(m["t"][n:-n], y[n:-n], label=r["label"])
    ax[2].set_xlabel("time [s]")
    ax[2].set_ylabel("outlet conversion (period average)")
    ax[2].set_title("axis-side outlet, mean 500 rpm", fontsize=9)
    ax[2].legend(fontsize=7)
    for a_ in ax:
        a_.grid(True, alpha=0.3)
    fig.suptitle("Lopez-Guajardo conditions (Sc 1e4, 320 s from rest): our solver vs their published values", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, "lg_replica.png"), dpi=160)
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
    ap.add_argument("--extra", action="append", default=[], metavar="LABEL:BURST:STOP",
                    help="add a mean-500 schedule on the axis-side outlet, e.g. bo_opt:3.2:0.6 "
                         "(the confirmation run for lg_method.py); repeatable")
    args = ap.parse_args()
    for e in args.extra:
        lab, b, s_ = e.split(":")
        EXTRA.append((lab, "ax", 500, float(b), float(s_), None))

    FS.FAST = args.fast
    M.D_MOL = D_LG
    cfg = dict(M.SMOKE if args.smoke else dict(M.FULL, **CFG))
    results_dir = args.results_dir or os.path.join(RESULTS_ROOT, "smoke_lg_replica" if args.smoke else "lg_replica")
    runs = all_runs(args.smoke)
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        runs = [r for r in runs if r["tag"] in keep]
    if args.list:
        for r in runs:
            a, b = M.score_window(r, cfg)
            print(f"{r['tag']:22s} mean {r['mean']:5.0f}  burst {r['run_s'] if r['stop'] else 0:4.1f} s  stop {r['stop']:5.2f} s  "
                  f"peak {r['w_hi']:6.0f} rpm  window [{a:.1f}, {b:.0f}]  LG {r['lg']}")
        print(f"{len(runs)} runs, D = {D_LG:g} m^2/s (Sc = {M.NU0 / D_LG:.0f})")
        return
    os.makedirs(results_dir, exist_ok=True)
    if args.analyze_only:
        analyze(results_dir, cfg, args.smoke)
        return
    for app in ("pimpleFoam", "foamDictionary", "blockMesh", "checkMesh"):
        if shutil.which(app) is None:
            sys.exit(f"ERROR: {app} not on PATH (source the OpenFOAM bashrc).")
    work_root = args.work_root or results_dir
    tpl_root = os.path.join(work_root, "_templates")
    os.makedirs(tpl_root, exist_ok=True)
    t0 = time.time()
    tpls = {g: rest_template(g, tpl_root) for g in sorted({r["geom"] for r in runs})}
    print(f"LG conditions -> {results_dir}\n  {len(runs)} runs x {cfg['episode']:g} s from rest, D = {M.D_MOL:g}, "
          f"maxCo {M.MAXCO}; templates ready ({(time.time() - t0) / 60:.1f} min)\n", flush=True)
    runs.sort(key=lambda r: -r["w_hi"])
    with ThreadPoolExecutor(max_workers=args.workers or len(runs)) as ex:
        futs = [ex.submit(M.run_episode, r, cfg, tpls, results_dir, work_root, args.resume) for r in runs]
        for fut in as_completed(futs):
            fut.result()
    print(f"\nall runs done in {(time.time() - t0) / 3600:.2f} h", flush=True)
    analyze(results_dir, cfg, args.smoke)


if __name__ == "__main__":
    main()
