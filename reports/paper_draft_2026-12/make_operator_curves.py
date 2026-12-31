#!/usr/bin/env python3
"""Preliminary operator curves (conversion vs motor power, conversion vs peak speed)
from EXISTING runs only. Mixed protocols, see caption notes in main.tex:
  tall reactor  : results_full_tc + endgame B/E (from rest, 300 s, last period / last 10 s)
  short reactor : warmed 60 s sweeps (last period) + endgame A BO optimum (warmed 130 s, last tau)
All at production Courant number 1.8 (outlet artifact inflates absolute X; rankings hold).
Run: python3 make_operator_curves.py   (from this folder; not needed on Overleaf)"""
import csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../taylorCouetteGym/experiments"))
MVC = os.path.join(ROOT, "modulation_vs_constant")
EG = os.path.join(ROOT, "endgame/results")

def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def fam(rows, mode):
    r = [x for x in rows if x["mode"] == mode]
    r.sort(key=lambda x: float(x["wb_rpm"]))
    return ([float(x["P_motor_W"]) for x in r], [float(x["peak_rpm"]) for x in r],
            [float(x["X_conv_lastperiod"]) for x in r], [float(x["wb_rpm"]) for x in r])

def first_csv(d):
    return os.path.join(d, sorted(f for f in os.listdir(d) if f.startswith("summary_table") and f.endswith(".csv"))[0])

tall = table(first_csv(os.path.join(MVC, "results_full_tc")))
short25 = table(first_csv(os.path.join(MVC, "results_warmed_T2p5_D80")))
short10 = table(first_csv(os.path.join(MVC, "results_warmed_T10_D80")))
B = {r["tag"]: r for r in table(os.path.join(EG, "B/summary_table.csv"))}
E = {r["tag"]: r for r in table(os.path.join(EG, "E/summary_table.csv"))}
A = json.load(open(os.path.join(EG, "A/summary.json")))

C_CONST, C_P1, C_P2, C_OPT, C_LG = "#444444", "#2a7fd4", "#8fbbe8", "#d62728", "#999999"

fig, ax = plt.subplots(2, 2, figsize=(10, 8))
rows_out = []

def plot_family(a_pow, a_peak, data, color, label, marker, ls="-"):
    P, pk, X, wb = data
    a_pow.plot(P, X, ls, color=color, marker=marker, label=label)
    a_peak.plot(pk, X, ls, color=color, marker=marker, label=label)
    for p, k, x, w in zip(P, pk, X, wb):
        rows_out.append((label, w, k, p, x))

# --- tall reactor
plot_family(ax[0, 0], ax[0, 1], fam(tall, "constant"), C_CONST, "constant (tall)", "o")
plot_family(ax[0, 0], ax[0, 1], fam(tall, "pulsed"), C_P1, "pulsed D=0.80, T=10 s (tall)", "s")
for tag, lab, col, mk in [("champ_D90_T5", "BO optimum D=0.90, T=5 s", C_OPT, "*"),
                          ("champ_D80_T2p5", "D=0.80, T=2.5 s", C_P2, "D")]:
    r = B[tag]
    for a, x in [(ax[0, 0], float(r["P_motor_W"])), (ax[0, 1], float(r["w_hi_rpm"]))]:
        a.plot(x, float(r["X_last10"]), mk, color=col, ms=14 if mk == "*" else 7, label=lab, zorder=5)
    rows_out.append((lab + " (tall)", float(r["mean_cmd_rpm"]), float(r["w_hi_rpm"]), float(r["P_motor_W"]), float(r["X_last10"])))
for tag, lab, mk in [("lg_opt_D20_T30_sc1075", "Lopez-Guajardo optimum D=0.20, T=30 s", "v"),
                     ("lg_min_D80_T5_sc1075", "Lopez-Guajardo local min D=0.80, T=5 s", "^")]:
    r = E[tag]
    for a, x in [(ax[0, 0], float(r["P_motor_W"])), (ax[0, 1], float(r["w_hi_rpm"]))]:
        a.plot(x, float(r["X_last10"]), mk, color=C_LG, ms=8, label=lab, zorder=4)
    rows_out.append((lab + " (tall)", float(r["mean_cmd_rpm"]), float(r["w_hi_rpm"]), float(r["P_motor_W"]), float(r["X_last10"])))

# --- short reactor (warmed)
plot_family(ax[1, 0], ax[1, 1], fam(short25, "constant"), C_CONST, "constant (short, warmed)", "o")
plot_family(ax[1, 0], ax[1, 1], fam(short25, "pulsed"), C_P1, "pulsed D=0.80, T=2.5 s", "s")
plot_family(ax[1, 0], ax[1, 1], fam(short10, "pulsed"), C_P2, "pulsed D=0.80, T=10 s", "D", ls="--")
ob = A["observed_best"]
for a, x in [(ax[1, 0], 3.727), (ax[1, 1], ob["w_hi_rpm"])]:
    a.plot(x, ob["X_last"], "*", color=C_OPT, ms=14, label="BO optimum (130 s protocol)", zorder=5)
rows_out.append(("BO optimum (short, 130 s protocol)", 300, ob["w_hi_rpm"], 3.727, ob["X_last"]))

for i, name in enumerate(["Tall reactor ($\\Gamma=30$), from rest, 300 s", "Short reactor ($\\Gamma=6$), warmed"]):
    ax[i, 0].set_xlabel("mean motor power [W]")
    ax[i, 1].set_xlabel("peak rotation speed [rpm]")
    ax[i, 1].set_xscale("log")
    for j in range(2):
        ax[i, j].set_ylabel("conversion")
        ax[i, j].set_title(name, fontsize=10)
        ax[i, j].grid(alpha=0.3)
    ax[i, 0].legend(fontsize=7, loc="lower right")
fig.suptitle("PRELIMINARY operator curves from existing runs (mixed protocols, Courant 1.8)", fontsize=11)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
fig.savefig(os.path.join(out, "operator_curves_prelim.png"), dpi=200)
with open(os.path.join(out, "operator_curves_prelim.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["series", "mean_rpm", "peak_rpm", "power_W", "conversion"]); w.writerows(rows_out)
print("wrote figures/operator_curves_prelim.png and .csv")
