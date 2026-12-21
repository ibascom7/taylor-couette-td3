# Frontier campaigns (paper draft, Dec 2026)

Goal of the paper: a method for finding the rotation schedule that gives a
catalytic-wall Taylor-Couette reactor the most conversion for the least power
(or the lowest peak speed). These campaigns produce every headline number under
ONE protocol, replacing the mixed-protocol runs used in the first draft
(`reports/paper_draft_2026-12/`).

## Run sheet (Carya)

In the /home clone: commit and push `experiments/frontier/`. Then on Carya:

```bash
cd /project/mwang/ibascom/taylor-couette-td3      # your /project clone
git pull
cd taylorCouetteGym                                # sbatch ONLY from here
mkdir -p experiments/frontier/logs
sbatch experiments/frontier/run_carya_frontier_short.slurm   # Campaign 1, ~20 h
sbatch experiments/frontier/run_carya_finite_rate.slurm      # Campaign 3, ~8 h
sbatch experiments/frontier/run_carya_frontier_tall.slurm    # Campaign 2, days
sbatch experiments/frontier/run_carya_lg_replica.slurm       # Campaign 4, about a week
sbatch experiments/frontier/run_carya_lg_method.slurm        # Campaign 5, 3-5 days
```

After Campaign 5 finishes, `results/lg_method/CONFIRM.txt` gives `--extra` flags
(for example `--extra bo_opt:3.20:0.60`). Add them to the python line of
`run_carya_lg_replica.slurm` and submit it again: finished Campaign 4 runs are
skipped and only the search winner is run on the tall reactor.

Campaigns 2, 4 and possibly 5 outlive one walltime: when a job ends without printing
"all runs done", submit the same file again; it continues where it stopped.

Check progress or make the figures at any time (partial results are fine):

```bash
python3 experiments/frontier/frontier_sweep.py --analyze-only
python3 experiments/frontier/frontier_sweep.py --reactor tall --analyze-only
python3 experiments/frontier/finite_rate.py --analyze-only
python3 experiments/frontier/lg_replica.py --analyze-only
python3 experiments/frontier/lg_method.py --analyze-only
```

When a campaign finishes, commit `experiments/frontier/results/<name>/` on Carya
(tables, json, png) and pull it into the /home clone.

| Campaign | What | Script | Carya job | Cost | Status |
|---|---|---|---|---|---|
| 1 | Short-reactor frontier: constant vs pulsed at every mean speed, cell counts, early-cell screening test (47 runs) | `frontier_sweep.py` | `run_carya_frontier_short.slurm` | 1 node, 48 cores, ~18-20 h | built, smoke test passed 2026-12-21 |
| 2 | Tall-reactor frontier, same protocol scaled to the 130 s residence time (12 runs) | `frontier_sweep.py --reactor tall` | `run_carya_frontier_tall.slurm` | 13 cores, several days, resubmit to resume | built, see smoke log |
| 3 | Finite-rate wall reaction: where does the pulsing gain fade? (16 runs) | `finite_rate.py` | `run_carya_finite_rate.slurm` | 17 cores, ~8 h | built, see smoke log |
| 4 | Lopez-Guajardo conditions (Sc 1e4, 320 s from rest, mean 500, axis-side outlet vs our side outlet): validate against their published values, then apply our schedule (10 runs) | `lg_replica.py` | `run_carya_lg_replica.slurm` | 11 cores, about a week, resubmit to resume | built, see smoke log |
| 5 | Box 1 method under Lopez-Guajardo conditions: stop scan + kick + Bayesian optimization at mean 500 on the short axis-outlet model (~107 runs), winner confirmed on the tall reactor through Campaign 4 | `lg_method.py` | `run_carya_lg_method.slurm` | 46 cores, 3-5 days | built, see smoke log |
| - | Cell count as a screening signal, retrospective test on the 42 mechanism runs (no simulation) | `screening_retro.py` | none, runs in seconds | | done 2026-12-21 |

Smoke logs are in `logs/smoke_*.log`. The campaign scripts take `--list`, `--smoke`,
`--resume`, `--analyze-only`, `--only`, `--workers`, `--work_root`, `--results_dir`.

## Campaign 1 protocol

- Case `side_outlet_case_sc1075_graded` (Gamma = 6, Sc = 1075), maxCo 0.9.
- Start from the steady state under constant 300 rpm; run 130 s; score the last
  residence time (26 s, whole periods for pulsed runs).
- Primary metric: wall-budget conversion `x_budget` (immune to the outlet-cell
  jet); outlet conversion `x_out` reported alongside.
- Reuses `experiments/mechanism/mechanism_sweep.py` as a library (templates,
  waveform, the `mechClocks` function object, metrics). Nothing in that file is
  modified.

## Run

```bash
cd taylorCouetteGym
python3 experiments/frontier/frontier_sweep.py --list          # the 47 runs
python3 experiments/frontier/frontier_sweep.py --smoke         # ~15 min, real pimpleFoam
mkdir -p experiments/frontier/logs
sbatch experiments/frontier/run_carya_frontier_short.slurm     # Carya, FROM taylorCouetteGym/
python3 experiments/frontier/frontier_sweep.py --analyze-only  # any time, partial OK
```

## What the analysis answers

- `frontier.png`: conversion against motor power and against peak speed, constant
  vs pulsed (best stop at each mean). The paper's main figure for the short reactor.
- `frontier_report.json`:
  - `per_mean`: best stop, gain over constant at equal mean speed, power a constant
    schedule would need to match it, gain at equal peak speed.
  - `crossover`: the lowest mean speed where pulsing gives a significant gain.
  - `path_dependence`: constant rotation started from rest vs from the warmed state.
  - `screening`: whether Taylor cells added in the first 10-15 s predict the final gain.
  - `sigma`: noise floor from the jittered replicates.

## Campaign 2 (tall reactor)

- The tall case is built at run time from the short case plus
  `full_tc_grad_case/system/blockMeshDict`, so the two reactors differ only in mesh
  (same boundary conditions, schemes, logging function objects).
- Warm 130 s at constant 300 rpm, run 390 s, score the last 130 s.
- Runs take days. The job keeps its cases in `_work_tall/` (git-ignored, on the
  project disk) so a resubmitted job continues each run from its last saved time.

## Campaign 3 (finite-rate wall)

- First-order surface reaction `D dc/dn = -k c` through OpenFOAM's `mixed`
  condition with `valueFraction = k / (k + D/delta)`, `delta` = 12.5 um (wall face
  to cell centre). Exact for this mesh; no coded boundary condition.
- k = 1e-5, 1e-4, 1e-3 m/s and the perfect sink; each level has its own warm-up.
- `finite_rate.png`: conversion and pulsing gain against Damkohler number, and the
  stop-length scan at each level.

## Campaign 4 (Lopez-Guajardo conditions)

What our side-outlet model changed relative to theirs, and what this campaign undoes:

| | Lopez-Guajardo model | Our search model (short) | Our tall model | Campaign 4 |
|---|---|---|---|---|
| Height | 190.5 mm | 38.1 mm | 190.5 mm | 190.5 mm |
| Diffusivity (Sc) | 1e-9 (1e4), per author email | 1e-8 (1075) | 1e-8 (1075) | 1e-9 (1e4) |
| Outlet | toward the axis, under the inner cylinder | 0.42 mm slit at the base of the catalytic wall | same slit | both, side by side |
| Inlet | manifold above the inner cylinder | developed annular flow on the top face | same | same as ours |
| Mean speed | 500 rpm | 300 rpm | 300 and 500 | 500 |
| Start, length | from rest, 320 s | warmed, 130 s | from rest, 300 s | from rest, 320 s |
| Scoring | "average output conversion", window never stated | last 26 s | last 130 s | whole run, last 130 s, last 30 s all reported |
| Numerics | COMSOL finite elements with artificial diffusion ("crucial") | OpenFOAM finite volume, limited schemes, no added diffusion | same | same as ours |

Not reproducible from the paper: manifold dimensions, the stabilisation settings,
the initial concentration field, the averaging window. The axis-side outlet here is
a radial channel of height d under the cylinder with the outlet at r_i/2; these two
numbers are guesses from their Fig. 2b and Fig. 8.

Read-out: (1) do constant 300/500/800 land near their 0.26/0.42/0.64; (2) is the
ranking D20/T30 > constant > D80/T5 reproduced with either outlet; (3) does our
short-stop schedule beat constant 500 under their conditions.

## Screening test (cell count)

`screening_retro.py` asks whether the Taylor-cell count during the bursts of
cycles 2-3 (the first 15-23 s) ranks schedules the way their final conversion at
130 s does. On the existing mechanism runs the rank correlation is 0.81 at nominal
viscosity (19 runs), 0.73 at 2x (13) and 0.52 at 0.7x (10); conversion measured
over the same early window gives 0.54, -0.03 and 0.60. Keeping only schedules that
added cells early never discarded the best schedule. Campaign 1 repeats the test
across mean speeds.

## Campaign 5 (the method under Lopez-Guajardo conditions)

Purpose: (1) see where our short-stop schedule, found on the simplified model,
sits relative to the optimum under their conditions; (2) test whether the method
finds a schedule that beats their proposed best (20 % duty, 30 s period).

- Objective: conversion at a fixed mean of 500 rpm, peak capped at 2500 rpm
  (their criterion and their largest peak). Power is logged for every run.
- Search box: burst 1-8 s, stop 0-26 s. Constant rotation, their optimum, their
  worst region and our 4.5 s / 0.5 s schedule are all inside it and are evaluated
  first, together with the stop-length scan (Box 1 step 4a) and a kick run (4b).
- Search model: short reactor, axis-side outlet, Sc 1e4, warmed at constant 500,
  130 s per run, last residence time scored (Box 1 step 6).
- Confirmation: the winner, their optimum, their worst case, our schedule and
  constant rotation all run on the tall reactor for 320 s from rest (Campaign 4).
- Known weak point: their optimum has a 30 s period, longer than the short
  reactor's 26 s residence time, so the short model may misrank it. The
  tall-reactor runs decide.
- `method_report.json` states: the optimum, its margin over each reference
  schedule, whether it beats their optimum by more than three noise standard
  deviations, whether our schedule is within noise of the optimum, how many runs
  the search needed, and whether the optimum's stop length fell inside the step-4
  bounds.
