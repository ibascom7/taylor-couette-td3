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
sbatch experiments/frontier/run_carya_lg_method.slurm        # Campaign 5, 3-4 days
```

After Campaign 5 finishes, `results/lg_method/CONFIRM.txt` gives `--extra` flags
(for example `--extra procedure_winner:3.20:0.60`). Add them to the python line of
`run_carya_lg_replica.slurm` and submit it again: finished Campaign 4 runs are
skipped and only the search winner is run on the tall reactor.

Campaigns 2, 4 and 5 run as a chain of 48-hour jobs. Each job queues a follow-up
copy of itself that starts only if the job is cut off, and continues from where
it stopped (up to 12 links). Runs save every 10 s of reactor time, so a cut-off
loses little. Campaign 5 lists its unfinished runs in
`results/lg_method/pending.json` and finishes them first in the next link.
Nothing to do by hand; `squeue -u $USER` shows the waiting follow-up, and
`scancel` on it stops the chain.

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
| 5 | Box 1 procedure tested on the shortened LG replica: Part A runs the procedure as written (~45 runs), Part B is an unrestricted search that serves as the answer key (~73 runs); winner confirmed at full height through Campaign 4 | `lg_method.py` | `run_carya_lg_method.slurm` | 46 cores, 3-4 days | built, see smoke log |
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

## Campaign 5 (the Box 1 procedure under Lopez-Guajardo conditions)

The procedure was prototyped on the side-outlet model. This is its test in a second
context. Everything runs on the SHORTENED LG replica (axis-side outlet, Sc 1e4,
mean 500 rpm, peak capped at 2500 rpm); the winner is confirmed at full height
through Campaign 4.

- **Part A, the procedure exactly as Box 1 states it** (about 45 runs): baseline
  three times, a kick, the stop scan, a search box set from the kick and the scan,
  8 space-filling + up to 20 Bayesian-optimization runs, replicates of the top three.
  It can stop early: if a restart adds no Taylor cells, or no stop length beats
  constant rotation by three noise standard deviations, it reports "keep constant".
- **Part B, the audit** (about 73 runs): an unrestricted search over burst 1-8 s and
  stop 0.1-26 s that ignores the mechanism, plus LG's optimum, LG's worst region
  and our 4.5 s / 0.5 s schedule. Its best is the answer key for Part A.
- **Cell-count screen**: logged on every run, not enforced. The report says how
  many runs it would have abandoned and whether any was a good schedule.
- `method_report.json` answers: did the procedure find the audit's optimum; how
  many runs each needed; does the winner beat LG's optimum; where does our old
  schedule sit; was the audit's best inside the procedure's box.
- Transfer to full height: the winner, LG's optimum, LG's worst, our two
  schedules and constant rotation are scored on both the shortened and the full
  LG replica, which gives a ranking check across six schedules.
- Known weak point: LG's optimum has a 30 s period, longer than the shortened
  reactor's 26 s residence time, so the shortened model may misjudge it; the
  full-height runs decide.
