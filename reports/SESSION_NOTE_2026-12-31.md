# Status note for a new session (written 2026-12-31)

This note is for a Claude session starting on Isaiah's laptop with no memory of
the work done on his desktop. Read it before doing anything, then check it
against the files it points to: results may have landed since it was written.

## The project in three sentences

Isaiah Bascom (undergraduate; advisor Min Wang; co-author Yuhe Wang) is writing a
paper on how to schedule the rotation of a catalytic-wall Taylor-Couette reactor
so that conversion is highest for a given mean speed. The reactor is simulated in
OpenFOAM; schedules were found with reinforcement learning (TD3) and Bayesian
optimization. The draft is `reports/paper_draft_2026-12/main.tex` (rebuild with
`latexmk -pdf main.tex`).

## Working rules Isaiah has set

- Never `git commit` or `git push` unless he asks for that specific commit.
  Staging with `git add` and suggesting a message is the limit.
- Simulations run on the UH Carya cluster from
  `/project/mwang/ibascom/taylor-couette-td3`. Code and results move through
  GitHub only (commit and push on one side, pull on the other). Submit jobs with
  `sbatch` only from inside `taylorCouetteGym/`.
- The laptop probably has no OpenFOAM. The desktop does; local test runs were
  done there.
- He wants plain, definite statements: what was measured, what was not, and what
  follows. Say when a number is an estimate.
- Only one RL version (duty_v3) appears in the paper.

## Where everything is

| What | Path |
|---|---|
| Paper draft, figures, bibliography | `reports/paper_draft_2026-12/` |
| Campaign scripts, job files, run sheet | `taylorCouetteGym/experiments/frontier/` (start with its `README.md`) |
| Campaign results | `taylorCouetteGym/experiments/frontier/results/{short,tall,finite_rate,lg_replica,lg_method}/` |
| Simulation engine the campaigns import | `taylorCouetteGym/experiments/mechanism/mechanism_sweep.py` |

Each results folder has a `*_report.json` and a `*_table.csv`. Read those rather
than trusting the numbers below if they disagree.

## What the December campaigns found

Conversion values are wall-budget conversion over the last residence time.
Run-to-run noise is about 0.002 unless stated.

**Campaign 1, short reactor (finished).** Constant rotation has two steady states
above about 400 rpm: started from the settled 300 rpm flow it keeps 4 Taylor
cells; started from rest it gets 6 and a higher conversion. Against the better
constant start, the best pulsed schedule gains +0.013 at 100 rpm, +0.035 at 150,
+0.043 at 200, +0.039 at 300, +0.021 at 400, +0.012 at 500, and nothing at 700.

**Campaign 2, tall reactor (main runs finished).** Pulsed against constant:
+0.109 at 200 rpm, +0.130 at 300 rpm (0.779 to 0.909, replicated), +0.072 at
500 rpm. These constants were started from the 300 rpm flow. Three from-rest
constant runs (200, 300, 500 rpm) were submitted on 2026-12-28 and should be
finished; they are needed before the tall gains can be quoted, especially at
500 rpm.

**Campaign 3, finite-rate wall (finished, already in the draft).** Pulsing gains
11-13% when the wall reaction is fast (Damkohler number 64, 635, infinite) and
nothing at Damkohler number 6. See Table `tab:finite_rate`.

**Campaign 4, replica of Lopez-Guajardo's reactor at full height (finished).**
At 500 rpm mean with their outlet: constant 0.349, their optimum (6 s burst,
24 s stop) 0.567, their worst region (4 s burst, 1 s stop) 0.522, our schedule
(0.5 s stop) 0.496. Their published values are 0.422, 0.572 and about 0.33. With
our side outlet and everything else the same, their optimum scores 0.292 and
loses to constant (0.346). So the outlet position decides which kind of schedule
wins. This explains the disagreement with their paper.

**Campaign 5, the Box 1 procedure on the shortened replica (finished).** The
procedure did not find the best schedule. Its winner (6.75 s burst, 3.72 s stop)
scored 0.169, below Lopez-Guajardo's optimum (0.186). An unrestricted Bayesian
search found stops of 20-25 s scoring 0.22-0.25, with its fitted optimum near
0.21. Three causes:

1. The stop scan was still improving at its longest stop (1.9 s) and the
   procedure has no rule to extend it; the search range was then capped at 3.8 s.
2. The cell count was 6 for every schedule, so the vortex-count mechanism that
   steps 2-3 rely on is not what produces the gain in this geometry.
3. The cell-count screen would have discarded the best schedule.

Caution: the long-stop runs are noisy (about 0.03 between near-identical
schedules) because a 130 s run holds only four 30 s cycles and one is scored. The
best stop is at the 26 s limit of the search, so the optimum may be longer.

## Still running on Carya when this was written

The LG replica job is running two schedules at full height: `procedure_winner`
(6.75 s / 3.72 s) and `audit_best` (7.86 s / 25.03 s). Expected finish January
1-2. Jobs continue themselves every 48 hours, so an empty `squeue -u $USER`
means finished. To bring results back, on Carya:

```bash
cd /project/mwang/ibascom/taylor-couette-td3
git add taylorCouetteGym/experiments/frontier/results/tall \
        taylorCouetteGym/experiments/frontier/results/lg_replica
git commit -m "tall from-rest baselines; LG full-height confirmation"
git push
```

Then `git pull` on the laptop.

## Open decisions (Isaiah's, not settled)

1. **What to do about Box 1.** Either revise the procedure (extend the stop scan
   while it is improving; make the cell-count steps optional) and rerun it on the
   replica, saying plainly that it was revised after failing; or report it as it
   happened: works on the side-outlet reactor, fails when the outlet changes. The
   desktop session recommended revising, rerunning, and reporting both attempts.
2. **What the paper's main takeaway is now.** Box 1 was going to be it. The
   outlet-geometry finding and the frontier may now carry the paper. This should
   be discussed with Min Wang before much more writing.

## State of the draft

- 13 `\needexp{...}` markers remain, naming Campaigns 1, 2, 4 and 5. The data to
  fill the Campaign 1, 4 and 5 markers now exists; Campaign 2 waits on the
  from-rest baselines.
- The limits section still says pulsing lost to constant rotation at 100 rpm on
  the short reactor. Campaign 1 shows a small gain there (+0.013). Fix it with
  the other Campaign 1 numbers.
- Box 1 in the draft describes the procedure as it was run in Campaign 5. Do not
  present it as validated.
- The abstract and contributions were written before these results and overstate
  the procedure.
- Several entries in `references.bib` are flagged VERIFY.

## Unknowns worth stating

- Why constant 333 rpm on the short reactor scores below constant 300 rpm
  (0.334 against 0.345, both starts, both 4 cells).
- Why the replica's constant value (0.349) is below Lopez-Guajardo's (0.422) and
  why their worst region is not bad in the replica.
- What mechanism makes long stops win with the axis-side outlet.
