#!/bin/bash
# =====================================================================
# Carya: CAMPAIGN 2 -- conversion frontier on the TALL reactor
# (experiments/frontier/frontier_sweep.py --reactor tall; paper draft Dec 2026).
#
# 12 runs on the tall mesh (full_tc_grad_case blockMesh, Gamma = 30, 16,650
# cells) with the short case's numerics and logging, same protocol as
# Campaign 1 scaled to the 130 s residence time: warmed 130 s at constant
# 300 rpm, 390 s run, score the last 130 s, maxCo 0.9, wall-budget conversion,
# cell counts.
#   constant   200 300 333 500 700 rpm                                  (5)
#   pulsed     4.5 s bursts + 0.5 s stops at mean 200 300 500;
#              0.25 s and 1.0 s stops at mean 300                       (5)
#   replicates constant 300 and pulsed 300/0.5 s, mean +0.5 rpm         (2)
#
# COST (extrapolated from a 6 s local test, 4 min of wall time per simulated
# second at 300 rpm, and Carya running ~3x slower than that workstation):
# about 1 day for the warm-up, then ~3 days for a 300 rpm run and about a week
# for 700 rpm. One walltime is NOT enough for the fast runs.
#
# RESUME: the cases run on PERSISTENT disk (experiments/frontier/_work_tall,
# git-ignored), so a resubmit continues every unfinished run from its last
# saved time folder (one every 65 s of reactor time) and skips the warm-up.
# Just resubmit this file until the log says "all runs done".
#
# Submit FROM taylorCouetteGym/ (paths are $SLURM_SUBMIT_DIR-relative):
#     mkdir -p experiments/frontier/logs
#     sbatch experiments/frontier/run_carya_frontier_tall.slurm
# Monitor: tail -f experiments/frontier/logs/frontier_tall_*.out
# Partial results any time:
#     python3 experiments/frontier/frontier_sweep.py --reactor tall --analyze-only
# =====================================================================

#SBATCH -J frontier_tall
#SBATCH -o experiments/frontier/logs/%x_%j.out
#SBATCH -e experiments/frontier/logs/%x_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 13                     # 12 workers + main thread
#SBATCH --mem=24G
#SBATCH -t 48:0:0
#SBATCH --mail-type=ALL
#SBATCH --mail-user=bascomisaiah@gmail.com

set -euo pipefail

OPENFOAM_MODULE="OpenFOAM/v2506-foss-2025b"
set +u; module purge; module load "$OPENFOAM_MODULE"; source "$FOAM_BASH"; set -u
unset PYTHONPATH PYTHONHOME
PYTHON=/project/mwang/ibascom/envs/tc/bin/python

cd "$SLURM_SUBMIT_DIR"
mkdir -p experiments/frontier/logs

# AUTO-CONTINUE: queue a follow-up copy of this job that starts ONLY if this one
# is cut off by the walltime (or fails), and continues where it stopped. If this
# job finishes normally the follow-up is cancelled by Slurm. At most 12 links of 48 h, so
# a real error cannot resubmit forever. To stop the chain: scancel the follow-up.
CHAIN=${CHAIN:-0}
if [ "$CHAIN" -lt 12 ]; then
    sbatch --dependency=afternotok:"$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
           --export=ALL,CHAIN=$((CHAIN + 1)) experiments/frontier/run_carya_frontier_tall.slurm \
        && echo "queued follow-up link $((CHAIN + 1)) (runs only if this job is cut off)"
fi
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
WORK_ROOT=experiments/frontier/_work_tall

echo "=== FRONTIER (tall): host=$(hostname) cores=${SLURM_CPUS_PER_TASK:-?} work=$WORK_ROOT ==="
"$PYTHON" experiments/frontier/frontier_sweep.py --reactor tall \
    --work_root "$WORK_ROOT" \
    --results_dir experiments/frontier/results/tall \
    --workers 12 \
    --resume
echo "=== frontier (tall) done -> experiments/frontier/results/tall ==="
