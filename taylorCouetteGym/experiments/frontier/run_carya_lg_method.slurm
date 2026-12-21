#!/bin/bash
# =====================================================================
# Carya: CAMPAIGN 5 -- the Box 1 method under Lopez-Guajardo conditions
# (experiments/frontier/lg_method.py; paper draft Dec 2026).
#
# Tests the Box 1 procedure in a second context: the SHORTENED Lopez-Guajardo
# replica (axis-side outlet, Sc 1e4), mean 500 rpm, peak <= 2500 rpm.
#   Part A  the procedure as written: baseline x3, kick, stop scan (6),
#           8 + up to 20 search runs in the mechanism-bounded box, 6 replicates
#   Part B  the audit: LG optimum, LG worst region, our 4.5/0.5 schedule,
#           30 space-filling + 40 Bayesian-optimization runs over burst 1-8 s,
#           stop 0.1-26 s (no mechanism), to mark Part A against
# About 120 runs, 44 at a time (10 for Part A, 34 for Part B). A calm run takes
# several hours; runs bursting to 2000-2500 rpm are several times slower.
# Expect 3-4 days (estimate).
#
# RESUME: every finished run is appended to
# experiments/frontier/results/lg_method/evaluations.csv, and runs in flight are
# listed in pending.json with their cases on persistent disk. A continued job
# first finishes those runs from their last saved time, then carries on.
#
# When it finishes, results/lg_method/CONFIRM.txt holds the command that
# confirms the winner on the tall reactor (Campaign 4 with --extra).
#
# Submit FROM taylorCouetteGym/:
#     mkdir -p experiments/frontier/logs
#     sbatch experiments/frontier/run_carya_lg_method.slurm
# =====================================================================

#SBATCH -J lg_method
#SBATCH -o experiments/frontier/logs/%x_%j.out
#SBATCH -e experiments/frontier/logs/%x_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 46
#SBATCH --mem=32G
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
           --export=ALL,CHAIN=$((CHAIN + 1)) experiments/frontier/run_carya_lg_method.slurm \
        && echo "queued follow-up link $((CHAIN + 1)) (runs only if this job is cut off)"
fi
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
WORK_ROOT=experiments/frontier/_work_lg_method      # persistent: unfinished runs continue after a cut-off

echo "=== LG METHOD: host=$(hostname) cores=${SLURM_CPUS_PER_TASK:-?} work=$WORK_ROOT ==="
"$PYTHON" experiments/frontier/lg_method.py \
    --work_root "$WORK_ROOT" \
    --results_dir experiments/frontier/results/lg_method \
    --workers 44 \
    --resume
echo "=== LG method done -> experiments/frontier/results/lg_method ==="
