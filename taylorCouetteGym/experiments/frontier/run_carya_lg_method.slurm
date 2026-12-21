#!/bin/bash
# =====================================================================
# Carya: CAMPAIGN 5 -- the Box 1 method under Lopez-Guajardo conditions
# (experiments/frontier/lg_method.py; paper draft Dec 2026).
#
# Finds the best square-wave schedule at mean 500 rpm (peak <= 2500 rpm) on
# the SHORT reactor with the axis-side outlet at Sc 1e4:
#   40 design points (constant, LG optimum, LG worst, our 4.5/0.5 schedule,
#   the stop-length scan, space-filling points) -> 60 Bayesian-optimization
#   points -> 6 replicates of the top 3, plus one "kick" run.
# 44 runs at a time. A calm run takes a few hours; runs that burst to
# 2000-2500 rpm are several times slower. Expect 3-5 days (estimate).
#
# RESUME: every finished run is appended to
# experiments/frontier/results/lg_method/evaluations.csv. Resubmitting this
# file reloads it and continues the budget; runs in flight when the job died
# are redone.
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
#SBATCH -t 160:0:0
#SBATCH --mail-type=ALL
#SBATCH --mail-user=bascomisaiah@gmail.com

set -euo pipefail

OPENFOAM_MODULE="OpenFOAM/v2506-foss-2025b"
set +u; module purge; module load "$OPENFOAM_MODULE"; source "$FOAM_BASH"; set -u
unset PYTHONPATH PYTHONHOME
PYTHON=/project/mwang/ibascom/envs/tc/bin/python

cd "$SLURM_SUBMIT_DIR"
mkdir -p experiments/frontier/logs
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
WORK_ROOT="${TMPDIR:-/tmp/$USER}/lg_method_work"

echo "=== LG METHOD: host=$(hostname) cores=${SLURM_CPUS_PER_TASK:-?} work=$WORK_ROOT ==="
"$PYTHON" experiments/frontier/lg_method.py \
    --work_root "$WORK_ROOT" \
    --results_dir experiments/frontier/results/lg_method \
    --workers 44 \
    --resume
echo "=== LG method done -> experiments/frontier/results/lg_method ==="
