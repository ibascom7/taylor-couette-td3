#!/bin/bash
# =====================================================================
# Carya: CAMPAIGN 3 -- finite-rate wall reaction
# (experiments/frontier/finite_rate.py; paper draft Dec 2026).
#
# Does the pulsing gain survive when the catalyst is not infinitely fast?
# 16 runs on the short reactor, Campaign 1 protocol (warmed, 130 s, last 26 s,
# maxCo 0.9): wall rate constant k = 1e-5, 1e-4, 1e-3 m/s and the perfect sink
# (Damkohler number k d / D = 6.35, 63.5, 635, infinity), each with constant
# 300 rpm and pulsed mean 300 with 0.25 / 0.5 / 1.0 s stops.
#
# One node: base compile -> four warm-ups in parallel (~1-1.5 h) -> 16 runs at
# once (~4-6 h each). Expect ~8 h; walltime 24 h. Node-local work dir; a
# resubmit re-parses COMPLETE runs and redoes the rest.
#
# Submit FROM taylorCouetteGym/:
#     mkdir -p experiments/frontier/logs
#     sbatch experiments/frontier/run_carya_finite_rate.slurm
# =====================================================================

#SBATCH -J finite_rate
#SBATCH -o experiments/frontier/logs/%x_%j.out
#SBATCH -e experiments/frontier/logs/%x_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 17
#SBATCH --mem=16G
#SBATCH -t 24:0:0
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
WORK_ROOT="${TMPDIR:-/tmp/$USER}/finite_rate_work"

echo "=== FINITE RATE: host=$(hostname) cores=${SLURM_CPUS_PER_TASK:-?} work=$WORK_ROOT ==="
"$PYTHON" experiments/frontier/finite_rate.py \
    --work_root "$WORK_ROOT" \
    --results_dir experiments/frontier/results/finite_rate \
    --workers 16 \
    --resume
echo "=== finite rate done -> experiments/frontier/results/finite_rate ==="
