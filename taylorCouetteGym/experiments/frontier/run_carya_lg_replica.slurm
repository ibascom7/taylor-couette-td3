#!/bin/bash
# =====================================================================
# Carya: CAMPAIGN 4 -- Lopez-Guajardo conditions
# (experiments/frontier/lg_replica.py; paper draft Dec 2026).
#
# 10 runs on the tall reactor at THEIR conditions: D = 1e-9 (Sc ~ 1e4), 320 s
# from rest, maxCo 0.9. Two outlets: "ax" (axis-side outlet under the inner
# cylinder, like their Fig. 2b) and "so" (our side-outlet slit, as control).
#   ax  constant 300 / 500 / 800; D20/T30 and D80/T5 at mean 500;
#       our schedule (4.5 s bursts, 0.25 s and 0.5 s stops) at mean 500
#   so  constant 500; D20/T30; D80/T5
#
# COST (extrapolated, not measured): ~4-5 days for a 500 rpm run on Carya;
# the two D20/T30 runs burst to 2500 rpm and will need two or three walltimes.
#
# RESUME: cases live on persistent disk (experiments/frontier/_work_lg,
# git-ignored). Resubmit this file until the log says "all runs done".
# Partial table any time:
#     python3 experiments/frontier/lg_replica.py --analyze-only
#
# Submit FROM taylorCouetteGym/:
#     mkdir -p experiments/frontier/logs
#     sbatch experiments/frontier/run_carya_lg_replica.slurm
# =====================================================================

#SBATCH -J lg_replica
#SBATCH -o experiments/frontier/logs/%x_%j.out
#SBATCH -e experiments/frontier/logs/%x_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 11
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
           --export=ALL,CHAIN=$((CHAIN + 1)) experiments/frontier/run_carya_lg_replica.slurm \
        && echo "queued follow-up link $((CHAIN + 1)) (runs only if this job is cut off)"
fi
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
WORK_ROOT=experiments/frontier/_work_lg

echo "=== LG CONDITIONS: host=$(hostname) cores=${SLURM_CPUS_PER_TASK:-?} work=$WORK_ROOT ==="
"$PYTHON" experiments/frontier/lg_replica.py \
    --work_root "$WORK_ROOT" \
    --results_dir experiments/frontier/results/lg_replica \
    --workers 10 \
    --extra procedure_winner:6.75:3.72 \
    --extra audit_best:7.86:25.03 \
    --resume
echo "=== LG conditions done -> experiments/frontier/results/lg_replica ==="
