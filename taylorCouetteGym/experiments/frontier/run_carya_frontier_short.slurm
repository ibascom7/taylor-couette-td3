#!/bin/bash
# =====================================================================
# Carya: CAMPAIGN 1 -- conversion frontier on the SHORT reactor
# (experiments/frontier/frontier_sweep.py; paper draft Dec 2026).
#
# 47 runs, one protocol (warmed at constant 300 rpm, 130 s, score the last
# residence time, maxCo 0.9, outlet + wall-budget conversion, cell counts):
#   constant   100 150 200 250 300 333 400 500 700 1000 rpm            (10)
#   pulsed     4.5 s bursts, stops 0.25/0.5/0.75/1.0 s at mean
#              100 150 200 300 400 500 700 rpm                         (28)
#   replicates constant 300 and pulsed 300/0.5 s, jittered mean x3      (6)
#   from rest  constant 300, 500, 1000 (path dependence of the baseline) (3)
#
# One node, 47 threaded workers: base compile (~1 min) -> one warm-up (60 s
# at 300 rpm, ~1-1.5 h) -> all runs at once. A 300 rpm run takes ~4-5 h; cost
# scales with peak speed, so constant 1000 rpm is the tail (~15-18 h).
# Expect ~18-20 h total; walltime is set to 48 h for headroom.
# The cases run on node-local $TMPDIR; each finished run's outputs are copied
# to experiments/frontier/results/short/runs/<tag>/ and marked COMPLETE.
#
# RESUME after a walltime kill: resubmit. Runs marked COMPLETE are only
# re-parsed; the rest restart from scratch (the node-local work dir is gone).
#
# Submit FROM taylorCouetteGym/ (paths are $SLURM_SUBMIT_DIR-relative):
#     cd /project/.../taylor-couette-td3/taylorCouetteGym
#     mkdir -p experiments/frontier/logs       # slurm needs it to exist
#     sbatch experiments/frontier/run_carya_frontier_short.slurm
# Monitor: tail -f experiments/frontier/logs/frontier_short_*.out
# Replot anywhere: python3 experiments/frontier/frontier_sweep.py --analyze-only
# =====================================================================

#SBATCH -J frontier_short
#SBATCH -o experiments/frontier/logs/%x_%j.out
#SBATCH -e experiments/frontier/logs/%x_%j.err
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 48                     # 47 workers + main thread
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
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
WORK_ROOT="${TMPDIR:-/tmp/$USER}/frontier_short_work"

echo "=== FRONTIER (short): host=$(hostname) cores=${SLURM_CPUS_PER_TASK:-?} work=$WORK_ROOT ==="
"$PYTHON" experiments/frontier/frontier_sweep.py \
    --work_root "$WORK_ROOT" \
    --results_dir experiments/frontier/results/short \
    --workers 47 \
    --resume
echo "=== frontier (short) done -> experiments/frontier/results/short ==="
