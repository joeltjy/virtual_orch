#!/bin/bash
#SBATCH -J chord_templates_mine
#SBATCH -A hai-res
#SBATCH -p hai-res-l40s
#SBATCH --qos=hai-res-main
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o /data/scratch-oc40/joel/overnight/logs/chord_templates_mine_%j.log
# 2026-11-29 (Joel): reduction chord -> orchestration templates from the IOD corpus, for a no-forward-pass WAIT-chord orchestrator.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd /data/scratch-oc40/joel/overnight
/data/scratch/joeltjy1/conda_envs/experiments/bin/python -u chord_templates_mine.py /data/scratch-oc40/joel/overnight/chord_templates
