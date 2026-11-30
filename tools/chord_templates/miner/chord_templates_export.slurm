#!/bin/bash
#SBATCH -J chord_templates_export
#SBATCH -A hai-res
#SBATCH -p hai-res-l40s
#SBATCH --qos=hai-res-main
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o /data/scratch-oc40/joel/overnight/logs/chord_templates_export_%j.log
# 2026-11-29: select / export the chord template bank, held-out evaluation, example MIDIs.
set -euo pipefail
export PYTHONUNBUFFERED=1
cd /data/scratch-oc40/joel/overnight
/data/scratch/joeltjy1/conda_envs/experiments/bin/python -u chord_templates_export.py chord_templates chord_templates/v1 300000
