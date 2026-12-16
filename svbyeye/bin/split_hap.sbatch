#!/bin/bash
#SBATCH --job-name=split_hap
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=msismall
#SBATCH -o logs/split_%A_%a.out
#SBATCH -e logs/split_%A_%a.err
set -euo pipefail
: "${PROJECT:?set it to the project folder on the cluster}"
module load samtools/1.21
line=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$PROJECT/di/svbyeye/inputs/manifest.tab")
sample=$(echo "$line" | cut -f1); asm=$(echo "$line" | cut -f2)
[[ "$sample" == panTro6_chimp ]] && { echo "skip chimp"; exit 0; }
bash $PROJECT/di/svbyeye/bin/split_one.sh "$sample" "$asm" "$PROJECT/di/pav_run/assemblies"
