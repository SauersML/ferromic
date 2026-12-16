#!/bin/bash
#SBATCH --job-name=hg38_mmi
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --partition=msismall
#SBATCH -o logs/build_index.%j.out
#SBATCH -e logs/build_index.%j.err
set -euo pipefail
: "${PROJECT:?set it to the project folder on the cluster}"
module load minimap2/2.30
REF=$PROJECT/di/hg38.no_alt.fa
OUT=$PROJECT/di/svbyeye/ref/hg38.asm20.mmi
minimap2 -x asm20 -t 8 -d "$OUT" "$REF"
echo "INDEX_DONE $OUT"; ls -la "$OUT"
