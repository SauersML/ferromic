#!/bin/bash
#SBATCH --job-name=pav_dry
#SBATCH --time=0:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --partition=msismall
#SBATCH -o pav_dry_%j.out
#SBATCH -e pav_dry_%j.err
set -uo pipefail
: "${PROJECT:?set it to the project folder on the cluster}"
: "${LAB_SHARED:?set it to the folder with the shared conda environments and pipelines}"
PAV=$LAB_SHARED/software/pipelines/pav
ENV=$LAB_SHARED/conda_shared/envs/pav5
export PATH="$ENV/bin:$PAV:$PATH"
# config.json and assemblies.tsv there: pav_config.json and pav_assemblies.tsv after envsubst
cd $PROJECT/di/pav_run
echo "=== snakemake version ==="; $ENV/bin/snakemake --version
echo "=== DRY RUN ==="
$ENV/bin/snakemake -s $PAV/Snakefile --configfile config.json -n -p 2>&1 | tail -40
