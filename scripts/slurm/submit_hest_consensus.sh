#!/bin/bash
#SBATCH --job-name=hest_consensus
#SBATCH --account=gpu_rittscher.prj
#SBATCH --partition=gpu_rtx8000_48gb,gpu_a100_40gb,gpu_a100_80gb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --qos=gpu_bmrc_4hr
#SBATCH --chdir=/well/rittscher/users/mju725/hest_atlas/experiments_consensus
#SBATCH --output=/well/rittscher/users/mju725/hest_atlas/bash_jobs/LOGS/consensus_%j.out
#SBATCH --error=/well/rittscher/users/mju725/hest_atlas/bash_jobs/LOGS/consensus_%j.err

set -euo pipefail

module purge
module load Miniforge3/24.1.2-0
eval "$(conda shell.bash hook)"
conda activate /well/rittscher/users/mju725/conda/skylake/envs/rapids_singlecell

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Started: $(date)"
echo "Host: $(hostname)"
echo "Job: ${SLURM_JOB_ID}"

python -u "${SLURM_SUBMIT_DIR:-$PWD}/scripts/run_hest_consensus.py" \
    --cache-dir /well/rittscher/users/mju725/hest_atlas/merged_embeddings \
    --hest-dir /well/rittscher/users/mju725/hest_atlas/data/HEST1K \
    --output-dir /well/rittscher/users/mju725/hest_atlas/experiments_consensus/encoder_agreement_gpu

echo "Ended: $(date)"
