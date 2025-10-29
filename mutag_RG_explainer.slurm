#!/bin/bash
# File: mutag_RG_explainer.slurm

## ===================== SLURM =====================
#SBATCH -J rgx_mutag_explainer
#SBATCH -p nvidia
#SBATCH --gres=gpu:v100:1
#SBATCH --constraint=v100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 7:00:00
#SBATCH --array=0-9
#SBATCH -o slurm_out/mutag_%A_%a.out
#SBATCH -e slurm_out/mutag_%A_%a.err
## =================================================

echo "[$(date)] Starting job on node $(hostname)"
echo "[$(date)] Job ID: $SLURM_JOB_ID, Array Task ID: $SLURM_ARRAY_TASK_ID"

## ================== Environment ==================
# Load miniconda module
module load miniconda/3-4.11.0

# Initialize conda
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh

# Try to activate the conda environment
if conda activate rgpy37 2>/dev/null; then
    echo "[$(date)] Successfully activated rgpy37 environment"
    PYBIN="${CONDA_PREFIX}/bin/python"
else
    echo "[$(date)] Failed to activate rgpy37 environment, trying alternative paths"
    # Try alternative conda setup
    if [ -f "/home/nz2212/.conda/envs/rgpy37/bin/python" ]; then
        PYBIN="/home/nz2212/.conda/envs/rgpy37/bin/python"
        echo "[$(date)] Using direct path to rgpy37 python: $PYBIN"
    else
        echo "[$(date)] Using system python3"
        PYBIN="python3"
    fi
fi

echo "[$(date)] Using Python: $PYBIN"

# Verify Python works
$PYBIN --version || echo "[$(date)] WARNING: Python version check failed"

# Check if Python script exists
if [ ! -f "run_RG_explainer.py" ]; then
    echo "[$(date)] ERROR: run_RG_explainer.py not found in current directory"
    echo "[$(date)] Current directory: $(pwd)"
    echo "[$(date)] Contents: $(ls -la)"
    exit 1
fi

## ==================== Params =====================
# Core Parameters
SEED="${SLURM_ARRAY_TASK_ID}"
DATASET="mutag"

# Training Parameters (from run_mutag.sh)
N_EPOCHS=10
SIZE_REG=0.01
SIM_REG=0.01
MODEL="PG"
RADIUS_PENALTY=0.01

RESULT_FILE="results/${DATASET}_RG_explainer_seed_${SEED}.txt"

# Create results and slurm_out directories
mkdir -p results slurm_out

echo "[$(date)] Starting seed=$SEED for $DATASET"

## ============== GPU & Environment Check ===============
echo "[$(date)] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"

# Check GPU availability
if command -v nvidia-smi &> /dev/null; then
    echo "[$(date)] GPU Status:"
    nvidia-smi
else
    echo "[$(date)] Warning: nvidia-smi not found"
fi

## ================== TRAINING =====================
echo "[$(date)] Running RG Explainer with parameters:"
echo "  Dataset: $DATASET"
echo "  Seed: $SEED"
echo "  Epochs: $N_EPOCHS"
echo "  Size reg: $SIZE_REG"
echo "  Sim reg: $SIM_REG"
echo "  Radius penalty: $RADIUS_PENALTY"

# Run the training script
echo "[$(date)] Executing: $PYBIN run_RG_explainer.py --dataset $DATASET --seed $SEED --n_epochs $N_EPOCHS --size_reg $SIZE_REG --sim_reg $SIM_REG --radius_penalty $RADIUS_PENALTY"

"${PYBIN}" -u run_RG_explainer.py \
  --model "${MODEL}" \
  --dataset "${DATASET}" \
  --seed "${SEED}" \
  --n_epochs "${N_EPOCHS}" \
  --size_reg "${SIZE_REG}" \
  --sim_reg "${SIM_REG}" \
  --radius_penalty "${RADIUS_PENALTY}" \
  > "${RESULT_FILE}" 2>&1

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "[$(date)] Successfully completed seed=$SEED for $DATASET"
else
    echo "[$(date)] ERROR: Training failed with exit code $EXIT_CODE"
    echo "[$(date)] Check ${RESULT_FILE} for details"
    if [ -f "${RESULT_FILE}" ]; then
        echo "[$(date)] Last few lines of output:"
        tail -10 "${RESULT_FILE}"
    fi
fi

echo "[$(date)] Job finished"

