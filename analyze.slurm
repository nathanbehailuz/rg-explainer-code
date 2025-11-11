#!/bin/bash
# File: analyze.slurm

## ===================== SLURM =====================
#SBATCH -J rgx_analyze
#SBATCH -p nvidia
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o slurm_out/analyze_%j.out
#SBATCH -e slurm_out/analyze_%j.err
## =================================================

echo "[$(date)] Starting job on node $(hostname)"
echo "[$(date)] Job ID: $SLURM_JOB_ID"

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

# Change to the working directory
cd /scratch/nz2212/RG-explainer_release_code

# Check if Python script exists
if [ ! -f "analysis/analyze.py" ]; then
    echo "[$(date)] ERROR: analysis/analyze.py not found"
    echo "[$(date)] Current directory: $(pwd)"
    exit 1
fi

# Create output directories
mkdir -p analysis/txts slurm_out

## ==================== Analysis ====================
echo "[$(date)] Running analysis script"
echo "[$(date)] Executing: $PYBIN analysis/analyze.py"

"${PYBIN}" -u analysis/analyze.py

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo "[$(date)] Analysis completed successfully"
else
    echo "[$(date)] ERROR: Analysis failed with exit code $EXIT_CODE"
fi

echo "[$(date)] Job finished"

