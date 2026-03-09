#!/bin/bash
#SBATCH --job-name=berdiff_ibd
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/berdiff_%j.out
#SBATCH --error=logs/berdiff_%j.err

# =============================================================================
# BerDiff-IBD: Full pipeline script
# Usage (interactive):  bash run.sh train
#                       bash run.sh sample
#                       bash run.sh evaluate
#                       bash run.sh all
# Usage (SLURM):        sbatch run.sh train
# =============================================================================

set -euo pipefail

# ---- Paths (edit these) ----------------------------------------------------
PROJECT_DIR="/uhome/hoda2/projects/p60290_1/BerDiff"
ENV_DIR="/uhome/hoda2/projects/p60290_1/envs/nnunet_env"
DATA_DIR="/uhome/hoda2/projects/p60290_1/nnUNet_Dataset/nnUNet_raw/Dataset300_RAOS_IBD_FullSplit"
CHECKPOINT_DIR="${PROJECT_DIR}/checkpoints"
OUTPUT_DIR="${PROJECT_DIR}/outputs"
CACHE_DIR="${PROJECT_DIR}/cache"
# -----------------------------------------------------------------------------

# Activate environment
source "${ENV_DIR}/bin/activate"

# Create log directory for SLURM
mkdir -p "${PROJECT_DIR}/logs"

# Get the stage to run (default: all)
STAGE="${1:-all}"

echo "============================================"
echo " BerDiff-IBD Pipeline"
echo " Stage: ${STAGE}"
echo " Date:  $(date)"
echo " GPU:   ${CUDA_VISIBLE_DEVICES:-not set}"
echo "============================================"

# ---- TRAIN ------------------------------------------------------------------
run_train() {
    echo ""
    echo ">> STAGE 1: Training"
    echo "-------------------------------------------"
    cd "${PROJECT_DIR}"

    python train.py \
        --data_dir "${DATA_DIR}" \
        --cache_dir "${CACHE_DIR}" \
        --epochs 100 \
        --batch_size 4 \
        --lr 1e-4 \
        --checkpoint_dir "${CHECKPOINT_DIR}" \
        --save_every 10 \
        --n_context 3 \
        --min_foreground 50 \
        --diffusion_steps 1000 \
        --noise_schedule linear \
        --ltype bce \
        --mean_type xstart \
        --use_spatial_variance \
        --num_workers 4 \
        --seed 42

    echo ">> Training complete. Checkpoints in: ${CHECKPOINT_DIR}"
}

# ---- SAMPLE -----------------------------------------------------------------
run_sample() {
    echo ""
    echo ">> STAGE 2: Sampling (test cases)"
    echo "-------------------------------------------"
    cd "${PROJECT_DIR}"

    CHECKPOINT="${CHECKPOINT_DIR}/epoch_100.pt"
    if [ ! -f "${CHECKPOINT}" ]; then
        echo "ERROR: Checkpoint not found: ${CHECKPOINT}"
        echo "       Run training first or specify a different checkpoint."
        exit 1
    fi

    # Sample all test cases (those with hard labels starting with test_)
    for GT_FILE in "${DATA_DIR}"/labelsTr/test_*.nii.gz; do
        CASE_ID=$(basename "${GT_FILE}" .nii.gz)
        CASE_OUTPUT="${OUTPUT_DIR}/${CASE_ID}"

        if [ -d "${CASE_OUTPUT}" ] && [ -f "${CASE_OUTPUT}/sample_000.nii.gz" ]; then
            echo "   Skipping ${CASE_ID} (already sampled)"
            continue
        fi

        echo "   Sampling ${CASE_ID} ..."
        python sample.py \
            --checkpoint "${CHECKPOINT}" \
            --data_dir "${DATA_DIR}" \
            --case_id "${CASE_ID}" \
            --output_dir "${CASE_OUTPUT}" \
            --n_samples 16 \
            --batch_size 4
    done

    echo ">> Sampling complete. Outputs in: ${OUTPUT_DIR}"
}

# ---- EVALUATE ---------------------------------------------------------------
run_evaluate() {
    echo ""
    echo ">> STAGE 3: Evaluation (test cases)"
    echo "-------------------------------------------"
    cd "${PROJECT_DIR}"

    for GT_FILE in "${DATA_DIR}"/labelsTr/test_*.nii.gz; do
        CASE_ID=$(basename "${GT_FILE}" .nii.gz)
        CASE_OUTPUT="${OUTPUT_DIR}/${CASE_ID}"

        if [ ! -d "${CASE_OUTPUT}" ]; then
            echo "   Skipping ${CASE_ID} (no samples found)"
            continue
        fi

        echo "   Evaluating ${CASE_ID} ..."
        python evaluate.py \
            --samples_dir "${CASE_OUTPUT}" \
            --data_dir "${DATA_DIR}" \
            --case_id "${CASE_ID}"
    done

    echo ">> Evaluation complete. Results saved in each case's output dir."
}

# ---- Dispatch ---------------------------------------------------------------
case "${STAGE}" in
    train)
        run_train
        ;;
    sample)
        run_sample
        ;;
    evaluate)
        run_evaluate
        ;;
    all)
        run_train
        run_sample
        run_evaluate
        ;;
    *)
        echo "Unknown stage: ${STAGE}"
        echo "Usage: bash run.sh {train|sample|evaluate|all}"
        exit 1
        ;;
esac

echo ""
echo "============================================"
echo " Done! $(date)"
echo "============================================"
