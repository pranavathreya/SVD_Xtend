#!/usr/bin/env bash
#SBATCH --job-name=svd-web360-smoke
#SBATCH --account=bdxf-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=01:00:00

set -euo pipefail

# Export the five paths below before running sbatch smoke.slurm from the release.
# Stage frame-only clip folders and reference images from source-disjoint splits.

: "${SVD_IMAGE:?Set SVD_IMAGE to the absolute path of the Apptainer image}"
: "${SVD_MODEL:?Set SVD_MODEL to the absolute path of the cached SVD model snapshot}"
: "${SMOKE_TRAIN_DIR:?Set SMOKE_TRAIN_DIR to the staged training-only clip folders}"
: "${SMOKE_REFERENCE_DIR:?Set SMOKE_REFERENCE_DIR to the staged validation-only images}"
: "${SMOKE_OUTPUT_ROOT:?Set SMOKE_OUTPUT_ROOT to an absolute writable directory}"

cd "$SLURM_SUBMIT_DIR"
for path in "$SVD_IMAGE" "$SVD_MODEL" "$SMOKE_TRAIN_DIR" "$SMOKE_REFERENCE_DIR" "$SMOKE_OUTPUT_ROOT"; do
    if [[ "$path" != /* ]]; then
        echo "Expected an absolute path: $path" >&2
        exit 1
    fi
done
[[ -r "$SVD_IMAGE" && -d "$SVD_MODEL" && -d "$SMOKE_TRAIN_DIR" && -d "$SMOKE_REFERENCE_DIR" ]]

run_dir="$SMOKE_OUTPUT_ROOT/$SLURM_JOB_ID"
mkdir -p "$SMOKE_OUTPUT_ROOT"
mkdir "$run_dir"
printf 'Job %s\nRelease %s\nImage %s\nModel %s\nTraining %s\nReferences %s\n' \
    "$SLURM_JOB_ID" "$PWD" "$SVD_IMAGE" "$SVD_MODEL" "$SMOKE_TRAIN_DIR" "$SMOKE_REFERENCE_DIR" \
    | tee "$run_dir/run.txt"

# Hugging Face snapshots can link to weights in the adjacent blobs directory.
model_mount="$SVD_MODEL"
if [[ "$(basename "$(dirname "$SVD_MODEL")")" == snapshots ]]; then
    model_mount="$(dirname "$(dirname "$SVD_MODEL")")"
fi
container=(
    srun apptainer exec --nv
    --bind "$PWD:$PWD"
    --bind "$model_mount:$model_mount:ro"
    --bind "$SMOKE_TRAIN_DIR:$SMOKE_TRAIN_DIR:ro"
    --bind "$SMOKE_REFERENCE_DIR:$SMOKE_REFERENCE_DIR:ro"
    --bind "$run_dir:$run_dir"
    "$SVD_IMAGE"
)
shape=(--width 256 --height 128 --num_frames 8)
train=(
    accelerate launch --num_processes 1 --mixed_precision fp16 train_svd.py
    --base_folder "$SMOKE_TRAIN_DIR" --output_dir "$run_dir/model"
    --pretrained_model_name_or_path "$SVD_MODEL" "${shape[@]}"
    --mixed_precision fp16 --seed 123 --per_gpu_batch_size 1
    --gradient_accumulation_steps 1 --gradient_checkpointing --num_workers 0
    --learning_rate 1e-5 --lr_warmup_steps 0 --checkpointing_steps 5
    --skip_inline_validation --check_finite
)

"${container[@]}" "${train[@]}" --max_train_steps 5
test -d "$run_dir/model/checkpoint-5/unet"
"${container[@]}" "${train[@]}" --max_train_steps 10 --resume_from_checkpoint checkpoint-5
test -d "$run_dir/model/checkpoint-10/unet"
test -s "$run_dir/model/model_index.json"

# Each invocation loads the exported UNet in a fresh process.
for trial in validation validation_repeat; do
    "${container[@]}" python validate_svd.py \
        --pretrained_model_name_or_path "$SVD_MODEL" --checkpoint "$run_dir/model" \
        --reference_dir "$SMOKE_REFERENCE_DIR" --output_dir "$run_dir/$trial" \
        "${shape[@]}" --seed 123 --mixed_precision fp16 --device cuda
done
shopt -s nullglob
clips=("$run_dir/validation_frames/"*/)
[[ ${#clips[@]} -gt 0 ]]
for clip in "${clips[@]}"; do
    frames=("$clip"*.png)
    [[ ${#frames[@]} -eq 8 ]]
    for frame in "${frames[@]}"; do
        test -s "$frame"
    done
done
diff -qr "$run_dir/validation_frames" "$run_dir/validation_repeat_frames"
echo "Training, resume, export and fixed-seed generation passed. Outputs: $run_dir"
