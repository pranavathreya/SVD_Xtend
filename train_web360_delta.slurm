#!/usr/bin/env bash
#SBATCH --job-name=svd-web360-three-epoch
#SBATCH --account=bdxf-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=04:00:00

set -euo pipefail

: "${SVD_IMAGE:?Set SVD_IMAGE to the FFmpeg-enabled SIF}"
: "${SVD_MODEL:?Set SVD_MODEL to the pinned local model directory}"
: "${WEB360_AUDIT:?Set WEB360_AUDIT to the full audited dataset}"
: "${WEB360_RUN_DIR:?Set WEB360_RUN_DIR to the output directory}"
release="$SLURM_SUBMIT_DIR"
for path in "$SVD_IMAGE" "$SVD_MODEL" "$WEB360_AUDIT" "$WEB360_RUN_DIR"; do
    [[ "$path" == /* ]] || { echo "Expected absolute path: $path" >&2; exit 1; }
done
[[ -r "$SVD_IMAGE" && -r "$SVD_MODEL/model_index.json" && -r "$WEB360_AUDIT/split_manifest.csv" ]]
mkdir -p "$WEB360_RUN_DIR"

model_mount="$SVD_MODEL"
if [[ "$(basename "$(dirname "$SVD_MODEL")")" == snapshots ]]; then
    model_mount="$(dirname "$(dirname "$SVD_MODEL")")"
fi
revision="$(git -C "$release" rev-parse HEAD)"
cd "$WEB360_RUN_DIR"

srun apptainer exec --nv --cleanenv \
    --bind "$release:$release:ro" \
    --bind "$model_mount:$model_mount:ro" \
    --bind "$WEB360_AUDIT:$WEB360_AUDIT:ro" \
    --bind "$WEB360_RUN_DIR:$WEB360_RUN_DIR" \
    "$SVD_IMAGE" python "$release/scripts/train_web360_delta.py" \
    --audit "$WEB360_AUDIT" --model "$SVD_MODEL" --output "$WEB360_RUN_DIR" \
    --revision "$revision" --image "$SVD_IMAGE" "$@"
