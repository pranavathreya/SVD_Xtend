#!/usr/bin/env bash
#SBATCH --job-name=svd-web360-pilot
#SBATCH --account=bdxf-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=50G
#SBATCH --time=02:00:00

set -euo pipefail

: "${SVD_IMAGE:?Set SVD_IMAGE to the absolute Apptainer image path}"
: "${SVD_MODEL:?Set SVD_MODEL to the absolute cached base model path}"
: "${PILOT_STAGED:?Set PILOT_STAGED to the absolute staged pilot directory}"
: "${PILOT_OUTPUT_ROOT:?Set PILOT_OUTPUT_ROOT to an absolute writable directory}"
steps="${PILOT_STEPS:-20}"
target="${PILOT_TARGET:-temporal}"
[[ "$steps" =~ ^[1-9][0-9]*$ && "$target" =~ ^(temporal|output)$ ]]

release="$SLURM_SUBMIT_DIR"
for path in "$SVD_IMAGE" "$SVD_MODEL" "$PILOT_STAGED" "$PILOT_OUTPUT_ROOT"; do
    [[ "$path" == /* ]] || { echo "Expected an absolute path: $path" >&2; exit 1; }
done
[[ -r "$SVD_IMAGE" && -d "$SVD_MODEL" && -d "$PILOT_STAGED/train" ]]
[[ -r "$PILOT_STAGED/selection.json" && -d "$PILOT_STAGED/validation" ]]

mkdir -p "$PILOT_OUTPUT_ROOT"
run="$PILOT_OUTPUT_ROOT/$SLURM_JOB_ID"
mkdir "$run"
revision="$(git -C "$release" rev-parse HEAD)"
cd "$run"

model_mount="$SVD_MODEL"
if [[ "$(basename "$(dirname "$SVD_MODEL")")" == snapshots ]]; then
    model_mount="$(dirname "$(dirname "$SVD_MODEL")")"
fi
container=(
    srun apptainer exec --nv --cleanenv
    --bind "$release:$release:ro"
    --bind "$model_mount:$model_mount:ro"
    --bind "$PILOT_STAGED:$PILOT_STAGED:ro"
    --bind "$run:$run"
    "$SVD_IMAGE"
)

"${container[@]}" python - "$revision" "$SVD_IMAGE" "$SVD_MODEL" "$PILOT_STAGED" "$target" "$steps" <<'PY'
import json
import sys
from pathlib import Path

import torch

revision, image, model, staged, target, steps = sys.argv[1:]
selection = json.loads((Path(staged) / "selection.json").read_text())
if (selection["width"], selection["height"], selection["frames"], selection["fps"]) != (512, 256, 8, 8):
    raise ValueError("Expected staged 512 × 256, eight-frame, 8 fps clips.")
metadata = {
    "revision": revision, "image": image, "model": model, "staged_inputs": staged,
    "target": target, "steps": int(steps), "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__, "batch_size": 1, "gradient_accumulation_steps": 1,
    "learning_rate": 1e-5, "mixed_precision": "fp16", "seed": selection["seed"],
}
Path("run.json").write_text(json.dumps(metadata, indent=2) + "\n")
PY

seed="$(python3 -c 'import json; print(json.load(open("run.json"))["seed"])')"
SECONDS=0
"${container[@]}" accelerate launch --num_processes 1 --mixed_precision fp16 "$release/train_svd.py" \
    --base_folder "$PILOT_STAGED/train" --output_dir "$run/model" \
    --pretrained_model_name_or_path "$SVD_MODEL" --width 512 --height 256 --num_frames 8 \
    --mixed_precision fp16 --per_gpu_batch_size 1 --gradient_accumulation_steps 1 \
    --gradient_checkpointing --num_workers 0 --learning_rate 1e-5 --lr_warmup_steps 0 \
    --seed "$seed" --max_train_steps "$steps" --checkpointing_steps "$steps" \
    --checkpoints_total_limit 1 --skip_inline_validation --check_finite \
    --trainable_target "$target" --pilot_metrics
training_seconds="$SECONDS"
echo "Training, checkpoint and export completed in $training_seconds seconds"

"${container[@]}" python "$release/scripts/evaluate_web360_pilot.py" \
    --model "$SVD_MODEL" --staged "$PILOT_STAGED" --run "$run" --training-seconds "$training_seconds"
echo "Review: $run/review/index.html"
