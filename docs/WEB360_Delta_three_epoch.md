# Mac-matched WEB360 training on Delta

Run the commands below on Delta from the checkout containing
`train_web360_delta.slurm`. The run uses the original WEB360 MP4s and audited
manifest, the pinned pretrained model, and the FFmpeg-enabled SVD image.

```bash
export SVD_IMAGE="/work/hdd/bdxf/$USER/svd-apptainer/svd-dev-cu121-ffmpeg.sif"
export SVD_MODEL="/work/hdd/bdxf/$USER/svd-models/svd-img2vid-9cf024d"
export WEB360_AUDIT="/work/hdd/bdxf/$USER/web360-full-audit"
```

## Check the CUDA training path

Use a fresh preflight directory. The first job saves a checkpoint after
seven clips. Submit the second command after the first job completes with
exit code zero. It resumes into a new epoch using the same directory and
runs held-out evaluation after training.

```bash
export WEB360_RUN_DIR="/work/hdd/bdxf/$USER/web360-cuda-preflight"
sbatch --time=00:30:00 train_web360_delta.slurm --preflight

# After the first job completes successfully
sbatch --time=00:30:00 train_web360_delta.slurm --preflight --resume
```

Each job should log a four-window update and a three-window update. The
second job should start epoch 2 and log updates 3 and 4. Its outputs include
`epoch-02.pt` and `validation/epoch-02/metrics.json`. Compare the first
clip and seed in the Slurm output with the corresponding JSONL record.
For wall-time planning, divide the logged training seconds by the number
of windows and add startup, checkpoint, and validation times separately.

## Run all three epochs

Use a fresh output directory. The job takes one A100 and requests four
hours by default. Adjust the request using the measured CUDA throughput.

```bash
export WEB360_RUN_DIR="/work/hdd/bdxf/$USER/web360-cuda-mac-matched"
sbatch train_web360_delta.slurm
```

The run shuffles the frozen manifest in Mac order and selects the same
seeded eight-frame window per clip at 8 fps and 512 × 256. It uses FP32
temporal blocks, VAE encoding and AdamW state with FP16 frozen UNet layers.
The last three windows of every epoch are averaged together. Each epoch
has 359 optimizer updates, for a total of 1,077.

If interrupted, submit `sbatch train_web360_delta.slurm --resume` with the
same directory and configuration. Resume starts after the latest completed
epoch. Work from an incomplete epoch is repeated. Each epoch keeps its
temporal weights, optimizer and RNG state, update log, and fixed-seed
validation loss and previews for the four Mac review clips. The
checkpoint stores weights for the trainable blocks and requires the pinned
base model to reconstruct the full pipeline. The four-clip review and
the separate frozen 64-group comparison use those checkpoints.

## One-epoch resolution comparison

Fetch and check out `dev/web360-delta-high-res`. Use the SIF, model and
audit exports above. Set a fresh output directory for the 1024 × 512
preflight and submit both phases on the authorized GPU allocation.
Slurm starts the resume phase only after the first job succeeds.

```bash
export WEB360_RUN_DIR="/work/hdd/bdxf/$USER/web360-cuda-1024-preflight"
RESOLUTION_ARGS=(--width 1024 --height 512 --epochs 1)
trial=$(sbatch --parsable --account=bjhw-delta-gpu --time=00:30:00 \
    train_web360_delta.slurm --preflight "${RESOLUTION_ARGS[@]}") &&
trial_resume=$(sbatch --parsable --account=bjhw-delta-gpu --time=00:30:00 \
    --dependency="afterok:${trial%%;*}" --kill-on-invalid-dep=yes \
    train_web360_delta.slurm --preflight --resume "${RESOLUTION_ARGS[@]}") &&
printf 'Preflight %s, preflight resume %s\n' "$trial" "$trial_resume"
```

Both jobs should complete with exit code zero. Verify updates 3 and 4 in
the resume log and both `validation/epoch-02/native/metrics.json` and
`validation/epoch-02/common-512x256/metrics.json`. Use the preflight
update logs to estimate seconds per window and peak GPU memory. If the
GPU runs out of memory, repeat the preflight on a higher-memory GPU with
the same trainer arguments and a fresh output directory.

After the preflights pass, request enough wall time for 1,435 windows
plus startup, checkpoint and both validation passes. The launcher
defaults to four hours. Submit the full epoch from the pretrained model
into a new directory.

```bash
export WEB360_RUN_DIR="/work/hdd/bdxf/$USER/web360-cuda-1024-one-epoch"
sbatch --account=bjhw-delta-gpu train_web360_delta.slurm \
    --width 1024 --height 512 --epochs 1
```

Use the native 1024 × 512 previews to inspect detail and panorama seams.
Compare the common-resolution metrics and GIFs at
`validation/epoch-01/common-512x256/` with
`web360-cuda-mac-matched-bjhw/validation/epoch-01/` under your HDD work
directory. The existing baseline was evaluated at 512 × 256 with the
same four clips, loss seeds, generation settings, and no added wrap
padding. If resuming a trial or full run, provide the original resolution
and epoch arguments.
