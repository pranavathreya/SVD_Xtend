# WEB360 pilot on Delta

Use the same Apptainer image and local SVD snapshot as `smoke.slurm`. The
image needs CUDA PyTorch, Accelerate, Diffusers with `LoRALinearLayer`,
Transformers, Pillow, NumPy, OpenCV, Einops and TensorBoard. The staging
command uses Python 3 and FFmpeg. Run these commands from the dev checkout.

## Stage clips

Bring the audited WEB360 inputs to Delta. The audit directory needs the
original annotation CSV at `WEB360/WEB360_360TF_train.csv`, the duplicate and
overlap CSVs, and the frozen `split_manifest.csv`. The video directory must
contain the original MP4s named by clip ID. The staging script recomputes the
manifest with the shared splitter, then chooses a seeded sample with one clip
per source group and leaves the test split untouched.

```bash
export PILOT_STAGED="/work/hdd/bdxf/$USER/web360-pilot-inputs"
python3 scripts/stage_web360_pilot.py \
    --audit /absolute/path/to/web360-audit \
    --videos /absolute/path/to/videos_512x1024x100 \
    --output "$PILOT_STAGED"
```

The staged directory contains frame-only `train/` and `validation/` clip
folders, first-frame `references/`, and `selection.json`. You can use
`$PILOT_STAGED/train` and `$PILOT_STAGED/references` for the existing
smoke job. The pilot samples training clips with replacement from the staged
subset. It does not measure coverage of the complete WEB360 training split.

## Submit and review

Set `SVD_IMAGE` to the absolute path of the smoke job's SIF and `SVD_MODEL`
to the absolute path of the cached base SVD model snapshot. Then submit:

```bash
export PILOT_OUTPUT_ROOT="/work/hdd/bdxf/$USER/web360-delta-pilots"
sbatch pilot.slurm
```

The default is one GPU, batch size one, 20 optimizer updates, and temporal
transformer fine-tuning at 512 × 256 with eight frames. To compare with
output-convolution fine-tuning, run the same staged inputs with
`PILOT_TARGET=output sbatch pilot.slurm`. Each job writes into its own
Slurm job-ID directory and saves one resumable checkpoint and the pipeline.
Use `PILOT_STEPS` to change the number of updates.

Open `review/index.html` for the paired pretrained, tuned, reference and
static previews. `review/results.json` records the training settings,
clip IDs, fixed held-out denoising loss, video diagnostics and timings.
The held-out loss uses shared inputs and seeded noise for both UNets.
It is a diagnostic and differs from the stochastic training loss.

For a wall-time estimate, multiply the reported median update time after the
first five updates by the intended update count, then add checkpoint,
validation and startup/export time. The JSON reports synchronized CUDA update
times and peak PyTorch memory. Training, final checkpoint and pipeline export
are also timed together. Reprobe if the longer run changes batch size,
accumulation, resolution or the number of GPUs.
