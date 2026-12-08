# WEB360 smoke test on Apple Silicon

The native runner uses PyTorch MPS and updates only the SVD UNet output convolution. It uses 256 × 128 panoramas, eight frames at 8 fps, one clip per optimizer step, and ten training clips selected deterministically from different audited training groups. Two validation groups supply fixed-noise loss estimates. The verification phase generates twice from one validation clip. The test split is held out.

## Run locally

Use an Apple Silicon Python environment with PyTorch, Diffusers, Transformers, Accelerate, Pillow, NumPy, and Safetensors. FFmpeg must be on PATH. The pinned base model for the measured run was `stabilityai/stable-video-diffusion-img2vid` revision `9cf024d5bfa8f56622af86c884f26a52f6676f2e`. The local snapshot needs the FP16 UNet, image encoder, and VAE weights and the pipeline component configs.

Place the extracted WEB360 archive, both audit pair CSVs, and the split manifest under `downloads/web360-audit`, or pass `--audit`. To regenerate the manifest after gathering the audit inputs, run the following command.

```sh
python3 scripts/split_web360.py downloads/web360-audit downloads/web360-audit/split_manifest.csv
```

Use a fresh output directory and run each phase in its own process.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python scripts/finetune_svd_mac.py --phase start --output downloads/web360-mps-smoke
.venv/bin/python scripts/finetune_svd_mac.py --phase resume --output downloads/web360-mps-smoke
.venv/bin/python scripts/finetune_svd_mac.py --phase verify --output downloads/web360-mps-smoke
```

The start phase saves step 5 weights, optimizer state, and CPU and MPS RNG states. The resume phase restores them, runs through step 10, and exports the trained layer. The verification phase reloads that layer into a fresh base pipeline and compares two fixed-seed generations at 8-bit RGB precision. The report includes per-step loss, gradient norm, elapsed time, and sampled MPS driver allocation.

The metric checks exercise excess wrap-boundary L1 and adjacent-frame L1 on clean and corrupted controls. Adjacent-frame L1 is a flicker diagnostic on static controls. The planned distribution metrics, motion-compensated temporal error, and pose evaluations require their own evaluators and sample sets.

## 512 × 256 output-layer pilot

The `probe` preset runs four steps and resumes from step 2. The `pilot` preset runs 40 steps and resumes from step 20. Both keep eight frames and batch size 1. Run the same phases with `--preset probe` or `--preset pilot` and separate output directories. Only the pilot needs the `verify` phase for its four-clip baseline comparison.

Render the completed report with Matplotlib installed, then serve it locally.

```sh
.venv/bin/python scripts/render_web360_pilot.py downloads/web360-mps-512-pilot downloads/web360-mps-512-probe
python3 -m http.server 8770 --bind 127.0.0.1 --directory downloads/web360-mps-512-pilot
```

## Temporal-transformer pilot

Match the parameter selection in `train_svd.py` by tuning only UNet parameters whose names contain `temporal_transformer_block` under PyTorch MPS. First probe forward, backward, optimizer state, and memory at 512 × 256 with eight frames and batch size 1. For a matched comparison, use the same grouped WEB360 manifest, training clip order, four fixed validation clips, validation noise draws, and generation settings as the output-layer pilot. The same runner supports the temporal experiment with `--target temporal`. It keeps the temporal blocks in FP32, freezes the other UNet parameters, and enables gradient checkpointing. Use a separate output directory for each target and preset.

The report plots raw training loss and a trailing five-step mean. Validation markers show the fixed validation loss before and after training. Pass the other pilot’s `results.json` through `--comparison` to overlay both runs. Use the same dataset manifest, clip order, and fixed validation inputs.
