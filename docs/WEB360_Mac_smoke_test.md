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
