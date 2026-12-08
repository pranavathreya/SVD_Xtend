# WEB360 temporal-transformer training on Apple Silicon

## Agent handoff

Run the feasibility probe below first. Report the measured time per window and the estimated total time for three epochs, including validation and checkpoints. Then **stop and wait for explicit user approval before starting the full run**. A successful probe only completes the feasibility check.

## Target training configuration

| Setting | Value |
|---|---|
| Device | Apple Silicon GPU via PyTorch MPS |
| Model | Same pretrained image-conditioned SVD checkpoint as the Mac pilots |
| Trainable weights | Only UNet parameters matching `temporal_transformer_block`, following `train_svd.py`. Freeze the remaining UNet weights, VAE, and image encoder. |
| Input | 512 × 256, eight consecutive frames after resampling to 8 fps. Condition on the first frame of the window. |
| Data | Use the frozen grouped WEB360 manifest. Each epoch visits all 1,435 training clips once, with deterministic shuffling and a seeded start-frame selection per clip. Keep the test split untouched. |
| Optimizer | AdamW with a constant learning rate of 1e-5. Microbatch size 1. Average gradients over four windows per optimizer update. At the end of each epoch, average the remaining three windows and apply one final update. |
| Duration | Three epochs, 4,305 training windows, and 1,077 optimizer updates. Each epoch has 1,435 windows and 359 updates. |
| Checkpoints | Save at the end of each epoch. Include temporal weights, optimizer state, RNG states, and training position. |
| Validation | Use the same held-out clips, noise and timesteps for denoising loss, and seeds for generation across all checkpoints and baselines. Compare with pretrained SVD, the output-layer pilot, and static repetition of the conditioning frame. Review motion, flicker, seam continuity, and scene preservation. |

## Probe and estimate

1. Verify the grouped split manifest and the parameter names selected for training. Use the target configuration, including batch size 1 and accumulation over four windows. Save probe outputs in their own run directory.
2. Warm up through at least one complete optimizer update, then time **20–40 training windows after warm-up**, using a multiple of four. Include frame decode, preprocessing, forward and backward passes, and optimizer updates. Synchronize MPS for timing boundaries. Report the total timed wall time divided by the number of windows, plus a measure of variability. Record sampled MPS memory and check for finite loss and gradients.
3. Time one representative validation pass using the intended validation workload, including generation. Time writing one representative checkpoint and verify that a fresh process can reload it. Record the validation workload so the estimate can be interpreted.
4. Estimate the full-run wall time as **4,305 × measured seconds per window + 3 × checkpoint save time + 3 × validation time + startup and pretrained baseline validation**. List the components separately and state any assumptions about reusing existing baseline outputs. Include a range if per-window timing varies materially.
5. Share the probe result, timing breakdown, memory observations, and checkpoint reload status with the user. If the configuration fails, report the failure and the last successful stage. **Wait for the user’s decision before launching three epochs.**
