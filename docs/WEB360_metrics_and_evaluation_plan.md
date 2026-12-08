# Panoramic generation metrics and WEB360 evaluation plan

This plan evaluates image-conditioned Stable Video Diffusion (SVD) fine-tuned on WEB360, using the local SVD_Xtend training approach. Given a held-out input panorama, the model should produce a plausible, continuous panoramic video that preserves the scene. A separately evaluated pose-conditioned variant should also follow requested camera trajectories. WEB360 is the only reference dataset; pretrained model weights and evaluation models may have been trained on other data and must be disclosed. Calibrate thresholds on validation and evaluate the frozen final protocol on test; no numerical acceptance thresholds are assumed in advance.

## Data sources and their roles

- **WEB360 panoramic video and captions:** The source for training examples, validation and test references, content and motion distributions, seam baselines, and human review. The 360DVD paper describes 2,114 captioned equirectangular clips derived from ODV360 and online videos, including game content. Preserve original source-video IDs wherever available. [360DVD paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Wang_360DVD_Controllable_Panorama_Video_Generation_with_360-Degree_Video_Diffusion_Model_CVPR_2024_paper.pdf)
- **WEB360 poses and distance maps:** For the multi-pose evaluation, use the ViPE annotations released for WEB360 if permitted under the WEB360-only constraint and available for the chosen clips. These are model estimates, not ground truth. If unavailable or disallowed, estimate pose and depth from the WEB360 clips and document the method, failure rate, and scale assumptions. [ViPE project](https://research.nvidia.com/labs/toronto-ai/vipe/)
- **Generated outputs:** Condition on held-out WEB360 input frames and, for the pose-conditioned variant, matched pose trajectories. Captions describe and stratify scenes; the inspected SVD training path is image-conditioned, not text-conditioned. Generated outputs are not an additional reference dataset.
- **Derived controls:** Create corrupted versions of WEB360 validation clips, such as artificial seam offsets, flicker, and pose perturbations, to test metric sensitivity. These are diagnostic controls, not independent real-data baselines.

Verify that the WEB360 files, source identifiers, captions, and any pose/depth annotations actually available for the project can be matched before building the splits. Keep a manifest with clip ID, source ID, split, scene category, content type where known, frame rate, resolution, and annotation availability. Unknown provenance should be flagged; use duplicate and visual similarity checks to group related clips conservatively.

## Train, validation, and test

Split by original source video, not by frame or clip, so clips from the same source cannot cross splits. Identify near duplicates across sources and keep each duplicate group in one split. A provisional allocation is **70% train, 15% validation, and 15% test by source group**, adjusted to preserve scene, motion, and real/game diversity. Record counts of independent sources and clips in each split. If reliable source grouping is unavailable, document the resulting leakage risk and do not claim source-independent evaluation.

- **Train:** Fine-tune pretrained SVD on contiguous training-split video windows, conditioning on the first frame. For the pose variant, align a relative pose with every sampled frame. Only training-split data may fit model or learned evaluator parameters; preserve source grouping before extracting windows or resizing. Document pretrained weights, fine-tuned parameters, transforms, and training data provenance.
- **Validation:** Tune model choices, define eligible frame pairs and masks, calculate reference baselines, review generated outputs and derived controls, and select acceptance thresholds. Keep any learned evaluator training separate from its validation data.
- **Test:** Use untouched source groups for the final evaluation after freezing the model, preprocessing, pair selection, metric implementation, sample counts, and thresholds. Do not retune on test results. Report the number of eligible source videos and frame pairs for each metric.

The SVD_Xtend `dataset_split.py` helper shuffles video folders into train and validation only, without an explicit source-grouped test split. Replace or wrap it with frozen source-group manifests. The separate zero123pano loader also uses its validation selection for test; do not use that split as an independent test.

## Primary metrics

### Requirement 1: Correct panoramic content distribution

**Latitude-band FID, lower is better.** Extract matching perspective crops at predetermined yaw and latitude positions from generated frames and held-out WEB360 reference frames. Report FID per latitude band, an overall score, and the worst band. Sample a fixed number of frames and crops per source group; adjacent frames are correlated and should not be counted as independent scenes.

**Purpose:** Measure distribution-level differences in visual content and quality across the sphere. FID does not independently establish panoramic layout or preservation of the conditioning scene. Also assess input-scene preservation in stable visible regions using perceptual similarity and human review, and report results by time from the input frame; mask genuine scene changes and occlusions.

**Baseline data:** Repeatedly compare matched, source-disjoint subsets of WEB360 validation videos with equal sample counts. Estimate uncertainty by resampling source groups. Repeat using the frozen procedure on test data for the final comparison.

### Requirement 2: Realistic panoramic motion

**Spherical motion distribution distance, lower is better.** Estimate flow on reference and generated clips at matched frame rates and temporal intervals, convert flow to angular motion, and compare distributions of speed and direction by latitude. Specify the distance, angular bins, weighting, and flow estimator before evaluation. Where reliable, stratify by camera-dominated and object-dominated motion.

**Purpose:** Measure how closely generated motion patterns resemble those in WEB360. This is a distribution-level realism test and does not establish that a particular requested motion was followed. Report temporal warp error separately, including by time from the input, to detect flicker and late drift.

**Baseline data:** Compare matched, source-disjoint WEB360 validation subsets using the same estimator and sampling. Exclude or flag unreliable flow estimates using a predefined quality rule and report coverage.

### Requirement 3: Left-to-right continuity

**Excess seam discontinuity, lower is better.** Compare the color difference across the wraparound boundary with the distribution of differences across ordinary adjacent columns in the same frame. Fix the color space, local comparison method, and aggregation rule. Report per-clip median and high-percentile results.

**Purpose:** Detect an artificial seam while accounting for ordinary image edges. Measure each output frame and report input seam score, generated seam score, high-percentile errors and temporal variation. Use seam-centered perspective views in human review to detect broken structures that a pixel score can miss.

**Baseline data:** Compute the same score on WEB360 validation frames. Manually inspect high-scoring references for capture and stitching artifacts before setting the cutoff. Use artificially shifted seams to confirm sensitivity.

### Requirement 4: Same scene from different camera poses

For the pose-conditioned SVD variant, use two complementary primary measures on a curated subset of WEB360 frame pairs:

1. **Target-view perceptual error, lower is better:** Compare each generated target panorama with its captured WEB360 target frame using LPIPS or a specifically documented perceptual feature distance on matching perspective crops. Report stable, mutually visible regions separately from moving and newly revealed regions where masks are reliable.
2. **Cross-view reprojection error, lower is better:** Reproject overlapping visible regions between generated views using estimated pose and depth, then compute a defined photometric or perceptual residual. Exclude invalid and occluded regions and report the retained pixel fraction.

**Purpose:** The first measures fidelity to the observed target at the requested pose; the second measures consistency between generated views. Neither alone establishes correct 3D geometry.

**Baseline data:** Select WEB360 validation clips with sufficient estimated camera translation, overlap, and reliable pose/depth. Measure reprojection error between captured frame pairs using the same masks and estimator. For target-view scores, use real target images as the reference, and include simple baselines such as copying the source panorama and geometry-based warping when feasible. Report metrics by estimated pose separation and overlap, plus human inspection of representative pairs. Fix seeds and frame pairs before final test.

These are estimated-geometry tests: temporal changes, inaccurate pose/depth, and occlusion can affect the scores. Rotation-only tests are useful but do not demonstrate translation or parallax. Estimated translation may have uncertain scale; report its units and calibration or use clearly labeled relative units.

For the pose-conditioned variant, also assess pose-control behavior: hold input and seed fixed, vary the trajectory, and check whether estimated output motion responds in the intended direction. Use independent estimation or human review when possible and report estimator failures. For standard image-conditioned SVD without explicit pose input, report scene preservation and measurable cross-view consistency only; do not claim requested-pose control or target-pose fidelity.

## Secondary metrics

- **Requirement 1:** Valid spherical coverage and human ratings of panoramic layout and quality by latitude. Coverage detects missing regions; human review checks whether distribution scores track visible defects.
- **Requirement 2:** Temporal warp error in non-occluded regions for flicker; motion-control error against a supplied flow condition when applicable. If the same estimator creates and evaluates the condition, cross-check with an independent estimator or human review.
- **Requirement 3:** Seam gradient discontinuity, temporal variation in seam error, and human assessment of seam-centered views. These detect broken edges, intermittent seams, and structural failures.
- **Requirement 4:** Spherically weighted PSNR and SSIM against the target, feature-match success, and estimated pose error where a reliable independent pose estimate is available. State masks and spherical weighting. Do not treat estimated pose as ground truth.
- **Cross-cutting:** Human graphics-quality and frame-consistency ratings, assessed separately. A smooth or statistically plausible output can still be blurry or visibly incorrect.

Chamfer distance and volumetric IoU, used for 3D reconstruction in the [Zero-1-to-3 paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Liu_Zero-1-to-3_Zero-shot_One_Image_to_3D_Object_ICCV_2023_paper.pdf), require suitable reference geometry and are not primary metrics under this WEB360-only plan. Comparisons to estimated geometry should be labeled diagnostic.

## Baselines and acceptance thresholds

1. **Freeze the protocol:** Define output resolution, frame rate, length, crop positions, sampling counts, pose ranges, masks, and metric implementations. Match preprocessing between generated and reference material.
2. **Measure reference variation:** On validation sources, calculate real-versus-real distribution scores and real frame-pair reprojection scores. Bootstrap by source group and report confidence intervals. For seam scores, record the real-data distribution and inspect outliers; real source material may have defects.
3. **Measure model baselines:** Compare pretrained SVD and fine-tuned SVD on the same held-out input frames, seeds, resolution, frame count, FPS and sampling settings. Include static input-frame repetition, which can appear temporally stable while failing the motion requirement. For pose conditioning, include a no-pose or zero-pose ablation and, where feasible, geometry-based warping on the same target pairs. Keep padding fixed for the principal comparison; run padding on/off separately to distinguish its effect from fine-tuning. Report conditions that a baseline cannot accept rather than implying an equivalent pose-control capability.
4. **Check sensitivity:** Apply controlled seam, flicker, and pose/depth perturbations to validation examples. Confirm that the relevant metrics worsen and inspect failures.
5. **Set candidate thresholds with reviewers:** Collect absolute pass/fail or quality ratings for each requirement on randomized validation samples, including WEB360 controls and generated results. Choose metric thresholds in relation to observed human acceptability and reference variation. A preference for one model over another is not an absolute acceptance threshold.
6. **Validate and freeze:** Check false passes and false failures across scene types, latitude, motion, and pose separation. Record the cutoff, sample size, masks, and required coverage for each primary metric. If reference data is insufficient for a reliable cutoff, mark the metric provisional rather than inventing a number.
7. **Evaluate the held-out test split:** Report each primary and secondary result, confidence intervals, per-condition breakdowns, and a high-percentile or failure-rate view where applicable. Require each primary criterion to pass if that is the agreed product policy; retain human review for borderline cases.

For stochastic generation, report the mean or distribution across a fixed number of predetermined seeds as the main result. If reporting best-of-N, label it separately and fix N. The local `evaluate_perceptualsim.py` utility selects the best result across samples separately for each metric, so those scores can be optimistic and may describe different generated images.

## Incremental training and evaluation

Use the same source-group split at every stage. Resolution examples below are proposed experiments, not evidence that the hardware can run them. Preserve the 2:1 ERP aspect ratio and use the same resize procedure for references and outputs.

1. **Pipeline smoke test:** Run a small, representative training-split subset at 256 × 128 with a short clip, batch size 1, and a brief step budget. Generate validation samples and run every intended metric on a small validation subset. Confirm frame/pose alignment, loss and gradient behavior, finite outputs, checkpoint save/resume, model export/reload, and repeatability with fixed seeds. Check that synthetic seam and temporal corruptions move their scores in the expected direction. This stage verifies plumbing, not model quality.
2. **Pilot at the current script resolution:** Use 512 × 256 and eight frames as in the local SLURM script. Train on a larger training subset, compare with pretrained SVD and static-input baselines on fixed validation inputs, and inspect seam, motion, scene preservation, and any pose response. Profile training and evaluation memory and throughput. Advance only when data alignment and evaluation are credible, runs complete reliably, and validation examples show no unresolved major failure.
3. **Scale deliberately:** Test 1024 × 512, retaining frame count and batch size initially, then adjust clip length or effective batch in separate experiments if needed. Run a short memory and throughput probe before a longer job. Select resolution and training duration from validation quality, coverage, and resource measurements; record all changes. Recompute real-data baselines and thresholds at the final evaluation resolution because scores can change with preprocessing and scale.
4. **Final training and test:** Freeze the selected architecture, split, preprocessing, checkpoint selection rule, metrics, and thresholds. Train using the training split; use validation only for the predeclared checkpoint selection. Run the held-out test once under the frozen protocol. Keep lower-resolution stage results as diagnostic evidence, not final acceptance results.

Do not assume that a checkpoint trained at one resolution automatically transfers well to the next. Compare a continued run with an otherwise matched run initialized from the pretrained model when resources permit, and choose using validation. Save enough checkpoints for the declared selection rule.

## Hardware, SLURM, and reproducibility

Record a run manifest for each stage: SLURM job ID, partition, GPU model and actual VRAM per GPU, GPU count, CPU cores, host RAM request, wall-time limit and elapsed time, node count, software versions, precision, per-device batch, gradient accumulation, process count, resolution, frames, checkpoint settings, and code/model revisions. Log peak allocated and reserved GPU memory, host memory, steps per second, data-loading stalls, and GPU-hours. Measure training, validation, and inference separately; profile a representative full step including optimizer update and a representative decode.

The current `SVD_Xtend/train_svd.slurm` requests one node, two GPUs on `gpuH200x8`, 16 CPUs per task, `--mem=50G`, a 12-hour limit, fp16, batch size 1 per GPU, 512 × 256, and eight frames. `--mem=50G` is host RAM, not GPU VRAM. The separate validation SLURM file requests `gpuA100x4` and currently runs `one_off_val.py`; it should not be assumed to run the pose-conditioned evaluation. Partition names and available GPU memory are cluster-specific; verify the actual allocation with the cluster before setting resource requests.

Start with a measured single-GPU pilot if supported, then use more GPUs or a larger-memory GPU only when profiling justifies it. Data parallelism ordinarily replicates the model on each GPU, so two GPUs do not automatically pool VRAM for a single sample. Confirm that `accelerate` launches the intended number of worker processes and verify effective global batch = per-device batch × accumulation steps × participating processes. Set wall time and checkpoint cadence from measured throughput and allow time for validation and saving. Record the checkpoint selected for evaluation, and account for retries and queue time in planning.

Before scaling, verify the local pose-conditioned training and inference paths are equivalent: save and restore the trained pose projector as well as the UNet, provide the same pose tokens in evaluation, and reconcile FPS/motion-bucket and circular-padding settings. The standalone validation script constructs a standard SVD pipeline, and the final pipeline export shown in `train_svd.py` does not explicitly save the pose projector; checkpoint hooks do save it. Confirm end-to-end reload before treating a pose-conditioned result as valid. Do not assume a checkpoint is usable for inference merely because training completed.

### Hardware execution protocol

The following resource requests are **starting proposals**, not measured requirements or promises of cluster availability. Confirm partition names, GPU memory, node limits, storage paths, account and queue policy on the target cluster. Do not submit a production job until the preflight gates pass.

1. **Preflight and run setup:** Freeze the source-group split manifests and record the code revision, SVD checkpoint revision, data and pose manifest versions, dependency versions, SLURM script, and complete command. Verify 2:1 input resizing and frame/pose indexing. Establish a run directory with separate checkpoints, logs, validation outputs, metrics and configuration. Verify adequate scratch and checkpoint storage, data access, and write permissions. Test checkpoint resume and independent reload of the pose projector and UNet before a long pose-conditioned run.
2. **Small smoke job:** Request one available A100-class GPU initially, one node, and host memory/CPUs based on cluster policy; use the existing 50 GB and 16 CPUs as initial requests only if the cluster permits. Run 256 × 128, eight frames and per-device batch 1 for a short fixed step budget. If unsupported, document the failure and choose a compatible low 2:1 resolution. Verify finite loss and gradients, nonempty generated outputs, expected metric sensitivity to controlled defects, pose alignment, and successful checkpoint resume/reload. Capture peak VRAM and host RAM for training and validation. No quality claim is made at this stage.
3. **Pilot training:** Request one GPU initially and run 512 × 256, eight frames, batch 1, matching the existing training script's data dimensions. Profile a representative forward, backward and optimizer step and a separate generation/decode, including warm-up. Compare fixed validation inputs with pretrained SVD and static-frame repetition. Proceed only when repeated runs complete within resource limits, metrics and masks pass inspection, checkpoint restoration works, and no major seam, drift, or pose-alignment failure remains unresolved. Use multiple GPUs only if the single-GPU profile and throughput justify them.
4. **High-resolution probe:** Request an H200-class GPU if available and justified by measured memory needs. Attempt 1024 × 512 with the same frame count and batch size first. Measure peak memory, step time, decoding, and validation coverage. If the run runs out of memory, record the failure, then test a documented mitigation such as activation checkpointing, smaller decode chunks, or a smaller resolution; remeasure quality and throughput. Gradient accumulation can restore effective batch size but does not reduce the memory needed for one sample. Do not treat a successful inference-only probe as evidence that training fits.
5. **Final run and test:** Select the final resolution, GPU type/count, batch/accumulation, precision, duration, and checkpoint policy from validation results and measured cost. Run the frozen training plan, choose the checkpoint using the predeclared validation rule, then run the held-out test with the fixed evaluation path. Archive SLURM logs, manifest, generated samples, metric reports and checkpoint identifiers. Recompute reference baselines at the final evaluation resolution.

For each candidate, estimate training wall time as planned optimizer steps divided by measured optimizer steps per second, then add measured validation, checkpoint, startup, and recovery overhead. Estimate GPU-hours as allocated GPUs multiplied by elapsed job hours; record queue time separately. Request a wall-time buffer based on the pilot and cluster limits, and schedule checkpoints often enough to limit lost work. Avoid `checkpoints_total_limit=1` if that would delete candidates needed by the validation selection policy.

**Resource decision record:** For each stage capture: stage and purpose; GPU type, count and VRAM; SLURM partition, account, node count, CPU and host-memory requests; resolution, frames, precision, batch and accumulation; measured peak allocated/reserved VRAM, peak host RAM, throughput, elapsed time and GPU-hours; selected checkpoint; failure or completion; and the decision to advance, repeat or change one variable. CPU/RAM requests, steps, and job time remain estimates until measured. Match the baseline and fine-tuned evaluation settings, and record any hardware-dependent precision differences.

## Interpretation

The resulting thresholds support claims about performance on the held-out WEB360 distribution and the curated pose subset. They do not establish performance for scenes, motion, camera translations, or time horizons absent from the dataset. The 360DVD user study offers a useful evaluation design, but its preference percentages are not directly usable as numerical acceptance thresholds for this project.

## Implementation and handoff

- **Local dataset.** The verified WEB360 ZIP, extracted MP4s, and audit outputs are in `downloads/web360-audit/`, which Git ignores. Together they occupy about 12 GB. The legacy Delta path was absent from the project directory listing. The data still needs to be staged on Delta.
- **Overlap audit.** Sampled 42,458 frames at 4 fps from all 2,114 MP4s. The comparison used 256-bit grayscale difference hashes, circular yaw shifts, temporal alignment, and a higher-resolution Pearson luminance correlation check. SHA-256 confirmed four byte-identical pairs. The visual pass flagged 70 additional candidate pairs, 50 with median correlation of at least 0.98. Evidence is in `exact_duplicates.csv`, `overlap_candidates.csv`, and `fingerprints.jsonl` in the audit directory.
- **Frozen split.** `scripts/split_web360.py` links all 74 reported pairs, takes connected components, and assigns whole components using a versioned SHA-256 key and 70/15/15 group buckets. The manifest has 1,435 training, 339 validation, and 340 test clips across 2,040 groups. All reported links stay within one split, and reversing input row order reproduces the manifest byte-for-byte. The release lacks original-video IDs, so separation for sources with non-overlapping excerpts remains unverified.
- **Local reviewer.** `web360_review/` provides side-by-side playback, matched sample seeks, yaw correction, and browser-local review decisions with CSV export. The server is stopped. Restart it from the repo with `python3 web360_review/serve.py`.
- **Delta smoke test.** `smoke.slurm` runs one GPU under Apptainer at 256 × 128 with eight frames and batch size 1. It checkpoints at step 5, resumes to step 10, and checks fixed-seed generation after reloading the exported UNet. `train_svd.py` adds opt-in finite loss and gradient checks. Local syntax checks passed. The Delta run and metric checks are pending. Stage training frame folders and validation reference images from the manifest before submission. The launcher takes those prepared directories as inputs.
- **Public research note.** The GitHub Pages repo was updated in commit `213ff0a`. The live page includes the audit, charts, schematic GIFs, and downloadable pair lists, split manifest, and splitter. [Fine-tuning Stable Video Diffusion for 360° panoramas](https://pranavathreya.github.io/research/svd-360/)
