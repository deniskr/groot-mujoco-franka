---
name: training
description: "Use when post-training GR00T N1.7 with training.py on the HF Space (L40S): choosing steps/batch/checkpoint interval, estimating run time, starting/resuming/stopping a run, reading the training log, checking that checkpoints reached the bucket, or deciding when it is safe to pause the Space."
metadata:
  version: "1.0.0"
  source: session-experience
  measured_on: "2026-12-17, 1x L40S HF Space, 100-episode Franka dataset"
---

# Post-training GR00T N1.7 (training.py)

`training.py` fine-tunes `nvidia/GR00T-N1.7-3B` on `training_data/` (LeRobot v2.1, 100 episodes, 12.7k frames, 8,800 training samples after the action horizon) with the plain Hugging Face `Trainer`. The language model and vision encoder are frozen. The projector and the diffusion action head (~1.3 B parameters) are trained.

## Hyperparameters (defaults in training.py)

| Setting | Value | Source |
|---|---|---|
| `--max-steps` | 10 000 | NVIDIA's single-GPU N1.7 real-robot recipe (2k quick start, 10k–20k full) |
| `--batch-size` | 32 | Isaac-GR00T hardware guide: batch 32 on 1× L40, LLM and vision frozen |
| LR, schedule | 1e-4, cosine, 5 % warmup, weight decay 1e-5, grad clip 1.0 | read from `config.training` (Isaac-GR00T `TrainingConfig`) |
| optim, precision | `adamw_torch_fused`, bf16 + tf32 | `config.training` |
| `dataloader_num_workers` | 4 | with 0, the first shard blocked training for 65 s |
| `--save-steps` / `--save-total-limit` | 2000 (≈ 1 per hour) / 3 | user choice |

Keep `accelerator_config={"dispatch_batches": False}` (accelerate would otherwise cut `pixel_values` to `batch_size` rows) and `ignore_data_skip=True` (resume does not replay seen batches; GR00T's own launcher does the same). `CheckpointFormatCallback` copies `processor/` and `experiment_cfg/` into every `checkpoint-N`, so `run.py --model-path …/checkpoint-N` loads it directly.

## Measured timing and resources (1× L40S, batch 32)

- **Step time:** 1.71–1.73 s steady state.
- **Total run:** 10k steps take **4.8–5.1 h** wall clock, and 2000 steps take about 1 h.
- **Startup:** everything before the first step is short. Loading the model's checkpoint shards takes 2–4 s, and building the dataset stats takes under 1 s (`Generated 9 shards … Total steps: 8800, average shard length: 977.8`). The real wait is **62–93 s** for the first data shard to load (`Wait for shard … in 6x–9x seconds`). The 4 workers load their shards in parallel, so more workers do not lengthen it.
- **Checkpoint save:** about **1.5–2 min** per 24 GB save to the `/data` mount. The 50-step probe took 2:43 for training and 4:31 in total, including one checkpoint and the final `save_model`. With 5 saves, a 10k run spends about 8–10 min saving.
- **Shard reloading:** each worker reloads a shard about every 120 steps. The step time briefly rises to about 1.9 s, but `Wait … in 0.00 seconds` means training does not stall. The overhead is about 3 %.
- **GPU memory:** 40.4 / 45 GB at batch 32. Use `--batch-size 16` if anything else needs the GPU.
- **Host RAM:** about 36 / 60 GB with 4 workers. Drop to 2 workers if it keeps growing.
- **Data passes:** 10k × 32 / 8,800 ≈ **36 passes** over the data. The `epoch` value in the log is meaningless here: the Trainer counts `max_steps` as one epoch.
- **Estimating a new config:** steps × 1.72 s × (batch / 32) + about 3 min, assuming time per step scales linearly with batch size.

## Healthy log, for reference

- **Loss:** 0.57 → 0.05 within 100 steps, about 0.02 by step 2000. Noise of 0.018–0.03 is normal (flow matching samples a random timestep).
- **Gradient norm:** 0.3–0.5, well under the clip of 1.0.
- **Learning rate:** reaches 1e-4 at step 500 (5 % warmup), then decays on the cosine curve.
- **Probe runs:** a 50-step probe with `--max-steps 50` compresses the whole learning-rate schedule into 50 steps, so its loss is not comparable with a full run. Observed: 0.39 → 0.066 over 50 steps. A 1-step smoke test gave loss 0.75 with a gradient norm of 9.0, which is the untrained starting point. Its 67 s runtime was almost entirely the first shard load.
- **Misleading summary line:** `train_samples_per_second` in the final summary (5.9 for the probe) includes startup and saving. Use the progress bar's s/it instead.
- **Trainable parameter counts printed at startup:** DiT 1.09 B and SelfAttentionTransformer 0.20 B, so about 1.29 B trainable parameters.

## Running on the HF Space

1. **Probe first:** run `uv run python training.py --max-steps 50 --output-dir outputs/probe`. It measures s/step and peak memory (`nvidia-smi`).
2. **Clear old output:** before a fresh full run, `rm -rf outputs/groot-franka`. With `--resume`, a leftover probe checkpoint would bring back its nearly finished learning-rate schedule.
3. **Use tmux:** always run training in tmux, because the marimo terminal can close and kill it. `mkdir -p logs && tmux new -s train 'uv run python training.py 2>&1 | tee logs/train.log'`.
   - Detach: `Ctrl-b d`. Reattach: `tmux attach -t train`.
   - Scroll: `Ctrl-b [`, exit with `q`.
   - Follow the log: `tail -f logs/train.log`.
4. **Sleep time off:** turn off the Space sleep time for the run. A sleeping or restarting Space kills tmux too.
5. **Stopping:** press `Ctrl-C` in the session, or run `tmux send-keys -t train C-c`. Everything since the last checkpoint is lost, so stop just after a `Copying processor directory … checkpoint-N` line.
6. **Resuming:** `tmux new -s train 'uv run python training.py --resume 2>&1 | tee -a logs/train.log'`.
   - Check that the progress bar starts at N/10000 and the learning rate continues from where it was. A value near 1e-6 means it restarted warmup.
   - A checkpoint can be resumed only if it has `optimizer.pt`, `scheduler.pt`, `rng_state.pth`, `trainer_state.json`, all `model-0000X-of-00003.safetensors` shards and the index.

## Checkpoints, bucket storage and billing

- **Size:** a checkpoint is **24 GB**: 12.6 GB is the full 3B model in 3 shards (4.99 + 4.97 + 2.62 GB), and 13.0 GB is `optimizer.pt`. The final `save_model` adds another 12.6 GB.
- **Rotation:** the Trainer saves the new checkpoint before deleting the oldest one. Peak usage is therefore (limit + 1) × 24 GB.
- **Storage limit:** `/data` is the `groot-storage` bucket, mounted with hf-mount (FUSE). A free account has **100 GB of private storage** in total. Uploads over the limit fail with `403 Private storage limit reached`, but the files still show up locally.
  - Delete unused data with `hf buckets rm <user>/groot-storage/cache --recursive`; the Space no longer uses `cache/`.
  - Delete a no-longer-needed old checkpoint before the next save.
- **Re-uploading refused files:** the mount does not retry refused uploads by itself. After freeing space, `touch *` in each affected `checkpoint-N` folder re-queued them, and all the files then reached the bucket (2026-12-17). See the `hf-job` skill.
- **Shutdown:** the mount gets only a short time to finish uploading when the Space stops (45 s by default), so files not yet uploaded are lost when the Space pauses.
- **Verify before pausing:** compare `ls -la outputs/groot-franka/checkpoint-N` in the Space with `hf buckets list <user>/groot-storage/work/groot-mujoco-franka/outputs/groot-franka/checkpoint-N -R` on the Mac. Every size must match. Or run `uv run --script wait_for_upload.py <user>/groot-storage outputs/`, which needs `huggingface_hub>=2`; the project's 0.36.2 has no bucket API.
- **Stray files:** `.tmp*` files that exist only in the bucket are mount leftovers. Delete them with `hf buckets rm … --recursive --include "*.tmp*"`, doing a `--dry-run` first.
- **Billing:** an L40S costs $1.80/h, billed while *Starting* or *Running*. Paused time is not billed (`hf spaces pause <user>/groot-space`). The Space's `HF_TOKEN` is read-only, so it cannot upload with `hf buckets cp/sync`.

## Harmless startup warnings

- **Albumentations "new version available":** GR00T pins 1.4.18, so do not upgrade. Silence it with `NO_ALBUMENTATIONS_UPDATE=1`.
- **"flash_attn is not installed … sdpa":** this is deliberate, because the project excludes flash-attn. It affects only the frozen Qwen3-VL backbone, at an estimated ≤ 10–15 % speed cost.
- **`compute_dtype` / `output_dim` FutureWarnings:** these come from NVIDIA's `dit.py`, and `diffusers` is pinned.
- **TF32 API deprecation and "Could not estimate the number of tokens":** both are noise.

## Validating checkpoints

Do not evaluate on the same GPU while training runs: 40 of 45 GB is in use.

1. **Training loss:** this only shows that the model fits the data.
2. **Open-loop error:** in Isaac-GR00T, run `gr00t/eval/open_loop_eval.py --model-path …/checkpoint-N --traj-ids 0 1 2 3 4`. The MSE/MAE should fall from checkpoint to checkpoint.
3. **Closed-loop success rate:** run `run.py --model-path …/checkpoint-N --trials 20 --results …`. The cube positions are fixed (`rng(0)`), so runs are comparable. Run it on the base model and on each kept checkpoint, and pick the best success rate, not necessarily the last checkpoint. With 100 demos and about 36 data passes, later checkpoints can overfit.
