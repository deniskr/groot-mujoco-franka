---
name: hf-job
description: "Use when running a long job (training, batch evaluation) on the groot Hugging Face Space or as an HF Job: keeping it alive after the browser closes, writing large outputs to the /data bucket mount, checking that files really reached the bucket, hitting the 403 storage limit, cleaning up the bucket, or pausing the Space without losing data or paying for idle GPU."
metadata:
  version: "1.0.0"
  source: session-experience
  learned_on: "2026-12-17, groot-space on 1x L40S, bucket groot-storage mounted at /data"
---

# Running jobs on the Hugging Face Space (and HF Jobs)

The Space is a private Docker Space (`<user>/groot-space`; deployment files in `../groot-space`). The only way in is the marimo editor and its built-in terminal: there is no PRO plan, so no SSH or Dev Mode. Code is pulled from GitHub with `sync-code`. `/data` is the Storage Bucket `<user>/groot-storage`, mounted read-write with **hf-mount (FUSE)**; `mount | grep /data` shows `hf-mount on /data type fuse`. For the training run itself (timings, checkpoints, resume), see the `training` skill.

## Keep a long job alive

- **Use tmux, always.** A process started in the marimo terminal dies when that terminal tab closes, and the tab can close for no visible reason (it killed a training run after an hour). tmux is in the image and runs its own server, so jobs survive closing the tab or the browser.
  - `mkdir -p logs && tmux new -s job '<command> 2>&1 | tee logs/job.log'`. Use `tee -a` when restarting into the same log.
  - Detach: `Ctrl-b d`. Reattach: `tmux attach -t job`. List sessions: `tmux ls`.
  - Scroll: `Ctrl-b [`, then arrows or PgUp, then `q`. The mouse wheel works only after `Ctrl-b :` and `set -g mouse on`, and may still not work in the browser terminal, so prefer `less` or `tail -f logs/job.log`.
  - Stop: `Ctrl-C` inside the session, or `tmux send-keys -t job C-c`, or `tmux kill-session -t job`. Check with `nvidia-smi` that GPU memory was released.
- **Turn off the Space's sleep time** for the run, in Space settings. A sleeping or restarting Space kills the container, tmux included. Turn it back on afterwards.
- **One GPU job at a time.** Training uses about 40 of the L40S's 45 GB, so an evaluation on the same GPU would run out of memory and could crash the training.

## The /data bucket mount: how it really behaves

- **Upload timing:** files are uploaded **in the background after `close()`**. A file shows up in `ls` immediately, whether or not it has reached the bucket, and there is no status command or log visible from inside the Space.
- **Failures are silent:** a failed upload (the 403 quota error, for example) leaves the file visible locally but missing in the bucket, with no error in the job.
- **No automatic retry: re-trigger with `touch`.** A refused file stays pending and is not retried by itself; hf-mount re-queues it only after another write, an fsync or a metadata change. What worked (2026-12-17): after freeing bucket space, run `touch *` inside each affected checkpoint folder (`cd outputs/groot-franka/checkpoint-N && touch *`). Within minutes all files, including the 13 GB `optimizer.pt`, appeared in the bucket with matching sizes. `touch *` skips hidden files, so use `find <dir> -type f -exec touch {} +` to cover subfolders such as `experiment_cfg/` and dotfiles. Re-check with `hf buckets list` afterwards.
- **Shutdown: unuploaded data is lost.** On stop or pause, hf-mount tries to flush for at most `--flush-shutdown-timeout-ms` (45 s by default), then logs "Unflushed data for this mount is lost". A 24 GB checkpoint cannot upload in 45 s, so **never pause or restart before verifying the uploads**.
- **Bucket-only files:** the bucket can contain files the mount hides. Three `.tmp*` files of 12.6 GB appeared in the bucket next to checkpoint shards, invisible to `ls` or `find` in the Space. Clean them from the Mac CLI, not through the mount.
- **Unreliable for caches and git clones:** earlier, wheels unpacked by uv lost files on the mount, the MuJoCo Menagerie git clone came out corrupt, and loading models from it was slow. So `start.sh` keeps the uv cache, robot descriptions and `HF_HOME` models on the image's own disk. Do not move them back to `/data`.
- **Version needed:** the project's `huggingface_hub` (0.36.2) has **no bucket API**. Use the `hf` CLI on the Mac, or a PEP 723 script that declares `huggingface_hub>=2` (2.8.0 was current), e.g. `wait_for_upload.py`.

## Storage limit (free account)

- **Size of the limit:** **100 GB of private storage in total**, shared by all private models, datasets and buckets. Over it, writes fail with `403 Forbidden: Private storage limit reached for user …`. Through the mount you only see files that never arrive.
- **Check usage:** `hf buckets info <user>/groot-storage` (`size` is in bytes). Plan for peaks: the HF Trainer writes the new checkpoint before rotating out the old one.
- **Server-side copies count too:** `hf buckets cp` from bucket to bucket is also refused with the 403 when over the limit.
- **Free space:** delete what the Space no longer uses, such as the old `cache/` from before caches moved to the image (`hf buckets rm <user>/groot-storage/cache --recursive`). Also delete old checkpoints before the next one is written.
- **Bigger artifacts:** for large outputs, consider writing to the container's local disk (an L40S Space has 380 GB) and uploading explicitly with `hf buckets sync`, so failures are visible. That needs a **write** token in the Space; the current `HF_TOKEN` secret is read-only.

## Verify before pausing

1. **Stop the job first,** so no file is still open.
2. **Compare sizes.** In the Space, run `ls -la <dir>`. On the Mac, run `hf buckets list <user>/groot-storage/<path-under-/data> -R`. Every file must exist with the same byte size. Timestamps differ and don't matter: the mount keeps file times in memory only.
3. **If files are missing,** free space if the bucket is near 100 GB, then `touch` the missing files in the Space to re-queue them, and compare again.
4. **Or wait for the uploads:** `uv run --script wait_for_upload.py <user>/groot-storage <dir>` polls every 30 s until local and bucket sizes all match, or gives up after `--timeout-min` (default 60) and lists the missing files. It needs a token that can read the bucket.
5. **Only then pause:** `hf spaces pause <user>/groot-space`.

## Bucket CLI cheat sheet (run on the Mac)

```
hf buckets list <user>/groot-storage/<prefix> -R -h      # files, recursive, human-readable sizes
hf buckets info <user>/groot-storage                     # total size, file count
hf buckets rm <user>/groot-storage/<prefix> --recursive --include "*.tmp*" --dry-run   # preview a pattern delete
hf buckets rm <user>/groot-storage/<prefix> --recursive --include "*.tmp*"
hf buckets cp hf://buckets/<user>/groot-storage/a hf://buckets/<user>/groot-storage/b   # server-side copy
hf buckets sync ./dir hf://buckets/<user>/groot-storage/dir   # explicit upload, reports failures
```

- **Always `--dry-run` first:** deletes are permanent, because buckets have no history, and `--recursive` without `--include` removes everything under the prefix.
- **Paths:** `/data` is the bucket root, so `/data/work/groot-mujoco-franka/outputs` corresponds to `work/groot-mujoco-franka/outputs` in the bucket. Look there in the web UI, not at the top level.

## Billing

- **When the Space is billed:** per minute while *Starting* or *Running*, whether or not anything is running in it. Build time is free, and **paused time is not billed**. Rates: L40S $1.80/h (8 vCPU, 62 GB RAM, 48 GB GPU of which about 45 GB is usable, 380 GB disk); CPU Upgrade $0.03/h.
- **Restarting:** `hf spaces restart <user>/groot-space` restarts on the configured hardware, and billing starts at boot. Switch to CPU Upgrade first if you only need to look at files.
- **Bucket storage:** free within the 100 GB. A free account cannot go over it, which is why you get the 403.

## HF Jobs (`hf jobs run`): not tried yet

According to the HF docs, a bucket mounts into a Job the same way: `hf jobs run -v hf://buckets/<user>/groot-storage:/data <image> <command>`. It uses the same hf-mount, so everything above applies: background uploads, silent 403s, data lost if the job ends before the flush. Jobs end when the command exits, so finish with an explicit `hf buckets sync`, or verify uploads before trusting the outputs. Check the current `hf jobs` docs before first use.
