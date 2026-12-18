#!/usr/bin/env bash
# Publishes checkpoint-<step> from the bucket to the HF model repo, then tags it checkpoint-<step>.
# Runs inside an HF Job with the bucket at /data (see `just publish-ckpt`), so the weights go
# bucket -> Hub without passing through a laptop.
#   publish_checkpoint.sh <step> <repo> main      # the checkpoint becomes main
#   publish_checkpoint.sh <step> <repo> tag-only  # main keeps its weights; only the tag points at these
# Either way main's eval/ gains this checkpoint's evaluation (and the zero-shot one).
set -euo pipefail
step=$1 repo=$2 target=$3
outputs=/data/work/groot-mujoco-franka/outputs
checkpoint=$outputs/groot-franka/checkpoint-$step
hf() { uvx --from 'huggingface_hub>=1.4' hf "$@"; }
latest_eval() { ls -d "$outputs"/evaluations/*_"$1" | sort | tail -1; }  # evaluate.py's <time>_<model> folders

du -sh "$checkpoint"/*
# Optimizer, scheduler and RNG state only matter for resuming training, and they are pickles.
upload_weights() {
  hf upload "$repo" "$checkpoint" . "$@" --commit-message "checkpoint-$step: weights and processor" \
    --exclude optimizer.pt --exclude scheduler.pt --exclude 'rng_state*' --exclude training_args.bin --exclude README.md
}
upload_evals() {
  for run in zero-shot "checkpoint-$step"; do
    hf upload "$repo" "$(latest_eval "$run")" "eval/$run" "$@" --commit-message "eval/$run"
  done
}

if [ "$target" = main ]; then
  upload_weights
  upload_evals
  hf repos tag create "$repo" "checkpoint-$step" -m "step $step"
else
  # Build the tagged commit on a scratch branch off main, tag it, then drop the branch.
  hf repos branch create "$repo" "publish-$step" --revision main
  upload_weights --revision "publish-$step"
  upload_evals --revision "publish-$step"
  hf repos tag create "$repo" "checkpoint-$step" -m "step $step" --revision "publish-$step"
  hf repos branch delete "$repo" "publish-$step"
  upload_evals
fi
echo "published checkpoint-$step to $repo ($target)"
