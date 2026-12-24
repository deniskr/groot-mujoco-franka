#!/usr/bin/env bash
# Publishes checkpoint-<step> from the bucket to the HF model repo, then tags it checkpoint-<step>.
# Runs inside an HF Job with the bucket at /data (see `just publish-ckpt`), so the weights go
# bucket -> Hub without passing through a laptop.
#   publish_checkpoint.sh <step> <repo> main      # the checkpoint becomes main
#   publish_checkpoint.sh <step> <repo> tag-only  # main keeps its weights; only the tag points at these
#   publish_checkpoint.sh rl-<step> <repo> main   # the RL export outputs/rl-export/long-step<step>, tagged rl-<step>
# Either way the evaluation rollouts (this checkpoint's and the zero-shot one) go to the dataset
# <eval-repo> (4th argument), not to the model repo, each under its evaluations/ folder name
# (<time>_<model>). A folder already in the dataset is updated in place, so re-publishing is safe.
set -euo pipefail
step=$1 repo=$2 target=$3 eval_repo=${4:-deniskrivitski/groot-eval-rollouts}
outputs=/data/work/groot-mujoco-franka/outputs
case $step in
  rl-*) model=long-step${step#rl-}; checkpoint=$outputs/rl-export/$model; tag=$step
        note="${step#rl-} PPO iterations from checkpoint-10000"; evals=$model ;;  # zero-shot is published already
  *)    model=checkpoint-$step; checkpoint=$outputs/groot-franka/$model; tag=$model
        note="step $step"; evals="zero-shot $model" ;;
esac
hf() { uvx --from 'huggingface_hub>=1.4' hf "$@"; }
latest_eval() { ls -d "$outputs"/evaluations/*_"$1" | sort | tail -1; }  # evaluate.py's <time>_<model> folders

du -sh "$checkpoint"/*
# Optimizer, scheduler and RNG state only matter for resuming training, and they are pickles.
# '.tmp*' are leftovers of an interrupted save. --delete removes the shards of the weights being
# replaced: a bf16 export has 2 shards and an fp32 checkpoint 3, and uploaded files are kept.
upload_weights() {
  hf upload "$repo" "$checkpoint" . "$@" --commit-message "$tag: weights and processor" \
    --exclude optimizer.pt --exclude scheduler.pt --exclude 'rng_state*' --exclude training_args.bin --exclude README.md \
    --exclude '.tmp*' --delete 'model-*.safetensors'
}
upload_evals() {
  for run in $evals; do
    folder=$(basename "$(latest_eval "$run")")  # kept as is in the dataset, e.g. 20261218-2205_checkpoint-10000
    hf upload "$eval_repo" "$outputs/evaluations/$folder" "$folder" --repo-type dataset --commit-message "$folder"
  done
}

if [ "$target" = main ]; then
  upload_weights
  hf repos tag create "$repo" "$tag" -m "$note"
else
  # Build the tagged commit on a scratch branch off main, tag it, then drop the branch.
  hf repos branch create "$repo" "publish-$step" --revision main
  upload_weights --revision "publish-$step"
  hf repos tag create "$repo" "$tag" -m "$note" --revision "publish-$step"
  hf repos branch delete "$repo" "publish-$step"
fi
upload_evals
echo "published $tag to $repo ($target), evals to $eval_repo"
