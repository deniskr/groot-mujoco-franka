#!/usr/bin/env bash
# Runs inside an HF Job on the groot-space image (see the job recipes in the justfile), from the
# project clone the recipe made: fetch Isaac-GR00T, build the venv, then run the given command.
# The bucket is mounted at /data.
#   job.sh <command...>
set -euo pipefail

# The image holds these caches, but only start.sh points at them, and a job doesn't run it.
export HF_HOME=$HOME/.cache/huggingface                       # GR00T-N1.7-3B, Cosmos-Reason2-2B
export UV_CACHE_DIR=$HOME/.cache/uv                           # Python wheels
export ROBOT_DESCRIPTIONS_CACHE=$HOME/.cache/robot_descriptions  # Panda and 2F-85 models
# Both models are already in HF_HOME; without this, the gated repos would be looked up online,
# which fails without a token. A job that gets HF_TOKEN and needs the Hub passes HF_HUB_OFFLINE=0.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
# Offline, transformers' check whether the backbone's tokenizer derives from Mistral raises
# instead of falling back; Isaac-GR00T's gr00t/__init__.py short-circuits it behind this flag.
# run.py sets it itself, training.py doesn't.
export GROOT_PATCH_MISTRAL=1
export NO_ALBUMENTATIONS_UPDATE=1

GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/NVIDIA/Isaac-GR00T.git ../Isaac-GR00T
git -C ../Isaac-GR00T -c advice.detachedHead=false checkout -q dac54b3
uv sync --locked
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$@"
