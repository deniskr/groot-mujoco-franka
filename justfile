demo instruction:
  uv run mjpython run.py --viewer --instruction {{quote(instruction)}}

generate *args:
  uv run mjpython generate_training_data.py {{args}}

ffmpeg7 := `brew --prefix ffmpeg@7 2>/dev/null || echo /nonexistent`

check *args:
  DYLD_LIBRARY_PATH="{{ffmpeg7}}/lib:${DYLD_LIBRARY_PATH:-}" uv run check_dataset.py {{args}}

# HF Jobs: the groot-space image on the hardware `flavor` (`hf jobs hardware` lists them), with the
# bucket at /data. A job clones this branch's
# pushed HEAD, so push first. Follow a job with `hf jobs logs -f <id>`, list them with `hf jobs ps`.
hf := "uvx --from 'huggingface_hub>=2' hf"
job := hf + " jobs run --detach -v hf://buckets/deniskrivitski/groot-storage:/data"
image := "hf.co/spaces/deniskrivitski/groot-space"
clone := "git clone -q https://github.com/deniskr/groot-mujoco-franka.git /tmp/work/groot-mujoco-franka && cd /tmp/work/groot-mujoco-franka && git checkout -q " + `git rev-parse HEAD`
project := "/data/work/groot-mujoco-franka"

# Closed-loop evaluation. Results land in outputs/evaluations/<time>_<model>/ of the bucket's
# project clone; rerunning continues that folder.
eval-zero-shot trials="100" flavor="l4x1":
  {{job}} --flavor {{flavor}} --timeout 8h {{image}} bash -c "{{clone}} && bash job.sh uv run evaluate.py --model-path nvidia/GR00T-N1.7-3B --trials {{trials}} --out {{project}}/outputs/evaluations"

eval-ckpt step trials="100" flavor="l4x1":
  {{job}} --flavor {{flavor}} --timeout 8h {{image}} bash -c "{{clone}} && bash job.sh uv run evaluate.py --model-path {{project}}/outputs/groot-franka/checkpoint-{{step}} --trials {{trials}} --out {{project}}/outputs/evaluations"

# Extend the four existing evaluations to `trials` in total, one job each. Each job continues the
# model's latest folder with new seeds (trial 101 on), so nothing is rerun; its log should start
# with "continuing: ..., 100/300 trials done". About 1.5 h for zero-shot, 45 min per checkpoint on L4.
eval-extend trials="300" flavor="l4x1":
  just eval-zero-shot {{trials}} {{flavor}}
  for step in 6000 8000 10000; do just eval-ckpt $step {{trials}} {{flavor}}; done

# Publish checkpoint-<step> from the bucket to the HF model repo and tag it (publish_checkpoint.sh,
# passed inline, so nothing needs pushing first). target: main, or tag-only to leave main as it is.
# The evaluation rollouts go to the dataset deniskrivitski/groot-eval-rollouts, not the model repo.
# The job gets your HF token as a secret; it runs on CPU, the upload is the slow part.
model_repo := "deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube"

publish-ckpt step target="main":
  HF_TOKEN="${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}" {{job}} --secrets HF_TOKEN --flavor cpu-upgrade --timeout 2h {{image}} bash -c "$(cat publish_checkpoint.sh)" publish_checkpoint.sh {{step}} {{model_repo}} {{target}}

# Continue training from the latest checkpoint-N in outputs/groot-franka to --max-steps (10k).
# The last checkpoint is the final model; publish it with publish-ckpt. About 1.7 s/step plus a
# few minutes of loading and a 5-minute wait for the bucket mount to catch up.
# The log is appended to logs/train.log of the bucket's project clone.
train-resume flavor="l40sx1":
  {{job}} --flavor {{flavor}} --timeout 4h {{image}} bash -c "set -o pipefail; {{clone}} && mkdir -p {{project}}/logs && bash job.sh uv run python training.py --resume --output-dir {{project}}/outputs/groot-franka 2>&1 | tee -a {{project}}/logs/train.log"

# RL post-training (rl.py, settings in rl.yaml). Feasibility check: checkpoint-<step> through RLinf's
# policy for one episode, no Ray, side by side with the evaluate.py path. Debug files land in
# outputs/rl-check/<time>/ of the bucket's project clone.
rl-check step="10000" flavor="l40sx1":
  {{job}} --flavor {{flavor}} --timeout 1h {{image}} bash -c "{{clone}} && bash job.sh uv run python rl.py check --model-path {{project}}/outputs/groot-franka/checkpoint-{{step}} --out {{project}}/outputs/rl-check; status=\$?; sleep 120; exit \$status"

# PPO from checkpoint-<step>. Extra arguments override rl.yaml, e.g. `just rl 10000 l40sx1
# runner.max_epochs=2` for the smoke run. Checkpoints go to outputs/rl/, the log to logs/rl.log.
# The 5-minute wait at the end lets the bucket mount finish uploading, as in training.py.
rl step="10000" flavor="l40sx1" *overrides:
  {{job}} --flavor {{flavor}} --timeout 4h {{image}} bash -c "set -o pipefail; {{clone}} && mkdir -p {{project}}/logs && bash job.sh uv run python rl.py train rl.yaml actor.model.model_path={{project}}/outputs/groot-franka/checkpoint-{{step}} runner.logger.log_path={{project}}/outputs/rl {{overrides}} 2>&1 | tee -a {{project}}/logs/rl.log; status=\$?; sleep 300; exit \$status"


# Long PPO run in experiment pickcube_ppo_long: `iterations` more iterations from its newest
# complete checkpoint (model, optimizer, step), or from checkpoint-10000 if it has none. A
# checkpoint every 100 iterations; rl.yaml keeps the 3 newest (12 GB each). The timeout allows
# 80 s per iteration (about 68 s measured on one L40S, plus saves) and 30 min for startup.
# Log: logs/rl-long.log (appended). E.g. `just rl-long 500`, then `just rl-long 500` again.
rl-long iterations flavor="l40sx1" *overrides:
  {{job}} --flavor {{flavor}} --timeout $(( {{iterations}} * 80 / 60 + 30 ))m {{image}} bash -c "set -o pipefail; {{clone}} && mkdir -p {{project}}/logs && bash job.sh uv run python rl.py train --iterations {{iterations}} rl.yaml actor.model.model_path={{project}}/outputs/groot-franka/checkpoint-10000 runner.logger.log_path={{project}}/outputs/rl runner.logger.experiment_name=pickcube_ppo_long runner.save_interval=100 {{overrides}} 2>&1 | tee -a {{project}}/logs/rl-long.log; status=\$?; sleep 300; exit \$status"

# Export checkpoint global_step_<step> of pickcube_ppo_long to outputs/rl-export/long-step<step>, then
# evaluate it as eval-ckpt does (same seeds, so comparable with checkpoint-10000's 35%). Results land
# in outputs/evaluations/<time>_long-step<step>/. The 2-minute wait lets the bucket mount upload.
rl-eval step trials="300" flavor="l4x1":
  {{job}} --flavor {{flavor}} --timeout 8h {{image}} bash -c "{{clone}} && bash job.sh bash -c 'uv run python rl.py export {{project}}/outputs/rl/pickcube_ppo_long/checkpoints/global_step_{{step}} {{project}}/outputs/groot-franka/checkpoint-10000 {{project}}/outputs/rl-export/long-step{{step}} && uv run evaluate.py --model-path {{project}}/outputs/rl-export/long-step{{step}} --trials {{trials}} --out {{project}}/outputs/evaluations'; status=\$?; sleep 120; exit \$status"
