demo instruction:
  uv run mjpython run.py --viewer --instruction {{quote(instruction)}}

teleop *args:
  uv run mjpython teleop.py {{args}}

generate *args:
  uv run mjpython generate_training_data.py {{args}}

replay *args:
  uv run replay.py {{args}}

dataset *args:
  uv run dataset.py {{args}}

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
eval-zero-shot trials="100" flavor="l40sx1":
  {{job}} --flavor {{flavor}} --timeout 8h {{image}} bash -c "{{clone}} && bash job.sh uv run evaluate.py --model-path nvidia/GR00T-N1.7-3B --trials {{trials}} --out {{project}}/outputs/evaluations"

eval-ckpt step trials="100" flavor="l40sx1":
  {{job}} --flavor {{flavor}} --timeout 8h {{image}} bash -c "{{clone}} && bash job.sh uv run evaluate.py --model-path {{project}}/outputs/groot-franka/checkpoint-{{step}} --trials {{trials}} --out {{project}}/outputs/evaluations"

# Continue training from the latest checkpoint-N in outputs/groot-franka to --max-steps (10k),
# then save the final model there. About 1.7 s/step plus a few minutes of loading and saving.
# The log is appended to logs/train.log of the bucket's project clone.
train-resume flavor="l40sx1":
  {{job}} --flavor {{flavor}} --timeout 4h {{image}} bash -c "set -o pipefail; {{clone}} && mkdir -p {{project}}/logs && bash job.sh uv run python training.py --resume --output-dir {{project}}/outputs/groot-franka 2>&1 | tee -a {{project}}/logs/train.log"
