# Rerun recordings for training and evaluation

Both scripts write `.rrd` files, opened with `uv run rerun <file>`. `rerun-sdk==0.22.1` is an explicit dependency: it is the newest version `lerobot==0.3.3` accepts (<0.23). Keep it to a few `rr.log` lines per script and log only what is easy to get.

## Evaluation (`evaluate.py`)

- One recording per trial: `trials/trial-NNN.rrd` replaces `trials/trial-NNN.npz`.
- Timeline `frame`. Logged: both cameras (JPEG), joint state and commands (`state/joint/j1..j7`, `command/joint/j1..j7`), `state/gripper`, `metrics/cube_lift_m`, `policy/latency_s`.
- `.mp4` files, `trials.jsonl` and `eval.yaml` are unchanged.

## Training (`training.py`)

- A small `TrainerCallback` logs whatever the Trainer logs (loss, grad_norm, learning_rate, epoch) as `train/<key>` on the timeline `step`.
- Output: `<output-dir>/train-<start-step>.rrd`. Every resume uses the same recording ID (the output dir), so `rerun train-*.rrd` shows the whole run as one recording.
- Scalars only, no images.
