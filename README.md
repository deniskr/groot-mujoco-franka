# groot-mujoco-franka

![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)

An NVIDIA Isaac GR00T N1.7 policy drives a simulated Franka Panda in MuJoCo from a language instruction and two camera views, in a closed loop. The repository also generates scripted demonstrations, post-trains the policy on them, trains it further with reinforcement learning and evaluates the result.

On 300 held-out scenes the policy lifts the cube in **52%** of trials (95% CI 46–57%), after post-training on 100 demonstrations and reinforcement learning. Post-training alone gives **35%**, and the base model **3%**.

- Model: [`deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube`](https://huggingface.co/deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube)
- Training data: [`deniskrivitski/franka-mujoco-pick-red-cube`](https://huggingface.co/datasets/deniskrivitski/franka-mujoco-pick-red-cube)

![RL checkpoint, trial 113: lifted at the second attempt](docs/success-rl500-trial113-second-attempt.gif)

*A success after reinforcement learning: trial 113, real time. Left: exterior camera. Right: wrist camera, as the policy sees it. The first close misses the cube. The gripper re-opens and grasps it at the second attempt, which no demonstration showed.*

![checkpoint-10000, trial 23: failed](docs/failure-ckpt10000-trial23-stops-short.gif)

*A failure: checkpoint-10000, trial 23, 6× speed. The cube is far from the robot. The gripper closes about 11 cm short of it and never touches it. The RL checkpoint fails this scene the same way.*

## Scope

A **demonstrator**: not a product, not maintained.

- **Simulation only.** There is no hardware interface. No policy here has run on a physical robot, and nothing is validated for real-robot safety.
- **One scene, one task.** The policy is evaluated on the distribution it was trained on, so the numbers say nothing about generalization.
- Contacts are not calibrated against a real Robotiq 2F-85.
- Weights and data are on the Hugging Face Hub, not in this repository.

## Architecture

```mermaid
flowchart TB
    I["instruction — 'pick up the red cube'"]

    subgraph OBS["observation, re-read every step"]
        E["exterior cam — 320×180 RGB, frames [t-15, t]"]
        W["wrist cam — 320×180 RGB, frames [t-15, t]"]
        S["state — eef_9d(9), gripper(1), joints(7)"]
    end

    P["GR00T N1.7 3B<br/>OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"]
    A["40-step chunk — joint targets(7) + gripper(1)"]
    M["MuJoCo — execute the first 28 steps<br/>15 Hz, 33 physics steps per control frame"]

    I --> P
    OBS --> P
    P --> A
    A --> M
    M -- "re-render both cameras, re-plan" --> OBS
```

| Piece | What is used |
|---|---|
| Policy | [`nvidia/GR00T-N1.7-3B`](https://huggingface.co/nvidia/GR00T-N1.7-3B), embodiment tag `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT` |
| Simulator | MuJoCo 3.10.0, elliptic friction cone, implicit-fast integrator |
| Arm | Franka Emika Panda (`panda_nohand`) + Robotiq 2F-85, from MuJoCo Menagerie via `robot-descriptions` |
| Table | robosuite 1.5.2 `TableArena` |
| Control | Position actuators on 7 arm joints; the gripper command is binarized at 0.5, as in the reference DROID client |
| Success test | `evaluate.py`: cube centre ≥ 5 cm above its rest height for 10 consecutive control frames. `run.py` reports a looser test: the cube moved 2 cm |

Files:

- **`scene.py`** — builds the model. The arm stands on a plinth beside the table, its base 0.17 m *below* the tabletop, because on the real DROID rig the work surface sits above the base plate; objects bolted to the tabletop land below anything the policy saw in training. The wrist camera is constructed from the physical requirement (fingers visible at the bottom of the frame, workspace unoccluded) rather than derived from an extrinsic whose reference frame could not be verified.
- **`run.py`** — the loop: render, assemble the observation, call the policy, execute part of the chunk, repeat.
- **`generate_training_data.py`** — scripted mink-IK demonstrations (reach, close, lift) written as a LeRobot v2.1 dataset to `training_data/`.
- **`training.py`** — post-trains GR00T N1.7 on `training_data/` with the Hugging Face Trainer.
- **`rl.py`**, **`rl.yaml`** — reinforcement learning (PPO) from a post-trained checkpoint with RLinf, and the export of the result to a checkpoint `evaluate.py` reads.
- **`evaluate.py`** — closed-loop evaluation of one model on held-out seeds. It writes `eval.yaml`, per-trial rows, recordings and videos.
- **`plot_results.py`** — draws the two result figures from the evaluations' per-trial rows.
- **`justfile`**, **`job.sh`**, **`publish_checkpoint.sh`** — run training, reinforcement learning, evaluation and publishing as Hugging Face Jobs, with the storage bucket at `/data`.

## Quickstart

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and `git-lfs`. A GPU is optional: it runs on CPU, slowly.

```bash
# 1. Isaac-GR00T provides the policy and the DROID sample episodes; it is not on PyPI.
#    Clone it beside this repository. Its episodes and wheels are Git LFS objects.
#    Pinned to the commit that produced the results below. It requires Python 3.12.
git lfs install
git clone https://github.com/NVIDIA/Isaac-GR00T.git
git -C Isaac-GR00T checkout dac54b3

# 2. This repository
git clone https://github.com/deniskr/groot-mujoco-franka.git
cd groot-mujoco-franka

# 3. Environment, from pyproject.toml (uv fetches Python 3.12 itself if you lack it)
uv sync

# 4. Run one rollout with the interactive viewer
uv run run.py --viewer
```

Without the LFS filters step 1 still exits 0, and the failure surfaces later in `uv sync` as an unreadable archive. `git -C Isaac-GR00T lfs pull` repairs such a clone.

Linux needs system libraries: `libGL.so.1` for every run (robosuite imports OpenCV), an EGL implementation for `MUJOCO_GL=egl`, and `ffmpeg` for the videos:

```bash
apt install libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri ffmpeg   # Debian/Ubuntu
```

macOS needs none of these.

On macOS the interactive viewer must run under `mjpython`, which needs `libpython` linked into the venv once:

```bash
ln -s "$(uv run python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')/libpython3.12.dylib" \
      .venv/libpython3.12.dylib
uv run mjpython run.py --viewer
```

Without a display, drop `--viewer` (`MUJOCO_GL=egl` is needed on headless Linux, not on macOS):

```bash
MUJOCO_GL=egl uv run run.py
```

Several rollouts with the cube placed randomly in x ∈ [0, 0.25], y ∈ [-0.12, 0.12]:

```bash
MUJOCO_GL=egl uv run run.py --trials 6
```

The trained policy instead of the base model. It needs the gated `nvidia/Cosmos-Reason2-2B` backbone, so accept its terms on the Hub and `hf auth login` first:

```bash
# main is the RL checkpoint; add --revision checkpoint-10000 for the post-trained one
hf download deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube --local-dir checkpoints/pickcube
uv run mjpython run.py --viewer --model-path checkpoints/pickcube            # macOS
MUJOCO_GL=egl uv run evaluate.py --model-path checkpoints/pickcube --trials 10
```

The checkpoint and the robot description download on the first run and are cached. Later runs work offline: `run.py` probes the Hub once at startup and sets `HF_HUB_OFFLINE=1` if nothing answers. Set `HF_HUB_OFFLINE` yourself to override the probe.

Every rollout writes a side-by-side video of both cameras to `videos/<time>_trial<n>_<moved|failed>.mp4` (gitignored, never overwritten). This needs `ffmpeg` on `PATH` and is skipped without it. Earlier zero-shot experiments, under a different protocol, are in [`evaluations/archive/`](evaluations/archive).

Expected output: each inference's action chunk, verbatim, then the verdict. `*` marks the steps the loop executes before re-planning.

```
device: cuda
  action 1/20 from policy.get_action(), verbatim: 40 steps x 17 dims, '*' marks the 28 this loop executes
     step   eef_9d[0] ...   eef_9d[8] gripper_position[0] joint_position[0] ... joint_position[6]
   *   0    ‹value› ...     ‹value›            ‹value›          ‹value› ...          ‹value›
   ...
      39    ‹value› ...     ‹value›            ‹value›          ‹value› ...          ‹value›
  action 2/20 from policy.get_action(), verbatim: ...
  ...
trial 1/1: moved
  video: 20260812-104500_trial1_moved.mp4

1/1 moved
```

That is 41 lines per inference, so redirect it if you only want the verdicts.

The arm starts from a real DROID episode's first frame, high and behind the cube. A run ends on success or after `--max-inferences` chunks. `--endless` runs one trial until Ctrl-C.

## Post-training

1. **Data.** `generate_training_data.py` runs a scripted mink-IK controller (reach, close, lift 15 cm) in the same scene. It keeps an episode only if the cube ends at least 10 cm up.
   - 158 seeds drawn, 100 episodes kept: 12,700 frames at 15 fps, two cameras, the DROID 17-d state and action layout.
2. **Training.** `training.py` uses NVIDIA's single-GPU N1.7 recipe: batch 32, lr 1e-4 cosine, 10,000 steps, language model and vision encoder frozen.
   - One L40S, about 1.7 s per step (`just train-resume`).
3. **Evaluation.** `evaluate.py` runs 300 trials on seeds 5001–5300, which training never saw (`just eval-zero-shot`, `just eval-ckpt <step>`, `just rl-eval <iterations>`).
   - Scenes come from the training data's sampler. Every model sees the same 300 scenes.
   - At most 20 inferences per trial, 28 of each 40-step chunk executed.
   - Success: the cube centre 5 cm above rest for 10 consecutive frames.

## Reinforcement learning

`rl.py` continues from checkpoint-10000 with PPO, run by [RLinf](https://github.com/RLinf/RLinf). RLinf is pinned in `pyproject.toml` and not modified: `rl.py` registers the scene, the DROID adapters and a model loader from outside. The settings are in `rl.yaml`.

1. **Environment.** The evaluation's scene and protocol: an episode is at most 20 inferences, with 28 steps of each chunk executed.
   - Layouts come from the same sampler, with seeds from 20000 upward. No evaluation scene is seen in training.
   - The reward is 1 when the evaluation's success test passes, otherwise 0.
2. **Exploration.** GR00T's flow-matching head turns noise into an action chunk in 4 deterministic steps, so it has no action probability for PPO to use.
   - RLinf's `flow_sde` makes one of the 4 steps a Gaussian jump, and PPO uses the log-probability of that step.
   - A small value head on the action head estimates the return.
3. **Training.** The action head is trained. The language model and vision encoder stay frozen.
   - 500 iterations (`just rl-long 500`). An iteration is 16 environments × 20 chunks and one PPO pass over them.
   - 12,176 episodes in total, about 81 hours of simulated time.
   - One L40S, 68 s per iteration, 9.9 hours.
4. **Export.** `rl.py export` writes the result as a checkpoint that `evaluate.py` reads (`just rl-eval 500`).

The run has known flaws:

- The KL penalty set in `rl.yaml` had no effect, because the RLinf actor used here does not read it.
- The check that RLinf's rollout reproduces `evaluate.py` matched the first action chunk within 0.014 rad per joint, but not the outcome of the one episode compared.
- It is one run with one seed, and only the checkpoint at 500 iterations was evaluated.

## Results

![success rate with 95% confidence intervals](docs/success-rate.png)

| Model | Lifted | 95% CI | No contact | Contact, no grasp | Grasped, not lifted |
|---|---|---|---|---|---|
| zero-shot `nvidia/GR00T-N1.7-3B` | 8 / 300 (2.7%) | 1.2–5.2% | 89 | 164 | 39 |
| checkpoint-6000 | 113 / 300 (37.7%) | 32.2–43.4% | 82 | 93 | 12 |
| checkpoint-8000 | 107 / 300 (35.7%) | 30.2–41.4% | 86 | 88 | 19 |
| checkpoint-10000 | 106 / 300 (35.3%) | 29.9–41.0% | 82 | 95 | 17 |
| **checkpoint-10000 + RL** (`main`) | **155 / 300 (51.7%)** | 45.9–57.4% | 49 | 78 | 18 |

CIs are exact (Clopper–Pearson). "+ RL" is checkpoint-10000 after 500 PPO iterations.

- **Post-training works.** It raises the success rate from 3% to about 36%.
- **Reinforcement learning adds 16 points.** On the same 300 scenes the rate goes from 35.3% to 51.7% (paired difference +16.3 points, 95% CI +11.0 to +21.4, McNemar p = 3e-9). RL lifts 60 scenes that checkpoint-10000 failed and loses 11.
- **The gain is second attempts, not a better reach.** After a missed grasp the RL policy re-opens the gripper and tries again, and 61 of its 155 successes come that way. Its first attempt succeeds in 94 trials, against 106 before RL.
- **The three post-trained checkpoints do not differ** (paired McNemar p ≥ 0.36). Training loss fell from 0.011 to 0.006 between steps 6000 and 10000 and the success rate did not move.
- **The scene decides the outcome.** 83 scenes are lifted by all three post-trained checkpoints and 168 by none. Failures are systematic, not chance. RL lifts 46 of those 168.

### Where it fails

![success rate by cube distance](docs/success-by-distance.png)

| Cube x | Training episodes | zero-shot | 6000 | 8000 | 10000 | 10000 + RL |
|---|---|---|---|---|---|---|
| 0–0.05 m (nearest) | 29 | 0 / 49 | 17 / 49 | 18 / 49 | 18 / 49 | 35 / 49 |
| 0.05–0.10 m | 28 | 0 / 80 | 45 / 80 | 42 / 80 | 38 / 80 | 54 / 80 |
| 0.10–0.15 m | 28 | 1 / 59 | 39 / 59 | 37 / 59 | 37 / 59 | 38 / 59 |
| 0.15–0.20 m | 15 | 2 / 49 | 9 / 49 | 10 / 49 | 13 / 49 | 20 / 49 |
| 0.20–0.25 m (farthest) | 0 | 5 / 63 | 3 / 63 | 0 / 63 | 0 / 63 | 8 / 63 |

"Training episodes" counts the demonstrations. RL trained on layouts from the whole range.

The post-trained checkpoints fail for two reasons, in order of cost:

1. **A reach error of 2–3 cm, with no recovery.** Where demonstrations are plentiful (x < 0.15 m) the policy still fails about half of the trials.
   - It overshoots near cubes by about 2 cm and undershoots far ones by about 3 cm (median, trials that touch the cube without grasping it). Successful grasps end within 1.5 cm.
   - It never recovers. 320 of 326 successes come at the third inference. Every failure runs all 20, and in every failure the gripper has already closed. The demonstrations contain no second attempt.
   - Why the reach is this coarse is not established. Candidates: 100 episodes, the frozen vision encoder, 28 steps (1.9 s) executed without re-planning.
2. **No demonstrations beyond x = 0.19 m.** The scripted controller failed on all 40 layouts it drew beyond 0.20 m, and failed episodes were dropped.
   - The policy lifts almost nothing there, and no more than the base model.
   - These 63 trials are a third of all failures.

What reinforcement learning changed:

- **It recovers from a missed grasp.** 61 successes come after the gripper re-opens and closes again. In 20 of them the sequence is the same: a close beside the cube at 3 s, re-open at 5.7 s, grasp at 8 s, lifted at 9 s.
- **The first reach is no more accurate.** It succeeds in 94 trials, against 106 before RL. The overshoot on near cubes is still there, and the second attempt corrects it.
- **The retry is slow and often blind.** In the other late successes the arm hovers with the gripper closed for up to 30 s, opening and closing on nothing, before an approach that works. Most failed trials do this until the trial ends. A success takes 9.1 s on average, against 3.9 s.
- **Far cubes stay mostly out of reach.** 8 / 63 are lifted beyond 0.20 m, each after 6 to 18 inferences. In 32 of the 63 the gripper never touches the cube.
  - A likely reason: the reward comes only with a lift, so it is no signal where the policy never lifts.
- **Distractors are disturbed more.** One moves more than 1 cm in 24 trials, against 16.

A rarer failure: with the cube out of reach, the policy sometimes goes for a nearer object. The gripper closes on a distractor in 5–7 trials per post-trained checkpoint.

![checkpoint-10000, trial 25: wrong object](docs/failure-ckpt10000-trial25-wrong-object.gif)

*Checkpoint-10000, trial 25, 6× speed. The red cube is out of reach, behind the green cylinder. The gripper grasps the cylinder, lifts it and later drops it. It never goes down to the cube. The RL checkpoint also grasps the cylinder here, and holds it to the end of the trial.*

Next steps, cheapest first: evaluate the RL checkpoints saved at 300 and 400 iterations, sweep the number of executed steps at evaluation (no retraining), repeat the RL run with another seed, make time count in the RL reward, fix the generator for far cubes.

Full analysis: [docs/evaluation-conclusions.md](docs/evaluation-conclusions.md) for post-training and [docs/rl-evaluation-conclusions.md](docs/rl-evaluation-conclusions.md) for reinforcement learning. Every trial, failures included, is in the dataset [`deniskrivitski/groot-eval-rollouts`](https://huggingface.co/datasets/deniskrivitski/groot-eval-rollouts).

## Licence and attribution

- **Code:** Apache-2.0, see [LICENSE](LICENSE).
- **Renders** in `docs/` and `evaluations/` depict third-party robot models and textures. Their notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Start pose:** the first frame of an episode of the [DROID dataset](https://droid-dataset.github.io/), [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Joint jitter of ±0.05 rad is added.
- **Policy:** [Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T). The weights are under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). Built on NVIDIA Cosmos.
