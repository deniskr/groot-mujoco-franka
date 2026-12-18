# groot-mujoco-franka

![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)

A closed inference loop: an NVIDIA Isaac GR00T policy drives a simulated Franka Panda in MuJoCo from a language instruction and two camera views. The repository also generates scripted demonstrations, post-trains GR00T N1.7 on them and evaluates the result. On 100 held-out scenes the post-trained policy lifts the cube in **39%** of trials. The base model lifts it in **5%**.

The post-trained model is [`deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube`](https://huggingface.co/deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube). Its training data is [`deniskrivitski/franka-mujoco-pick-red-cube`](https://huggingface.co/datasets/deniskrivitski/franka-mujoco-pick-red-cube).

![post-trained checkpoint-8000, trial 21: lifted](docs/success-ckpt8000-trial21.gif)

*Post-trained checkpoint-8000, trial 21, real time. Left half: exterior camera. Right half: the wrist camera, as the policy sees it.*

![post-trained checkpoint-8000, trial 25: failed](docs/failure-ckpt8000-trial25.gif)

*A failure: checkpoint-8000, trial 25, 6× speed. The cube is in the far third of the workspace. The gripper stops short of it and never touches it in 20 inferences. This is the most common failure, see [Post-training](#post-training).*

## Scope and status

This is a **demonstrator**, not a product and not a maintained project.

- Runs **in simulation only** (MuJoCo). There is no hardware interface in this repository.
- **No policy here has ever been deployed on a physical robot.** Nothing in it has been validated for real-robot safety.
- One scene and one task. The post-trained policy is evaluated only on the distribution it was trained on, so its numbers say nothing about generalization.

What it does:
- Builds a MuJoCo scene whose geometry, cameras and lighting are chosen to keep observations inside the distribution the GR00T DROID head was trained on.
- Runs the perception → policy → actuation loop closed, and reports whether the cube was lifted.
- Generates scripted demonstrations in that scene, post-trains GR00T N1.7 on them, and evaluates the base model and each checkpoint under one protocol.

What it does not do: evaluate across a task suite, or calibrate its contact model against a real Robotiq 2F-85. Weights and data are not in this repository. They are on the Hugging Face Hub, linked above.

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
- **`evaluate.py`** — closed-loop evaluation of one model on held-out seeds. It writes `eval.yaml`, per-trial rows, recordings and videos.
- **`justfile`**, **`job.sh`**, **`publish_checkpoint.sh`** — run training, evaluation and publishing as Hugging Face Jobs, with the storage bucket at `/data`.

## Quickstart

Python 3.12, with [uv](https://docs.astral.sh/uv/), and `git-lfs` (`brew install git-lfs`, `apt install git-lfs`) for step 1. A GPU is optional — it runs on CPU, slowly.

```bash
# 1. Isaac-GR00T provides the policy and the DROID sample episodes; it is not on PyPI.
#    It belongs beside this repository, not inside it. The episodes and the deployment
#    wheels are Git LFS objects, so register the LFS filters before cloning.
#    Pinned to upstream main as of 2026-10-14, which requires Python 3.12. The results
#    below were produced earlier, on ab88b50 under Python 3.10, and not re-measured since.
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

Without the LFS filters, step 1 still exits 0: Git writes text pointers where the objects should be, and the failure surfaces later in `uv sync` as an unreadable archive. A `demo_data` parquet or a `.whl` of a few hundred bytes is a pointer, not a file; `git -C Isaac-GR00T lfs pull` repairs a clone made that way. `git lfs install` only registers the filters in your global Git config and is idempotent.

On Linux the wheels do not carry their system libraries. robosuite imports OpenCV unconditionally, so `libGL.so.1` is needed for every run, headless or not, and `MUJOCO_GL=egl` needs an EGL implementation — on a machine without a GPU, Mesa's software one. Add `ffmpeg` for the video step described below:

```bash
apt install libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri ffmpeg   # Debian/Ubuntu
```

macOS needs none of these.

On macOS the interactive viewer must run under `mjpython`, which the `mujoco` package installs alongside it. `mjpython` embeds CPython and has to `dlopen` `libpython`, which uv's standalone Python keeps outside every path `mjpython` searches, so link it into the venv once:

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

The post-trained policy instead of the base model. It needs the gated `nvidia/Cosmos-Reason2-2B` backbone, so accept its terms on the Hub and `hf auth login` first:

```bash
hf download deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube --local-dir checkpoints/pickcube --exclude "eval/*"
uv run mjpython run.py --viewer --model-path checkpoints/pickcube            # macOS
MUJOCO_GL=egl uv run evaluate.py --model-path checkpoints/pickcube --trials 10
```

The checkpoint downloads from the Hugging Face hub on first run, and the robot description `scene.py` builds the arm from is cloned into `~/.cache/robot_descriptions` the same way. Both are read from those caches afterwards, so one completed online run is all a later offline one needs.

Offline, `run.py` probes the hub endpoint once at startup and, when nothing answers, sets `HF_HUB_OFFLINE=1` for the rest of the process: the two repositories it loads -- `nvidia/GR00T-N1.7-3B` and the `nvidia/Cosmos-Reason2-2B` backbone whose config, processor and tokenizer come with it -- are then taken from the cache without a single lookup. Without that, huggingface_hub retries each of those metadata lookups five times on a growing backoff before falling back to the copy it already has, which costs minutes before the first inference. Setting `HF_HUB_OFFLINE` yourself overrides the probe, to `1` to insist on the cache on a working network or to `0` to keep the lookups; on `1` a file the cache is missing fails the run rather than downloading.

Every rollout renders both camera views into `frames/` (scratch, rewritten each time) and then compresses them side by side into `videos/<time>_trial<n>_<moved|failed>.mp4`. Videos accumulate and are never overwritten. `frames/` and `videos/` are gitignored. The evaluations behind the numbers below are published, every trial included, in the model repo's [`eval/`](https://huggingface.co/deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube/tree/main/eval). Earlier zero-shot experiments, under a different protocol, are in [`evaluations/archive/`](evaluations/archive). The video step needs `ffmpeg` on `PATH` and is skipped with a message if it is missing.

Expected output: the action chunk each inference produced, verbatim and column-labelled, then the verdict. `*` marks the leading steps this loop executes before re-planning; the rest are discarded.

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

That is a lot of output — 41 lines per inference, 17 columns wide — so redirect it if you are reading the verdicts. The matching observation dump is one uncommented `log_observation` call away, in `rollout`.

The arm starts from a real DROID episode's first frame — end effector high and behind the cube — and descends toward it. A run ends early on success, otherwise after `--max-inferences` chunks. `--endless` lifts both limits for a single trial, which then runs until Ctrl-C or the viewer is closed.

## Post-training

1. **Data.** `generate_training_data.py` runs a scripted mink-IK controller (reach, close, lift 15 cm) in the same scene and keeps an episode only if the cube ends at least 10 cm up.
   - 158 seeds were drawn and 100 episodes kept: 12,700 frames at 15 fps, two cameras, the DROID 17-d state and action layout.
   - Published as [`deniskrivitski/franka-mujoco-pick-red-cube`](https://huggingface.co/datasets/deniskrivitski/franka-mujoco-pick-red-cube).
2. **Training.** `training.py` uses NVIDIA's single-GPU N1.7 recipe: batch 32, lr 1e-4 cosine, 10k steps, language model and vision encoder frozen.
   - Runs on one L40S at about 1.7 s per step (`just train-resume`).
3. **Evaluation.** `evaluate.py` runs 100 trials with seeds 5001–5100, which training never saw (`just eval-zero-shot`, `just eval-ckpt <step>`).
   - The scene sampler is the training data's.
   - At most 20 inferences per trial, 28 of each 40-step chunk executed.
   - Success: the cube 5 cm up for 10 consecutive frames.

![success rate with 95% confidence intervals](docs/success-rate.png)

| Model | Lifted | 95% CI | Grasped | No contact | Contact, no grasp | Grasped, not lifted |
|---|---|---|---|---|---|---|
| zero-shot `nvidia/GR00T-N1.7-3B` | 5 / 100 | 1.6–11.3% | 21 | 29 | 50 | 16 |
| checkpoint-6000 | 42 / 100 | 32.2–52.3% | 45 | 23 | 32 | 3 |
| checkpoint-8000 | 39 / 100 | 29.4–49.3% | 45 | 31 | 24 | 6 |

Checkpoints 6000 and 8000 are indistinguishable at 100 trials. The model repo's `main` holds 8000, and both are tagged there.

**Where it fails.** Split by how far the cube is from the robot:

| Cube x | Training episodes | zero-shot | checkpoint-6000 | checkpoint-8000 |
|---|---|---|---|---|
| 0–0.08 m (near) | 45 | 0 / 35 | 18 / 35 | 15 / 35 |
| 0.08–0.16 m (middle) | 43 | 1 / 31 | 21 / 31 | 21 / 31 |
| 0.16–0.25 m (far) | 12 | 4 / 34 | 3 / 34 | 3 / 34 |

The scripted controller failed on 50 of the 62 far-cube layouts it drew. Those episodes were dropped, so the far third is barely in the training data, and the policy does not learn it. Making the generator succeed there is the obvious next step, more than training longer.

## Known limitations and failure modes

- **It does not succeed reliably.** 39% of trials (95% CI 29–49%), on the scene it was trained in, and 9% with the cube in the far third of the workspace.
- **No recovery.** A missed first approach is never retried successfully: every failure runs all 20 inferences.

## Licence

Apache-2.0, see [LICENSE](LICENSE). The renders in `docs/` and `evaluations/` depict third-party robot models and textures, whose notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The start pose comes from [DROID](https://droid-dataset.github.io/) (CC-BY-4.0). Built on NVIDIA Cosmos.
