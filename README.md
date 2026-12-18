# groot-mujoco-franka

![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.12-blue.svg)

A closed inference loop: an NVIDIA Isaac GR00T policy drives a simulated Franka Panda in MuJoCo from a language instruction and two camera views.

![successful trial 16](docs/demo-trial16.gif)

![successful trial 50](docs/demo-trial50.gif)

*Both of the two successful trials out of 50. Left half: exterior camera. Right half: the wrist camera, as the policy sees it.*

![failed trial 1](docs/demo-trial1.gif)

*A failure — trial 1, at 6× speed. The gripper reaches the cube, nudges it without closing on it, then drifts past and never returns, running out all 20 inferences with the cube outside the wrist view. 48 of the 50 trials failed; see [Known limitations](#known-limitations-and-failure-modes).*

## Scope and status

This is a **demonstrator**, not a product and not a maintained project.

- Runs **in simulation only** (MuJoCo). There is no hardware interface in this repository.
- **No policy here has ever been deployed on a physical robot.** Nothing in it has been validated for real-robot safety.
- The policy is used **zero-shot**. No training, finetuning or post-training happens in this repository.

What it does: builds a MuJoCo scene whose geometry, cameras and lighting are chosen to keep observations inside the distribution the GR00T DROID head was trained on, then runs the perception → policy → actuation loop closed, and reports whether the cube moved.

What it does not do: train or finetune anything, evaluate across a task suite, calibrate its contact model against a real Robotiq 2F-85, or ship model weights or datasets.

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
| Success test | Cube centre 2 cm from where it settled, for 10 consecutive control frames. The 4% figure below was measured with a 5 cm lift instead |

Two files:

- **`scene.py`** — builds the model. The arm stands on a plinth beside the table, its base 0.17 m *below* the tabletop, because on the real DROID rig the work surface sits above the base plate; objects bolted to the tabletop land below anything the policy saw in training. The wrist camera is constructed from the physical requirement (fingers visible at the bottom of the frame, workspace unoccluded) rather than derived from an extrinsic whose reference frame could not be verified.
- **`run.py`** — the loop: render, assemble the observation, call the policy, execute part of the chunk, repeat.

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

The checkpoint downloads from the Hugging Face hub on first run, and the robot description `scene.py` builds the arm from is cloned into `~/.cache/robot_descriptions` the same way. Both are read from those caches afterwards, so one completed online run is all a later offline one needs.

Offline, `run.py` probes the hub endpoint once at startup and, when nothing answers, sets `HF_HUB_OFFLINE=1` for the rest of the process: the two repositories it loads -- `nvidia/GR00T-N1.7-3B` and the `nvidia/Cosmos-Reason2-2B` backbone whose config, processor and tokenizer come with it -- are then taken from the cache without a single lookup. Without that, huggingface_hub retries each of those metadata lookups five times on a growing backoff before falling back to the copy it already has, which costs minutes before the first inference. Setting `HF_HUB_OFFLINE` yourself overrides the probe, to `1` to insist on the cache on a working network or to `0` to keep the lookups; on `1` a file the cache is missing fails the run rather than downloading.

Every rollout renders both camera views into `frames/` (scratch, rewritten each time) and then compresses them side by side into `videos/<time>_trial<n>_<moved|failed>.mp4`. Videos accumulate and are never overwritten. `frames/` and `videos/` are gitignored; the batch behind the success rate below is in [`evaluations/archive/readme-4pct/`](evaluations/archive/readme-4pct), and the other earlier batches are beside it. The video step needs `ffmpeg` on `PATH` and is skipped with a message if it is missing.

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

## Known limitations and failure modes

- **It does not succeed reliably. Measured success rate: 2 of 50 (4%).** One unattended batch of 50 rollouts on the defaults (`--execute-steps 28`, `--max-inferences 20`), cube position drawn uniformly from x ∈ [0, 0.25], y ∈ [-0.12, 0.12] with a fixed seed. The 95% confidence interval is 0.5% to 13.7%, so read this as "it works occasionally", not as a number precise enough to compare against. Treat any single rollout as an anecdote. All 50 rollouts are in [`evaluations/archive/readme-4pct/videos/`](evaluations/archive/readme-4pct/videos) — the failures too, not just the two that worked.
- **Asking it to push rather than pick takes it to 40%.** Same policy, same loop, same 50 seeded cube positions, same defaults; only the instruction (`--instruction "push the red cube"`) and the success test (cube 2 cm from where it settled, rather than lifted 5 cm) differ: **20 of 50, 40%**, 95% confidence interval 26.4% to 54.8%. That does not overlap the 4% above, but it is the task getting easier rather than the policy getting better — the arm behaves much the same either way, and what changes is how much positional error the goal tolerates. Grasping a 4 cm cube needs the fingertips within roughly a centimetre; a 4 cm cube under a gripper whose pads span 9.3 cm is contacted from about six, and the reach lands inside 6 cm about half the time. Of the 50 rollouts, 26 touched the cube, 20 shifted it past the threshold and 6 only nudged it; successes took a median of 6 inferences against the full 20 for failures. The tolerance-versus-success curve behind this is in [docs/accuracy-analysis.md](docs/accuracy-analysis.md).
- **The dominant gap is observation distribution, not embodiment.** DROID is a Franka Panda with a Robotiq 2F-85 — exactly what is simulated here, same action space, same embodiment tag. What differs is the pixels: flat-shaded primitives on a uniform table against DROID's cluttered, textured, warmly-lit scenes. Closing this would mean appearance and viewpoint augmentation, or finetuning on rendered frames. Neither is done here.
- **Characteristic failure: overshoot without recovery.** The loop converges laterally and vertically onto the cube, then parks with a stable offset along the table axis, past the cube. The policy carries a forward-motion prior and does not reverse once the target is behind it, so the error does not close. Residual offset ‹placeholder›.
- **Action-chunk truncation matters.** Every chunk's closest approach falls late in the 40 steps. Executing too few of them replays reach-and-reset forever and never runs the descend-and-close phase; `--execute-steps` is the dial.
- **Wrist camera coverage is uneven.** With a camera rigidly mounted beside a gripper that occupies a large part of its own frame, the workspace maps onto the lower half of the image and its far +y end is pressed against the gripper. A sweep over mount parameters found no pose that keeps the cube well framed across the whole y range; widening the field of view or accepting poor coverage of that strip are the options.
- **Flow-matching sampling noise is large relative to the effects being measured.** Two runs of the same configuration produce visibly different chunks. Single-sample comparisons below ‹placeholder› are not interpretable; use repeated trials.
- **The instruction is barely load-bearing.** The scene contains one graspable red cube; phrasing had no measurable effect in testing. This is a single hard-coded scene, not a task suite.
- **The success test is a height check.** Cube centre above a threshold for consecutive frames. It rejects a nudge, but it is not a grasp-quality metric.
- **Contacts are not calibrated.** Friction cone and `impratio` were tuned so the 2F-85 behaves plausibly, not to match measurements from real hardware.
- **CPU inference is slow.** Loading the 3B checkpoint and each inference both take a while without a GPU; per-inference latency ‹placeholder›.

## Attribution

This repository is Apache-2.0 (see [LICENSE](LICENSE)). It vendors no third-party source or asset files — every model and asset below is resolved at install or run time from its own distribution, under its own licence. The committed renders in `docs/` and `evaluations/` do depict those models and embed robosuite's textures, so the relevant copyright notices are reproduced in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

| Component | Source | Licence |
|---|---|---|
| Isaac GR00T (code) | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) | Apache-2.0 |
| GR00T N1.7 3B (**weights**) | [nvidia/GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) | [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) — separate from the code licence |
| MuJoCo | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | Apache-2.0 |
| Franka Emika Panda model | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), via `robot-descriptions` | Apache-2.0 |
| Robotiq 2F-85 model | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), via `robot-descriptions` | BSD-2-Clause (© 2013 ROS-Industrial) |
| Table arena | [robosuite](https://github.com/ARISE-Initiative/robosuite) | MIT |
| DROID | [droid-dataset.github.io](https://droid-dataset.github.io/) — the sample episodes distributed with Isaac-GR00T supply the start pose and frame conventions | see the dataset's own terms |

Franka, Robotiq and NVIDIA names are used only to identify the hardware and models involved. This project is not affiliated with, endorsed by, or supported by any of them.
