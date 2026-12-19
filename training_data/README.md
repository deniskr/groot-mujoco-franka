---
license: cc-by-4.0
task_categories:
  - robotics
tags:
  - LeRobot
  - franka-panda
  - robotiq-2f-85
  - mujoco
  - simulation
  - droid
  - gr00t
pretty_name: Franka Panda MuJoCo — pick up the red cube
size_categories:
  - 10K<n<100K
---

# Franka Panda in MuJoCo: pick up the red cube

100 scripted demonstrations of a simulated Franka Panda with a Robotiq 2F-85 gripper. Each one
picks a red cube off a table among three distractors, in [LeRobot](https://github.com/huggingface/lerobot)
v2.1 format. The observation and action layout follows DROID. It was used to post-train
[`deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube`](https://huggingface.co/deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube)
from `nvidia/GR00T-N1.7-3B` with the `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT` embodiment tag.

Browse it in the [LeRobot dataset visualizer](https://huggingface.co/spaces/lerobot/visualize_dataset?path=/deniskrivitski/franka-mujoco-pick-red-cube/episode_0).

The videos are AV1, the LeRobot default, kept as encoded because these are the exact frames the model was trained on. They play in Chrome, Firefox and Edge. Safari plays AV1 only on Macs with AV1 hardware decoding (M3 and later), and shows a struck-out play button elsewhere.

| | |
|---|---|
| Episodes | 100 (all successful) |
| Frames | 12,700 (127 per episode), 15 fps |
| Task | `"pick up the red cube"` (the only one) |
| Cameras | `observation.images.exterior_image_1_left`, `observation.images.wrist_image_left`: 320×180 RGB, AV1 |
| `observation.state` (17) | `x y z` + 6D rotation (`r00…r12`) of the end effector in the base frame, `grip` (0 open, 1 closed), joints `j1…j7` |
| `action` (17) | the same layout, commanded: FK of the joint targets, the gripper command, the joint targets |
| Format | LeRobot `codebase_version` v2.1, plus `meta/modality.json` and `meta/relative_stats.json` in Isaac-GR00T's format |

## How it was made

The generator is [`generate_training_data.py`](https://github.com/deniskr/groot-mujoco-franka/blob/training/generate_training_data.py),
in the scene built by [`scene.py`](https://github.com/deniskr/groot-mujoco-franka/blob/training/scene.py).

- **Scene.** MuJoCo 3.10, with the Franka Panda and Robotiq 2F-85 models from MuJoCo Menagerie and the robosuite
  table arena. The arm base sits 0.17 m below the tabletop, as on the DROID rig.
- **Draw.** Episode *i* uses seed 1000 + *i*. The seed fixes:
  - the start pose: DROID episode 1's first frame ± 0.05 rad per joint;
  - the cube centre: uniform in x ∈ [0, 0.25] m, y ∈ [−0.12, 0.12] m;
  - three distractors (box, cylinder, sphere), at least 11 cm apart.
- **Controller.** Scripted with [mink](https://github.com/kevinzakka/mink) differential IK, 127 frames per episode:
  1. still, 15 frames
  2. reach to the cube with the gripper open, 45 frames
  3. close, 2 frames
  4. lift 15 cm, 25 frames
  5. still, 40 frames
- **Filter.** An episode is kept only if the cube ends at least 10 cm up.
  - 158 seeds (1000–1157) were drawn, 100 kept and 58 dropped.
  - `meta/generation.jsonl` records the seed, start pose, layout and lift of every kept episode.
  - `meta/failures.jsonl` records the dropped seeds.
- **Held out.** Evaluation of the trained policy uses seeds 5001 and up, so none of its scenes appear here.

## Known bias: no far-cube episodes

The scripted controller fails when the cube is far from the robot, and failed episodes were dropped.
No kept episode has the cube beyond x = 0.193 m:

| Cube x | Drawn | Kept | Dropped |
|---|---|---|---|
| 0–0.05 m (nearest) | 30 | 29 | 1 |
| 0.05–0.10 m | 32 | 28 | 4 |
| 0.10–0.15 m | 31 | 28 | 3 |
| 0.15–0.20 m | 25 | 15 | 10 |
| 0.20–0.25 m (farthest) | 40 | 0 | 40 |

The policy trained on it inherits this. In 300 evaluation trials it lifts the cube in 0 of 63 with
the cube beyond 0.20 m, against 93 of 188 with the cube nearer than 0.15 m (see the model card).

`meta/failures.jsonl` stores only the seed of each dropped episode. Its layout can be rebuilt by
calling `scene.training_episode(seed)`.

## Use

```bash
hf download deniskrivitski/franka-mujoco-pick-red-cube --repo-type dataset --local-dir training_data
```

GR00T reads the folder directly (`training.py` in groot-mujoco-franka). With LeRobot:
`LeRobotDataset("deniskrivitski/franka-mujoco-pick-red-cube")`, using a LeRobot version that reads v2.1.

## Licence

- **This dataset:** CC-BY-4.0. The depicted robot models and textures keep their own licences, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- **Start pose:** the first frame of an episode of the [DROID dataset](https://droid-dataset.github.io/), [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). Joint jitter of ±0.05 rad is added.
