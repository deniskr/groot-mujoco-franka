# Plan: publish the post-trained GR00T on the Hugging Face Hub

**Card conventions** (HF model-card docs, release checklist, NVIDIA's own GR00T N1.7 finetunes):
- **Metadata:** `base_model: nvidia/GR00T-N1.7-3B`, `pipeline_tag: robotics`, `datasets:`, and the licence as `license: other` + `nvidia-open-model-license`.
- **Results:** a table in the card.
  - `.eval_results/` is HF's new format for evaluation scores: a folder of small YAML files in the model repo (`dataset id`, `task_id`, `value`). The Hub shows each score on the model page and adds it to that benchmark's leaderboard.
  - Each entry must point to a benchmark dataset that HF has registered and allow-listed, such as GPQA or HLE. A custom MuJoCo pick-cube evaluation isn't one, so the format doesn't apply here.
- **Content:** a demo GIF, copy-paste usage, which checkpoint was picked and why, limitations, safetensors only.
  - *Copy-paste usage* means commands a reader pastes into a terminal unchanged to download and run the model, e.g. `hf download deniskrivitski/<repo>`, then `uv run evaluate.py --model-path deniskrivitski/<repo> --trials 10`.

**Results so far** (`evaluate.py`, 100 held-out seeds, lift ≥ 5 cm for 10 frames):

| Model | Lifted | 95% CI | Grasped | Median inferences to success |
|---|---|---|---|---|
| zero-shot | 5% | 1.6–11.3% | 21% | 13 |
| checkpoint-6000 | 42% | 32.2–52.3% | 45% | 3 |
| checkpoint-8000 | 39% | 29.4–49.3% | 45% | 3 |
| checkpoint-10000 | pending | | | |

6000 and 8000 are a tie: their intervals overlap almost entirely. Both are about 8× zero-shot.

## 1. Model repo
- **Hub:** `deniskrivitski/GR00T-N1.7-3B-Franka-MuJoCo-PickCube`, private until §4 step 7.
  - Checkpoints are **tags** in one repo: `checkpoint-6000`, `checkpoint-8000`, later `checkpoint-10000`. `main` = the recommended one.
  - Extra tags are cheap: shard `model-00001-of-00003` has the same sha256 in 6000 and 8000 (that's the frozen backbone), so the Hub stores it once.
  - Choosing `main`: highest success rate. On a tie within the CI, the later checkpoint. Today that is 8000, until 10000 is evaluated.
- **Contains:**
  - weights: `config.json`, `model-*.safetensors` + index
  - processor files: `processor_config.json`, `statistics.json`, `embodiment_id.json`
  - training record: `experiment_cfg/`, `trainer_state.json`
  - for the card: `assets/` (GIFs, loss curve)
  - **all per-trial evidence, public:** `eval/{zero-shot,checkpoint-6000,checkpoint-8000,…}/`, each a verbatim copy of the `groot-output/evaluations/<run>/` folder: `eval.yaml`, `trials.jsonl`, `log.txt`, `trials/*.npz`, `videos/*.mp4`. That is about 30 MB of npz and 680 MB of video for the three runs so far.
    - It lives in the model repo so the numbers sit beside the weights they describe. Each checkpoint tag carries its own evaluation.
    - The card states that `eval/` is CC-BY-4.0 (it's your content, not NVIDIA's weights).
  - **Left out:** `optimizer.pt`, `scheduler.pt`, `rng_state*.pth`, `training_args.bin`, `train-*.rrd`.
- **On disk:** sibling `gr00t-post-training/GR00T-N1.7-3B-Franka-MuJoCo-PickCube/`.
  - Cloned with `GIT_LFS_SKIP_SMUDGE=1`, so the weights are small placeholder files and the card is edited and pushed with git.
  - Weights go bucket → Hub through an HF Job (`hf upload … --exclude …`, then `hf repo tag create`) and never touch the laptop.
- **Card sections:**
  1. title
  2. success and failure GIFs
  3. results table above, plus failure modes (no contact / contact without grasp / grasped but not lifted)
  4. inputs and outputs (embodiment tag, cameras, state, 40-step action chunk at 15 Hz)
  5. usage
  6. training recipe
  7. limitations (sim only, one task)
  8. revisions
  9. licence and attribution
  10. citation

## 2. This repo's README
- **Compare like with like:** zero-shot vs post-trained, both under `evaluate.py`. The old 4% comes from `run.py`, a different protocol.
  - Use the existing zero-shot run `evaluations/20261218-1014_zero-shot` (5%).
  - **Replace** the old zero-shot numbers (4% pick and 40% push, from `run.py`) with the new evaluation, so the comparison is apples to apples. The old batches stay in `evaluations/archive/`, with nothing about them in the README.
  - Copy the three `eval.yaml` summaries into `evaluations/` of this repo, so the README's numbers are backed by committed files.
- **Rewrite statements that are now false:** "no training happens here", "Two files", "Neither is done here", and the three ‹placeholder›s.
- **Add** a *Post-training* section: data generation → training → evaluation, the results table, and links to the HF model and dataset. Claim in-distribution success only, not generalization.

## 3. Dataset repo: yes
- `deniskrivitski/franka-mujoco-pick-red-cube`, uploaded as-is from `training_data/` (66 MB, LeRobot v2.1).
- Dataset card: `task_categories: robotics`, `LeRobot` tag, seed ranges, generator commit.
- **Licence: CC-BY-4.0.**
  - CC licences are written for data and media. Apache-2.0 is a software licence: its terms talk about source, object form and patents, which don't map onto episodes and videos.
  - DROID, whose episode 1 supplies the start pose (`scene.DROID_HOME`), is CC-BY-4.0. Using the same licence keeps the attribution chain uniform, as LeRobot's DROID copies do.
  - The rendered assets are compatible with it: Menagerie Panda (Apache-2.0), Robotiq 2F-85 (BSD-2) and robosuite textures (MIT) are all permissive. Their notices go in the card, pointing to THIRD_PARTY_NOTICES.
  - Code stays Apache-2.0 on GitHub. The weights stay under the NVIDIA Open Model License, which they inherit.
- The model card's `datasets:` links to it, so the model is reproducible from the Hub alone.
- **Preview with videos.** It should work in the [LeRobot visualizer Space](https://huggingface.co/spaces/lerobot/visualize_dataset) (`?path=/deniskrivitski/<dataset>/episode_0`), but needs a test.
  - **Format:** the Space says it supports "v2.0+", and LeRobot's own code reads both v2.1 and v3.0 layouts. Some features (3D replay) are v3.0-only and limited to a few robots anyway.
  - **While private:** the Space signs in through HF OAuth with `read-repos`, so sign in to preview the private repo.
  - **Videos are AV1** (`info.json`). The browser decodes them, which works in Chrome, Firefox and Edge. Safari needs AV1 hardware (M3 Macs and later). Most LeRobot datasets use AV1 too.
  - The Hub's generic dataset viewer shows only the parquet tables, without video.
  - **Tag the repo `v2.1`:** LeRobot's loader looks for a revision named after the `codebase_version`.
  - **Fallback if v2.1 doesn't render:** add a v3.0 copy on a branch (`convert_dataset_v21_to_v30`). Keep v2.1 on `main`, because that's what GR00T reads.

## 4. Steps
1. ~~Read the `eval.yaml` files~~ (done). Upload 6000 and 8000 before any further `train-resume`: training keeps only the 3 newest checkpoints, and a run beyond 10000 would delete 6000.
2. Create both private repos and the local clone. Check private storage quota against checkpoint size.
3. HF Job: upload checkpoint-6000 and tag it, then checkpoint-8000 to `main` and tag it. Upload `training_data/` to the dataset repo.
4. Write the model card, `assets/`, `eval/` and the dataset card.
5. In a fresh clone, run `evaluate.py --model-path deniskrivitski/<repo> --trials 5`.
6. When the checkpoint-10000 evaluation is in, tag it. Apply the rule above for `main`, then update the tables.
7. Update this README, make a Collection of model + dataset, flip both repos public, and repeat step 5 logged out.

## Decided
- Repo names: `GR00T-N1.7-3B-Franka-MuJoCo-PickCube` (model), `franka-mujoco-pick-red-cube` (dataset).
- Zero-shot baseline: `evaluations/20261218-1014_zero-shot` (5%). It replaces the old `run.py` numbers in the README.
- Per-trial recordings: public, in the model repo's `eval/`.
- Licence for the dataset and eval evidence: CC-BY-4.0.
- Rule for `main`: the highest success rate wins, and on a tie within the CI the later checkpoint wins.

## Open questions
- None.
