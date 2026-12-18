# Closed-loop evaluation: checkpoint-6000, checkpoint-8000, zero-shot reference

**Goal:** success rates for each checkpoint and for the zero-shot base model, in a scene drawn from the training distribution, with all the data the model card and README will need. Nothing is published.

**Why a new scene:** the training data placed three distractors at random near the cube and varied the start pose by ±0.05 rad per joint (seeds 1000–1157). `run.py` keeps the distractors far away and always starts from the same pose, so the fine-tuned model has never seen its scene.

## Steps

1. **Shared sampler.** Add `scene.training_episode(seed)`, which returns the start pose and object layout; `generate_training_data.py` and `evaluate.py` both use it. Evaluation uses held-out seeds `5000+n`.
   - Check: it reproduces all 100 rows of `training_data/meta/generation.jsonl` exactly.
   - Check: a render of seed 1000 beside frame 0 of training episode 0.
2. **`evaluate.py`** runs batch evaluations in that scene.
   - Options: `--model-path` and `--trials 100`; a rerun resumes an unfinished evaluation.
   - The model name in the folder comes from the path: `zero-shot` for `nvidia/GR00T-N1.7-3B`, otherwise the checkpoint folder's name.
   - Primary success: cube lifted ≥ 5 cm for 10 frames, the same test as the README's 4%.
   - Also recorded per trial: moved, contact, grasp, failure mode, closest approach and the offset left at it, latency of each inference, sampling noise (4 extra samples of the first observation), and the start state.
   - `run.py` keeps its scene and batch mode, for reproducing the README's 4%. It only shares its rollout code with `evaluate.py`.
3. **One folder per evaluation:** `outputs/evaluations/<time>_<model>/` in the bucket, e.g. `20261218-1030_checkpoint-8000/`. Each folder holds:
   - `eval.yaml`: model and checkpoint hashes, training provenance, code and library versions, hardware, scene, protocol, and results with a 95% CI.
   - `trials.jsonl`: one row per trial.
   - `trials/trial-NNN.npz`: per-frame arrays.
   - `log.txt`: full stdout.
   - `videos/trial-NNN_<result>.mp4`: no commit hash in the name.
   - `model/`: `trainer_state.json`, `experiment_cfg/` and `config.json`, copied from the checkpoint.

   The old `results*.jsonl` batches and their videos move to `evaluations/archive/`.
4. **HF Jobs.** `eval_job.sh` runs in the Space image `hf.co/spaces/deniskrivitski/groot-space`, on `l40sx1`, with the bucket mounted at `/data` (`-v hf://buckets/deniskrivitski/groot-storage:/data`). It:
   1. Sets three variables to the caches already in the image. `start.sh` normally sets them, but a job doesn't run `start.sh`:
      - `HF_HOME=$HOME/.cache/huggingface`: the GR00T-N1.7-3B and Cosmos-Reason2-2B weights;
      - `UV_CACHE_DIR=$HOME/.cache/uv`: the Python wheels;
      - `ROBOT_DESCRIPTIONS_CACHE=$HOME/.cache/robot_descriptions`: the Panda and 2F-85 models.
   2. Clones the project at the pushed HEAD and Isaac-GR00T at `dac54b3`, then runs `uv sync`.
   3. Runs `evaluate.py` with the model from `/data/work/groot-mujoco-franka/outputs/groot-franka/checkpoint-N` and its output in `/data/work/groot-mujoco-franka/outputs/evaluations/<id>/`. That is `outputs/evaluations/` of the project clone the Space uses, so the results are visible from the Space as well.
5. **`justfile`: two recipes**, `eval-zero-shot` and `eval-ckpt <step>`. Each starts one detached job and takes an optional trial count, default 100. `just eval-ckpt 8000 2` doubles as a smoke test, so there is no separate recipe for it. Every job gets a `--timeout`, because the default is 30 min.
6. **Run:**
   1. A short local test.
   2. **Push the branch (needs your OK).**
   3. A 2-trial job, to check the setup and measure the time per trial.
   4. `just eval-zero-shot`, `just eval-ckpt 6000` and `just eval-ckpt 8000`.

**Out of scope:** publishing, model card or README text, further training, and changes to the Space image.

**How many trials:** the trials needed per model depend on the gap to detect. These figures use a 95% two-sided test with 80% power.
- Zero-shot vs fine-tuned: the gap is likely large (from 4% to well over 40%), so about 10 trials would show it.
- Between the two checkpoints, at success rates near 70%:

| Gap to detect | Trials per model |
|---|---|
| 20 points (60% vs 80%) | 78 |
| 15 points (70% vs 85%) | 118 |
| 10 points (75% vs 85%) | 247 |

- The 95% interval on one model's rate is ±13 points at n=50, ±9 at n=100 and ±6 at n=200.
- Every model sees the same seeds, so a paired comparison needs somewhat fewer trials than these figures.

**Decided:**
- 100 trials per model. That gives a ±9-point interval and detects a gap of about 17 points between the checkpoints.
- If the checkpoints come out closer than that, `just eval-ckpt <step> 200` extends the same folder.
- Videos and `.npz` files stay out of git, in the bucket only.
