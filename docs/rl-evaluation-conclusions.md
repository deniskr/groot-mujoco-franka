# RL post-training: evaluation conclusions

Analysis of the evaluation `20261224-0734_long-step500` as of 2026-12-24: checkpoint-10000 after
500 PPO iterations with [RLinf](https://github.com/RLinf/RLinf), called **RL-500** below. It ran
the protocol of [evaluation-conclusions.md](evaluation-conclusions.md): 300 trials, seeds
5001–5300, the same scenes and start poses as every earlier evaluation (checked row by row, the
differences are exactly 0). All numbers were recomputed from `trials.jsonl` and match `eval.yaml`.
Confidence intervals are exact 95% (Clopper–Pearson). Paired tests are exact McNemar.

## Summary

1. **RL works.** RL-500 lifts the cube in **155 / 300 trials (51.7%)** against 106 / 300 (35.3%)
   for checkpoint-10000: +16.3 points on the same scenes (95% CI +11.0 to +21.4, p = 2.6e-9).
2. **The whole gain is second attempts.** The first grasp attempt succeeds no more often than
   before (94 trials against 106). The other 61 successes come after the policy re-opens the
   gripper and tries again, which the behaviour-cloned policy never did and the demonstrations
   never showed.
3. **The retry is crude.** After a miss the arm hovers with the gripper closed, sometimes for 30 s,
   and opens and closes on nothing many times. Most failed trials do this too, to the end.
4. **Far cubes are still mostly unsolved**: 8 / 63 beyond x = 0.20 m, against 0 / 63 before.
5. **Training success stopped rising at about iteration 200** of 500. Only step 500 was evaluated.
6. **The run cost about 10 L40S hours** and 12,176 simulated episodes with a 0-or-1 reward.
7. **Three things did not run as configured or planned**: the KL penalty was never applied, the
   learning-rate warmup was ten times longer than intended, and the feasibility check never
   passed its own criterion. None of them invalidates the result, which was measured with
   `evaluate.py` on the exported weights.

## 1. Headline numbers

| Model | Lifted | 95% CI | Touched cube | Grasped | No contact | Contact, no grasp | Grasped, not lifted |
|---|---|---|---|---|---|---|---|
| zero-shot | 8 / 300 (2.7%) | 1.2–5.2% | 211 | 47 | 89 | 164 | 39 |
| checkpoint-6000 | 113 / 300 (37.7%) | 32.2–43.4% | 218 | 125 | 82 | 93 | 12 |
| checkpoint-8000 | 107 / 300 (35.7%) | 30.2–41.4% | 214 | 126 | 86 | 88 | 19 |
| checkpoint-10000 | 106 / 300 (35.3%) | 29.9–41.0% | 218 | 123 | 82 | 95 | 17 |
| **RL-500** | **155 / 300 (51.7%)** | 45.9–57.4% | 251 | 173 | 49 | 78 | 18 |

Paired on the 300 common scenes:

| RL-500 against | Both lift | Only RL-500 | Only the other | Neither | McNemar p | Difference |
|---|---|---|---|---|---|---|
| checkpoint-10000 | 95 | 60 | 11 | 134 | 2.6e-9 | +16.3 points (CI +11.0 to +21.4) |
| checkpoint-8000 | 98 | 57 | 9 | 136 | 1.2e-9 | +16.0 points |
| checkpoint-6000 | 93 | 62 | 20 | 125 | 3.7e-6 | +14.0 points |

The interval for the difference is Newcombe's paired score interval.

- RL-500 lifts 46 of the 168 scenes that no behaviour-cloned checkpoint lifted, and keeps 78 of
  the 83 that all three lifted.
- What happened to checkpoint-10000's failures (rows) under RL-500 (columns):

| checkpoint-10000 \ RL-500 | Lifted | No contact | Contact, no grasp | Grasped, not lifted |
|---|---|---|---|---|
| Lifted (106) | 95 | 1 | 6 | 4 |
| No contact (82) | 16 | 46 | 17 | 3 |
| Contact, no grasp (95) | 35 | 2 | 53 | 5 |
| Grasped, not lifted (17) | 9 | 0 | 2 | 6 |

**The blocks of 100 seeds differ.** RL-500 lifts 64 in the first block, then 41 and 50. The result
is the 300-trial figure.

- A spread this wide is unusual if the three blocks are equally hard (p = 0.005; p = 0.66 for
  checkpoint-10000). The test was chosen after seeing the numbers, so the p-value overstates it.
- The mix of cube distances does not explain it: it predicts 51–53 lifts in every block.
- The cause is not established. The middle block may simply hold harder scenes.

| Seeds | zero-shot | 6000 | 8000 | 10000 | RL-500 |
|---|---|---|---|---|---|
| 5001–5100 | 5 | 42 | 39 | 36 | 64 |
| 5101–5200 | 2 | 31 | 29 | 32 | 41 |
| 5201–5300 | 1 | 40 | 39 | 38 | 50 |

## 2. The gain is second attempts

A trial is one inference per 28-frame chunk (1.9 s). The behaviour-cloned policy reaches, closes
the gripper in the second chunk and lifts in the third. If the close misses, it stays closed for
the rest of the trial. RL-500 still makes that first attempt, and then does something new.

| Inferences until success | 2 | 3 | 4 | 5 | 6–10 | 11–20 |
|---|---|---|---|---|---|---|
| checkpoint-10000 (106 successes) | 1 | 105 | 0 | 0 | 0 | 0 |
| RL-500 (155 successes) | 0 | 94 | 1 | 20 | 21 | 19 |

- **First-attempt successes: 94 for RL-500, 106 for checkpoint-10000.** Paired, RL-500 lost 20
  first-attempt scenes and gained 8 (p = 0.04). The first reach did not get better, and may have
  got slightly worse.
- **Later successes: 61 for RL-500, 0 for checkpoint-10000.** 52 of the 61 are scenes
  checkpoint-10000 failed. The other 9 it lifted at the first attempt.
- Net: 61 later successes more, 12 first-attempt successes fewer, 49 more in total.

The gripper traces of all 300 RL-500 recordings (`.rrd`, gripper position per frame) show what a
retry is:

- Every trial closes the gripper for the first time at frame 44–50, in the second chunk.
- All 94 first-attempt successes close once and never re-open. Every later success re-opens at
  least once.
- **The 20 successes at exactly 5 inferences follow one script.** Close on nothing at 3 s, stay
  closed for a whole chunk, re-open on the first frame of the fourth chunk (5.7 s), close on the
  cube at 8 s, success at 9 s.
  - The first close lands a median 2.5 cm beyond the cube, along the axis the jaws close on. In
    15 of the 20 the cube's height dips just before it, as if a finger pressed on the cube.
  - This is the "overshoots near cubes by about 2 cm" failure of the earlier analysis: 15 of
    these 20 scenes ended in contact without a grasp before RL.
- **The 40 successes after 6 or more inferences are not a clean second attempt.** They close a
  median of 6 times. In the videos the arm hovers closed and empty near the cube, opening and
  closing in place, and then makes one late approach that works. Trials 64 and 271 stay closed
  and almost still for 23–27 s first.
- Re-opening follows the chunks: a third of all re-opens are on the first frame of a new chunk,
  and another quarter within the next four frames.

The demonstrations contain no second attempt, so RL produced this behaviour from the reward alone.
Why the policy waits so long in the slow cases is not established. One candidate is the weak time
pressure: with γ = 0.99 per chunk, a success at chunk 20 is still worth 84% of one at chunk 3.

## 3. What did not improve

| Cube x | Trials | 10000: lifted | RL-500: lifted | of which first attempt | of which later |
|---|---|---|---|---|---|
| 0–0.05 m (nearest) | 49 | 18 | 35 | 20 | 15 |
| 0.05–0.10 m | 80 | 38 | 54 | 31 | 23 |
| 0.10–0.15 m | 59 | 37 | 38 | 31 | 7 |
| 0.15–0.20 m | 49 | 13 | 20 | 12 | 8 |
| 0.20–0.25 m (farthest) | 63 | 0 | 8 | 0 | 8 |

- **The first reach.** In no bin does the first attempt succeed clearly more often than before.
  The gain is largest where the earlier policy overshot (x < 0.10 m), because an overshoot leaves
  the gripper over the cube and a second close can work.
- **The 0.10–0.15 m bin** did not move: 7 scenes gained, 6 lost.
- **Far cubes.** 8 / 63 beyond 0.20 m, all after 6–18 inferences, against 0 / 63 (p = 0.008). The
  base model lifts 5 / 63 there. In 32 of the 63 the gripper still never touches the cube.
  - RL trained on the evaluation's layout sampler, so it saw far cubes, which the demonstrations
    never contained. But the reward is 1 only on a lift, and a policy that never lifts far cubes
    gets no signal there. This is an interpretation, not a measurement.
- **Failures still do not end.** All 145 failures run the full 20 inferences.
  - 27 close once and never re-open, as before RL. 24 of them never touched the cube.
  - The other 118 re-open and close again. Trials that touch the cube without grasping it close
    a median of 13 times, and up to 24.
  - Across all 300 trials, 1,341 of 1,502 closes lasting 3 frames or more held nothing.
- **Trials 23 and 25**, the failure examples in the READMEs, fail the same way. In 23 the gripper
  closes 12 cm short of a far cube. In 25 it grasps the green cylinder and holds it for 37 s.
- **Reach accuracy at closest approach** improved, but a trial with retries has more chances to
  get close, so this does not measure the first reach.

| Median, cm | abs x | abs y | abs z | Gripper to cube |
|---|---|---|---|---|
| checkpoint-10000, all trials | 1.29 | 1.61 | 0.78 | 2.89 |
| RL-500, all trials | 0.49 | 1.62 | 0.72 | 2.28 |
| checkpoint-10000, contact without grasp (95) | 2.36 | 1.58 | 1.21 | 3.51 |
| RL-500, contact without grasp (78) | 1.56 | 1.86 | 1.20 | 3.14 |

  The pattern "beyond near cubes, short of far ones" remains in the trials that touch without
  grasping, smaller on the far side: median x offset +2.0 cm in the nearest bin (before: +2.2)
  and −1.7 cm in the farthest (before: −4.2).

## 4. Side effects

- **Successes take longer.** Mean time to success is 9.1 s against 3.9 s. The median is unchanged
  (4.1 s against 3.9 s), and the slowest tenth take more than 22 s.
- **Distractors are disturbed more often.** One moves more than 1 cm in 24 trials against 16, and
  more than 5 cm in 17 against 8. In 3 successes a distractor moved (none before): 1.3 cm, 1.4 cm,
  and in trial 263 a finger sends the sphere rolling 20 cm.
- **Drops.** In 9 trials the cube was lifted at least 2 cm and fell back. One of them succeeded
  later (trial 41). Trials 150 and 300 passed 5 cm and lost the cube before the 10 frames were up.
- **5 scenes that every earlier checkpoint lifted are now lost** (trials 121, 132, 199, 253, 258).
- Inference latency is unchanged: 0.17 s mean on an L4.

## 5. The training run

| | |
|---|---|
| Start | checkpoint-10000 (behaviour cloning on 100 demonstrations) |
| Algorithm | PPO with RLinf at commit `fffa35d`, not forked: `rl.py` registers the env, the DROID adapters and a model loader from outside |
| Exploration | `flow_sde`, noise level 0.5, at one random step of the 4 denoising steps per chunk |
| Reward | 1 when the cube has been 5 cm up for 10 frames (the evaluation's success test), else 0 |
| Episode | at most 20 chunks of 28 frames, the evaluation protocol |
| Scenes | the evaluation's layout sampler, seeds from 20000 and from 1,020,000 upward. Evaluation seeds 5001–5300 cannot occur |
| Trained | the action head (537 tensors, 1.62 B parameters) and a new value head, dropped at export |
| Frozen | the vision-language backbone |
| Optimizer | AdamW, actor lr 5e-6, value lr 1e-4, clip 0.2, γ 0.99, λ 0.95, GAE, bf16 |
| Per iteration | 16 envs × 20 chunks = 320 transitions, 10 optimizer steps (batch 32), every transition used once |
| Total | 500 iterations, 12,176 episodes, 160,000 transitions, 4.4 M control frames (81 simulated hours), 5,000 optimizer steps |
| Hardware | one NVIDIA L40S. Peak 32 GB GPU memory and 55 GB RAM, measured in the speed tests |
| Time | 68.5 s per iteration (rollout 42 s, update 23 s). 9.9 h in two segments, resumed at iteration 200 |
| Cost | about $18 at $1.80 per L40S hour, without the pilot and the tests |
| Evaluated weights | bf16, 2 shards, 6.3 GB, published as `main` and tag `rl-500` of the model repository. Exported from `outputs/rl/pickcube_ppo_long/checkpoints/global_step_500` in the project bucket |

Training success (share of finished episodes that lifted, exploration noise on):

| Iterations | 1–25 | 26–50 | 51–100 | 101–200 | 201–300 | 301–400 | 401–500 |
|---|---|---|---|---|---|---|---|
| Lifted | 28.1% | 32.9% | 37.6% | 47.0% | 48.4% | 50.7% | 49.9% |
| Episodes | 513 | 550 | 1,128 | 2,443 | 2,477 | 2,556 | 2,509 |

- **Flat since about iteration 150–200.** The last 300 iterations (5.8 h) moved it by about 3 points.
- The final 49.9% with noise agrees with the evaluation's 51.7% without.
- No collapse, no NaN. Approximate KL per update stayed at 0.006–0.010, clip fraction at 0.07.
- The gradient norm before clipping was 87–194 at every step against a clip of 1.0. Every update
  was clipped, so the clip sets the step size, not the learning rate alone.
- One iteration has about 24 episodes, so a single iteration's success rate is good to ±10 points.

## 6. What ran differently from the configuration and the plan

- **The KL penalty was never applied.** `rl.yaml` sets `kl_beta: 0.01`. RLinf's embodied actor
  does not read it (only its other actors and the `reinpp` advantage do). Nothing pulled the
  policy toward the behaviour-cloned one except PPO's clip and the small learning rate.
- **The warmup lasted 10 iterations (100 optimizer steps)**, not the one iteration the `rl.yaml`
  comment describes. RLinf steps the scheduler once per iteration.
- **Weights and optimizer state were bf16**, with no fp32 master copy. RLinf warns about this at startup.
- **The resume restarted the scene seeds.** The second segment replayed about 4,700 layouts the
  first had used: about 7,600 distinct layouts over 12,176 episodes.
- **The feasibility check never passed.** The plan required RLinf's noise-free rollout to give the
  same outcome as `evaluate.py` on one seed.
  - The first chunk agrees within 0.0135 rad per joint.
  - The episode on seed 5001 failed in RLinf, where `evaluate.py` lifts at the third inference.
  - One episode proves little either way, but the two rollout paths are not shown to be equivalent.
- **No export round trip.** Exporting checkpoint-10000 without training and comparing was never done.
- **The exported checkpoint describes itself as the behaviour-cloned one.** Its
  `trainer_state.json` is copied unchanged, so `eval.yaml` reports step 10000 and 320,000 samples.
  The export folder has an `rl_source.json`. The evaluation folder does not.
- Changed for speed or memory, with the reasons in `rl.yaml`: 16 envs instead of 8, two rollout
  stages, micro batch 8, actor kept on the GPU, no env-action noise.

## 7. Limits of this analysis

- **One run, one seed.** The run-to-run spread of RL is unknown. The confidence interval covers
  variation over scenes only.
- **One checkpoint.** Steps 300 and 400 exist and were not evaluated. Whether 500 iterations were
  needed is inferred from training success, not measured.
- **The gripper command is not recorded.** Closes and re-opens are inferred from jumps in the
  gripper position.
- **The recordings of checkpoint-10000 were not re-read.** That it never re-opens rests on the
  earlier analysis and on its successes all coming at the second or third inference.
- "Gripper closed on a distractor" could not be counted. Only the distractors' largest
  displacement is recorded.
- 300 trials resolve a single rate to about ±6 points.

## 8. Showcase trials

Videos are in the evaluation's `videos/`. Contact sheets of the trials below are in
`groot-output/rl-retry-sheets/`.

| Trial | Cube x, y (m) | What it shows |
|---|---|---|
| 113, 226 | 0.06, −0.07 / 0.09, −0.06 | **The clean second attempt**, 9 s: closes beyond the cube, hovers, re-opens, grasps. Both ended in contact without a grasp before RL |
| 290, 3 | 0.11, −0.08 / 0.10, −0.09 | First-attempt success in 4 s on a scene checkpoint-10000 touched and missed |
| 6, 225 | 0.22, −0.01 / 0.21, 0.03 | Far cube lifted after 7 and 6 inferences |
| 271 | 0.23, 0.01 | Far cube lifted after 18 inferences: closes 3.6 cm short, waits about 23 s, then grasps |
| 94 | 0.19, −0.08 | Success at the last inference, after 8 empty open-close cycles beside the cube |
| 23 | 0.23, −0.05 | Failure, unchanged: closes 12 cm short and never re-opens |
| 25 | 0.22, 0.04 | Failure, unchanged: grasps the green cylinder and holds it for 37 s |
| 4 | 0.02, −0.01 | Failure: two closes beside the cube, then hovering and empty cycles until the end |
| 150 | 0.21, 0.06 | Failure: off-centre grasp, the cube reaches 10 cm and slips out after 6 frames |
| 263 | 0.03, 0.05 | Success with a side effect: a finger sends the sphere rolling 20 cm |

The videos of checkpoint-10000 are in the dataset
[`deniskrivitski/groot-eval-rollouts`](https://huggingface.co/datasets/deniskrivitski/groot-eval-rollouts),
for a before-and-after pair on one scene.

## 9. Next steps, cheapest first

1. **Evaluate steps 300 and 400** (`just rl-eval 300`, about 1 h on an L4 each). If they score like
   step 500, a run of 200–300 iterations is enough.
2. **Fix the record before the next run**: remove or replace the unused `kl_beta`, correct the
   warmup comment, continue the seeds on resume, and write the RL run into the export's metadata.
3. **Settle the feasibility check**: the same 20 seeds through both rollout paths, and an export
   round trip of checkpoint-10000.
4. **Repeat the run with another seed**, to learn the run-to-run spread.
5. **Make time count**: a per-chunk cost or a smaller γ, against the long hovering.
6. **Give far cubes a signal**: demonstrations beyond 0.20 m or a shaped reward. A sparse reward
   cannot teach what the policy never achieves.
7. Still open from the earlier analysis: sweep the number of executed steps at evaluation.

Scripts behind these numbers, in `groot-output/`: `analyse_rl_eval.py` (sections 1–4),
`analyse_rl_training.py` (section 5), `analyse_rl_retries.py` (section 2).
