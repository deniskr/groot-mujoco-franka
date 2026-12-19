# Evaluation conclusions

Analysis of the four closed-loop evaluations in `groot-output/evaluations/` as of 2026-12-19:
zero-shot `nvidia/GR00T-N1.7-3B` and post-trained checkpoints 6000, 8000 and 10000. Each now has
300 trials (seeds 5001–5300, identical scenes for every model). The READMEs currently report the
first 100 trials only. All numbers below were recomputed from `trials.jsonl` and match each
`eval.yaml`. Confidence intervals are exact 95% (Clopper–Pearson).

## Summary

1. Post-training works: about **36%** lifted against **2.7%** for the base model.
2. The published 39% and 5% came from a favourable first 100 seeds. The 300-trial figures are lower.
3. Checkpoints 6000, 8000 and 10000 are the same policy as far as the task shows. Training loss
   fell by 40% between them and success did not move.
4. Success is decided by the scene, not by chance. The same seeds succeed or fail at every checkpoint.
5. There are two separate failure causes, and the READMEs name only the first:
   - **No demonstrations beyond x = 0.19 m.** The policy lifts nothing there (0 / 63).
   - **A 2–3 cm reach error inside the covered region**, with no recovery after a missed grasp.
     This costs more trials than the coverage gap does.
6. The showcase failure (checkpoint-8000, trial 25) is misdescribed. The arm does not stop short of
   the cube. It reaches for the green cylinder and closes on it.

## 1. Headline numbers

| Model | Lifted | 95% CI | Touched cube | Grasped | No contact | Contact, no grasp | Grasped, not lifted |
|---|---|---|---|---|---|---|---|
| zero-shot | 8 / 300 (2.7%) | 1.2–5.2% | 211 | 47 | 89 | 164 | 39 |
| checkpoint-6000 | 113 / 300 (37.7%) | 32.2–43.4% | 218 | 125 | 82 | 93 | 12 |
| checkpoint-8000 | 107 / 300 (35.7%) | 30.2–41.4% | 214 | 126 | 86 | 88 | 19 |
| checkpoint-10000 | 106 / 300 (35.3%) | 29.9–41.0% | 218 | 123 | 82 | 95 | 17 |

The first 100 seeds were the best or near-best block for every model:

| Seeds | zero-shot | 6000 | 8000 | 10000 |
|---|---|---|---|---|
| 5001–5100 | 5 | 42 | 39 | 36 |
| 5101–5200 | 2 | 31 | 29 | 32 |
| 5201–5300 | 1 | 40 | 39 | 38 |

The blocks are statistically consistent with each other (p ≥ 0.12 for every model), so this is
ordinary sampling variation and not a protocol change. It does mean the published 39% and 5%
overstate both models. The honest figures are 36% and 3%.

## 2. More training steps changed nothing

Paired on the 300 common seeds:

| Pair | Both lift | Only first | Only second | Neither | McNemar p | Agreement (κ) |
|---|---|---|---|---|---|---|
| 6000 vs 8000 | 93 | 20 | 14 | 173 | 0.39 | 0.76 |
| 6000 vs 10000 | 88 | 25 | 18 | 169 | 0.36 | 0.69 |
| 8000 vs 10000 | 96 | 11 | 10 | 183 | 1.00 | 0.85 |

Over the same steps the training loss kept falling and the action sampler grew more confident:

| Step | Training loss (±250 steps) | Sampler spread, median (rad) | Lifted / 300 |
|---|---|---|---|
| 6000 | 0.0109 | 0.0048 | 113 |
| 8000 | 0.0074 | 0.0030 | 107 |
| 10000 | 0.0063 | 0.0025 | 106 |

- Training loss is not a proxy for task success here. The policy became more certain, not more correct.
- No validation loss was logged, so there is no direct evidence of overfitting. The flat success
  rate says the limit is the data, not the optimisation.
- The earlier conclusion "training longer cannot fix it" is confirmed.

## 3. Outcomes are determined by the scene

Of the 300 seeds, 83 are lifted by all three checkpoints and 168 by none. Independent outcomes at
the same rates would give about 14 and 78. Only 49 seeds (16%) are in dispute between checkpoints.

- The failures are systematic. Rerunning a failed seed, or sampling the policy again, will not help.
- The confidence interval describes variation over scenes, which is the right thing for it to describe.
- The zero-shot successes are unrelated to the checkpoints' successes (κ ≈ −0.03).

## 4. Cause one: the demonstrations stop at x = 0.19 m

| Cube x | Training episodes kept / drawn | zero-shot | 6000 | 8000 | 10000 |
|---|---|---|---|---|---|
| 0–0.08 m (near) | 45 / 48 | 0 / 104 | 49 / 104 | 47 / 104 | 47 / 104 |
| 0.08–0.16 m (middle) | 43 / 48 | 1 / 92 | 56 / 92 | 54 / 92 | 50 / 92 |
| 0.16–0.25 m (far) | 12 / 62 | 7 / 104 | 8 / 104 | 6 / 104 | 9 / 104 |

The thirds hide how sharp the edge is. In 5 cm bins:

| Cube x | Kept / drawn | zero-shot | 6000 | 8000 | 10000 |
|---|---|---|---|---|---|
| 0–0.05 m | 29 / 30 | 0 / 49 | 17 / 49 | 18 / 49 | 18 / 49 |
| 0.05–0.10 m | 28 / 32 | 0 / 80 | 45 / 80 | 42 / 80 | 38 / 80 |
| 0.10–0.15 m | 28 / 31 | 1 / 59 | 39 / 59 | 37 / 59 | 37 / 59 |
| 0.15–0.20 m | 15 / 25 | 2 / 49 | 9 / 49 | 10 / 49 | 13 / 49 |
| 0.20–0.25 m | 0 / 40 | 5 / 63 | 3 / 63 | 0 / 63 | 0 / 63 |

- The scripted controller failed on **all 40** layouts it drew beyond x = 0.20 m. The farthest kept
  cube is at x = 0.193 m. "Barely in the training data" understates it: the last fifth of the
  workspace is absent.
- The policy does not extrapolate even a few centimetres. Within the far third, checkpoint-10000
  lifts 9 / 52 cubes that lie closer to a training cube and 0 / 52 that lie farther.
- 21% of evaluation trials (63 / 300) fall where there is no demonstration at all. On the other
  237 trials the checkpoints score 45–46%.
- In the far third the post-trained policy is no better than the base model (6–9 against 7 of 104).
  This earlier claim holds at 300 trials.
- Beyond x = 0.20 m the base model lifts 5 / 63 and checkpoints 8000 and 10000 lift 0 / 63
  (Fisher p ≈ 0.06). Post-training may have removed the little far reach the base model had.
  The counts are too small to be sure.

The earlier diagnosis is right, and the fix it proposed (make the generator succeed on far cubes)
is still needed.

## 5. Cause two: a reach error inside the covered region

The earlier write-up attributes the failures to the missing far data. That explains about a third
of them. Fixing it fully would raise the overall rate to roughly 45–50%, not higher, because the
policy fails about half of the trials where it has plenty of data:

- Near third: 45 kept training episodes, the most of any third, and only 45% success.
- Middle third: 54–61% success. The published 68% for checkpoint-8000 was the first-100 figure.
  It is 59% (54 / 92, CI 48–69%).

The misses are biased, not scattered. Position of the gripper relative to the cube at closest
approach, for trials that touched the cube without grasping it (median, +x is beyond the cube):

| Cube x | Trials (6000 / 8000 / 10000) | x offset | z offset |
|---|---|---|---|
| near | 45 / 38 / 40 | +2.0 to +2.2 cm (overshoot) | +1.3 to +1.4 cm |
| middle | 13 / 16 / 23 | +1.7 to +2.5 cm (overshoot) | — |
| far | 35 / 34 / 32 | −2.8 to −3.9 cm (undershoot) | +1.0 to +1.1 cm |

For comparison, successful grasps end 1.3–1.5 cm from the cube centre with no x bias.

- The policy overshoots near cubes and undershoots far ones. Its reach is pulled toward the middle
  of the workspace, and success peaks at x ≈ 0.09–0.10 m.
- In far-cube trials with no contact, the gripper stays on the robot side of the cube in 44 / 57
  (checkpoint-8000) and 49 / 56 (checkpoint-10000).
- Near cubes off the centreline are harder: for checkpoint-8000, 29 / 55 lifted with |y| < 6 cm
  against 18 / 49 with |y| ≥ 6 cm.
- Start-pose jitter and the distance to the nearest distractor have no measurable effect.

Why the policy localises the cube this coarsely is **not established** by this data. Candidates
are the small dataset (100 episodes), the frozen vision encoder, and 28 action steps (1.9 s)
executed without looking again.

**No recovery turns each miss into a failure.** Of 326 checkpoint successes, 320 came at the third
inference. All 574 checkpoint failures ran the full 20 inferences, and in every one the gripper
had closed at some point. The demonstrations contain no reopening and no second approach, so the
policy has none. The base model does retry: its successes take a median of 13.5 inferences.

The published sentence "every checkpoint-8000 success came within 3 inferences" now has one
exception in 107 (one success at inference 10). Checkpoint-6000 has four in 113.

## 6. Wrong-object reaches, and the showcase failure

- Seed 5025 (trial 25), used in both READMEs as the typical failure, has the cube at x = 0.22 m and
  the green cylinder between it and the robot. All three checkpoints go to the cylinder, come
  within 2 cm of its centre and close the gripper there. Checkpoint-8000 pushes it 12 cm.
- The caption "the gripper stops short of it and never touches it" is literally true and gives the
  wrong explanation. Either replace the example or describe what happens.
- This is a minor mode. The gripper closes on a distractor in 5–7 of about 190 failures per
  checkpoint. It comes closer to a distractor than to the cube in 18–28, almost all with a far cube.
- "This is the most common failure" needs rewording. A far cube with no contact is the largest
  single cell (about 29% of failures). Overall, contact without a grasp (88–95 trials) is as
  common as no contact (82–86 trials).
- The `no_contact` label means only that the gripper never touched the cube. It includes trials
  where a distractor was grasped or knocked off the table.

## 7. What the base model does

- 8 / 300 lifted. It touches the cube as often as the checkpoints do (70%) but moves a distractor
  more than 1 cm in 210 of 300 trials and never closes the gripper in about a third of its failures.
- Its few successes are mostly far cubes, the opposite of the checkpoints.
- The post-training gain is therefore real and large (p < 1e-23, paired), and it is a gain in
  precision and in ignoring distractors, not in reach.

## 8. Which checkpoint is best

None. The data cannot separate them (section 2), so the success rate should not pick `main`.
Checkpoint-10000 is the choice on other grounds: it is what the recipe produces when run to the
end, and its reported rate is not biased by selection. Checkpoints 8000 and 10000 agree on 279 of
300 seeds, so the move changes nothing a user could measure.

## 9. Corrections to the published text

| Published | Status at 300 trials |
|---|---|
| Post-trained 39%, base 5% | Replace with 36% (CI 30–41%) and 2.7% (CI 1.2–5.2%) |
| 6000 and 8000 indistinguishable | Holds. 10000 joins them |
| Middle third 68% | 59% (54 / 92) |
| Far third no better than base | Holds (6–9 against 7 of 104) |
| Far third "barely learned" because 12 of 100 episodes are far | Sharper: no episode beyond x = 0.193 m, and 0 / 63 lifted beyond 0.20 m |
| Far-cube data is the obvious next step, more than training longer | Half right. Longer training is ruled out. Far data is one of two causes, and the smaller one |
| Every success within 3 inferences, every failure runs 20 | Failures: holds. Successes: 320 of 326 |
| Trial 25: gripper stops short, the most common failure | Wrong explanation. It grasps the cylinder |
| One NVIDIA L4, mean latency 0.16 s | True for the checkpoints. Zero-shot trials 1–2 ran on a T4 at 18 s per inference. Checkpoint-10000 trials 1–100 ran on an L40S |
| Per-frame recordings are `trials/*.npz` | Trials 101–300, and all of checkpoint-10000, are `.rrd` without gripper, cube or distractor positions |
| `checkpoint-10000`: evaluation pending | Done |

Protocol notes that belong in the cards:

- Checkpoint-10000 trials 1–100 ran from an uncommitted tree (`9e2da8d-dirty`). Their success rate
  matches the clean trials 101–300 (36 / 100 against 70 / 200, p = 0.90).
- Training was resumed at steps 2000 and 8000 without fast-forwarding the data stream.
- `failures.jsonl` stores no layouts. The dropped-episode positions were rebuilt by re-running the sampler.

## 10. What to do next

In order of expected value per unit of effort:

1. **Sweep `execute_steps` at evaluation time** (for example 8 and 16 instead of 28). It needs no
   retraining and tests directly whether re-planning sooner corrects the 2–3 cm reach error.
2. **Fix the generator beyond x = 0.19 m** and regenerate. Acceptance should be stated per 5 cm
   bin of x, not per third. Expected gain: up to about 10 points overall.
3. **Add recovery to the demonstrations**: a perturbed first approach, a reopen and a second
   approach. This addresses the larger failure cause and the absence of retries together.
4. **Hold out some demonstrations and log validation action error by cube x** during training, so
   the next run shows when it stops improving without a closed-loop evaluation.
5. **Score distractor contact** in `evaluate.py` and store layouts in `failures.jsonl`, so the
   wrong-object mode and the generator's failures can be read from the rows.

## Decisions taken (2026-12-19)

- `main` moves to checkpoint-10000: it is the end of the training schedule, and choosing it involves
  no selection on the evaluation seeds. The earlier "later checkpoint wins a tie" rule is dropped.
- Both READMEs report the 300-trial numbers.
- The failure examples are now checkpoint-10000 trial 23 (stops short of a far cube) and trial 25
  (grasps the green cylinder), each captioned as what it shows.
