# Far-cube layouts are missing from the training data, and the policy fails there

**Type:** data / generator bug
**Found:** 2026-12-18, while preparing the HF release of checkpoints 6000 and 8000
**Affects:** `generate_training_data.py`, `training_data/`, every post-trained checkpoint

## Summary

The post-trained policy almost never succeeds when the cube is in the far third of the workspace
(x 0.16–0.25 m, measured from the table origin; the arm base is at x = −0.45 m). Both checkpoints
lift the cube there 3 times in 34, against 21 times in 31 in the middle third.

The cause is the training data. The scripted demonstrator fails on most far-cube layouts, failed
episodes are discarded, so only 12 of the 100 training episodes show a far cube. The evaluation
draws the cube uniformly, so about a third of evaluation trials fall in a region the policy barely saw.

## Evidence

Success by cube x, from `evaluate.py` with 100 trials per model and seeds 5001–5100
(`groot-output/evaluations/*/trials.jsonl`):

| Cube x | Training episodes kept | Dropped by the generator | zero-shot | checkpoint-6000 | checkpoint-8000 |
|---|---|---|---|---|---|
| 0–0.08 m (near) | 45 | 3 | 0 / 35 | 18 / 35 | 15 / 35 |
| 0.08–0.16 m (middle) | 43 | 5 | 1 / 31 | 21 / 31 | 21 / 31 |
| 0.16–0.25 m (far) | 12 | 50 | 4 / 34 | 3 / 34 | 3 / 34 |

- **Generator:** 158 seeds (1000–1157) were drawn, 100 kept and 58 dropped (`training_data/meta/failures.jsonl`).
  50 of the 58 failures are far-cube layouts. Every dropped episode ended with the cube at its rest height
  (lift ≈ −0.0001 m), so the cube was never lifted at all, not lifted too little.
- **Policy:** in the far third, checkpoint-8000 is no better than the base model (3/34 vs 4/34).
  Most far-cube failures are `no_contact` or `contact_no_grasp`. The gripper stops short of the cube
  or touches it without closing on it (e.g. trial 25 in the checkpoint-8000 videos).

## Related finding: no recovery

Every checkpoint-8000 success came within 3 inferences, and every failure ran the full 20 inferences
(checkpoint-6000: successes at 3 or 5). The policy succeeds on the first approach or not at all. The
demonstrations contain no retries, so the policy has never seen a recovery from a missed grasp.

## Impact

- The headline 39% understates the middle of the workspace (68%) and hides the far third (9%).
- Training longer cannot fix it: the far-cube data simply isn't there. The far-third success rate
  was 3/34 at both step 6000 and step 8000.

## Likely causes (unverified, check in this order)

1. **Reach too short in time.** The reach phase is a fixed 45 frames with joint velocity capped at
   `MAX_DQ = 0.05` rad per frame. A far cube needs more joint travel from the DROID start pose and
   may not be reached in time. Check: log the TCP–cube distance at the end of the reach phase for the
   failed seeds.
2. **IK conflict near the workspace edge.** The orientation tasks (gripper pointing down, roll aligned
   to a cube face) may compete with the position task as the arm stretches. Check: position error of
   the `FrameTask` at the end of the reach for the failed seeds.
3. **Grasp geometry.** The approach angle at full reach may push the cube instead of enclosing it.
   Check: replay a failed seed in the viewer (`just generate` with that seed).

## Proposed fix

- Fix the generator so far-cube layouts succeed. The first option to try is a reach phase whose
  length scales with the distance, or a pre-grasp waypoint above the cube.
- Or, if the controller can't be fixed quickly: oversample far layouts until each third of x has a
  similar number of kept episodes.
- Optionally, add demonstrations of recovery: perturb the first grasp, then re-approach.
- Regenerate `training_data/`, retrain, and re-run `just eval-ckpt <step>`.

## Acceptance criteria

- [ ] Kept episodes are roughly balanced across the three x thirds (each ≥ 25% of the dataset).
- [ ] The generator's drop rate for far layouts is below 20%, or the drops are explained.
- [ ] With 100 evaluation trials, the far-third success rate of the new checkpoint is clearly above
      3/34, with a 95% CI that does not overlap checkpoint-8000's far-third CI.
- [ ] The model card, dataset card and README position tables are updated with the new numbers.

## Reproduce the numbers

```bash
# Success by cube x, for one evaluation folder
python3 - <<'EOF'
import json, sys
rows = [json.loads(l) for l in open("../groot-output/evaluations/20261218-1052_checkpoint-8000/trials.jsonl")]
for lo, hi in [(0, 0.08), (0.08, 0.16), (0.16, 0.25)]:
    b = [r for r in rows if lo <= r["layout"]["cube"][0] <= hi]
    print(f"x {lo}-{hi}: {sum(r['lifted'] for r in b)}/{len(b)}")
EOF

# Training coverage: kept episodes by cube x, and dropped seeds re-drawn with the scene's sampler
uv run python -c "
import json
from scene import training_episode
edges = [(0, 0.08), (0.08, 0.16), (0.16, 0.25)]
kept = [json.loads(l)['layout']['cube'][0] for l in open('training_data/meta/generation.jsonl')]
dropped = [training_episode(json.loads(l)['seed'])[1]['cube'][0] for l in open('training_data/meta/failures.jsonl')]
for name, xs in (('kept', kept), ('dropped', dropped)):
    print(name, [sum(lo <= x <= hi for x in xs) for lo, hi in edges])
"
```
