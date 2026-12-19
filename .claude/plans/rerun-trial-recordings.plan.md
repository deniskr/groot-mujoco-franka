# Per-trial Rerun recordings instead of .npz

## Context

`evaluate.py` saves each trial's per-frame data as `trials/trial-NNN.npz`: plain numpy arrays, useful for numbers but impossible to look at. You chose to replace them with a Rerun recording, `trials/trial-NNN.rrd`. It holds everything the `.npz` held plus both camera images, all on one timeline, so a failed trial (overshoot, missed grasp) can be stepped through frame by frame in the Rerun viewer.

The `.mp4` videos stay, for the README and model card; `trials.jsonl` and `eval.yaml` are unchanged. `rerun-sdk` 0.22.1 is already installed as a lerobot dependency, so nothing new is added to `pyproject.toml`.

## Changes: `evaluate.py` only

1. **One recording per trial.** Use `rr.new_recording("groot-eval", recording_id="<eval-id>/trial-NNN")`, then `rr.save(folder / "trials" / "trial-NNN.rrd", recording=rec)` before logging and `rec.flush()` after the trial. Every `rr.log` / `rr.set_time_sequence` call passes `recording=rec`, using the 0.22 API: `set_time_sequence`, `set_time_seconds`, `rr.Scalar`.
2. **Timelines:** `frame` (control frame index) and `time` (frame / 15 s).
3. **Logged in `evaluate_trial`, replacing the `frames` dict:**

| Entity | Type | When |
|---|---|---|
| `cameras/exterior`, `cameras/wrist` | `rr.Image(...).compress(jpeg_quality=90)` | every saved frame (in `snap()`) |
| `world/cube` | `rr.Transform3D(translation, quaternion)` + static `rr.Boxes3D(half_sizes=0.02)` | every frame |
| `world/tcp`, `world/distractors` | `rr.Points3D` | every frame |
| `state/joint/j1..j7`, `state/gripper` | `rr.Scalar` | every frame |
| `command/joint/j1..j7`, `command/gripper` | `rr.Scalar` (`data.ctrl`) | every frame |
| `metrics/cube_lift_m`, `metrics/tcp_cube_m` | `rr.Scalar` | every frame |
| `policy/chunk` | `rr.Tensor(40×17, dim_names=["step", "dim"])` | each inference |
| `policy/latency_s` | `rr.Scalar` | each inference |
| `trial` | static `rr.TextDocument` (the trials.jsonl row as YAML, plus the chunk key names) | end of trial |

4. **Metrics stay in memory.** `cube_pos`, `tcp` and `distractor_pos` are kept as lists only to compute the summary row, as now. `np.savez_compressed` and the `arrays` return value go away.
5. **Docstring:** say how to open a recording (`uv run rerun trial-001.rrd`, viewer 0.22.1 to match the file) and how to read numbers back:
   `rr.dataframe.load_recording(path).view(index="frame", contents="/state/**").select().read_pandas()`

**Size:** about 15 MB per trial (2 × JPEG frames dominate), about 1.5 GB per 100-trial evaluation. Three evaluations come to about 4.5 GB in the bucket.

## Verification

1. Re-run the stub test (`$TMPDIR/fake_eval.py`, stand-in policy and renderer) for 2 trials:
   - each `trials/trial-00N.rrd` exists and no `.npz` is written;
   - `rr.dataframe.load_recording` lists the expected entities, and `state/joint/j1` has one row per frame (85 for 3 inferences).
2. Re-run the replay test (`$TMPDIR/replay_eval.py`), which must still report lifted and grasped.
3. On your Mac: `uv run evaluate.py --trials 1 --max-inferences 2 --out /tmp/eval-test`, then `uv run rerun /tmp/eval-test/*/trials/trial-001.rrd`. Check that both cameras, the cube, the TCP and the joint plots scrub together. The sandbox can't open the viewer, so this step is yours.
