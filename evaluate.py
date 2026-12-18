"""Closed-loop evaluation of one GR00T model in the training-distribution scene.

Trial n starts from scene.training_episode(EVAL_SEED_BASE + n): the start pose and object layout
are drawn exactly as the training data's were, from seeds training never used. Success is the
cube lifted LIFT_HEIGHT for HOLD_FRAMES frames. Everything else measured is recorded too, so
success can be re-scored later without re-running.

    uv run evaluate.py --model-path nvidia/GR00T-N1.7-3B
    uv run evaluate.py --model-path outputs/groot-franka/checkpoint-8000 --trials 100

Each evaluation gets its own folder, <out>/<YYYYMMDD-HHMM>_<model>/, holding eval.yaml
(metadata and summary), trials.jsonl, trials/*.rrd (per-frame Rerun recordings), videos/ and log.txt.
Rerunning with the same model and protocol continues that model's latest folder: an
interrupted evaluation resumes, and a larger --trials extends it with new seeds.
"""

import run  # first: it sets the Hugging Face environment before gr00t is imported

import argparse
import hashlib
import importlib.metadata
import itertools
import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, deque
from pathlib import Path

import mujoco
import numpy as np
import rerun as rr
import torch
import yaml
from PIL import Image
from scipy.stats import binomtest

from scene import (CAMERAS, CUBE_HIGH, CUBE_LOW, EVAL_SEED_BASE, FREE_OBJECTS, LAYOUT_HIGH, LAYOUT_LOW,
                   MIN_SEPARATION, START_JITTER, data, model, reset, training_episode)

BASE_MODEL = "nvidia/GR00T-N1.7-3B"
LIFT_HEIGHT = 0.05  # the test behind the README's 4 %
HOLD_FRAMES = run.HOLD_FRAMES
PROJECT = Path(__file__).parent
FRAMES_DIR = Path(tempfile.gettempdir()) / "eval-frames"  # scratch on local disk, not on /data

CUBE_GEOM = model.body_geomadr[model.body("cube").id]
DISTRACTORS = [name for name in FREE_OBJECTS if name != "cube"]


def gripper_geoms(prefix):
    return {g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith(prefix)}


GRIPPER = gripper_geoms("panda/robotiq/")
LEFT_FINGER, RIGHT_FINGER = gripper_geoms("panda/robotiq/left_"), gripper_geoms("panda/robotiq/right_")


def geoms_touching_cube():
    touching = set()
    for g1, g2 in zip(data.contact.geom1, data.contact.geom2):
        if CUBE_GEOM in (g1, g2):
            touching.add(g1 if g2 == CUBE_GEOM else g2)
    return touching


def evaluate_trial(seed, args, renderer):
    """One rollout from seed. Returns the trial's summary row and its per-frame arrays."""
    start_qpos, layout = training_episode(seed)
    torch.manual_seed(seed)
    video_delta = run.policy.modality_configs["video"].delta_indices
    history = {cam: deque(maxlen=1 - min(video_delta)) for cam in CAMERAS}
    shutil.rmtree(FRAMES_DIR, ignore_errors=True)
    for cam in CAMERAS:
        (FRAMES_DIR / cam).mkdir(parents=True)
    frame_numbers = itertools.count()

    def snap(save=True):
        number = next(frame_numbers) if save else None
        if save:
            rr.set_time_sequence("frame", number)
        for cam in CAMERAS:
            renderer.update_scene(data, camera=cam)
            history[cam].append(renderer.render())
            if save:
                Image.fromarray(history[cam][-1]).save(FRAMES_DIR / cam / f"{number:05d}.png")
                rr.log(f"cameras/{cam}", rr.Image(history[cam][-1]).compress(jpeg_quality=90))

    reset(start_qpos, None, objects=layout)
    cube_rest = data.body("cube").xpos.copy()
    distractors_rest = np.array([data.body(name).xpos for name in DISTRACTORS])
    base = data.body("panda/link0")
    frames = {key: [] for key in ("qpos_arm", "gripper", "ctrl", "tcp", "cube_pos", "cube_quat", "distractor_pos")}
    chunks, latencies = [], []
    contact = grasped = False
    held, success_frame, noise_std = 0, None, None

    for _ in range(history[CAMERAS[0]].maxlen - 1):  # fill the delta window before inferring
        snap(save=False)
    snap()
    for inference in range(1, args.max_inferences + 1):
        obs = run.observe(history, args.instruction)
        tic = time.perf_counter()
        action, _ = run.policy.get_action(obs)
        latencies.append(time.perf_counter() - tic)
        rr.log("policy/latency_s", rr.Scalar(latencies[-1]))
        run.log_action(action, inference, args.max_inferences, args.execute_steps)
        chunks.append(np.concatenate([action[key][0] for key in action], axis=-1))
        if inference == 1 and args.noise_samples:
            # Sampling noise: the same observation, sampled again. Std over the samples of every
            # joint target in the chunk, then the median over steps and joints, in rad.
            samples = [action["joint_position"][0]]
            samples += [run.policy.get_action(obs)[0]["joint_position"][0] for _ in range(args.noise_samples)]
            noise_std = float(np.median(np.std(samples, axis=0)))
        for t in range(args.execute_steps):
            run.step_frame(action, t)
            snap()
            frames["qpos_arm"].append(data.qpos[:7].copy())
            frames["gripper"].append(data.joint("panda/robotiq/right_driver_joint").qpos[0] / 0.8)
            frames["ctrl"].append(data.ctrl.copy())
            frames["tcp"].append(run.tcp().copy())
            frames["cube_pos"].append(data.body("cube").xpos.copy())
            frames["cube_quat"].append(data.body("cube").xquat.copy())
            frames["distractor_pos"].append([data.body(name).xpos.copy() for name in DISTRACTORS])
            for i, (qpos, ctrl) in enumerate(zip(data.qpos[:7], data.ctrl[:7]), 1):
                rr.log(f"state/joint/j{i}", rr.Scalar(qpos))
                rr.log(f"command/joint/j{i}", rr.Scalar(ctrl))
            rr.log("state/gripper", rr.Scalar(frames["gripper"][-1]))
            rr.log("metrics/cube_lift_m", rr.Scalar(data.body("cube").xpos[2] - cube_rest[2]))
            touching = geoms_touching_cube()
            contact |= bool(touching & GRIPPER)
            grasped |= bool(touching & LEFT_FINGER) and bool(touching & RIGHT_FINGER)
            held = held + 1 if data.body("cube").xpos[2] - cube_rest[2] >= LIFT_HEIGHT else 0
            if held >= HOLD_FRAMES:
                success_frame = len(frames["tcp"]) - 1
                break
        if success_frame is not None:
            break

    arrays = {key: np.array(values) for key, values in frames.items()}
    arrays |= {"chunks": np.array(chunks), "chunk_keys": np.array(list(action)), "latency_s": np.array(latencies)}
    lifted = success_frame is not None
    cube_disp = np.linalg.norm(arrays["cube_pos"] - cube_rest, axis=1)
    moved_frames = np.convolve(cube_disp > run.MOVE_DISTANCE, np.ones(HOLD_FRAMES), "valid")
    tcp_to_cube = arrays["tcp"] - arrays["cube_pos"]
    closest = int(np.argmin(np.linalg.norm(tcp_to_cube, axis=1)))
    base_R = base.xmat.reshape(3, 3)  # the base never moves, so its frame now is its frame then
    row = {
        "seed": seed,
        "lifted": lifted,
        "moved": bool((moved_frames >= HOLD_FRAMES).any()),
        "contact": contact,
        "grasped": grasped,
        "failure_mode": "lifted" if lifted else "grasped_not_lifted" if grasped
                        else "contact_no_grasp" if contact else "no_contact",
        "max_lift_m": float((arrays["cube_pos"][:, 2] - cube_rest[2]).max()),
        "max_disp_m": float(cube_disp.max()),
        "closest_tcp_cube_m": float(np.linalg.norm(tcp_to_cube[closest])),
        "closest_offset_base_m": (base_R.T @ tcp_to_cube[closest]).tolist(),  # tcp minus cube, base axes
        "distractor_max_disp_m": float(np.linalg.norm(arrays["distractor_pos"] - distractors_rest, axis=2).max()),
        "inferences": len(chunks),
        "frames": len(arrays["tcp"]),
        "success_frame": success_frame,
        "latency_s": [round(x, 4) for x in latencies],
        "noise_std_rad": noise_std,
        "start_qpos": start_qpos.tolist(),
        "layout": layout,
    }
    return row, arrays


def summarize(rows):
    """The results section of eval.yaml, from all finished trials."""
    n, lifted = len(rows), sum(row["lifted"] for row in rows)
    ci = binomtest(lifted, n).proportion_ci(method="exact") if n else None  # Clopper-Pearson, as in the README
    latencies = [x for row in rows for x in row["latency_s"]]
    noise = [row["noise_std_rad"] for row in rows if row["noise_std_rad"] is not None]
    successes = [row["inferences"] for row in rows if row["lifted"]]
    return {
        "trials": n,
        "lifted": lifted,
        "lifted_rate": lifted / n if n else None,
        "lifted_ci95": [float(ci.low), float(ci.high)] if ci else None,
        "moved_rate": sum(row["moved"] for row in rows) / n if n else None,
        "contact_rate": sum(row["contact"] for row in rows) / n if n else None,
        "grasped_rate": sum(row["grasped"] for row in rows) / n if n else None,
        "failure_modes": dict(Counter(row["failure_mode"] for row in rows)),
        "median_inferences_to_success": float(np.median(successes)) if successes else None,
        "latency_mean_s": float(np.mean(latencies)) if latencies else None,
        "latency_p95_s": float(np.percentile(latencies, 95)) if latencies else None,
        "noise_std_median_rad": float(np.median(noise)) if noise else None,
        "closest_offset_median_abs_m": np.median(np.abs([row["closest_offset_base_m"] for row in rows]), axis=0).tolist() if n else None,
        "closest_tcp_cube_median_m": float(np.median([row["closest_tcp_cube_m"] for row in rows])) if n else None,
    }


def git_commit(repo):
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()
    return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain") else "")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def describe_model(model_path):
    """Identity and training provenance of the model, and the files copied into model/."""
    if model_path == BASE_MODEL or not Path(model_path).is_dir():
        from huggingface_hub import snapshot_download
        snapshot = Path(snapshot_download(model_path, local_files_only=True))
        return {"path": model_path, "hub_revision": snapshot.name}, None
    checkpoint = Path(model_path)
    print(f"hashing the model files in {checkpoint}")
    trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
    losses = [entry["loss"] for entry in trainer_state["log_history"] if "loss" in entry]
    description = {
        "path": str(checkpoint),
        "base_model": BASE_MODEL,
        "safetensors_sha256": {p.name: sha256(p) for p in sorted(checkpoint.glob("model-*.safetensors"))},
        "training": {
            "global_step": trainer_state["global_step"],
            "max_steps": trainer_state["max_steps"],
            "train_batch_size": trainer_state.get("train_batch_size"),
            "samples_seen": trainer_state["global_step"] * (trainer_state.get("train_batch_size") or 0),
            "last_loss": losses[-1] if losses else None,
            "min_loss": min(losses) if losses else None,
            "dataset": {
                "path": "training_data",
                "info_json_sha256": sha256(PROJECT / "training_data/meta/info.json"),
                "generation_jsonl_sha256": sha256(PROJECT / "training_data/meta/generation.jsonl"),
                **{key: json.loads((PROJECT / "training_data/meta/info.json").read_text())[key]
                   for key in ("total_episodes", "total_frames", "fps")},
            },
        },
    }
    return description, checkpoint


def model_name(model_path):
    return "zero-shot" if model_path == BASE_MODEL else Path(model_path).name


def find_or_create_folder(out, name, protocol):
    """The model's latest folder if it was run under this protocol, else a new one."""
    folders = sorted(folder for folder in out.glob(f"*_{name}") if (folder / "eval.yaml").exists())
    if folders and yaml.safe_load((folders[-1] / "eval.yaml").read_text())["protocol"] == protocol:
        return folders[-1], True
    folder = out / f"{time.strftime('%Y%m%d-%H%M', time.gmtime())}_{name}"
    (folder / "trials").mkdir(parents=True)
    (folder / "videos").mkdir()
    return folder, False


class Tee:
    """Writes everything printed to the terminal into log.txt as well."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", default=BASE_MODEL, help="hub id or a checkpoint-N folder")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--instruction", default="pick up the red cube")
    parser.add_argument("--execute-steps", type=int, default=28)
    parser.add_argument("--max-inferences", type=int, default=20)
    parser.add_argument("--noise-samples", type=int, default=4, help="extra samples of each trial's first observation")
    parser.add_argument("--out", type=Path, default=PROJECT / "outputs/evaluations")
    args = parser.parse_args()

    protocol = {
        "instruction": args.instruction,
        "execute_steps": args.execute_steps,
        "max_inferences": args.max_inferences,
        "noise_samples": args.noise_samples,
        "fps": run.FPS,
        "success": f"cube centre >= {LIFT_HEIGHT} m above rest for {HOLD_FRAMES} consecutive frames",
        "lift_height_m": LIFT_HEIGHT,
        "move_distance_m": run.MOVE_DISTANCE,
        "hold_frames": HOLD_FRAMES,
        "torch_seed": "the trial's seed",
    }
    folder, resuming = find_or_create_folder(args.out, model_name(args.model_path), protocol)
    sys.stdout = Tee(sys.__stdout__, open(folder / "log.txt", "a"))
    trials_file = folder / "trials.jsonl"
    rows = [json.loads(line) for line in trials_file.read_text().splitlines()] if trials_file.exists() else []
    print(f"{'continuing' if resuming else 'new evaluation'}: {folder}, {len(rows)}/{args.trials} trials done")
    if len(rows) >= args.trials:
        print(yaml.safe_dump(summarize(rows), sort_keys=False))
        return

    tic = time.perf_counter()
    run.load_policy(args.model_path)
    load_s = time.perf_counter() - tic
    if resuming:
        meta = yaml.safe_load((folder / "eval.yaml").read_text())
    else:
        model_info, checkpoint = describe_model(args.model_path)
        if checkpoint:
            (folder / "model").mkdir()
            for name in ("trainer_state.json", "config.json"):
                shutil.copy(checkpoint / name, folder / "model" / name)
            shutil.copytree(checkpoint / "experiment_cfg", folder / "model" / "experiment_cfg")
        meta = {
            "eval": {"id": folder.name, "model": model_name(args.model_path),
                     "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
            "model": model_info | {"embodiment_tag": "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"},
            "protocol": protocol,
            "scene": {
                "sampler": "scene.training_episode(seed), the same draw as the training data",
                "seeds": f"{EVAL_SEED_BASE} + trial (training used 1000-1157)",
                "cube_xy_box": [CUBE_LOW.tolist(), CUBE_HIGH.tolist()],
                "distractor_xy_box": [LAYOUT_LOW.tolist(), LAYOUT_HIGH.tolist()],
                "min_separation_m": MIN_SEPARATION,
                "distractors": DISTRACTORS,
                "start_jitter_rad": START_JITTER,
                "cameras": {cam: "320x180 RGB" for cam in CAMERAS},
                "note": "training frames were AV1-encoded; evaluation feeds raw renders",
            },
        }
    meta["runs"] = meta.get("runs", []) + [{
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_commit": git_commit(PROJECT),
        "isaac_gr00t_commit": git_commit(PROJECT.parent / "Isaac-GR00T"),
        "versions": {pkg: importlib.metadata.version(pkg)
                     for pkg in ("torch", "transformers", "mujoco", "numpy", "gr00t")},
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu",
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if torch.cuda.is_available() else None,
        "cuda": torch.version.cuda,
        "model_load_s": round(load_s, 1),
        "trials_before": len(rows),
    }]
    (folder / "eval.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))

    renderer = mujoco.Renderer(model, 180, 320)
    for trial in range(len(rows) + 1, args.trials + 1):
        tic = time.perf_counter()
        rr.init("groot-eval", recording_id=f"{folder.name}/trial-{trial:03d}")
        rr.save(folder / "trials" / f"trial-{trial:03d}.rrd")
        row, arrays = evaluate_trial(EVAL_SEED_BASE + trial, args, renderer)
        rr.disconnect()  # closes the .rrd
        row = {"trial": trial} | row | {"wall_s": round(time.perf_counter() - tic, 1)}
        result = "lifted" if row["lifted"] else "moved" if row["moved"] else "failed"
        row["video"] = run.encode_video(FRAMES_DIR, folder / "videos" / f"trial-{trial:03d}_{result}.mp4")
        with trials_file.open("a") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        print(f"trial {trial}/{args.trials}: {row['failure_mode']}, max lift {row['max_lift_m'] * 100:.1f} cm,"
              f" {row['wall_s']} s")
        meta["runs"][-1]["trials_after"] = trial
        meta["results"] = summarize(rows)
        (folder / "eval.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    renderer.close()
    results = meta["results"]
    print(f"\n{results['lifted']}/{results['trials']} lifted, 95% CI {results['lifted_ci95']}")


if __name__ == "__main__":
    main()
