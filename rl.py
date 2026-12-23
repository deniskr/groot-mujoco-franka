"""RL post-training of GR00T N1.7 on the pick-cube scene, with RLinf's PPO.

RLinf runs the PPO loop: an env worker steps the scene, a rollout worker samples action
chunks from GR00T, and an actor worker updates the policy. This file is what RLinf does not
know about our project, plus three commands:

    uv run python rl.py check --model-path <checkpoint-N>    # one episode, no Ray, debug files
    uv run python rl.py train rl.yaml [key=value ...]        # PPO; settings in rl.yaml
    uv run python rl.py export <global_step_N dir> <base checkpoint-N> <out dir>

RLinf imports this file in every one of its worker processes (RLINF_EXT_MODULE=rl) and calls
register(), which teaches it three things:
  1. PickCubeEnv: our MuJoCo scene as a batch of envs, with reward 1 when evaluate.py's
     success test passes.
  2. The DROID adapters: how our observations become GR00T inputs and GR00T's action chunks
     become joint targets.
  3. build_model: loads a checkpoint with our embodiment tag. RLinf's own N1.7 loader only
     accepts the LIBERO/ManiSkill-style tags it lists, so we replace it.
RLinf itself is used unmodified.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

# Before Ray is imported (rlinf imports it). Run under `uv run`, Ray would start every worker
# with `uv run` in a copy of this folder, where the editable ../Isaac-GR00T dependency is missing.
# Off, the workers use this venv's Python directly.
os.environ.setdefault("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")

from rlinf.envs import VectorEnv  # noqa: E402

PROJECT = Path(__file__).parent
EMBODIMENT = "oxe_droid_relative_eef_relative_joint"  # the tag run.py and training.py use
INSTRUCTION = "pick up the red cube"
LIFT_HEIGHT = 0.05  # evaluate.py's success test: cube centre this far above rest...
HOLD_FRAMES = 10  # ...for this many consecutive control frames
VIDEO_HISTORY = 16  # the head sees the frames at delta -15 and 0
RL_SEED_BASE = 20000  # scene seeds for RL episodes; training data used 1000+, evaluation 5000+


# 1. The environment ------------------------------------------------------------------------


class PickCubeEnv(VectorEnv):
    """num_envs copies of the pick-cube scene, stepped one after another in this process.

    One call to chunk_step executes a whole action chunk (28 frames). An episode ends with
    reward 1 the frame the cube has been lifted LIFT_HEIGHT for HOLD_FRAMES frames, or with
    reward 0 after cfg.max_episode_steps frames. Finished envs are reset at the end of the
    chunk (auto reset), and the finished episode's metrics go out in info["final_info"].
    """

    def __init__(self, cfg, num_envs, seed_offset=0, total_num_processes=1, worker_info=None, **_):
        import mujoco
        import run  # imported here, not at the top: only the env worker needs the scene
        import scene

        self.mujoco, self.run, self.scene = mujoco, run, scene
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.max_frames = int(cfg["max_episode_steps"])
        self.next_seed = RL_SEED_BASE + int(cfg.get("seed", 0)) + 1_000_000 * int(seed_offset)
        self.datas = [mujoco.MjData(scene.model) for _ in range(num_envs)]
        self.renderer = mujoco.Renderer(scene.model, 180, 320)
        self.substeps = round(1 / run.FPS / scene.model.opt.timestep)
        self.history = [{cam: deque(maxlen=VIDEO_HISTORY) for cam in scene.CAMERAS} for _ in range(num_envs)]
        self.seeds = np.zeros(num_envs, dtype=np.int64)
        self.cube_rest_z = np.zeros(num_envs)
        self.held = np.zeros(num_envs, dtype=np.int64)  # consecutive frames the cube has been up
        self.frames = np.zeros(num_envs, dtype=np.int64)  # frames since the episode started
        self.returns = np.zeros(num_envs, dtype=np.float32)
        self.on_frame = None  # rl.py check sets this to record every frame of env 0
        self.chunk_frames = 0  # length of the chunk being executed; 0 renders every frame
        self.is_start = True  # RLinf's env worker sets this before its first reset

    def reset(self, *, seed=None, options=None, env_ids=None, **_):
        """Reset all envs, or only env_ids, each from the next scene seed."""
        if seed is not None:
            self.next_seed = int(seed)
        if env_ids is None and options:
            env_ids = options.get("env_idx")
        ids = range(self.num_envs) if env_ids is None else [int(i) for i in np.ravel(env_ids)]
        for i in ids:
            self.seeds[i], self.next_seed = self.next_seed, self.next_seed + 1
            start_qpos, layout = self.scene.training_episode(int(self.seeds[i]))
            d = self.datas[i]
            self.scene.reset(start_qpos, None, objects=layout, data=d)
            self.cube_rest_z[i] = d.body("cube").xpos[2]
            self.held[i] = self.frames[i] = 0
            self.returns[i] = 0
            for cam, frame in self._render(i).items():  # the scene is at rest: 16 equal frames
                self.history[i][cam].extend([frame] * VIDEO_HISTORY)
        return self._observation(), {}

    def chunk_step(self, chunk_actions, **_):
        """Execute [num_envs, chunk, 8] actions: 7 joint targets and the gripper command."""
        actions = np.asarray(chunk_actions, dtype=np.float32)
        n, chunk = actions.shape[:2]
        self.chunk_frames = chunk
        rewards = torch.zeros(n, chunk)
        success = np.zeros(n, dtype=bool)
        for i in range(n):
            for t in range(chunk):
                if self._step_frame(i, actions[i, t], frames_left=chunk - 1 - t):
                    rewards[i, t] = 1.0
                    success[i] = True
                    break  # the episode is over; the rest of the chunk is not executed
        self.returns += rewards.sum(dim=1).numpy()
        timeout = (self.frames >= self.max_frames) & ~success
        terminations = torch.zeros(n, chunk, dtype=torch.bool)
        truncations = torch.zeros(n, chunk, dtype=torch.bool)
        terminations[:, -1] = torch.from_numpy(success)
        truncations[:, -1] = torch.from_numpy(timeout)

        obs = self._observation()
        episode = {
            "success_once": torch.from_numpy(success),
            "return": torch.from_numpy(self.returns.copy()),
            "episode_len": torch.from_numpy(self.frames.copy()),
            "reward": torch.from_numpy(self.returns / np.maximum(self.frames, 1)),
        }
        info = {"episode": episode, "seed": torch.from_numpy(self.seeds.copy())}
        done = torch.from_numpy(success | timeout)
        if done.any():
            info |= {"final_observation": obs, "final_info": {"episode": episode},
                     "_final_observation": done, "_final_info": done, "_elapsed_steps": done}
            obs, _ = self.reset(env_ids=np.flatnonzero(done.numpy()))
        # RLinf reads only the last observation and info of a chunk.
        return [obs] * chunk, rewards, terminations, truncations, [info] * chunk

    def step(self, actions, **kwargs):
        """One frame for every env: a chunk of length 1."""
        obs, rewards, terminations, truncations, infos = self.chunk_step(np.asarray(actions)[:, None], **kwargs)
        return obs[-1], rewards[:, -1], terminations[:, -1], truncations[:, -1], infos[-1]

    def prepare_actions(self, raw_chunk_actions, context):
        """The DROID adapter already returns [num_envs, chunk, 8] joint targets."""
        return np.asarray(context.to_numpy(raw_chunk_actions), dtype=np.float32)

    def _step_frame(self, i, action, frames_left=0):
        """Command one frame of env i, as run.step_frame does. True once it has succeeded.

        The next observation shows only the chunk's last frame (t) and the one 15 before it, so
        only those two are rendered; the others keep their place in the history as None. Short
        chunks, whose t-15 falls in the previous chunk, and rl.py check render every frame."""
        d = self.datas[i]
        d.ctrl[:7] = action[:7]
        d.ctrl[-1] = 255 if action[7] > 0.5 else 0  # binarized, as in run.step_frame
        for _ in range(self.substeps):
            self.mujoco.mj_step(self.scene.model, d)
        render = frames_left in (0, VIDEO_HISTORY - 1) or self.chunk_frames < VIDEO_HISTORY or self.on_frame
        for cam, frame in (self._render(i) if render else dict.fromkeys(self.scene.CAMERAS)).items():
            self.history[i][cam].append(frame)
        self.frames[i] += 1
        lift = d.body("cube").xpos[2] - self.cube_rest_z[i]
        self.held[i] = self.held[i] + 1 if lift >= LIFT_HEIGHT else 0
        if self.on_frame and i == 0:
            self.on_frame(d, self.history[0], lift)
        return self.held[i] >= HOLD_FRAMES

    def _render(self, i):
        frames = {}
        for cam in self.scene.CAMERAS:
            self.renderer.update_scene(self.datas[i], camera=cam)
            frames[cam] = self.renderer.render()
        return frames

    def _state(self, d):
        """The 17-d DROID state, computed as run.observe does: eef_9d, gripper, 7 joints."""
        base, site = d.body("panda/link0"), d.site("panda/attachment_site")
        base_R = base.xmat.reshape(3, 3)
        eef = self.run.eef_9d(base_R.T @ (site.xpos - base.xpos), base_R.T @ site.xmat.reshape(3, 3))
        gripper = d.joint("panda/robotiq/right_driver_joint").qpos[0] / 0.8
        return np.concatenate([eef, [gripper], d.qpos[:7]]).astype(np.float32)

    def _observation(self):
        states = np.stack([self._state(d) for d in self.datas])
        exterior, wrist = self.scene.CAMERAS
        # An episode that succeeds mid-chunk ends on a frame that was not rendered: render it
        # now. Its t-15 may be missing too; the oldest rendered frame stands in. That only
        # affects the final observation of a terminated episode, whose value GAE masks out.
        for i, h in enumerate(self.history):
            if h[exterior][-1] is None:
                for cam, frame in self._render(i).items():
                    h[cam][-1] = frame

        def first(frames):
            return next(f for f in frames if f is not None)

        def frames(cam):  # [num_envs, 2, 180, 320, 3]: the frames at t-15 and t, as run.observe stacks them
            return torch.from_numpy(np.stack([np.stack([first(h[cam]), h[cam][-1]]) for h in self.history]))

        # RLinf passes only its own keys to the policy (EnvOutput.prepare_observations), so the
        # cameras go under its names, and anything extra under "policy_inputs".
        return {
            "states": torch.from_numpy(states),
            "main_images": frames(exterior),
            "wrist_images": frames(wrist),
            "task_descriptions": [INSTRUCTION] * self.num_envs,
            # RLinf rounds "states" to bf16 before the policy sees it. The adapter decodes
            # relative actions from this copy instead, as evaluate.py does in float32.
            "policy_inputs": {"states_fp32": torch.from_numpy(states.copy())},
        }


# 2. The DROID adapters -----------------------------------------------------------------------


def droid_obs_to_gr00t(env_obs):
    """PickCubeEnv observation -> the flat dict GR00T's processor reads."""
    states = env_obs["policy_inputs"]["states_fp32"].cpu().float().numpy()[:, None]  # [num_envs, 1, 17]
    return {
        "video.exterior_image_1_left": env_obs["main_images"].cpu().numpy(),
        "video.wrist_image_left": env_obs["wrist_images"].cpu().numpy(),
        "state.eef_9d": states[..., 0:9],
        "state.gripper_position": states[..., 9:10],
        "state.joint_position": states[..., 10:17],
        "annotation.language.language_instruction": list(env_obs["task_descriptions"]),
    }


def droid_action_from_gr00t(action, chunk_size=1):
    """Decoded GR00T action chunk -> [num_envs, chunk_size, 8]: joint targets, then gripper."""
    return np.concatenate([action["joint_position"][:, :chunk_size],
                           action["gripper_position"][:, :chunk_size]], axis=-1)


# 3. The model ------------------------------------------------------------------------------


def build_model(cfg, torch_dtype=torch.bfloat16):
    """RLinf's GR00T N1.7 policy (flow_sde sampling + value head) loaded from our checkpoint.

    The same steps as rlinf.models.embodiment.gr00t.gr00t_n1d7.get_model, except that it uses
    Isaac-GR00T's own EmbodimentTag, which has our tag, instead of RLinf's replacement enum.
    """
    from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
    from gr00t.data.embodiment_tags import EmbodimentTag
    from rlinf.models.embodiment.gr00t.gr00t_n1d7.gr00t_action_model import GR00T_N1_7_ForRLActionPrediction
    from rlinf.models.embodiment.gr00t.utils import replace_dropout_with_identity

    # Rollout and actor run different batch sizes; reduced-precision bf16 reductions would
    # make their log-probs disagree (the cause of RLinf issue #1831).
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    config = Gr00tN1d7Config.from_pretrained(cfg.model_path)
    config.action_dim = cfg.action_dim
    model = GR00T_N1_7_ForRLActionPrediction.from_pretrained(
        config=config,
        local_model_path=cfg.model_path,
        pretrained_model_name_or_path=cfg.model_path,
        backbone_model_path=cfg.get("backbone_model_path"),
        torch_dtype=torch_dtype,
        embodiment_tag=EmbodimentTag(EMBODIMENT),
        denoising_steps=cfg.denoising_steps,
        output_action_chunks=cfg.num_action_chunks,
        obs_converter_type=cfg.obs_converter_type,
        rl_head_config=cfg.rl_head_config,
    )
    model.to(torch_dtype)
    if cfg.rl_head_config.add_value_head:
        model.action_head.value_head._init_weights()  # new: not in the BC checkpoint
    if cfg.rl_head_config.disable_dropout:
        replace_dropout_with_identity(model)  # dropout would make log-probs inconsistent
    return model


# 4. What RLinf calls in every worker --------------------------------------------------------


def register():
    from rlinf.envs import register_env
    from rlinf.models import register_model
    from rlinf.models.embodiment.gr00t import simulation_io

    register_env("pickcube", batched=True, override=True)(PickCubeEnv)
    simulation_io.OBS_CONVERSION["droid"] = droid_obs_to_gr00t
    simulation_io.ACTION_CONVERSION_N1D7["droid"] = droid_action_from_gr00t
    register_model("gr00t_n1d7", build_model, force=True)  # same model_type, our loader


# 5. Commands ---------------------------------------------------------------------------------


def model_cfg(model_path):
    """The actor.model section of rl.yaml, for check, which runs without RLinf's config."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(PROJECT / "rl.yaml").actor.model
    cfg.model_path = str(model_path)
    return cfg


def reference_observation(env):
    """Env 0's current observation in Gr00tPolicy's format, as run.observe builds it."""
    state = env._state(env.datas[0])
    cams = env.scene.CAMERAS
    return {
        "video": {cam: np.stack([env.history[0][cam][0], env.history[0][cam][-1]])[None] for cam in cams},
        "state": {"eef_9d": state[None, None, 0:9], "gripper_position": state[None, None, 9:10],
                  "joint_position": state[None, None, 10:17]},
        "language": {env.run.policy.language_key: [[INSTRUCTION]]},
    }


def check(args):
    """Feasibility: load the checkpoint through RLinf's policy, compare its first chunk with
    Gr00tPolicy's (the evaluate.py path), then run one episode with debug logging."""
    import rerun as rr
    import run  # first: it sets the Hugging Face environment before gr00t is imported
    from PIL import Image

    out = args.out / time.strftime("%Y%m%d-%H%M%S")
    (out / "frames").mkdir(parents=True)
    log = open(out / "debug.jsonl", "w")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    register()

    def vram():
        return round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None

    tic = time.perf_counter()
    cfg = model_cfg(args.model_path)
    policy = build_model(cfg).to(device)
    policy.eval()  # not chained: RLinf's GR00T eval() returns None instead of self
    print(f"RLinf policy loaded in {time.perf_counter() - tic:.0f} s, peak VRAM {vram()} GB")
    env = PickCubeEnv({"max_episode_steps": cfg.num_action_chunks * args.max_inferences}, num_envs=1)
    obs, _ = env.reset(seed=args.seed)

    # Side by side: the same observation and the same initial noise through both paths.
    run.load_policy(str(args.model_path))
    torch.manual_seed(args.seed)
    reference, _ = run.policy.get_action(reference_observation(env))
    torch.manual_seed(args.seed)
    ours, _ = policy.predict_action_batch(obs, mode="eval")
    reference = droid_action_from_gr00t(reference, cfg.num_action_chunks)[0]
    diff = np.abs(np.asarray(ours)[0] - reference).max(axis=0)
    side_by_side = {"max_abs_diff_per_dim": diff.round(5).tolist(), "labels": [f"j{i}" for i in range(1, 8)] + ["grip"],
                    "first_step_ours": np.asarray(ours)[0, 0].round(4).tolist(), "first_step_reference": reference[0].round(4).tolist()}
    print("first chunk, RLinf vs Gr00tPolicy, max |diff| per dim:", side_by_side["max_abs_diff_per_dim"])
    (out / "side_by_side.json").write_text(json.dumps(side_by_side, indent=2))
    run.policy = None  # free the reference copy before the episode
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # One episode through RLinf's policy, one debug row per chunk.
    rr.init("groot-rl-check", recording_id=out.name)
    rr.save(out / "episode.rrd")
    frame_count = [0]

    def on_frame(d, history, lift):
        rr.set_time_sequence("frame", frame_count[0])
        for cam in env.scene.CAMERAS:
            (out / "frames" / cam).mkdir(exist_ok=True)
            Image.fromarray(history[cam][-1]).save(out / "frames" / cam / f"{frame_count[0]:05d}.png")
            rr.log(f"cameras/{cam}", rr.Image(history[cam][-1]).compress(jpeg_quality=90))
        rr.log("metrics/cube_lift_m", rr.Scalar(lift))
        frame_count[0] += 1

    env.on_frame = on_frame
    obs, _ = env.reset(seed=args.seed)
    torch.manual_seed(args.seed)
    for chunk in range(args.max_inferences):
        gr00t_in = droid_obs_to_gr00t(obs)
        t0 = time.perf_counter()
        actions, result = policy.predict_action_batch(obs, mode=args.mode)
        t1 = time.perf_counter()
        obs_list, rewards, terminations, truncations, infos = env.chunk_step(env.prepare_actions(actions, _Ctx))
        t2 = time.perf_counter()
        obs = obs_list[-1]  # the next chunk sees the new state, as in RLinf's EnvWorker
        actions = np.asarray(actions)
        row = {
            "chunk": chunk,
            "obs_in": {k: {"shape": list(np.shape(v)), "dtype": str(getattr(v, "dtype", type(v).__name__))} for k, v in gr00t_in.items()},
            "state_in": gr00t_in["state.joint_position"][0, 0].round(4).tolist(),
            "gripper_in": float(gr00t_in["state.gripper_position"][0, 0, 0]),
            "video_frame_deltas": [-(VIDEO_HISTORY - 1), 0],
            "action_out_first": actions[0, 0].round(4).tolist(),
            "action_out_last": actions[0, -1].round(4).tolist(),
            "reward": float(rewards.sum()),
            "terminated": bool(terminations[0, -1]),
            "truncated": bool(truncations[0, -1]),
            "frames": int(infos[-1]["episode"]["episode_len"][0]),  # taken before any auto reset
            "seconds": {"policy": round(t1 - t0, 3), "env": round(t2 - t1, 3)},
            "peak_vram_gb": vram(),
        }
        if result.get("prev_logprobs") is not None:  # train mode: flow_sde sampling
            logprobs = result["prev_logprobs"].float()
            row["logprob_mean"] = float(logprobs.mean())
            row["denoise_step_with_noise"] = int(result["forward_inputs"]["denoise_inds"][0, 0])
            normalized = result["forward_inputs"]["chains"][0, -1, :cfg.num_action_chunks, :cfg.action_dim].float()
            row["normalized_action"] = {"min": float(normalized.min()), "max": float(normalized.max()),
                                        "mean": float(normalized.mean()), "std": float(normalized.std())}
            row["value"] = float(result["prev_values"].float().mean()) if result.get("prev_values") is not None else None
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"chunk {chunk}: reward {row['reward']}, policy {row['seconds']['policy']} s, env {row['seconds']['env']} s")
        if row["terminated"] or row["truncated"]:
            break
    rr.disconnect()
    success = bool(row["terminated"])
    (out / "summary.json").write_text(json.dumps({"seed": args.seed, "mode": args.mode, "success": success,
                                                  "chunks": chunk + 1, "peak_vram_gb": vram()}, indent=2))
    run.encode_video(out / "frames", out / f"episode_{'lifted' if success else 'failed'}.mp4")
    shutil.rmtree(out / "frames")
    print(f"{'lifted' if success else 'failed'} after {chunk + 1} chunks; debug files in {out}")


class _Ctx:
    """The one ActionContext method PickCubeEnv.prepare_actions uses, for check."""

    @staticmethod
    def to_numpy(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def latest_checkpoint(cfg):
    """(step, path) of the experiment's newest complete checkpoint, or (0, None). Complete means
    full_weights.pt exists: RLinf writes it last, so a job killed mid-save is skipped."""
    ckpts = Path(cfg.runner.logger.log_path) / cfg.runner.logger.experiment_name / "checkpoints"
    done = [p for p in ckpts.glob("global_step_*") if (p / "actor/model_state_dict/full_weights.pt").exists()]
    if not done:
        return 0, None
    path = max(done, key=lambda p: int(p.name.removeprefix("global_step_")))
    return int(path.name.removeprefix("global_step_")), path


def train(config, overrides, iterations=None):
    """Start RLinf's three worker groups and its PPO runner: the PPO part of RLinf's
    examples/embodiment/train_embodied_agent.py, which is not in the pip package.

    With iterations, continue from the experiment's newest complete checkpoint (model, optimizer
    and step) for that many more iterations, or start fresh if there is none."""
    import run  # noqa: F401  sets the Hugging Face environment, which the Ray workers inherit

    os.environ.setdefault("RLINF_EXT_MODULE", "rl")
    os.environ["PYTHONPATH"] = os.pathsep.join([str(PROJECT), os.environ.get("PYTHONPATH", "")])
    import torch.multiprocessing as mp
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict
    from rlinf.config import validate_cfg
    from rlinf.runners.embodied_runner import EmbodiedRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import EmbodiedComponentPlacement
    from rlinf.workers.actor.embodied_fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.rollout.utils import get_rollout_backend_worker

    mp.set_start_method("spawn", force=True)
    register()  # this process resolves the env and model types while validating the config
    with initialize_config_dir(config_dir=str(config.parent.resolve()), version_base="1.1"):
        cfg = compose(config_name=config.stem, overrides=overrides)
    if iterations:
        step, path = latest_checkpoint(cfg)
        with open_dict(cfg):
            cfg.runner.max_epochs = step + iterations  # RLinf counts iterations from 0, not from the resume
            if path:
                cfg.runner.resume_dir = str(path)
        print(f"iterations {step} -> {step + iterations}, from {path or cfg.actor.model.model_path}")
    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster, distributed_log_dir=cfg.runner.per_worker_log_path)
    placement = EmbodiedComponentPlacement(cfg, cluster)
    actor = EmbodiedFSDPActor.create_group(cfg).launch(
        cluster, name=cfg.actor.group_name, placement_strategy=placement.get_strategy("actor"))
    rollout = get_rollout_backend_worker(cfg).create_group(cfg, placement).launch(
        cluster, name=cfg.rollout.group_name, placement_strategy=placement.get_strategy("rollout"))
    env = EnvWorker.create_group(cfg).launch(
        cluster, name=cfg.env.group_name, placement_strategy=placement.get_strategy("env"))
    class Runner(EmbodiedRunner):
        """RLinf's runner plus env/success_last25 in the table and TensorBoard: the success rate of
        all episodes finished in the last 25 iterations (one iteration's ~20 episodes are too few
        to see a trend). Counts from the start of this run, not of a resumed experiment."""

        recent = deque(maxlen=25)  # (successes, episodes) per iteration

        def print_metrics_table_async(self, step, total_steps, start_time, metrics, start_step=0):
            episodes = float(metrics.get("env/num_trajectories", 0))
            if episodes:
                self.recent.append((float(metrics["env/success_once"]) * episodes, episodes))
                successes, total = map(sum, zip(*self.recent))
                metrics["env/success_last25"] = successes / total
                self.metric_logger.log({"env/success_last25": metrics["env/success_last25"]}, step)
            super().print_metrics_table_async(step, total_steps, start_time, metrics, start_step)

    runner = Runner(cfg=cfg, actor=actor, rollout=rollout, env=env, reward=None)
    runner.init_workers()
    runner.run()


def export(ckpt, base, out):
    """RLinf checkpoint -> a checkpoint-N folder evaluate.py and publish-ckpt load unchanged.

    Starts from a copy of the BC checkpoint (config, processor, experiment_cfg), loads the
    trained weights from RLinf's full_weights.pt into it, and drops the value head, which only
    PPO uses."""
    from transformers import AutoModel

    import gr00t.model  # noqa: F401  registers Gr00tN1d7 with AutoModel

    weights = Path(ckpt) / "actor" / "model_state_dict" / "full_weights.pt"
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if ".value_head." not in k}
    model = AutoModel.from_pretrained(base, torch_dtype=torch.bfloat16)
    before = model.state_dict()
    changed = [k for k, v in state.items() if k in before and not torch.equal(before[k], v.to(before[k].dtype))]
    print(f"{len(changed)} of {len(state)} tensors differ from {base}, e.g. {changed[:3]}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded {len(state)} tensors; missing {len(missing)}, unexpected {len(unexpected)}")
    if missing or unexpected:
        print("  missing:", missing[:10], "\n  unexpected:", unexpected[:10])
    shutil.copytree(base, out, ignore=shutil.ignore_patterns("*.safetensors", "model.safetensors.index.json",
                                                             "optimizer.pt", "rng_state.pth", "scheduler.pt"))
    model.save_pretrained(out)
    (Path(out) / "rl_source.json").write_text(json.dumps({"rlinf_checkpoint": str(ckpt), "base": str(base)}, indent=2))
    print(f"exported to {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("check", help="one episode through RLinf's policy, no Ray, with debug files")
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--seed", type=int, default=5001, help="scene seed; 5001 is evaluate.py's trial 1")
    p.add_argument("--mode", choices=["eval", "train"], default="eval", help="eval: no flow_sde noise")
    p.add_argument("--max-inferences", type=int, default=20)
    p.add_argument("--out", type=Path, default=PROJECT / "outputs/rl-check")
    p = commands.add_parser("train", help="PPO with RLinf")
    p.add_argument("--iterations", type=int, help="continue from the newest checkpoint for this many iterations")
    p.add_argument("config", type=Path)
    p.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. runner.max_steps=2")
    p = commands.add_parser("export", help="RLinf checkpoint -> checkpoint-N folder")
    p.add_argument("ckpt", type=Path, help="…/checkpoints/global_step_N")
    p.add_argument("base", type=Path, help="the BC checkpoint training started from")
    p.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "check":
        check(args)
    elif args.command == "train":
        train(args.config, args.overrides, args.iterations)
    else:
        export(args.ckpt, args.base, args.out)


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT))
    main()
