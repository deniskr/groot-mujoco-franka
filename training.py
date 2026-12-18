"""Post-train GR00T N1.7 on training_data/ with the Hugging Face Trainer.

Defaults follow NVIDIA's single-GPU N1.7 recipe (batch 32, 10k steps, lr 1e-4 cosine) and fit
one L40S (48 GB): the language model and vision encoder stay frozen. A checkpoint is written
every --save-steps; each one is self-contained, so run.py can load it with --model-path.

    uv run python training.py --max-steps 50          # probe: real s/step and peak VRAM
    uv run python training.py                         # full run: 1.7 s/step, about 4.8 h on an L40S
    uv run python training.py --resume                # continue from the latest checkpoint-N
    uv run python run.py --model-path outputs/groot-franka/checkpoint-4000 --trials 20

The last checkpoint is the final model. With --hub-repo, its model files are also committed to that
model repo and tagged checkpoint-<step> (needs a write token, and HF_HUB_OFFLINE unset).

What the Trainer logs (loss, grad_norm, learning_rate) also goes to <output-dir>/train-<start-step>.rrd;
view it with `uv run rerun outputs/groot-franka/train-*.rrd`.
"""

import argparse
import time
from pathlib import Path

import rerun as rr
from huggingface_hub import HfApi
from transformers import Trainer, TrainerCallback, TrainingArguments

from gr00t.configs.base_config import get_default_config
from gr00t.experiment.utils import CheckpointFormatCallback
from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline

BASE_MODEL = "nvidia/GR00T-N1.7-3B"  # the checkpoint run.py uses
EMBODIMENT = "oxe_droid_relative_eef_relative_joint"  # the tag run.py uses; our data has DROID's keys
DATASET = Path(__file__).parent / "training_data"  # LeRobot v2.1, the format GR00T reads

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/groot-franka"))
parser.add_argument("--max-steps", type=int, default=10_000)
parser.add_argument("--batch-size", type=int, default=32, help="32 peaks at 40 of 45 GB on an L40S")
parser.add_argument("--save-steps", type=int, default=2000, help="about one per hour at 1.7 s/step")
parser.add_argument("--save-total-limit", type=int, default=3, help="older checkpoints are deleted")
parser.add_argument("--resume", action="store_true", help="continue from the latest checkpoint-N in --output-dir")
parser.add_argument("--hub-repo", help="model repo to commit the last checkpoint to, tagged checkpoint-<step>")
args = parser.parse_args()

# 1. GR00T config: which data, which embodiment, which pretrained checkpoint.
config = get_default_config().load_dict(
    {
        "data": {
            "datasets": [
                {"dataset_paths": [str(DATASET)], "mix_ratio": 1.0, "embodiment_tag": EMBODIMENT}
            ]
        }
    }
)
config.training.start_from_checkpoint = BASE_MODEL
config.model.use_relative_action = True  # actions as offsets from the current state
config.validate()  # keeps only our embodiment's modality config (drops the other robots)
# Left at GR00T's defaults: the language model and vision encoder are frozen; the projector
# and the diffusion action head are trained.

# 2. GR00T builds the model, the dataset, the collator and the processor. The processor
# normalizes state/action, tokenizes the instruction and resizes the images.
experiment_cfg_dir = args.output_dir / "experiment_cfg"
processor_dir = args.output_dir / "processor"
experiment_cfg_dir.mkdir(parents=True, exist_ok=True)
pipeline = Gr00tN1d7Pipeline(config, experiment_cfg_dir)
pipeline.setup()
model = pipeline.return_model()
train_dataset, _ = pipeline.return_dataset()
data_collator = pipeline.return_collator()
processor = pipeline.return_processor()
processor.save_pretrained(processor_dir)  # saved first, so every checkpoint can copy it

# 3. Train with the plain Hugging Face Trainer. The optimizer settings are GR00T's
# TrainingConfig defaults (lr 1e-4, cosine, 5 % warmup, weight decay 1e-5, grad clip 1.0).
t = config.training
training_args = TrainingArguments(
    output_dir=str(args.output_dir),
    max_steps=args.max_steps,
    per_device_train_batch_size=args.batch_size,
    learning_rate=t.learning_rate,
    lr_scheduler_type=t.lr_scheduler_type,
    warmup_ratio=t.warmup_ratio,
    weight_decay=t.weight_decay,
    max_grad_norm=t.max_grad_norm,
    optim=t.optim,
    bf16=t.bf16,
    tf32=t.tf32,
    logging_steps=t.logging_steps,
    save_strategy="steps",
    save_steps=args.save_steps,
    save_total_limit=args.save_total_limit,
    report_to="none",
    remove_unused_columns=False,  # the batch keys are not forward()'s argument names
    dataloader_num_workers=4,  # with 0, the training loop waited 65 s for the first shard
    # On resume, do not replay every batch already seen to fast-forward the IterableDataset:
    # it samples shuffled shards, so starting with fresh ones loses nothing. GR00T does the same.
    ignore_data_skip=True,
    # GR00T's dataset is an IterableDataset, for which accelerate defaults to dispatching batches:
    # it slices every tensor to [0:batch_size] along dim 0. That would cut pixel_values, which
    # holds all image patches of the batch stacked in dim 0, down to batch_size rows.
    accelerator_config={"dispatch_batches": False},
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    data_collator=data_collator,
)
# Copies processor/ and experiment_cfg/ into each checkpoint-N, so it loads on its own.
trainer.add_callback(
    CheckpointFormatCallback(run_name=args.output_dir.name, exp_cfg_dir=experiment_cfg_dir, processor_dir=processor_dir)
)


class RerunCallback(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        rr.init("groot-train", recording_id=args.output_dir)  # resumed runs join the same recording
        rr.save(Path(args.output_dir) / f"train-{state.global_step}.rrd")

    def on_log(self, args, state, control, logs=None, **kwargs):
        rr.set_time_sequence("step", state.global_step)
        for key, value in logs.items():
            rr.log(f"train/{key}", rr.Scalar(value))


trainer.add_callback(RerunCallback())
try:
    trainer.train(resume_from_checkpoint=args.resume or None)

    # 4. The Trainer saves a checkpoint at the last step too, so checkpoint-<last step> is the
    # final model; there is no separate final save. Commit its model files to the model repo,
    # the files publish_checkpoint.sh uploads. upload_folder returns once the commit is on the
    # Hub, which the bucket mount does not promise.
    checkpoint = args.output_dir / f"checkpoint-{trainer.state.global_step}"
    if args.hub_repo:
        api = HfApi()
        commit = api.upload_folder(
            repo_id=args.hub_repo,
            folder_path=checkpoint,
            commit_message=f"{checkpoint.name}: weights and processor",
            # Optimizer, scheduler and RNG state only matter for resuming, and they are pickles.
            # .tmp* are the bucket mount's leftover upload copies of the shards.
            ignore_patterns=["optimizer.pt", "scheduler.pt", "rng_state*", "training_args.bin", "README.md", ".tmp*"],
        )
        api.create_tag(args.hub_repo, tag=checkpoint.name, tag_message=f"step {trainer.state.global_step}", revision=commit.oid)
        print(f"Committed {checkpoint} to {commit.commit_url}, tagged {checkpoint.name}")
finally:
    # A bucket mount uploads closed files in the background; when a job ends, whatever has not
    # reached the bucket yet is lost. Wait for it, whether training finished or failed.
    print("Waiting 5 minutes for the bucket mount to finish uploading")
    time.sleep(5 * 60)
