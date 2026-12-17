"""Post-train GR00T N1.7 on training_data/ with the Hugging Face Trainer.

The shortest run that works end to end: a few steps, a small batch, then save a checkpoint
that run.py can load with --model-path. Meant for a Linux CUDA GPU (the HF Space).

    uv run python training.py
    uv run python training.py --output-dir /data/outputs/groot-franka --max-steps 1 --batch-size 2
    uv run python run.py --model-path outputs/groot-franka
"""

import argparse
from pathlib import Path

from transformers import Trainer, TrainingArguments

from gr00t.configs.base_config import get_default_config
from gr00t.model.gr00t_n1d7.setup import Gr00tN1d7Pipeline

BASE_MODEL = "nvidia/GR00T-N1.7-3B"  # the checkpoint run.py uses
EMBODIMENT = "oxe_droid_relative_eef_relative_joint"  # the tag run.py uses; our data has DROID's keys
DATASET = Path(__file__).parent / "training_data"  # LeRobot v2.1, the format GR00T reads

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/groot-franka"))
parser.add_argument("--max-steps", type=int, default=1)
parser.add_argument("--batch-size", type=int, default=2)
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
experiment_cfg_dir.mkdir(parents=True, exist_ok=True)
pipeline = Gr00tN1d7Pipeline(config, experiment_cfg_dir)
pipeline.setup()
model = pipeline.return_model()
train_dataset, _ = pipeline.return_dataset()
data_collator = pipeline.return_collator()
processor = pipeline.return_processor()

# 3. Train with the plain Hugging Face Trainer.
training_args = TrainingArguments(
    output_dir=str(args.output_dir),
    max_steps=args.max_steps,
    per_device_train_batch_size=args.batch_size,
    learning_rate=1e-4,
    bf16=True,
    logging_steps=1,
    save_strategy="no",  # one save at the end, below
    report_to="none",
    remove_unused_columns=False,  # the batch keys are not forward()'s argument names
    dataloader_num_workers=0,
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
trainer.train()

# 4. Save in the layout Gr00tPolicy loads: the model in the folder, the processor in processor/.
trainer.save_model(str(args.output_dir))
processor.save_pretrained(args.output_dir / "processor")
print(f"Saved the post-trained model to {args.output_dir}")
