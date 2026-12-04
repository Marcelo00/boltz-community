"""Score a checkpoint with the MD validator, one row of ensemble metrics per record.

The checkpoint is given explicitly: the config's pretrained is the run's starting point,
not its result. The data, model and trainer settings come from the training config, so
the records, features, sampling and metrics are those of the run's validation. A
training checkpoint is scored with its EMA weights, as in validation. The medians that
validation logs are printed at the end.

Another dataset is scored by overriding data.datasets.0.target_dir and
data.datasets.0.split (a file with the ids to score). Any other config value can be
overridden the same way, e.g. model.validation_args.diffusion_samples=100.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from export_ema import ema_state_dict
from torch import Tensor
from torch.utils.data import DataLoader
from trainv3 import load_config, load_model

from boltz.data.module.trainingv3 import BoltzTrainingDataModule, DataConfig
from boltz.model.models.boltz2 import Boltz2
from boltz.model.validation import md_metrics as mm


def load_weights(checkpoint: str, model_args: dict) -> Boltz2:
    """Load a checkpoint, with its EMA weights if it holds them."""
    model = load_model(checkpoint, model_args)
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ema = ema_state_dict(raw)
    if ema is not None:
        # The EMA weights have the keys of the state dict, so after the checkpoint
        # fixes of the model they replace exactly the weights that load_model loaded
        model.on_load_checkpoint({"state_dict": ema})
        model.load_state_dict(ema, strict=False)
    weights = "EMA weights" if ema is not None else "state dict"
    print(f"Scoring the {weights} of {checkpoint}")
    return model


def score_records(model: Boltz2, loader: DataLoader, bf16: bool) -> pd.DataFrame:
    """Sample every record of the loader and score it against its MD frames."""
    validator = model.validators[0]
    rows = []
    for (_, record), features in zip(loader.dataset.records, loader):
        batch = {
            k: v.to(model.device) if isinstance(v, Tensor) else v
            for k, v in features.items()
        }
        autocast = torch.autocast(model.device.type, torch.bfloat16, enabled=bf16)
        with torch.no_grad(), autocast:
            out = validator.run_model(model, batch, idx_dataset=0)
        values, record_type = validator.score_record(batch, out["sample_atom_coords"])
        rows.append({"record_id": record.id, "record_type": record_type, **values})
        print(f"{len(rows)}/{len(loader)} {record.id}", flush=True)
    return pd.DataFrame(rows)


def medians(scores: pd.DataFrame) -> pd.DataFrame:
    """Get the median of each metric over all records and per record type."""
    metrics = list(mm.METRIC_NAMES)
    by_type = scores.groupby("record_type")[metrics].median().T
    return pd.concat([scores[metrics].median().rename("all"), by_type], axis=1)


def main() -> None:
    """Score the checkpoint and write the per-record metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Training config of the run.")
    parser.add_argument("--output", type=Path, required=True, help="Metrics csv.")
    parser.add_argument("--checkpoint", required=True, help="The checkpoint to score.")
    args, overrides = parser.parse_known_args()

    _, cfg = load_config(args.config, overrides)
    if cfg.matmul_precision is not None:
        torch.set_float32_matmul_precision(cfg.matmul_precision)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_weights(args.checkpoint, cfg.model).to(device).eval()
    sampler = model.structure_module
    print(
        f"Sampling {model.validation_args.diffusion_samples} structures per record, "
        f"step_scale {sampler.step_scale}, noise_scale {sampler.noise_scale}"
    )

    loader = BoltzTrainingDataModule(DataConfig(**cfg.data)).val_dataloader()
    bf16 = (cfg.trainer or {}).get("precision") == "bf16-mixed"
    scores = score_records(model, loader, bf16)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.output, index=False)
    print(medians(scores).to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
