"""Train Method C end to end using a Stage 1 checkpoint.

From the repository root:
    python transformer/code/train_hybrid_path.py --config transformer/config.json --device cuda --name method-c-v1
"""
import argparse
from pathlib import Path

import torch

from dataset import ROOT, load_config
from train_ot_path import run_structure_training
from train_ot_reconstruction import sha256


def initialize_from_stage1(model, dataset, config):
    """Copy the pretrained trunk into the trainable structure model."""
    path = (ROOT / config["train_hybrid_path"]["stage1_checkpoint"]).resolve()
    digest = sha256(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if sha256(path) != digest:
        raise ValueError("Stage 1 checkpoint changed while loading")
    if checkpoint.get("stage") != "ot_reconstruction" or checkpoint.get("format_version") != 1:
        raise ValueError("Expected a Stage 1 OT reconstruction checkpoint")
    if checkpoint["state_ids"] != dataset.states:
        raise ValueError("Stage 1 state vocabulary differs from the current dataset")
    original = checkpoint["config"]
    if Path(original["data_dir"]).resolve() != dataset.directory.resolve():
        raise ValueError("Stage 1 checkpoint points to a different dataset")
    for key in ("Dataset", "Encoder", "PatientAggregator", "Decoder"):
        if original[key] != config[key]:
            raise ValueError(f"Stage 1 checkpoint and current {key} settings differ")

    state = checkpoint["model"]
    if not torch.equal(state["encoder.state_embedding.weight"],
                       state["decoder.state_embedding.weight"]):
        raise ValueError("Stage 1 checkpoint contains inconsistent shared embeddings")
    for name in ("encoder", "aggregator", "decoder"):
        prefix = name + "."
        getattr(model, name).load_state_dict({
            key.removeprefix(prefix): value for key, value in state.items()
            if key.startswith(prefix)
        }, strict=True)
    return {"stage1_checkpoint": str(path), "stage1_sha256": digest,
            "stage1_epoch": checkpoint["epoch"]}


def run_training(config, device, name):
    return run_structure_training(
        config, device, name, stage="hybrid_path",
        initialize=lambda model, dataset: initialize_from_stage1(model, dataset, config),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", required=True, help="Experiment name for checkpoints and results")
    args = parser.parse_args()
    run_training(load_config(args.config), args.device, args.name)


if __name__ == "__main__":
    main()
