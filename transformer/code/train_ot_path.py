"""Train Method A end to end from random initialization.

From the repository root:
    python transformer/code/train_ot_path.py --config transformer/config.json --device cuda --name method-a-v1
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn

from dataset import ROOT, PatientDataset, load_config, to_device
from train_ot_reconstruction import (
    atomic_json, data_manifest, make_optimizer, sha256,
)


from encoder import EncoderConfig, PathEncoder
from patient_aggregator import AggregatorConfig, PatientAggregator
from decoder import DecoderConfig, EdgeDecoder
from train_frozen_path import structure_metrics, plot_history


class PathStructureModel(nn.Module):
    """Build edge features and score them with a shared structure head."""

    def __init__(self, n_states, config, initial_gate):
        super().__init__()
        encoder_config = EncoderConfig.from_config(config)
        width = encoder_config.d_model
        self.encoder = PathEncoder(n_states, encoder_config)
        self.aggregator = PatientAggregator(width, AggregatorConfig.from_config(config))
        self.decoder = EdgeDecoder(self.encoder.state_embedding, width,
                                   config["Dataset"]["time_scale"], DecoderConfig.from_config(config))
        self.head = nn.Linear(width, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, math.log(initial_gate / (1 - initial_gate)))

    def forward(self, sample):
        name = sample["patient"]
        encoded = self.encoder([sample])
        summaries = self.aggregator(encoded, {name: sample["weights"]})
        return self.decoder(summaries, {name: sample["days"]})[name]


def evaluate(model, patients, device, penalty):
    model.eval()
    rows = []
    with torch.no_grad():
        for raw in patients:
            sample = to_device(raw, device)
            metrics, _ = structure_metrics(model.head, model(sample), sample, penalty)
            rows.append({"patient": sample["patient"], **{key: float(value) for key, value in metrics.items()}})
    mean = {key: sum(row[key] for row in rows) / len(rows)
            for key in ("loss", "soft_coverage", "complexity")}
    if not all(math.isfinite(value) for value in mean.values()):
        raise ValueError("Nonfinite structure metrics")
    return mean, rows


def run_training(config, device, name):
    return run_structure_training(config, device, name)


def run_structure_training(config, device, name, *, stage="ot_path", initialize=None):
    import matplotlib  # Validate plotting dependency before starting the run.
    settings = config[f"train_{stage}"]
    if not name or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("Supply a valid experiment --name")
    for key in ("max_epochs", "eval_every", "early_stopping_patience"):
        if type(settings[key]) is not int or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("lambda_complexity", "early_stopping_min_delta", "weight_decay",
                "learning_rate", "gradient_clip", "eps"):
        value = settings[key]
        if not math.isfinite(value) or value < 0 or (
                value == 0 and key in ("learning_rate", "gradient_clip", "eps")):
            raise ValueError(f"Invalid {key}")
    if not 0 < settings["initial_gate"] < 1 or settings["optimizer"] not in ("adam", "adamw"):
        raise ValueError("Require initial_gate in (0,1) and optimizer adam or adamw")

    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    scale = config["Dataset"]["time_scale"]
    dataset = PatientDataset(config["data_dir"], scale)
    inputs = data_manifest(dataset)
    patients = [dataset[index] for index in range(len(dataset))]
    torch.manual_seed(config["seed"])
    model = PathStructureModel(len(dataset.states), config, settings["initial_gate"]).to(device)
    initialization = initialize(model, dataset) if initialize is not None else {}
    optimizer = make_optimizer(model, settings)
    penalty = settings["lambda_complexity"]

    model_dir, results_dir = [
        (ROOT / settings[key]).resolve() / dataset.directory.resolve().name / name
        for key in ("model_root", "results_root")
    ]
    if model_dir == results_dir or model_dir.exists() or results_dir.exists():
        raise FileExistsError("Choose a new --name and distinct output roots")
    model_dir.mkdir(parents=True)
    results_dir.mkdir(parents=True)
    internal = results_dir / "internal"
    figures = results_dir / "figures"
    internal.mkdir()
    figures.mkdir()
    names = [sample["patient"] for sample in patients]
    provenance = {
        **initialization,
        "input_sha256": inputs,
        "state_ids": dataset.states,
        "time_scale": scale,
    }

    def save(filename, epoch, metrics):
        payload = {
            "stage": stage, "format_version": 1,
            "model": model.state_dict(), "config": config,
            "epoch": epoch, "metrics": metrics, "provenance": provenance,
        }
        if filename == "last.pt":
            payload["optimizer"] = optimizer.state_dict()
        path = model_dir / filename
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    history = []
    best = reference = float("inf")
    stale = 0
    stop_reason = "max_epochs"
    metadata = {"status": "running", "experiment": name, "config": config, **provenance}
    atomic_json(internal / "metadata.json", metadata)
    try:
        with (results_dir / "history.csv").open("w", newline="") as handle:
            writer = None
            for epoch in range(settings["max_epochs"] + 1):
                if epoch:
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    for raw in patients:
                        sample = to_device(raw, device)
                        metrics, _ = structure_metrics(model.head, model(sample), sample, penalty)
                        (metrics["loss"] / len(patients)).backward()
                    nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"],
                                            error_if_nonfinite=True)
                    optimizer.step()
                if epoch % settings["eval_every"] and epoch != settings["max_epochs"]:
                    continue
                mean, rows = evaluate(model, patients, device, penalty)
                record = {"epoch": epoch, **mean, "weighted_complexity": penalty * mean["complexity"],
                          **{f"coverage__{row['patient']}": row["soft_coverage"] for row in rows}}
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                handle.flush()
                history.append(record)
                print(json.dumps(record), flush=True)
                save("last.pt", epoch, mean)
                if mean["loss"] < best:
                    best = mean["loss"]
                    save("best.pt", epoch, mean)
                if mean["loss"] < reference - settings["early_stopping_min_delta"]:
                    reference, stale = mean["loss"], 0
                else:
                    stale += 1
                if stale >= settings["early_stopping_patience"]:
                    stop_reason = "early_stopping"
                    break

        selected = torch.load(model_dir / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(selected["model"])
        if data_manifest(dataset) != inputs:
            raise ValueError("Dataset changed during training")
        mean, rows = evaluate(model, patients, device, penalty)
        with (results_dir / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows([{"patient": "__all_patients__", **mean}, *rows])
        arrays = {"patient_ids": np.asarray(names), "state_ids": np.asarray(dataset.states),
                  "checkpoint_sha256": np.asarray(sha256(model_dir / "best.pt"))}
        with torch.no_grad():
            for index, raw in enumerate(patients):
                sample = to_device(raw, device)
                _, gates = structure_metrics(model.head, model(sample), sample, penalty)
                layout = {key: value.cpu().numpy() for key, value in
                          model.decoder.edge_layout(sample["days"]).items()}
                details = {"gates": gates.cpu().numpy().reshape(-1, 1), **layout}
                arrays.update({f"patient_{index}__{key}": value for key, value in details.items()})
        np.savez_compressed(internal / "details.npz", **arrays)
        plot_history(history, names, figures)
        metadata.update(status="completed", stop_reason=stop_reason, best_epoch=selected["epoch"],
                        last_epoch=epoch, best_metrics=mean)
        atomic_json(internal / "metadata.json", metadata)
    except (Exception, KeyboardInterrupt) as error:
        metadata.update(status="failed", error=str(error))
        atomic_json(internal / "metadata.json", metadata)
        raise
    return model_dir, results_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", required=True, help="Experiment name for checkpoints and results")
    args = parser.parse_args()
    run_training(load_config(args.config), args.device, args.name)


if __name__ == "__main__":
    main()
