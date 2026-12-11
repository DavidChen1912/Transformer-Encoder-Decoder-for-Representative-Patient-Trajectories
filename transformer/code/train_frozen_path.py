"""Train Method B on fixed features from a Stage 1 best.pt checkpoint.

From the repository root:
    python transformer/code/train_frozen_path.py --config transformer/config.json --device cuda --name method-b-v1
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
    atomic_json, data_manifest, make_optimizer, restore_checkpoint, sha256,
)


def structure_metrics(head, hidden, sample, penalty):
    gates = head(hidden).squeeze(-1).sigmoid()
    coverage = (sample["weights"] * gates[sample["edge_indices"]].prod(dim=1)).sum()
    complexity = gates[sample["target"].flatten() > 0].mean()
    loss = 1 - coverage + penalty * complexity
    return {"loss": loss, "soft_coverage": coverage, "complexity": complexity}, gates


def evaluate(head, patients, penalty):
    head.eval()
    rows = []
    with torch.no_grad():
        for hidden, sample, _ in patients:
            metrics, _ = structure_metrics(head, hidden, sample, penalty)
            rows.append({"patient": sample["patient"], **{key: float(value) for key, value in metrics.items()}})
    mean = {key: sum(row[key] for row in rows) / len(rows)
            for key in ("loss", "soft_coverage", "complexity")}
    if not all(math.isfinite(value) for value in mean.values()):
        raise ValueError("Nonfinite structure metrics")
    return mean, rows


def plot_history(history, names, folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, ax = plt.subplots(layout="constrained")
    ax.plot(epochs, [row["loss"] for row in history], label="Total loss")
    ax.plot(epochs, [1 - row["soft_coverage"] for row in history], label="Coverage loss")
    ax.plot(epochs, [row["weighted_complexity"] for row in history], label="Weighted complexity")
    ax.set(xlabel="Epoch", ylabel="Loss")
    ax.legend()
    fig.savefig(folder / "loss_curve.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    for name in names:
        ax.plot(epochs, [row[f"coverage__{name}"] for row in history], label=name)
    ax.set(xlabel="Epoch", ylabel="Soft coverage")
    ax.legend(fontsize=8, ncol=2)
    fig.savefig(folder / "patient_coverage_curves.png", dpi=180)
    plt.close(fig)


def run_training(config, device, name):
    import matplotlib  # Validate plotting dependency before starting the run.
    settings = config["train_frozen_path"]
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

    checkpoint_path = (ROOT / settings["stage1_checkpoint"]).resolve()
    checkpoint_digest = sha256(checkpoint_path)
    upstream, checkpoint = restore_checkpoint(checkpoint_path, device)
    if sha256(checkpoint_path) != checkpoint_digest:
        raise ValueError("Stage 1 checkpoint changed while loading")
    upstream.requires_grad_(False).eval()
    scale = checkpoint["config"]["Dataset"]["time_scale"]
    dataset = PatientDataset(config["data_dir"], scale)
    if dataset.states != checkpoint["state_ids"]:
        raise ValueError("Stage 1 state vocabulary differs from the current dataset")
    if Path(checkpoint["config"]["data_dir"]).resolve() != dataset.directory.resolve():
        raise ValueError("Stage 1 checkpoint points to a different dataset")
    inputs = data_manifest(dataset)
    patients = []
    with torch.no_grad():
        for index in range(len(dataset)):
            sample = to_device(dataset[index], device)
            patient = sample["patient"]
            hidden = upstream([sample])[patient]["hidden"].detach()
            layout = {key: value.cpu().numpy()
                      for key, value in upstream.decoder.edge_layout(sample["days"]).items()}
            loss_inputs = {key: sample[key] for key in ("patient", "weights", "edge_indices", "target")}
            patients.append((hidden, loss_inputs, layout))
    del upstream, checkpoint, sample
    if data_manifest(dataset) != inputs:
        raise ValueError("Dataset changed during feature extraction")

    torch.manual_seed(config["seed"])
    head = nn.Linear(patients[0][0].shape[-1], 1).to(device)
    initial_gate = settings["initial_gate"]
    nn.init.zeros_(head.weight)
    nn.init.constant_(head.bias, math.log(initial_gate / (1 - initial_gate)))
    optimizer = make_optimizer(head, settings)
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
    names = [sample["patient"] for _, sample, _ in patients]
    provenance = {
        "stage1_checkpoint": str(checkpoint_path),
        "stage1_sha256": checkpoint_digest,
        "input_sha256": inputs,
        "state_ids": dataset.states,
        "time_scale": scale,
    }

    def save(filename, epoch, metrics):
        payload = {
            "stage": "frozen_path", "format_version": 1,
            "head": head.state_dict(), "input_dim": head.in_features,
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
                    head.train()
                    optimizer.zero_grad(set_to_none=True)
                    for hidden, sample, _ in patients:
                        metrics, _ = structure_metrics(head, hidden, sample, penalty)
                        (metrics["loss"] / len(patients)).backward()
                    nn.utils.clip_grad_norm_(head.parameters(), settings["gradient_clip"],
                                            error_if_nonfinite=True)
                    optimizer.step()
                if epoch % settings["eval_every"] and epoch != settings["max_epochs"]:
                    continue
                mean, rows = evaluate(head, patients, penalty)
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
        head.load_state_dict(selected["head"])
        mean, rows = evaluate(head, patients, penalty)
        with (results_dir / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows([{"patient": "__all_patients__", **mean}, *rows])
        arrays = {"patient_ids": np.asarray(names), "state_ids": np.asarray(dataset.states),
                  "checkpoint_sha256": np.asarray(sha256(model_dir / "best.pt"))}
        with torch.no_grad():
            for index, (hidden, sample, layout) in enumerate(patients):
                _, gates = structure_metrics(head, hidden, sample, penalty)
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
