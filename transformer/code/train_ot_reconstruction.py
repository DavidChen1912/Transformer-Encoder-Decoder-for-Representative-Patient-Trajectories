"""Stage 1: jointly train encoder, aggregator, decoder, and a linear OT head.

From the repository root:
    python transformer/code/train_ot_reconstruction.py --config transformer/config.json
    python transformer/code/train_ot_reconstruction.py --config transformer/config.json --device cuda --name d64-slots8

Executing this CLI STARTS TRAINING. Existing encoder/aggregator/decoder CLIs
remain inspection-only. Hyperparameters: config["train_ot_reconstruction"].
One epoch visits ALL patients, accumulates equally weighted gradients, and makes
ONE optimizer step. Targets are the balanced joint OT recovered by dataset.py.
No held-out generalization or biological correctness is implied by training KL.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dataset import ROOT, PatientDataset, load_config, to_device
from encoder import EncoderConfig, PathEncoder
from patient_aggregator import AggregatorConfig, PatientAggregator
from decoder import DecoderConfig, EdgeDecoder


class OTReconstructionModel(nn.Module):
    """Shared trunk and Linear(D,1) head; no representative-structure head."""

    def __init__(self, n_states, config):
        super().__init__()
        ec = EncoderConfig.from_config(config)
        self.encoder = PathEncoder(n_states, ec)
        self.aggregator = PatientAggregator(ec.d_model, AggregatorConfig.from_config(config))
        self.decoder = EdgeDecoder(self.encoder.state_embedding, ec.d_model,
                                   config["Dataset"]["time_scale"], DecoderConfig.from_config(config))
        self.ot_head = nn.Linear(ec.d_model, 1)

    def forward(self, samples):
        samples = list(samples)
        encoded = self.encoder(samples)
        summaries = self.aggregator(encoded, {s["patient"]: s["weights"] for s in samples})
        hidden = self.decoder(summaries, {s["patient"]: s["days"] for s in samples})
        k = self.decoder.n_states
        outputs = {}
        for name, value in hidden.items():
            # Each interval is one distribution over ALL K*K pairs, not K rows.
            logits = self.ot_head(value).reshape(-1, k * k)
            log_prob = F.log_softmax(logits.to(torch.float64), dim=-1).reshape(-1, k, k)
            outputs[name] = {"hidden": value, "log_prob": log_prob}
        return outputs


def normalized_target(target):
    if target.ndim != 3 or target.shape[0] == 0 or target.shape[1] != target.shape[2]:
        raise ValueError("Target must have shape [intervals, states, states]")
    target = target.to(torch.float64)
    if not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("Target must be finite and nonnegative")
    total = target.sum(dim=(-2, -1), keepdim=True)
    if not torch.allclose(total, torch.ones_like(total), atol=1e-6, rtol=0):
        raise ValueError("Each target OT matrix must sum to 1 within 1e-6")
    # Remove only float32 sum drift; preserve zero entries and relative masses.
    return target / total


def interval_kl(log_prob, target):
    target = normalized_target(target)
    if log_prob.shape != target.shape or not torch.isfinite(log_prob).all():
        raise ValueError("Predicted log probabilities must be finite and match target shape")
    return F.kl_div(log_prob, target, reduction="none").sum(dim=(-2, -1))


def training_settings(config):
    values = config.get("train_ot_reconstruction")
    required = {"optimizer", "learning_rate", "weight_decay", "betas", "eps",
                "max_epochs", "gradient_clip", "eval_every", "early_stopping_patience",
                "early_stopping_min_delta", "target_max_interval_kl", "scheduler",
                "model_root", "results_root"}
    if not isinstance(values, dict) or set(values) != required:
        actual = set(values) if isinstance(values, dict) else set()
        raise ValueError(f"train_ot_reconstruction: missing={sorted(required-actual)}, unknown={sorted(actual-required)}")
    if values["optimizer"] not in {"adamw", "adam"} or values["scheduler"] != "none":
        raise ValueError("Supported optimizers: adamw/adam; scheduler must be none")
    for key in ("max_epochs", "eval_every", "early_stopping_patience"):
        if type(values[key]) is not int or values[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("learning_rate", "eps", "gradient_clip"):
        if not isinstance(values[key], (int, float)) or not math.isfinite(values[key]) or values[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("weight_decay", "early_stopping_min_delta"):
        if not isinstance(values[key], (int, float)) or not math.isfinite(values[key]) or values[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    threshold = values["target_max_interval_kl"]
    if threshold is not None and (not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or threshold < 0):
        raise ValueError("target_max_interval_kl must be null or finite and nonnegative")
    betas = values["betas"]
    if not isinstance(betas, (list, tuple)) or len(betas) != 2 or any(not 0 <= v < 1 for v in betas):
        raise ValueError("betas must contain two values in [0,1)")
    for key in ("model_root", "results_root"):
        if not isinstance(values[key], str) or not values[key]:
            raise ValueError(f"{key} must be a nonempty path")
    return dict(values)


def make_optimizer(model, settings):
    optimizer_class = torch.optim.AdamW if settings["optimizer"] == "adamw" else torch.optim.Adam
    # Module.parameters() deduplicates the state embedding shared by two modules.
    return optimizer_class(model.parameters(), lr=settings["learning_rate"],
                           weight_decay=settings["weight_decay"], betas=tuple(settings["betas"]),
                           eps=settings["eps"])


def atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def save_checkpoint(path, model, optimizer, config, states, epoch, metrics):
    temporary = path.with_suffix(".tmp")
    torch.save({
        "format_version": 1, "stage": "ot_reconstruction", "epoch": epoch,
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "config": config, "state_ids": states, "metrics": metrics,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_states": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else [],
        "python_rng_state": random.getstate(),
        "edge_order": "interval, source_index, target_index",
    }, temporary)
    os.replace(temporary, path)


def restore_checkpoint(path, device="cpu"):
    """Load project-produced trusted checkpoints, preserving shared embeddings."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") != "ot_reconstruction" or checkpoint.get("format_version") != 1:
        raise ValueError("Not a supported Stage-1 reconstruction checkpoint")
    state = checkpoint["model"]
    if not torch.equal(state["encoder.state_embedding.weight"], state["decoder.state_embedding.weight"]):
        raise ValueError("Checkpoint contains inconsistent copies of the shared embedding")
    model = OTReconstructionModel(len(checkpoint["state_ids"]), checkpoint["config"])
    model.load_state_dict(state)
    return model.to(device), checkpoint


def train_epoch(model, samples, optimizer, device, gradient_clip):
    if not samples:
        raise ValueError("Need at least one patient")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    order = list(range(len(samples)))
    random.shuffle(order)
    total = 0.0
    for index in order:
        sample = to_device(samples[index], device)
        prediction = model([sample])[sample["patient"]]
        patient_loss = interval_kl(prediction["log_prob"], sample["target"]).mean()
        if not torch.isfinite(patient_loss):
            raise ValueError(f"Non-finite loss for {sample['patient']}")
        (patient_loss / len(samples)).backward()
        total += float(patient_loss.detach()) / len(samples)
        del prediction, patient_loss, sample
    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    return total


@torch.no_grad()
def evaluate(model, samples, device, collect_details=False):
    model.eval()
    patients, details = {}, {}
    for raw in samples:
        sample = to_device(raw, device)
        name = sample["patient"]
        result = model([sample])[name]
        target = normalized_target(sample["target"])
        pred = result["log_prob"].exp()
        kl = interval_kl(result["log_prob"], target)
        tv = (pred - target).abs().sum(dim=(-2, -1)) / 2
        source_error = (pred.sum(-1) - target.sum(-1)).abs().amax(dim=-1)
        target_error = (pred.sum(-2) - target.sum(-2)).abs().amax(dim=-1)
        patients[name] = {
            "mean_kl": float(kl.mean()), "max_interval_kl": float(kl.max()),
            "mean_tv": float(tv.mean()),
            "max_source_marginal_error": float(source_error.max()),
            "max_target_marginal_error": float(target_error.max()),
            "interval_kl": kl.cpu().tolist(), "interval_tv": tv.cpu().tolist(),
        }
        if collect_details:
            layout = model.decoder.edge_layout(sample["days"])
            details[name] = {
                "hidden": result["hidden"].cpu().numpy(),
                "prediction": pred.cpu().numpy(), "target": target.cpu().numpy(),
                "days": sample["days"].cpu().numpy(),
                "interval_kl": kl.cpu().numpy(), "interval_tv": tv.cpu().numpy(),
                **{key: value.cpu().numpy() for key, value in layout.items()},
            }
    metrics = {
        "mean_kl": sum(v["mean_kl"] for v in patients.values()) / len(patients),
        "max_patient_kl": max(v["mean_kl"] for v in patients.values()),
        "max_interval_kl": max(v["max_interval_kl"] for v in patients.values()),
        "patients": patients,
    }
    return metrics, details


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def data_manifest(dataset):
    paths = [dataset.directory / "states.csv", *dataset.files]
    metadata = dataset.directory / "metadata.json"
    if metadata.exists():
        paths.append(metadata)
    return {str(p): sha256(p) for p in paths}


def make_figures(history, destination, names):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    destination.mkdir(exist_ok=True)
    epochs = [r["epoch"] for r in history]
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.plot(epochs, [r["mean_kl"] for r in history], label="Mean patient KL", linewidth=2)
        ax.plot(epochs, [r["max_patient_kl"] for r in history], label="Worst patient KL", linestyle="--")
        ax.set(xlabel="Epoch (one optimizer update)", ylabel="Evaluation KL", title="OT reconstruction")
        ax.legend(); fig.savefig(destination / "loss_curve.png", dpi=180); plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for name in names:
            ax.plot(epochs, [r[f"kl__{name}"] for r in history], label=name)
        ax.set(xlabel="Epoch (one optimizer update)", ylabel="Evaluation KL", title="Per-patient OT reconstruction")
        ax.legend(fontsize=8, ncol=2); fig.savefig(destination / "patient_loss_curves.png", dpi=180); plt.close(fig)


def run_training(config, device="cpu", name=None):
    settings = training_settings(config)
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; use --device cpu or enter an allocated GPU node")
    # Check the figure dependency before consuming training time.
    import matplotlib
    dataset = PatientDataset(config["data_dir"], config["Dataset"]["time_scale"])
    samples = [dataset[i] for i in range(len(dataset))]
    for sample in samples:
        normalized_target(sample["target"])
    names = [s["patient"] for s in samples]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate patient IDs")
    if type(config["seed"]) is not int:
        raise ValueError("seed must be an integer")
    random.seed(config["seed"]); torch.manual_seed(config["seed"])
    model = OTReconstructionModel(len(dataset.states), config).to(device)
    optimizer = make_optimizer(model, settings)
    experiment = name or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", experiment):
        raise ValueError("Experiment name must use letters, digits, dots, underscores, or hyphens")
    dataset_name = dataset.directory.resolve().name
    def directory(key):
        path = Path(settings[key])
        return (path if path.is_absolute() else ROOT / path) / dataset_name / experiment
    model_dir, results_dir = directory("model_root"), directory("results_root")
    if model_dir == results_dir or model_dir.exists() or results_dir.exists():
        raise FileExistsError("Choose a new --name; model/result destinations must be distinct and absent")
    inputs = data_manifest(dataset)
    model_dir.mkdir(parents=True, exist_ok=False)
    results_dir.mkdir(parents=True, exist_ok=False)
    internal = results_dir / "internal"; internal.mkdir()
    figures = results_dir / "figures"; figures.mkdir()
    metadata = {
        "stage": "ot_reconstruction", "status": "running", "experiment": experiment,
        "dataset": dataset_name, "patient_ids": names, "state_ids": dataset.states,
        "config": config, "resolved_training_settings": settings,
        "device": str(device), "torch_version": str(torch.__version__),
        "target_source": "dataset.py: balanced OT recovered from Markov path mass; normalized only for float32 sum drift",
        "objective": "KL(target || prediction), mean over intervals then equal mean over patients",
        "edge_order": "interval, source_index, target_index", "input_sha256": inputs,
        "source_sha256": {p.name: sha256(p) for p in [Path(__file__), *[
            Path(__file__).with_name(n) for n in ("dataset.py", "encoder.py", "patient_aggregator.py", "decoder.py")]]},
        "model_directory": str(model_dir), "results_directory": str(results_dir),
        "optimizer_parameters": optimizer.defaults,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Optimizer defaults contain only JSON-compatible values for Adam/AdamW.
    atomic_json(internal / "metadata.json", metadata)
    fields = ["epoch", "optimizer_steps", "train_kl", "mean_kl", "max_patient_kl", "max_interval_kl", "learning_rate", *[f"kl__{n}" for n in names]]
    history, stale = [], 0
    started = time.monotonic()
    best, stopper_best, best_epoch = float("inf"), float("inf"), 0
    stop_reason = "max_epochs"
    print(json.dumps({"experiment": experiment, "model_directory": str(model_dir),
                      "results_directory": str(results_dir), "patients": len(samples), "device": str(device)}), flush=True)
    try:
        for epoch in range(settings["max_epochs"] + 1):
            train_loss = None if epoch == 0 else train_epoch(model, samples, optimizer, device, settings["gradient_clip"])
            if epoch and epoch % settings["eval_every"] and epoch != settings["max_epochs"]:
                continue
            metrics, _ = evaluate(model, samples, device)
            score = metrics["mean_kl"]
            if not math.isfinite(score):
                raise ValueError("Non-finite evaluation KL")
            record = {"epoch": epoch, "optimizer_steps": epoch, "train_kl": train_loss,
                      "mean_kl": score, "max_patient_kl": metrics["max_patient_kl"],
                      "max_interval_kl": metrics["max_interval_kl"],
                      "learning_rate": optimizer.param_groups[0]["lr"],
                      **{f"kl__{n}": metrics["patients"][n]["mean_kl"] for n in names}}
            history.append(record)
            with (results_dir / "history.csv").open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                if len(history) == 1: writer.writeheader()
                writer.writerow(record)
            print(json.dumps(record), flush=True)
            save_checkpoint(model_dir / "last.pt", model, optimizer, config, dataset.states, epoch, metrics)
            if score < best:
                best, best_epoch = score, epoch
                save_checkpoint(model_dir / "best.pt", model, optimizer, config, dataset.states, epoch, metrics)
            if score < stopper_best - settings["early_stopping_min_delta"]:
                stopper_best, stale = score, 0
            else:
                stale += 1
            threshold = settings["target_max_interval_kl"]
            if threshold is not None and metrics["max_interval_kl"] <= threshold:
                stop_reason = "target_max_interval_kl"; break
            if stale >= settings["early_stopping_patience"]:
                stop_reason = "early_stopping"; break
        # All final exports refer to the same selected checkpoint, never last.pt.
        del model, optimizer
        model, selected = restore_checkpoint(model_dir / "best.pt", device)
        metrics, details = evaluate(model, samples, device, collect_details=True)
        if data_manifest(dataset) != inputs:
            raise ValueError("Input files changed during training; refusing to export stale features")
        summary_fields = ["patient", "best_epoch", "mean_kl", "max_interval_kl", "mean_tv", "max_source_marginal_error", "max_target_marginal_error"]
        rows = []
        for patient, values in metrics["patients"].items():
            rows.append({"patient": patient, "best_epoch": best_epoch,
                         **{k: values[k] for k in summary_fields[2:]}})
        rows.append({"patient": "__all_patients__", "best_epoch": best_epoch,
                     **{k: (max(r[k] for r in rows) if k.startswith("max_") else sum(r[k] for r in rows)/len(rows)) for k in summary_fields[2:]}})
        with (results_dir / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=summary_fields); writer.writeheader(); writer.writerows(rows)
        arrays = {"patient_ids": np.asarray(names), "state_ids": np.asarray(dataset.states),
                  "checkpoint_sha256": np.asarray(sha256(model_dir / "best.pt")),
                  "best_epoch": np.asarray(best_epoch)}
        # Numeric prefixes avoid patient-ID punctuation in archive member names.
        for i, patient in enumerate(names):
            for key, value in details[patient].items(): arrays[f"patient_{i}__{key}"] = value
        np.savez_compressed(internal / "details.npz", **arrays)
        make_figures(history, figures, names)
        metadata.update(status="completed", stop_reason=stop_reason, last_epoch=epoch,
                        best_epoch=best_epoch, best_metrics=metrics,
                        best_checkpoint_sha256=sha256(model_dir / "best.pt"),
                        elapsed_seconds=time.monotonic()-started,
                        completed_utc=datetime.now(timezone.utc).isoformat(),
                        details_index={str(i): n for i, n in enumerate(names)})
        atomic_json(internal / "metadata.json", metadata)
        print(json.dumps({"status": "completed", "stop_reason": stop_reason,
                          "best_epoch": best_epoch, "best_mean_kl": metrics["mean_kl"]}), flush=True)
    except BaseException as error:
        metadata.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                        error=f"{type(error).__name__}: {error}", elapsed_seconds=time.monotonic()-started)
        atomic_json(internal / "metadata.json", metadata)
        raise
    return {"model_directory": model_dir, "results_directory": results_dir, "metadata": metadata}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="cpu or cuda; no silent fallback")
    parser.add_argument("--name", help="Optional experiment name; default is a unique UTC timestamp")
    args = parser.parse_args()
    run_training(load_config(args.config), args.device, args.name)


if __name__ == "__main__":
    main()
