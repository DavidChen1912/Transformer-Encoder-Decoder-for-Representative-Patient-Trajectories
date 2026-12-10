"""Encode ALL patients separately with one shared temporal path encoder.

Run from the repository root (random weights, no training or saved files):
    python transformer/code/encoder.py --config transformer/config.json

All encoder hyperparameters come from config.json["Encoder"].
d_model = state_dim + transition_dim; per-head Q/K/V width = d_model / n_heads.
Gap preprocessing still uses Dataset.time_scale in dataset.py.
Import PathEncoder and call encoder(all_patient_samples) in the future pipeline.
The training pipeline uses this module; its standalone CLI is inspection-only.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn


@dataclass(frozen=True)
class EncoderConfig:
    state_dim: int
    transition_dim: int
    transition_hidden_dim: int
    n_heads: int
    encoder_layers: int
    ffn_dim: int
    dropout: float
    path_chunk_size: int

    @property
    def d_model(self):
        return self.state_dim + self.transition_dim

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name != "dropout" and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.d_model % self.n_heads:
            raise ValueError("state_dim + transition_dim must be divisible by n_heads")

    @classmethod
    def from_config(cls, config):
        if "Encoder" not in config:
            raise ValueError('Missing required "Encoder" section in config.json')
        values = config["Encoder"]
        if not isinstance(values, dict):
            raise ValueError("Encoder must be a JSON object")
        fields = set(cls.__dataclass_fields__)
        missing, unknown = fields - set(values), set(values) - fields
        if missing:
            raise ValueError(f"Missing Encoder settings: {sorted(missing)}")
        if unknown:
            raise ValueError(f"Unknown Encoder settings: {sorted(unknown)}")
        return cls(**values)


def positional_encoding(length, width, device, dtype):
    positions = torch.arange(length, device=device, dtype=dtype)[:, None]
    frequency = torch.exp(torch.arange(0, width, 2, device=device, dtype=dtype)
                          * (-math.log(10000.0) / width))
    encoding = torch.zeros(length, width, device=device, dtype=dtype)
    encoding[:, 0::2] = torch.sin(positions * frequency)
    encoding[:, 1::2] = torch.cos(positions * frequency[:width // 2])
    return encoding


class PathEncoder(nn.Module):
    """Encode a supplied collection with shared weights and separate patients.

    Input: iterable of ALL patient samples from PatientDataset. Each sample has
    patient (ID), states int64 [N,T], transition floating [N,T,3] = [q,gap,valid].
    Output: {patient_id: tokens [N,T,D]}. N and T may vary between patients.
    Attention operates within each path's visits, never across patients/paths.
    No pooling, detaching, or file loading occurs in forward(). The caller is
    responsible for passing its full cohort; omitted patients are not discovered.
    """

    def __init__(self, n_states, config):
        super().__init__()
        if type(n_states) is not int or n_states <= 0:
            raise ValueError("n_states must be a positive integer")
        self.config = config
        c = config
        self.state_embedding = nn.Embedding(n_states, c.state_dim)
        self.transition_embedding = nn.Sequential(
            nn.Linear(3, c.transition_hidden_dim), nn.GELU(),
            nn.Linear(c.transition_hidden_dim, c.transition_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=c.d_model, nhead=c.n_heads, dim_feedforward=c.ffn_dim,
            dropout=c.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(
            layer, c.encoder_layers, enable_nested_tensor=False)
        # Independently initialize weights after TransformerEncoder clones layers.
        for block in self.blocks.layers:
            nn.init.xavier_uniform_(block.self_attn.in_proj_weight)
            nn.init.zeros_(block.self_attn.in_proj_bias)
            for linear in (block.self_attn.out_proj, block.linear1, block.linear2):
                nn.init.xavier_uniform_(linear.weight)
                nn.init.zeros_(linear.bias)

    def forward(self, samples):
        if isinstance(samples, dict):
            raise TypeError("Pass a collection of patient samples, not a single sample")
        outputs = {}
        for sample in samples:
            name = sample["patient"]
            if not isinstance(name, str) or not name:
                raise ValueError("Each sample needs a nonempty patient ID")
            if name in outputs:
                raise ValueError(f"Duplicate patient ID: {name}")
            outputs[name] = self._encode_patient(sample["states"], sample["transition"])
        if not outputs:
            raise ValueError("Patient collection must not be empty")
        return outputs

    def _encode_patient(self, states, transition):
        if states.ndim != 2 or states.shape[0] == 0 or states.shape[1] == 0:
            raise ValueError("states must have nonempty shape [N, T]")
        if transition.shape != (*states.shape, 3):
            raise ValueError("transition must have shape [N, T, 3]")
        if states.dtype != torch.long or not transition.is_floating_point():
            raise ValueError("states must be int64 and transition must be floating point")
        if states.device != transition.device:
            raise ValueError("states and transition must be on the same device")
        outputs = []
        for start in range(0, len(states), self.config.path_chunk_size):
            stop = start + self.config.path_chunk_size
            state = self.state_embedding(states[start:stop])
            movement = self.transition_embedding(transition[start:stop])
            tokens = torch.cat((state, movement), dim=-1)
            tokens = tokens + positional_encoding(
                tokens.shape[1], tokens.shape[2], tokens.device, tokens.dtype)
            outputs.append(self.blocks(tokens))
        return torch.cat(outputs, dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from dataset import PatientDataset, load_config, to_device
    config = load_config(args.config)
    settings = EncoderConfig.from_config(config)
    torch.manual_seed(config["seed"])
    dataset = PatientDataset(config["data_dir"], config["Dataset"]["time_scale"])
    model = PathEncoder(len(dataset.states), settings).to(args.device).eval()
    reports = []

    def patient_samples():
        for i in range(len(dataset)):
            sample = to_device(dataset[i], torch.device(args.device))
            reports.append({
                "patient": sample["patient"],
                "states_shape": list(sample["states"].shape),
                "transition_shape": list(sample["transition"].shape),
            })
            yield sample

    with torch.no_grad():
        outputs = model(patient_samples())
    for report in reports:
        output = outputs[report["patient"]]
        if not torch.isfinite(output).all():
            raise ValueError(f"Non-finite encoder output for {report['patient']}")
        report["output_shape"] = list(output.shape)
    print(json.dumps({
        "mode": "untrained encoder inspection; ALL patients; no files saved",
        "patient_count": len(outputs), "encoder_config": asdict(settings),
        "d_model": settings.d_model, "head_dim": settings.d_model // settings.n_heads,
        "time_scale": dataset.time_scale,
        "parameters": sum(p.numel() for p in model.parameters()),
        "patients": reports,
    }, indent=2))


if __name__ == "__main__":
    main()
