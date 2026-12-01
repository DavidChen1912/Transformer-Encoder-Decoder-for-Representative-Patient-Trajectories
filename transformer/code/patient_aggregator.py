"""Pool each patient's encoded paths into a fixed-size summary set.

Run from the repository root (random weights; no training or files saved):
    python transformer/code/patient_aggregator.py --config transformer/config.json

This CLI loads ALL patients, calls the new encoder, and checks aggregation.
Hyperparameters come only from config.json["PatientAggregator"]. Token width
is inherited from Encoder, not independently configured here.
Old model.py/train.py are not changed or connected to this module yet.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import torch
from torch import nn


@dataclass(frozen=True)
class AggregatorConfig:
    summary_slots: int
    n_heads: int
    dropout: float

    def __post_init__(self):
        for name in ("summary_slots", "n_heads"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    @classmethod
    def from_config(cls, config):
        values = config.get("PatientAggregator")
        if not isinstance(values, dict):
            raise ValueError('Missing or invalid "PatientAggregator" section')
        fields = set(cls.__dataclass_fields__)
        missing, unknown = fields - set(values), set(values) - fields
        if missing or unknown:
            raise ValueError(f"PatientAggregator settings: missing={sorted(missing)}, unknown={sorted(unknown)}")
        return cls(**values)


class PatientAggregator(nn.Module):
    """[patient -> N,T,D] plus aligned path masses -> [patient -> K,D].

    encoded: dictionary returned by PathEncoder for the full patient collection.
    path_masses: dictionary {patient_id: floating tensor [N]}, in exactly the
    SAME path order as encoded[patient_id]. Pass dataset weights without sorting.

    Mean pooling acts over visits only. Shared learned queries read each
    patient's paths separately. In each attention head:
        attention = softmax(Q K^T / sqrt(head_dim) + log(path_mass)).
    Zero-mass paths are masked. Positive masses are normalized per patient.
    No path positional encoding is added: path-set order is arbitrary.
    Gradients flow through pooling and attention to the upstream encoder.
    """

    def __init__(self, d_model, config):
        super().__init__()
        if type(d_model) is not int or d_model <= 0 or d_model % config.n_heads:
            raise ValueError("d_model must be positive and divisible by aggregator n_heads")
        self.d_model = d_model
        self.config = config
        self.summary_queries = nn.Parameter(torch.empty(config.summary_slots, d_model))
        nn.init.normal_(self.summary_queries, std=0.02)
        self.cross_attention = nn.MultiheadAttention(
            d_model, config.n_heads, dropout=config.dropout, batch_first=True)

    def forward(self, encoded, path_masses):
        if not encoded:
            raise ValueError("Encoded patient collection must not be empty")
        if set(encoded) != set(path_masses):
            raise ValueError("Encoded patients and path-mass patients must match exactly")
        summaries = {}
        for patient, tokens in encoded.items():
            weights = path_masses[patient]
            if (tokens.ndim != 3 or tokens.shape[0] == 0 or tokens.shape[1] == 0
                    or tokens.shape[2] != self.d_model or not tokens.is_floating_point()):
                raise ValueError(f"{patient}: expected floating tokens [N,T,{self.d_model}]")
            if weights.ndim != 1 or weights.shape[0] != tokens.shape[0]:
                raise ValueError(f"{patient}: path masses must have shape [N]")
            if tokens.device != weights.device or tokens.device != self.summary_queries.device:
                raise ValueError(f"{patient}: inputs and module must be on the same device")
            if not torch.isfinite(weights).all() or (weights < 0).any() or not (weights > 0).any():
                raise ValueError(f"{patient}: masses must be finite, nonnegative, with positive total")
            if not torch.isfinite(tokens).all():
                raise ValueError(f"{patient}: encoded tokens must be finite")
            paths = tokens.mean(dim=1)
            # Normalize in log space to avoid losing extremely small positive mass.
            log_mass = weights.to(dtype=torch.float64).log()
            log_mass = (log_mass - torch.logsumexp(log_mass, dim=0)).to(paths.dtype)
            bias = log_mass.unsqueeze(0).expand(self.config.summary_slots, -1)
            summary, _ = self.cross_attention(
                self.summary_queries.unsqueeze(0), paths.unsqueeze(0), paths.unsqueeze(0),
                attn_mask=bias, need_weights=False)
            summaries[patient] = summary[0]
        return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from dataset import PatientDataset, load_config, to_device
    from encoder import EncoderConfig, PathEncoder
    config = load_config(args.config)
    encoder_config = EncoderConfig.from_config(config)
    settings = AggregatorConfig.from_config(config)
    torch.manual_seed(config["seed"])
    dataset = PatientDataset(config["data_dir"], config["model"]["time_scale"])
    encoder = PathEncoder(len(dataset.states), encoder_config).to(args.device).eval()
    aggregator = PatientAggregator(encoder_config.d_model, settings).to(args.device).eval()
    masses = {}

    def patients():
        for i in range(len(dataset)):
            sample = to_device(dataset[i], torch.device(args.device))
            masses[sample["patient"]] = sample["weights"]
            yield sample

    with torch.no_grad():
        encoded = encoder(patients())
        summaries = aggregator(encoded, masses)
    if not all(torch.isfinite(value).all() for value in summaries.values()):
        raise ValueError("Non-finite summary output")
    print(json.dumps({
        "mode": "untrained encoder + aggregator inspection; ALL patients; no files saved",
        "patient_count": len(summaries), "aggregator_config": asdict(settings),
        "d_model": encoder_config.d_model,
        "parameters": sum(p.numel() for p in aggregator.parameters()),
        "patients": [{
            "patient": name, "encoder_shape": list(encoded[name].shape),
            "pooled_shape": [encoded[name].shape[0], encoder_config.d_model],
            "mass_shape": list(masses[name].shape), "summary_shape": list(summary.shape),
        } for name, summary in summaries.items()],
    }, indent=2))


if __name__ == "__main__":
    main()
