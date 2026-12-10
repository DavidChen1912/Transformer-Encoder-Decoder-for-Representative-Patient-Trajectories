"""Decode ALL patient summaries into temporal-edge features, without heads.

Run from the repository root (random weights; no training or saved files):
    python transformer/code/decoder.py --config transformer/config.json

CLI: dataset -> encoder -> patient aggregator -> decoder, for all patients.
Output per patient: [(visits - 1) * n_states ** 2, d_model].
Hyperparameters come only from config.json["Decoder"]. Width is inherited from
Encoder; gap scaling uses the same model.time_scale as dataset.py. The decoder
shares the encoder's state embedding table. Old model.py/train.py are unchanged.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import torch
from torch import nn

from encoder import positional_encoding


@dataclass(frozen=True)
class DecoderConfig:
    n_heads: int
    decoder_layers: int
    ffn_dim: int
    dropout: float
    gap_hidden_dim: int

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name != "dropout" and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    @classmethod
    def from_config(cls, config):
        values = config.get("Decoder")
        if not isinstance(values, dict):
            raise ValueError('Missing or invalid "Decoder" section')
        fields = set(cls.__dataclass_fields__)
        missing, unknown = fields - set(values), set(values) - fields
        if missing or unknown:
            raise ValueError(f"Decoder settings: missing={sorted(missing)}, unknown={sorted(unknown)}")
        return cls(**values)


class DecoderBlock(nn.Module):
    """Pre-LayerNorm cross-attention and FFN, each with a residual branch."""

    def __init__(self, d_model, config):
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.summary_norm = nn.LayerNorm(d_model)
        self.cross_attention = nn.MultiheadAttention(
            d_model, config.n_heads, dropout=config.dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, config.ffn_dim), nn.GELU(),
            nn.Linear(config.ffn_dim, d_model))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, queries, summary):
        normalized_summary = self.summary_norm(summary).unsqueeze(0)
        update, _ = self.cross_attention(
            self.query_norm(queries).unsqueeze(0),
            normalized_summary, normalized_summary, need_weights=False)
        hidden = queries + self.dropout(update[0])
        return hidden + self.dropout(self.ffn(self.ffn_norm(hidden)))


class EdgeDecoder(nn.Module):
    """{patient: summary [S,D]} + {patient: days [T]} -> {patient: H [E,D]}.

    Queries contain ordered source/target embeddings, interval position, and
    actual gap / time_scale. They never contain target mass or path weights.
    All K*K edges are queried per interval, including zero-target-mass edges.
    Row order matches dataset.py: interval, source index, then target index.
    edge_id = interval * K*K + source_index * K + target_index.
    State indices refer to the shared PatientDataset vocabulary.

    The caller supplies the full patient collection and moves inputs/modules
    to one device. Patients are processed separately with shared weights.
    The shared embedding object must be supplied from the upstream PathEncoder.
    Do not construct a second independently initialized table for the decoder.
    """

    def __init__(self, state_embedding, d_model, time_scale, config):
        super().__init__()
        if not isinstance(state_embedding, nn.Embedding):
            raise TypeError("state_embedding must be the encoder's nn.Embedding")
        if type(d_model) is not int or d_model <= 0 or d_model % config.n_heads:
            raise ValueError("d_model must be positive and divisible by decoder n_heads")
        if not math.isfinite(time_scale) or time_scale <= 0:
            raise ValueError("time_scale must be finite and positive")
        self.state_embedding = state_embedding
        self.d_model = d_model
        self.time_scale = float(time_scale)
        self.config = config
        self.edge_projection = nn.Linear(2 * state_embedding.embedding_dim, d_model)
        self.gap_embedding = nn.Sequential(
            nn.Linear(1, config.gap_hidden_dim), nn.GELU(),
            nn.Linear(config.gap_hidden_dim, d_model))
        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, config) for _ in range(config.decoder_layers)])

    @property
    def n_states(self):
        return self.state_embedding.num_embeddings

    def edge_layout(self, days):
        """Return aligned edge IDs, interval indices, state indices, and days."""
        if days.ndim != 1 or len(days) < 2 or not torch.isfinite(days).all():
            raise ValueError("days must be a finite 1D tensor with at least two visits")
        if not (days[1:] > days[:-1]).all():
            raise ValueError("days must be strictly increasing")
        if days.device != self.state_embedding.weight.device:
            raise ValueError("days and decoder must be on the same device")
        k, steps = self.n_states, len(days) - 1
        interval = torch.arange(steps, device=days.device).repeat_interleave(k * k)
        state_ids = torch.arange(k, device=days.device)
        source = state_ids.repeat_interleave(k).repeat(steps)
        target = state_ids.repeat(k).repeat(steps)
        return {
            "edge_id": torch.arange(steps * k * k, device=days.device),
            "interval_index": interval,
            "source_index": source, "target_index": target,
            "source_day": days[interval], "target_day": days[interval + 1],
        }

    def build_queries(self, days):
        layout = self.edge_layout(days)
        source = self.state_embedding(layout["source_index"])
        target = self.state_embedding(layout["target_index"])
        pair = self.edge_projection(torch.cat((source, target), dim=-1))
        steps = len(days) - 1
        positions = positional_encoding(steps, self.d_model, pair.device, pair.dtype)
        gaps = ((days[1:] - days[:-1]).to(pair.dtype) / self.time_scale).unsqueeze(-1)
        time_features = positions + self.gap_embedding(gaps)
        return pair + time_features[layout["interval_index"]]

    def forward(self, summaries, patient_days):
        if not summaries or set(summaries) != set(patient_days):
            raise ValueError("Nonempty summary and day dictionaries must have matching patient IDs")
        outputs = {}
        for name, summary in summaries.items():
            if (summary.ndim != 2 or summary.shape[0] == 0
                    or summary.shape[1] != self.d_model or not summary.is_floating_point()):
                raise ValueError(f"{name}: summary must have shape [S,{self.d_model}]")
            if summary.device != self.state_embedding.weight.device:
                raise ValueError(f"{name}: summary and decoder must be on the same device")
            if not torch.isfinite(summary).all():
                raise ValueError(f"{name}: non-finite summary")
            hidden = self.build_queries(patient_days[name])
            for block in self.blocks:
                hidden = block(hidden, summary)
            outputs[name] = hidden
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    from dataset import PatientDataset, load_config, to_device
    from encoder import EncoderConfig, PathEncoder
    from patient_aggregator import AggregatorConfig, PatientAggregator
    config = load_config(args.config)
    ec = EncoderConfig.from_config(config)
    ac = AggregatorConfig.from_config(config)
    dc = DecoderConfig.from_config(config)
    torch.manual_seed(config["seed"])
    dataset = PatientDataset(config["data_dir"], config["model"]["time_scale"])
    encoder = PathEncoder(len(dataset.states), ec).to(args.device).eval()
    aggregator = PatientAggregator(ec.d_model, ac).to(args.device).eval()
    decoder = EdgeDecoder(encoder.state_embedding, ec.d_model, dataset.time_scale, dc).to(args.device).eval()
    masses, days = {}, {}

    def patients():
        for i in range(len(dataset)):
            sample = to_device(dataset[i], torch.device(args.device))
            masses[sample["patient"]] = sample["weights"]
            days[sample["patient"]] = sample["days"]
            yield sample

    with torch.no_grad():
        encoded = encoder(patients())
        summaries = aggregator(encoded, masses)
        del encoded
        outputs = decoder(summaries, days)
    if not all(torch.isfinite(value).all() for value in outputs.values()):
        raise ValueError("Non-finite decoder output")
    shared_ids = {id(p) for p in encoder.state_embedding.parameters()}
    print(json.dumps({
        "mode": "untrained encoder + aggregator + decoder inspection; ALL patients; no files saved",
        "patient_count": len(outputs), "decoder_config": asdict(dc),
        "d_model": ec.d_model, "head_dim": ec.d_model // dc.n_heads,
        "state_count": len(dataset.states), "time_scale": dataset.time_scale,
        "decoder_parameters_excluding_shared_embedding": sum(
            p.numel() for p in decoder.parameters() if id(p) not in shared_ids),
        "edge_order": "interval, source_index, target_index (shared state vocabulary)",
        "patients": [{
            "patient": name, "days": days[name].tolist(),
            "summary_shape": list(summaries[name].shape),
            "query_shape": [len(value), ec.d_model],
            "output_shape": list(value.shape),
            "ot_matrix_shape": [len(days[name]) - 1, len(dataset.states), len(dataset.states)],
        } for name, value in outputs.items()],
        "note": "ot_matrix_shape describes the future head target, not a decoder OT prediction",
    }, indent=2))


if __name__ == "__main__":
    main()
