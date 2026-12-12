# OT-Transformer Encoder–Decoder for Patient Trajectories

Optimal transport (OT) gives each patient thousands of candidate cell-state paths. The Transformer compresses those weighted paths, scores individual transitions, and lets us extract a representative backbone with branches. The benchmark asks whether **OT reconstruction pretraining** improves the mass retained at the same graph size, and whether the pretrained network benefits from **fine-tuning**.

[**Read the full manuscript**](ot_transformer_manuscript.pdf) · [**Download PDF**](ot_transformer_manuscript.pdf?raw=true)

## Architecture at a glance

![Shared Transformer encoder–decoder. Blue arrows show forward routes and dashed red arrows show the gradients for OT pretraining and for each structure-training method.](charts/tensor-flow.png)

The example below uses **seven shared cell states and five visits**. After zero-mass paths are filtered out, the path count `N` can differ by patient. Each patient still has 196 candidate temporal edges across four intervals.

| Step | Output for one patient | What it represents |
| --- | --- | --- |
| Path encoder | `[N, 5, 64]` | One contextual token per visit along each path |
| Mean pooling | `[N, 64]` | One vector per path, averaged over its visits |
| Mass-aware aggregation | `[8, 64]` | Eight patient summaries produced by learned queries |
| Edge-query decoder | `[196, 64]` | One patient-conditioned feature vector per interval, source state, and target state |
| Task heads | `[196, 1]` each | OT logits or structure retention gates |

## From input paths to temporal edges

**Embedding.** Each visit token combines a 32-dimensional state embedding with a 32-dimensional encoding of the outgoing transition. The transition MLP receives the conditional probability, scaled visit gap, and a flag for whether the interval exists. The final visit has no outgoing interval, so its flag is zero. Positional encoding supplies visit order, while actual gaps capture irregular timing. Each complete path has a separate mass used for aggregation.

![State embedding and transition MLP contribute 32 dimensions each to a token, followed by positional encoding.](chart/token-embedding.png)

### Inside an encoder block

Two pre-LayerNorm blocks contextualize each path independently. Four attention heads each use 16-dimensional queries, keys, and values. Their outputs are concatenated and projected back to width 64. The feed-forward network expands from 64 to 128 and returns to 64.

![Two pre-LayerNorm sublayers, one for self-attention and one for the feed-forward network, each with dropout and a residual connection.](chart/encoder-block.png)

**Patient aggregation.** Mean pooling gives one vector per path. Eight shared learned queries then use single-head cross-attention to read the patient's path vectors. Adding log path mass to the attention scores gives higher-mass paths a stronger prior. Queries are shared across patients, and every aggregation reads only the current patient's paths.

**Edge-query decoder.** Each query identifies an interval and an ordered source–target state pair. One cross-attention block reads the eight patient summaries to produce 196 edge vectors. Both heads read those decoder features.

## Two objectives and three training methods

**OT reconstruction.** A shared `Linear(64, 1)` gives one logit per temporal edge. Normalizing the 49 logits jointly within each interval yields four `7 × 7` joint OT distributions. Training minimizes KL divergence from the reference OT matrices, averaging over intervals within each patient.

**Representative structure.** A separate `Linear(64, 1)` and sigmoid give one retention gate per temporal edge. For a complete path, the product of its edge gates is the soft retained fraction. Weighting this fraction by the original path mass gives its contribution to coverage. The complexity term penalizes the mean gate over positive-mass candidate edges.

![Structure loss combines uncovered complete-path mass and an edge-complexity penalty.](charts/structure-objective.png)

| Method | Starting point | Updates during structure training |
| --- | --- | --- |
| **A · Direct end-to-end** | Random initialization | Encoder, patient aggregator, decoder, structure head |
| **B · Pretrain and freeze** | Best OT reconstruction checkpoint | Structure head only |
| **C · Pretrain and fine-tune** | Same checkpoint as B | Encoder, patient aggregator, decoder, structure head |

B and C first use the OT loss to update the shared network and OT head. They then start structure training with a new structure head. **A vs. C** tests the effect of OT pretraining under the same structure-training budget. **B vs. C** tests the effect of fine-tuning from the same checkpoint.

### One update per cohort pass

Each of the nine patients contributes a loss divided by nine. Backpropagation accumulates those gradients with model weights fixed, then gradient clipping and one AdamW step complete the update.

![Each patient contributes a scaled gradient, followed by clipping and one optimizer step after all nine patients.](charts/patient-gradient-accumulation.png)

## From gates to a representative trajectory

Sweep the gate threshold from high to low over positive-mass edges. At each threshold, prune edges that cannot participate in a complete first-to-last-visit path. Measure coverage by summing the **original masses of fully retained paths**.

For each edge budget from 0 to 196, keep the highest coverage attainable within the budget. Average the resulting curves equally across patients and compare A, B, and C under the same rules. The figure uses hypothetical scores to illustrate the procedure.

![Illustrative edge-budget curve. At a budget of 30, a graph with 29 edges and 56% coverage qualifies, while a graph with 50 edges exceeds the budget.](charts/edge-budget-evaluation.png)

At a chosen operating budget, the highest-original-mass retained path becomes the backbone. The connected retained edges around it show branches and merges. Each node is a state at a specific visit.

![Conceptual output showing many weighted candidate paths compressed into a backbone with a branch.](chart/representative-trajectory.png)
