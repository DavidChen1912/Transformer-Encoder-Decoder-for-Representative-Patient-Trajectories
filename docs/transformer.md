# OT-Transformer Encoder–Decoder for Patient Trajectories

Optimal transport (OT) gives each patient thousands of candidate cell-state paths. The Transformer compresses those weighted paths, scores individual transitions, and lets us extract a representative backbone with branches. The benchmark asks whether **OT reconstruction pretraining** improves the mass retained at the same graph size, and whether the pretrained network benefits from **fine-tuning**.

[**Read the full manuscript**](ot_transformer_manuscript.pdf) · [**Download PDF**](ot_transformer_manuscript.pdf?raw=true)

## Architecture at a glance

![Shared Transformer encoder–decoder. Blue arrows show forward routes and dashed red arrows show the gradients for OT pretraining and for each structure-training method.](charts/tensor-flow.png)

### The A/B/C benchmark

| Module or setting | A · Direct end-to-end | B · Pretrain and freeze | C · Pretrain and fine-tune |
| --- | --- | --- | --- |
| Starting point | Random initialization | Best OT reconstruction checkpoint | Same checkpoint as B |
| Encoder | Updated | Frozen | Updated |
| Patient aggregator | Updated | Frozen | Updated |
| Decoder | Updated | Frozen | Updated |
| Head 1 · OT reconstruction | Unused | Inactive | Inactive |
| Head 2 · Representative structure | Updated | Updated | Updated |

The table shows **which parameters change during structure training**. Before that stage, B and C use Head 1 to pretrain the shared network and then initialize a fresh Head 2. During structure training, Head 2 reads decoder features directly. **A vs. C** tests the effect of OT pretraining under the same structure-training budget. **B vs. C** tests the effect of fine-tuning from the same checkpoint.

## 1. Encoder · Context within each path

Consider one patient with seven shared states and five visits. A path such as `1 → 2 → 2 → 5 → 5` contributes five visit tokens. The encoder combines a 32-dimensional state embedding with a 32-dimensional output from a transition MLP, then adds positional encoding. The MLP receives the outgoing conditional probability, the elapsed days divided by the configured time scale, and a validity flag. The final visit has no outgoing transition, so its flag is zero. The **complete-path mass** is stored separately for patient aggregation.

![State embedding and transition MLP each contribute 32 dimensions before positional encoding.](chart/token-embedding.png)

### Inside an encoder block

Each path passes through **two pre-LayerNorm blocks**. Four self-attention heads each project queries, keys, and values to 16 dimensions. Each head computes a `[5, 5]` attention matrix for the five visits. The head outputs concatenate to width 64, and the feed-forward network expands that width to 128 and back. Both sublayers use residual connections.

![Two pre-LayerNorm sublayers for self-attention and the feed-forward network, each with dropout and a residual connection.](chart/encoder-block.png)

Self-attention here runs **across visits within a path**. For a patient with `N` positive-mass paths, the encoder returns `[N, 5, 64]`. The next module is where the model reads the set of paths together.

## 2. Patient aggregator · From N paths to eight summaries

Mean pooling over the five contextual visit tokens gives one vector per path, yielding `[N, 64]`. Eight learned summary queries cross-attend to these vectors. All patients use the same learned queries, and each query reads only the current patient's paths. Every summary slot can place a different weighting on the same set.

![Eight learned queries read N pooled path vectors. Log path mass biases the attention scores and the weighted values form eight patient summaries.](charts/transformer-guide/patient-aggregation.png)

The cross-attention score matrix is `[8, N]`. For each summary query, the model adds **log path mass** to the query–key score before applying softmax across paths. Equivalently, the attention weight is proportional to `path mass × exp(query–key score)`. This gives mass a direct role and still lets learned compatibility affect which paths a slot summarizes.

For example, two paths with masses 0.8 and 0.2 receive 80% and 20% of a slot's attention when their compatibility scores tie. If the second path's exponentiated score is six times the first's, the unnormalized weights are 0.8 and 1.2, so that slot gives the second path 60% of its attention. This is a toy example of attention weights, which the model uses to combine projected path vectors into one summary per slot.

## 3. Decoder · From patient summaries to 196 edge features

An edge query represents an **ordered source–target state pair in one interval**. For example, `state 2 at day 7 → state 5 at day 14` has a different query from the same state pair at a later interval. The model projects the concatenated source and target embeddings, then adds the interval position and an embedding of the elapsed days. Four intervals times 49 state pairs give `[196, 64]` input queries.

![In decoder cross-attention, 196 temporal-edge queries read the eight patient summaries and produce 196 patient-conditioned edge features.](charts/transformer-guide/edge-decoder.png)

The queries supply Q, and the `[8, 64]` patient summaries supply K and V. The block applies LayerNorm to each input before cross-attention, then adds the attention update back to the edge queries. A second pre-LayerNorm FFN with a residual connection completes the block. The attention scores are `[196, 8]`, so each candidate edge can read all eight summaries. Both heads receive the resulting `[196, 64]` edge features.

## 4. Head 1 · Reconstruct the adjacent OT matrices

A shared `Linear(64, 1)` gives one logit per edge. Group the logits by interval and apply log-softmax over all 49 source–target pairs in that interval. Each interval defines a **joint** source–target distribution whose 49 masses sum to one. Its entries include information about how much source mass was available as well as where that mass moved.

![OT reconstruction projects edge features to logits, normalizes within each interval, and compares the four joint distributions with their targets.](charts/transformer-guide/ot-reconstruction.png)

For a reference OT distribution `P` and model prediction `Q`, the interval loss is **`KL(P || Q) = Σ P × (ln P − ln Q)`**, summed over the 49 entries. A two-entry toy example with `P = [0.6, 0.4]` and `Q = [0.5, 0.5]` gives about **0.020 nats**. The loss reaches zero when the two distributions match. We average the four interval losses to obtain one loss per patient. This objective supplies the shared checkpoint used by B and C.

## 5. Head 2 · Learn to retain a compact set of edges

A separate `Linear(64, 1)` and sigmoid yield one gate between 0 and 1 per edge. These gates control **edge retention** and are optimized jointly through paths that share edges. For a path to contribute to soft coverage, every edge along it matters.

![The structure objective adds a path coverage loss and a weighted edge-complexity loss.](charts/structure-objective.png)

- **Coverage loss.** Multiply a path's original mass by the product of its edge gates, then sum across all paths. Subtract that soft coverage from one. A path of mass 0.10 and gates `[0.9, 0.8, 0.5, 0.75]` contributes `0.10 × 0.27 = 0.027` to soft coverage. A low gate can reduce the coverage of every path that uses its edge.
- **Complexity loss.** Average the gates over temporal edges with positive reference OT mass. Each eligible edge is counted once, regardless of how many paths use it. This creates an incentive to preserve mass using shared edges.
- **Total structure loss.** Add the coverage loss and the complexity loss scaled by `lambda_complexity`. This choice controls the trade-off during training. The hard coverage curve below evaluates the graph after applying gate thresholds.

### One update per cohort pass

Each of the nine patients contributes a loss divided by nine. Backpropagation accumulates those gradients with model weights fixed, then gradient clipping and one AdamW step complete the update.

![Each patient contributes a scaled gradient, followed by clipping and one optimizer step after all nine patients.](charts/patient-gradient-accumulation.png)

## From gates to a representative trajectory

Sweep the gate threshold from high to low over positive-mass edges. At each threshold, prune edges that cannot participate in a complete first-to-last-visit path. Measure coverage by summing the **original masses of fully retained paths**.

For each edge budget from 0 to 196, keep the highest coverage attainable within the budget. Average the resulting curves equally across patients and compare A, B, and C under the same rules. The figure uses hypothetical scores to illustrate the procedure.

![Illustrative edge-budget curve. At a budget of 30, a graph with 29 edges and 56% coverage qualifies, while a graph with 50 edges exceeds the budget.](charts/edge-budget-evaluation.png)

## Illustrative output · A representative backbone with branches

At a chosen operating budget, the highest-original-mass retained path becomes the backbone. The connected retained edges around it show branches and merges. Each node is a state at a specific visit.

![Conceptual output showing many weighted candidate paths compressed into a backbone with a branch.](chart/representative-trajectory.png)
