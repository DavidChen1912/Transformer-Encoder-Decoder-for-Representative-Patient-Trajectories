# OT-Transformer Encoder Decoder for CAR-T Cell-State Trajectories

## Why follow cell states over time?

CAR-T therapy modifies T cells to recognize and attack cancer cells. Longitudinal measurements can reveal sustained persistence, transient expansion, or limited expansion; persistent CAR T cells have been documented during long-term remission. Our question is which **state transitions** accompany different patient responses. [NCI overview](https://www.cancer.gov/about-cancer/treatment/types/immunotherapy/t-cell-transfer-therapy), [long-term persistence study](https://pubmed.ncbi.nlm.nih.gov/35110735/)

![Synthetic examples of sustained, transient, and limited CAR T-cell expansion over time. These curves illustrate the motivation and are not measurements from this cohort.](chart/car-t-dynamics.png)

## Project goal

### Identify how T-cell states evolve over time in each patient, and compare trajectories across patients.

We build patient-specific representative trajectories with a backbone and important branches through three stages:

- **scGHSOM clustering:** pool cells from all patients and time points to define shared cell states.
- **Optimal transport:** estimate population flow between adjacent visits and derive mass-weighted candidate paths.
- **Transformer Encoder Decoder:** summarize the candidate paths into each patient's representative backbone and important branches.

![Shared cell states feed adjacent-visit optimal transport and a Transformer encoder-decoder, followed by a comparison of three training methods.](docs/charts/study-overview.png)

# [More information: Transformer architecture and training](docs/transformer.md)

## 1. scGHSOM: establish shared cell states

![Cells from multiple patients and visits are pooled by scGHSOM into shared cell states. Schematic illustration.](chart/shared-cell-states.png)

## 2. Optimal transport: infer candidate trajectories

For each patient, solve OT between adjacent observed visits. The resulting population couplings provide transition masses; Markov chaining yields weighted candidate full paths. Many paths share segments, and their individual masses can become small as the number of visits grows.

![Adjacent state distributions produce an OT matrix; chaining adjacent couplings yields many candidate trajectories. Schematic illustration.](chart/ot-candidate-paths.png)

## 3. Transformer Encoder Decoder: learn a representative backbone and branches

**The challenge is to preserve important branching flow without showing thousands of overlapping candidate paths.** The model learns a compact representation of each patient's weighted path set, then selects a connected representative structure.

![Thousands of candidate paths are summarized by a Transformer Encoder Decoder into one backbone with an important branch. Conceptual output.](docs/chart/representative-trajectory.png)

### Transformer Encoder Decoder Architecture

![Shared encoder, patient aggregator, decoder, and two task heads. Solid arrows show forward routes and dashed arrows show which modules receive gradients.](docs/charts/tensor-flow.png)

The encoder processes each patient's weighted OT paths. The patient aggregator combines path vectors using their masses, and the decoder produces one representation per candidate transition. The OT head reconstructs adjacent transport matrices, and the structure head scores edges for the representative graph.

### Three training methods

| Module or setting | A · Direct end-to-end | B · Pretrain and freeze | C · Pretrain and fine-tune |
| --- | --- | --- | --- |
| Starting point | Random initialization | Best OT reconstruction checkpoint | Same checkpoint as B |
| Encoder | Updated | Frozen | Updated |
| Patient aggregator | Updated | Frozen | Updated |
| Decoder | Updated | Frozen | Updated |
| Head 1 · OT reconstruction | Unused | Inactive | Inactive |
| Head 2 · Representative structure | Updated | Updated | Updated |

The table shows **which parameters change during structure training**. Before that stage, B and C use Head 1 to pretrain the shared network and then initialize a fresh Head 2. During structure training, Head 2 reads decoder features directly. **A vs. C** tests the effect of OT pretraining under the same structure-training budget. **B vs. C** tests the effect of fine-tuning from the same checkpoint.

### Inside an encoder block

![Two-row pre-LayerNorm encoder block with attention, FFN, and two residual connections.](docs/chart/encoder-block.png)

### One optimizer step per cohort pass

Process patients individually and backpropagate each patient's loss divided by nine. After all nine patients contribute, clip the accumulated gradients and take one AdamW step.

![Accumulate scaled gradients from nine patients with fixed weights, then clip gradients and take one AdamW step.](docs/charts/patient-gradient-accumulation.png)

# [Read full manuscript](docs/ot_transformer_manuscript.pdf) · [Download PDF](https://github.com/DavidChen1912/OT-scGHSOM/raw/refs/heads/main/docs/ot_transformer_manuscript.pdf)
