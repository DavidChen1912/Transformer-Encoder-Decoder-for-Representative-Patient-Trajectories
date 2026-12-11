# Optimal Transport Pretraining for Patient Trajectories: A Transformer Encoder-Decoder Benchmark

@meta JING-WEI CHEN

### Abstract

Does optimal transport (OT) reconstruction pretraining help a Transformer summarize patient-specific cell-state trajectories? We benchmark three training strategies for a shared Transformer encoder-decoder: direct end-to-end structure training (A), OT pretraining with frozen shared modules (B), and OT pretraining followed by end-to-end fine-tuning (C). The model takes candidate paths composed from adjacent-visit OT plans and assigns a retention gate to each temporal edge. Its structure objective favors graphs that preserve complete-path mass with few edges. With seven states and five visits, the model aggregates up to 16,807 candidate paths into eight 64-dimensional summary vectors and scores 196 temporal edges. The benchmark measures retained complete-path mass across a common range of edge budgets, with equal weight for each of nine patients. Comparing A and C tests the contribution of reconstruction pretraining under the same structure-training budget. Comparing B and C tests the contribution of fine-tuning from an identical checkpoint.

**Keywords.** Longitudinal single-cell profiling, optimal transport, Transformer, trajectory summarization.

## 1. Introduction

Longitudinal single-cell measurements of CAR-T-associated T-cell populations yield snapshots of cell states at successive patient visits. To compare how these populations redistribute over time, we combine optimal transport (OT) with a Transformer encoder-decoder and benchmark three ways of training it. The central question is whether pretraining the encoder-decoder to reconstruct OT plans improves the compact trajectory graphs it subsequently produces. Response-group labels are reserved for downstream descriptive comparisons.

@image chart/car-t-dynamics.png

@caption Figure 1. Conceptual longitudinal abundance patterns. These synthetic curves motivate time-resolved analysis and are not measurements or response classifications from the patient cohort.

We pool cells for scGHSOM clustering to define a shared set of states. For each patient, OT estimates how relative mass can be allocated from source states at one visit to target states at the next, using a cost based on marker similarity and cluster hierarchy. For seven states and five visits, the adjacent plans yield up to 16,807 candidate paths. The Transformer compresses these weighted paths and identifies temporal edges for a backbone and branches.

@image docs/charts/study-overview.png

@caption Figure 2. From longitudinal samples to the training benchmark. A, B, and C share the Transformer architecture, structure objective, and evaluation protocol.

**Benchmark design.** Method A learns trajectory structure end to end from random initialization. Methods B and C first learn to reconstruct the adjacent OT matrices. B freezes the resulting encoder, aggregator, and decoder and trains the structure head alone. C fine-tunes those shared modules together with the structure head. We compare how much original complete-path mass each method retains at the same edge budget. A versus C tests the value of OT pretraining under a common structure-training budget. B versus C tests the value of fine-tuning from the same pretrained checkpoint. Direct OT summarization provides a reference.

## 2. Related work and positioning

Entropically regularized OT enables efficient coupling estimation through Sinkhorn scaling [1]. Waddington-OT connected adjacent single-cell snapshots to study developmental trajectories during reprogramming [2]. Global Waddington-OT estimates dynamics jointly over the observed time points [3]. LineageOT augments state measurements with lineage information to estimate cell-state transitions [4]. Our setting uses balanced transport between clustered marker profiles at consecutive patient visits. These plans estimate redistribution of population mass and supply fixed targets for the reconstruction task.

The Transformer contextualizes sequences through attention and positional information [5]. Learned-query set pooling is related to Set Transformer aggregation [6]. We combine short within-path self-attention with mass-weighted cross-attention over the patient path set. We do not apply quadratic self-attention across all 16,807 paths. Pre-LayerNorm residual blocks follow an established design [7]; optimization uses decoupled weight decay [8]. These are established components. The research question concerns their combination and evaluation for OT trajectory compression.

Growing hierarchical self-organizing maps supply the upstream hierarchy [9]. We use repository-specific scGHSOM outputs as fixed inputs, without claiming a new clustering algorithm. The nearest non-neural comparator is direct optimization of the identical coverage-complexity objective. That comparison isolates the contribution of learned representations from the objective itself. A stronger neural architecture is not assumed to produce a better explanation merely because it is more complex.

## 3. Optimal transport plans and reconstruction targets

### 3.1 Observations, state vocabulary, and scope

Patient $p$ has $T_{p}$ visits at strictly increasing numerical days. Intervals may be irregular and differ across patients. Labels day1, day4 and day19 are valid; a fixed schedule is not imposed. Cell IDs, patient IDs and days are metadata, not clustering marker features. After pooling cells across patients and visits, clustering assigns each cell to one of $K$ shared states. Approximately $F=25$ measured marker features characterize each state through a center and feature weights. $K=7$ is the worked deployment setting, not a universal clustering constraint.

@image chart/shared-cell-states.png

@caption Figure 3. Shared-state construction from pooled patient cells collected at different times. The displayed cluster count is schematic; the application setting uses seven states.

$$a_{p,t,i}=\frac{n_{p,t,i}}{\sum_{j=1}^{K}n_{p,t,j}},\qquad a_{p,t}\in\Delta^{K-1}.$$

The $n$ values count sampled cells. We model relative population mass; multiplying a plan by the sampled source-cell total produces a count-scaled display, not a validated estimate of in-vivo cell numbers. Patients are the biological replicates. Thousands of paths from one patient are dependent derived objects and cannot be treated as thousands of independent patients.

### 3.2 Optimal transport between adjacent visits

Each visit defines a histogram of relative mass over the shared states. A transport plan is a joint matrix: each entry allocates mass from one source state to one target state. Its row totals match the earlier visit histogram, and its column totals match the later one. The cost matrix favors redistribution between states with similar marker profiles and hierarchy positions. Entropic regularization spreads the allocation and permits efficient Sinkhorn scaling [1]. Section 5.1 uses these plans as reconstruction targets for the encoder-decoder.


Let $c_i$ and $b_i$ be the marker center and feature-weight vectors exported for state $i$. Their elementwise product defines the weighted feature vector. The implementation uses its Euclidean distance for the feature term. Let $\ell_i$ denote the hierarchy layer of state $i$. The hierarchy penalty $H$ is zero for identical states, one for same-layer siblings, and $\ell_i+\ell_j-1$ otherwise, then divided by its maximum. This is a repository-specific penalty, not a general tree-geodesic distance. Missing hierarchy annotations must be audited rather than interpreted as biological evidence.

$$D_{ij}=\left\|c_i\odot b_i-c_j\odot b_j\right\|_2+\lambda_{\rm hier}H_{ij},\qquad C_{ij}=\frac{D_{ij}}{\max_{u,v}D_{uv}}.$$

The diagonal is set to zero; a zero normalizing maximum gives a zero cost matrix. Marker preprocessing, marker order, hierarchy labels and both clustering thresholds are fixed and recorded. The cost matrix is shared across patients in the same clustering run. The hierarchy coefficient and the later structure coefficient are distinct hyperparameters.

$$P_{p,t}=\underset{P\geq0}{\mathrm{arg\,min}}\ \langle C,P\rangle+\epsilon\sum_{i,j}P_{ij}(\log P_{ij}-1),$$

$$P\mathbf{1}=a_{p,t},\qquad P^{\mathsf{T}}\mathbf{1}=a_{p,t+1}.$$

Each $P$ is a joint distribution over source and target states and sums to one. Sinkhorn scaling uses the kernel $\exp(-C/\epsilon)$. Termination must be checked with marginal residuals, not only changes in a scaling vector. When finite-iteration plans violate compatibility, preparation balances an in-memory copy to observed marginals by alternating rows and columns scaling. Original OT files remain intact. The balanced copy, not the untouched file, supplies training targets and path probabilities. Record residuals before and after balancing, maximum entry adjustment, and iteration count. Numerical reconciliation cannot replace an adequately converged OT solver; impossible support must raise an error.

### 3.3 Conditional transitions and complete-path mass

$$Q_{p,t,ij}=\frac{P_{p,t,ij}}{a_{p,t,i}}\quad(a_{p,t,i}>0),\qquad Q_{p,t,i,:}=0\quad(a_{p,t,i}=0).$$

$P$ answers how much of the entire normalized population is assigned to an edge. $Q$ answers where mass goes conditional on its source state. Tokens use $Q$ to describe transition preferences, whereas reconstruction targets $P$ so source abundance remains part of the task. The zero-source convention prevents undefined division; compatible path distributions assign zero mass to unreachable states.

$$w_{p,r}=a_{p,0,s_0}\prod_{t=0}^{T_p-2}Q_{p,t,s_t s_{t+1}},\qquad r=(s_0,\ldots,s_{T_p-1}).$$

This first-order Markov composition gives a normalized path distribution reproducing each adjacent $P$ when marginals agree. Adjacent couplings do not uniquely identify a multi-time joint law; the formula selects one consistent law. Paths are inferred population trajectories, not observed cell lineages. Zero-mass paths may remain in human-readable exports but are removed before logarithmic mass weighting.

@image chart/ot-candidate-paths.png

@caption Figure 4. Adjacent state couplings, joint OT matrices, and candidate full trajectories. Illustrative three-state values are schematic; complete-path mass is obtained by Markov composition.

### 3.4 Input contract

@table
Object|Seven-state, five-visit shape|Role
State IDs|[$N_p$, 5]|Shared integer vocabulary; one row per path
Transition inputs|[$N_p$, 5, 3]|Conditional Q, scaled outgoing gap, valid
Path weights|[$N_p$]|Separate normalized complete-path masses
Joint OT targets|[4, 7, 7]|Balanced adjacent couplings
State descriptors|[7, approximately 25]|Marker centers for interpretation

Each patient export contains state sequences, adjacent joint and conditional masses, and complete path weights. Shared marker descriptors are stored once per clustering run.

## 4. OT-Transformer Encoder-Decoder

Each method uses the same path encoder, patient aggregator, and temporal-edge decoder (Figure 5). A patient with $N_p$ positive-mass paths enters with five visit tokens per path. Aggregation returns eight summary vectors. The decoder cross-attends from 196 queries, one for each source-target pair in each of the four intervals, and returns one 64-dimensional feature vector per edge.

@image docs/charts/tensor-flow.png

@caption Figure 5. Shared Transformer architecture and training routes. Solid blue arrows trace the forward routes. The labeled B/C link marks loading the best shared checkpoint for structure training. Dashed red arrows show the active loss gradients. OT loss in Stage 1 updates the shared network for B and C. Structure loss reaches the encoder for A and C and updates only the structure head for B.

**Table 1. Parameter updates during structure training.**

@table
Module|A: Direct end-to-end|B: Pretrain and freeze|C: Pretrain and fine-tune
Encoder|Updated|Frozen|Updated
Patient aggregator|Updated|Frozen|Updated
Decoder|Updated|Frozen|Updated
OT head|Unused|Frozen and inactive|Frozen and inactive
Structure head|Updated|Updated|Updated

Both heads read the decoder output [196,64]. A shared Linear(64, 1) produces [196,1] OT logits, followed by interval-wise normalization to reconstruct four joint OT matrices. The structure head applies its own shared Linear(64, 1) and sigmoid to obtain [196,1] edge gates. For B and C, the transition between heads transfers the pretrained encoder, aggregator, and decoder parameters. Structure training reads decoder features directly. Sections 5.1 and 5.2 detail the two objectives.

In the observed cohort, $N_p$ ranges from 2,400 to 16,807 after zero-mass paths are removed. For a patient with 10,584 paths, the encoder produces [10,584,5,64] and visit pooling gives [10,584,64]. Cross-attention pooling gives [8,64] regardless of the number of positive-mass paths.

### 4.1 Token construction and irregular sampling

For visit $t$ along a path, a trainable lookup $E(s_t)$ supplies 32 state dimensions. A separate MLP supplies 32 transition dimensions from the outgoing conditional probability, actual gap divided by a shared time scale, and a valid flag. Set $c_{\mathrm{time}}=100$ days initially. The flag is one when an outgoing interval exists and zero at the final visit. Both $Q$ and gap are zero at that last visit, distinguishing termination from a genuine zero-probability edge.

@image docs/chart/token-embedding.png

@caption Figure 6. Token construction. State identity and transition context each contribute 32 features. Concatenation gives 64 features, followed by additive positional encoding.

$$v_{p,r,t}=[q_{p,r,t},\frac{\Delta d_{p,t}}{c_{\rm time}},1],\quad t<T_p-1;\qquad v_{p,r,T_p-1}=[0,0,0].$$

$$x_{p,r,t}=[E(s_t)\Vert f_{\rm tr}(v_{p,r,t})]+{\rm PE}(t),\qquad x_{p,r,t}\in\mathbb{R}^{64}.$$

The transition MLP is Linear(3,32), GELU, Linear(32,32). Concatenation allocates 32 coordinates to state identity and 32 to transition context without a second projection. Both branches receive gradients whenever the shared network is trainable. Separate branches provide transparent input allocation, not guaranteed equal information content or biological importance. Fixed sinusoidal position encoding is added elementwise afterward. Its index captures visit order; gap captures elapsed time. Neither assumes seven-day sampling. Absolute day is not separately embedded.

$${\rm PE}(t,2j)=\sin(t/10000^{2j/d}),\quad {\rm PE}(t,2j+1)=\cos(t/10000^{2j/d}),\quad d=64.$$

Marker centers affect upstream OT costs but do not enter primary tokens directly. A marker-augmented ablation may replace or enrich the state lookup under matched parameter budgets. Thus we do not claim an ID-only embedding explicitly encodes marker biology. State IDs have no ordinal biological meaning; their learned vectors are indexed parameters shared across patients.

### 4.2 Within-path attention and encoder blocks

One path supplies a $T_{p}$-by-64 token matrix $X$. Four heads independently project $X$ into queries, keys and values of width 16. A head shares projection weights across visits; different heads have distinct weights. Scores compare each visit query with all visit keys. Softmax operates across information-source columns within each query row.

$$A_h={\rm softmax}_{\rm columns}\left(\frac{(XW_h^Q)(XW_h^K)^{\mathsf{T}}}{\sqrt{16}}\right),\qquad O_h=A_h(XW_h^V).$$

$${\rm MHA}(X)=[O_1\Vert O_2\Vert O_3\Vert O_4]W^O.$$

With five visits, each score matrix is [5,5] and each head output is [5,16]. Concatenation and output projection restore [5,64]. Attention is bidirectional because the task retrospectively summarizes a complete time course; there is no future-prediction claim. Attention weights are internal information-routing coefficients, not biological transition probabilities or causal importance.

@image docs/chart/encoder-block.png

@caption Figure 7. One pre-LayerNorm encoder block. The two rows show successive attention and FFN sublayers, each followed by dropout and a residual addition. The primary encoder stacks two blocks.

$$U=X+{\rm Drop}({\rm MHA}({\rm LN}_1(X))),$$

$$Y=U+{\rm Drop}({\rm FFN}({\rm LN}_2(U))),\quad {\rm FFN}(u)={\rm GELU}(uW_1+b_1)W_2+b_2.$$

Use two independently parameterized pre-LayerNorm blocks. LayerNorm normalizes the 64 features of each token, not across patients or paths. Each residual adds the pre-sublayer representation to its transformed update. The FFN expands 64 to 128 and returns to 64 with GELU. Dropout is 0.1, including the standard encoder implementation's internal attention/FFN dropout; evaluation disables dropout. Two blocks are a starting capacity choice, not an assertion that additional depth is unnecessary. One-, two- and four-block networks are explicit ablations.

### 4.3 From contextual tokens to path vectors

$$R_{p,r}=\frac{1}{T_p}\sum_{t=0}^{T_p-1}Y^{(2)}_{p,r,t},\qquad R_p\in\mathbb{R}^{N_p\times64}.$$

Mean pooling occurs within a path after contextual encoding. It does not average state coordinates across different paths. Position encoding and attention let each token depend on ordered context before averaging; nevertheless mean pooling does not guarantee complete retention of order information. An architectural ablation prepends a learned [PATH] token before the first block and selects its final output instead of pooling. It is not appended after the encoder and is not used in the primary model. Current patient-wise processing handles each sequence length directly; introducing padding requires explicit attention and pooling masks.

### 4.4 Mass-aware patient aggregation

Let $S$ contain $M$ learned summary-query vectors shared across patients. The reference configuration uses $M=8$ and $d=64$. These slots are not predetermined branches, states or patient prototypes. Single-head cross-attention reads path vectors, adding log `path_mass` as a prior to attention logits. Zero-mass paths are removed. The projected weighted sum below gives the evaluation-mode computation, with projection biases omitted for clarity.

$$B_p=\frac{(SW_Q)(R_pW_K)^{\mathsf{T}}}{\sqrt{d}},\qquad \alpha_{p,mr}=\frac{w_{p,r}\exp B_{p,mr}}{\sum_u w_{p,u}\exp B_{p,mu}},$$

$$Z_p=\alpha_p(R_pW_V)W_O\in\mathbb{R}^{M\times d}.$$

For 16,807 positive paths the score matrix is [8,16,807] and the output [8,64]. Patients use the same $S$ and weights but generally produce different summaries. Cross-attention is computed separately for each patient. The mass prior prevents counting every enumerated low-mass alternative equally; learned scores can still emphasize contextually informative routes. Slots can collapse to similar summaries, and individual slots have no assigned biological interpretation. Reconstruction and capacity experiments determine whether this bottleneck retains sufficient information.

### 4.5 Temporal-edge queries and decoder

Each interval and ordered source-target state pair receives a query. Concatenate source and target embeddings in fixed order, apply a linear map, and add interval position encoding and a gap-MLP output. The gap MLP is Linear(1,32), GELU, Linear(32,64). The state lookup is shared with the encoder. A query contains no target $P$, $Q$ or gate value.

$$e_{p,tij}=W_{\rm edge}[E(i)\Vert E(j)]+b_{\rm edge}+{\rm PE}(t)+f_{\rm gap}(\frac{\Delta d_{p,t}}{c_{\rm time}}).$$

There are $L_p=(T_p-1)K^2$ rows, or 196 rows for four intervals and seven states. Each identifies one temporal edge, distinct from the encoder's 16,807 complete paths. In the two-state, three-visit example both counts happen to be eight; that equality is coincidental.

$$F_p=E_p+{\rm Drop}({\rm CA}({\rm LN}_E(E_p),{\rm LN}_Z(Z_p))),$$

$$H_p=F_p+{\rm Drop}({\rm FFN}_{\rm dec}({\rm LN}_F(F_p)))\in\mathbb{R}^{L_p\times d}.$$

Single-head cross-attention takes queries from normalized edge inputs and keys/values from normalized summaries. Scores have size [196,8], the value product [196,64], and the output projection preserves size. The decoder FFN uses 64-128-64 with GELU, dropout and a residual. There is no autoregressive generation or additional edge self-attention. Each $H$ row is one patient's contextual representation of an identified edge. Latent columns have no assigned biological meaning. Both task heads branch from $H$ before separate linear projections.

## 5. Objectives and training strategies

### 5.1 Stage 1: joint OT reconstruction

$$\ell_{p,tij}=h_{p,tij}^{\mathsf{T}}u_{\rm OT}+b_{\rm OT},\qquad \widehat{P}_{p,tij}=\frac{\exp\ell_{p,tij}}{\sum_{u,v}\exp\ell_{p,tuv}}.$$

A shared Linear(64, 1) maps [196,64] edge features to [196,1] logits in interval, source, and target order. Reshape to [4,49] and compute log-softmax over the 49 edges in each interval. The resulting log probabilities are used for KL. Exponentiation gives the predicted joint masses, which can be reshaped as [4,7,7]. A row-wise softmax would predict conditional $Q$ and discard source proportions from the target. Whole-interval softmax ensures nonnegative unit mass but does not enforce the source or target marginals. Marginal errors must therefore be measured explicitly.

$$\mathcal{L}_{\rm OT}=\frac{1}{P}\sum_{p=1}^{P}\frac{1}{T_p-1}\sum_{t=0}^{T_p-2}\sum_{i,j}P_{p,tij}\log\frac{P_{p,tij}}{\widehat{P}_{p,tij}}.$$

Use $0\log(0/q)=0$ for zero targets and `log_softmax` for stable predicted log probabilities. Average intervals within patients and then patients, giving equal patient weight regardless of visit/path count. Do not multiply this objective again by `path_mass`. The interval-logit gradient is predicted mass minus target mass, up to averaging constants. Gradients update the state table, transition MLP, encoder blocks, aggregation queries/projections, edge-query construction, decoder and OT head. The structure head is inactive.

This task autoencodes complete OT-derived inputs. Targets are mathematically related to inputs, so reconstruction demonstrates compression fidelity rather than independent biological prediction. Copying supplied OT achieves zero reconstruction error without compression and is an informative reference. Masking and denoising need separate leakage-aware designs because $P$, $Q$ and `path_mass` carry overlapping information; they are not assumed model capabilities here.

### 5.2 Structure training: path coverage and edge complexity

$$g_{p,e}=\sigma(h_{p,e}^{\mathsf{T}}u_g+b_g),\qquad c_{p,r}=\prod_{e\in r}g_{p,e}.$$

A sigmoid gate represents soft edge retention. Gates are not OT probabilities and need not sum to one. Their product couples decisions along a full path: retaining one edge does not preserve a path if another required edge is removed. Let the positive-edge set contain temporal edges with positive original target mass; extraction cannot add edges outside this support.

$$\mathcal{L}_{{\rm cov},p}=\sum_r w_{p,r}(1-c_{p,r}),\qquad \mathcal{L}_{{\rm cmp},p}=\frac{1}{|\mathcal{E}_p^+|}\sum_{e\in\mathcal{E}_p^+}g_{p,e},$$

$$\mathcal{L}_{\rm structure}=\frac{1}{P}\sum_p[\mathcal{L}_{{\rm cov},p}+\lambda_{\rm structure}\mathcal{L}_{{\rm cmp},p}].$$

@image docs/charts/structure-objective.png

@caption Figure 8. Structure objective: preserve complete-path mass while limiting retained-edge complexity.

@image docs/charts/coverage-loss.png

@caption Figure 9. Coverage loss. Each complete-path weight is weighted by its uncovered fraction under the soft-gate surrogate.

@image docs/charts/complexity-loss.png

@caption Figure 10. Edge-complexity loss. The candidate-edge set is restricted to positive-mass temporal edges in the implementation.

The coverage term penalizes omitted complete-path mass; complexity discourages retaining every edge. Shared edges cost once even when many paths traverse them. This coefficient is independent of the upstream hierarchy coefficient. The surrogate does not enforce a tree, a prescribed branch count or global connectivity. Small $\lambda$ can favor dense graphs and large $\lambda$ an empty graph. A coverage-complexity frontier is more informative than one selected setting.

The structure head maps [196,64] to [196,1] with a shared Linear(64, 1), followed by independently applied sigmoids. For one path such as state sequence 1-1-1-1-1, gather its four interval-specific gates, multiply them, then weight the product by the path's original complete mass. Repeat over all positive-mass paths. Because their weights sum to one, the resulting soft coverage is subtracted from one to obtain the coverage loss. The complexity term averages individual gates over the positive-OT edge support, so a shared edge incurs one charge even when it helps cover many paths. At initialization the head's weights are zero and its bias is the logit of 0.9. Each gate is initially 0.9 and the retention product for a four-edge path is 0.6561. Structure optimization uses soft gates throughout. The discrete threshold sweep is applied after training.

### 5.3 Methods A, B, and C

All three methods use the same structure head and objective. They differ in the initialization and trainability of the shared network, comprising the path encoder, patient aggregator and temporal-edge query decoder (Figure 5 and Table 1).

**A, direct end-to-end.** Initialize the shared network from scratch and optimize it jointly with the structure head from the first update.

**B, pretrained and frozen.** Restore the shared network from the best Stage 1 OT reconstruction checkpoint. Compute and cache the decoder features in evaluation mode without gradients. Optimize the newly initialized structure head alone.

**C, pretrained and fine-tuned.** Restore the shared network from the same Stage 1 checkpoint as B. Optimize it jointly with the newly initialized structure head.

In Stage 1, the OT objective updates the OT head and all shared modules. The checkpoint transfers shared weights to B and C. The OT head and Stage 1 optimizer state are outside the structure-training computation. Thus C versus A measures the contribution of reconstruction initialization under the same structure-training budget, with Stage 1 cost reported separately. C versus B measures the contribution of updating the pretrained shared network.

The parameter-update rules for structure training are summarized in Table 1. The comparison holds the structure objective, head initialization, and optimizer settings fixed.

### 5.4 One optimizer update per cohort pass

Process the nine patients sequentially with shared parameters. At the start of an epoch, clear accumulated gradients and hold parameters fixed during the cohort pass. For each patient, compute one loss and immediately backpropagate that loss divided by nine. For OT reconstruction, the patient loss first averages the four interval KL values. For structure training, it combines complete-path coverage and edge complexity for that patient. Accumulating these gradients yields the gradient of the equally weighted cohort objective. Patients contribute equally even when their path counts differ. Clip the accumulated gradient and call AdamW once after the ninth patient. Sequential backpropagation releases each patient's training activations before the next patient. Evaluation runs with dropout disabled, picks the best checkpoint by the active objective, and records convergence under the stopping settings in Section 8.5.

@image docs/charts/patient-gradient-accumulation.png

@caption Figure 11. Each epoch has one optimizer step. With weights fixed throughout the forward and backward passes, nine scaled patient gradients accumulate in the active trainable parameters before clipping and updating.

## 6. Gates to one representative trajectory graph

### 6.1 Support and complete-path pruning

Nodes are (visit,state), so identical state IDs at different visits are distinct nodes. Select an edge if its gate meets threshold tau and original $P$ is positive. Forward reachability starts at positive-mass states at the first visit; backward reachability starts at supported final states. Retain only edges reachable from a valid start that can also reach a valid end. This removes incomplete fragments without inventing unsupported edges. If no complete route remains, return an empty graph with zero coverage.

### 6.2 Backbone and connected branches

$$r_p^*=\arg\max_{r\subseteq G_p}\left[\log a_{p,0,s_0}+\sum_{t=0}^{T_p-2}\log Q_{p,t,s_t s_{t+1}}\right].$$

Dynamic programming over visits finds the maximum-original-mass retained path. Break ties deterministically using stored vocabulary order and record the rule. For a single connected visualization, optionally retain the weakly connected component containing this backbone. Weak connectivity ignores direction only for component selection; every retained edge still points forward in time. Exclude other complete components and include their lost mass in final accounting. Outputs can contain incoming merges and several initial states as well as outgoing branches. When this presentation rule is applied, the output is one connected temporal graph with one designated backbone.

@image docs/chart/representative-trajectory.png

@caption Figure 12. Representative output concept: a large path distribution is compressed into one trajectory graph with a backbone and an important branch. Repeated state IDs at distinct visits represent different temporal nodes. The curves illustrate structure rather than learned continuous geometry.

Export source/target day and state, learned gate, original balanced OT mass, and backbone membership for every retained edge. Also export the backbone and complete-path coverage, excluded mass, retained-edge count and branching-node count. Original masses are annotations; selecting edges does not automatically renormalize them into a conservative transport process. Maximum-mass designation does not prove a unique biological backbone.

### 6.3 Final output fidelity

$${\rm Coverage}(G_p)=\sum_r w_{p,r}\mathbf{1}\{\forall e\in r,\ e\in G_p\},\qquad {\rm Excluded}(G_p)=1-{\rm Coverage}(G_p).$$

Compute coverage after thresholding and complete-path pruning for the primary method comparison. When a single connected graph is displayed, recompute its coverage after component selection and report the mass removed. A soft surrogate can conceal a disconnected or low-coverage discrete graph. Report retained edges, branching nodes with more than one outgoing edge, merging nodes with more than one incoming edge, and mass removed at each cleaning stage. Importance here means retained path mass justifies structural cost; biological importance requires marker-based interpretation and independent evidence.

## 7. Exact verification on a small complete example

The following is an analytical calculation, not a trained-model result. Consider two states and visits at days 0, 4 and 19. Write the adjacent joint plans by rows: $P_{0}$ = [(0.30,0.30); (0.10,0.30)] and $P_{1}$ = [(0.10,0.30); (0.30,0.30)]. Their marginals are $a_{0}$ = (0.6,0.4), $a_{1}$ = (0.4,0.6), and $a_{2}$ = (0.4,0.6). $Q_{0}$ has rows (0.5,0.5) and (0.25,0.75); $Q_{1}$ has rows (0.25,0.75) and (0.5,0.5).

For path 1-1-2, full mass is 0.6 times 0.5 times 0.75 = 0.225. Its $Q$ inputs are 0.5 and 0.75, not joint masses 0.3 and 0.3. Scaled gaps are 0.04 and 0.15. The final transition tuple is (0,0,0). This distinction between joint, conditional and complete-path mass is essential for interpreting every exported tensor.

@table
Path|First Q|Second Q|Complete mass
1-1-1|0.50|0.25|0.075
1-1-2|0.50|0.75|0.225
1-2-1|0.50|0.50|0.150
1-2-2|0.50|0.50|0.150
2-1-1|0.25|0.25|0.025
2-1-2|0.25|0.75|0.075
2-2-1|0.75|0.50|0.150
2-2-2|0.75|0.50|0.150

Eight encoded paths produce [8,3,64], pooling produces [8,64], and aggregation produces [8,64]. Two intervals times two sources times two targets yield eight candidate edge queries. Decoder features are [8,64]; the OT head groups eight logits into two 2-by-2 joint plans, whereas the structure head produces eight gates. Tensor consistency alone does not establish the usefulness of the learned representation.

Index edges in interval/source/target order. A hypothetical binary selection (1,1,0,1,0,1,1,1) retains paths 1-1-2, 1-2-1, 1-2-2, 2-2-1 and 2-2-2. Their masses sum to 0.825, six of eight edges remain, and the backbone is 1-1-2. For $\lambda_{\mathrm{structure}}=0.8$ the objective is $0.175+0.8\times0.75=0.775$. Keeping all edges gives 0.8; keeping none gives 1.0. This verifies the tradeoff but does not establish global optimality or actual learned gates.

## 8. Experimental design and evaluation

### 8.1 Cohort audit and estimand

The prepared run `CART_0320-0.5-0.5` currently contains nine folders, `ROS_CART1903` through `ROS_CART1911`. Earlier eight-patient diagrams were pedagogical. Final inclusion criteria must document exclusions, exact marker panel, sample counts, response definitions and ethical permissions. No unverified clinical metadata is inferred. The estimand is a descriptive representation of the observed cohort, not predictive performance on future patients. All included patients may train a shared model and subsequently receive individual outputs; reconstruction is explicitly in-cohort.

Patients are biological replicates. Seed variation estimates optimization stability, not clinical population uncertainty. Resampling cells within patient and visit estimates sampling sensitivity conditional on that patient. If clustering is recomputed, align new states before comparing graphs; fixing vocabulary instead gives conditional uncertainty and must be described accordingly. Group comparisons require supplied labels, patient-level sample sizes and effect sizes, and remain exploratory with a small cohort.

### 8.2 Reconstruction fidelity

$${\rm TV}(P,\widehat{P})=\frac{1}{2}\sum_{i,j}|P_{ij}-\widehat{P}_{ij}|.$$

$$\delta_{\rm marg}=\max\{\|\widehat{P}\mathbf{1}-a_t\|_\infty,\|\widehat{P}^{\mathsf{T}}\mathbf{1}-a_{t+1}\|_\infty\}.$$

Report KL, TV and marginal residual for every patient/interval, with patient means and worst intervals. An average cannot hide a poorly reconstructed patient. Compare bottleneck capacities before attributing failure to the structure head. Reconstruction alone does not validate a graph, and accurate in-cohort output can reflect memorization without supporting generalization claims. Report reconstruction metrics for the checkpoint shared by B and C. The training configuration leaves the optional worst-interval KL stopping target unset.

### 8.3 Required baseline comparisons

@table
Comparator|Purpose and matching rule
Mass-ranked path union|Union highest-mass complete paths; compare at matched final edge counts after identical cleaning.
Edge-mass filtering|Threshold original joint edge mass; evaluate complete-path coverage rather than retained edge mass alone.
Direct gate optimization|Optimize the identical coverage-complexity loss with independent patient edge logits; isolate neural parameter sharing.
Discrete optimization|Optimize coverage subject to an edge budget; disclose solver time limits and optimality gaps.
Simple learned compression|Replace path attention with an MLP or mass-weighted mean; match decoder width and budget.

For discrete benchmarking, binary $x_{e}$ selects edges and binary $y_{r}$ indicates path coverage. Maximize the sum of $w_{r}$ $y_{r}$ subject to $y_{r}$ no greater than $x_{e}$ for every edge of path $r$ and a fixed edge budget. At a maximum, $y_{r}$ can be one exactly when every required edge is present. If the solver does not enforce connectivity, apply identical postprocessing and distinguish its pre-cleaning optimum from final graph scores. Enumerate all edge subsets for small teaching problems. Never call a time-limited full-problem incumbent an exact optimum.

### 8.4 Coverage across edge budgets

For each method and patient, sort the distinct gates on positive-mass OT edges in descending order. Start with the empty graph. At each threshold, admit all eligible edges whose gates meet the threshold, including all ties, and prune edges that lie on no supported path from the first visit to the last. Count the edges after pruning and score the resulting graph by summing the original masses of the complete paths it contains (Section 6.3). Here original denotes the fixed path masses constructed from the balanced input OT plans in Section 3, before gating or graph extraction. Each complete path contributes at most once. A threshold defines a nested edge set; the procedure evaluates those sets and their pruned graphs using the model's gate ordering.

For patient $p$, method $m$, and budget $b$, let $G_{p,m}(\tau)$ denote the pruned graph at threshold $\tau$. The patient curve is the largest attainable coverage among scanned graphs with at most $b$ retained edges. The empty graph always qualifies.

$$C_{p,m}(b)=\max_{\tau:\,|G_{p,m}(\tau)|_E\leq b}{\rm Coverage}(G_{p,m}(\tau)).$$

$$\overline{C}_{m}(b)=\frac{1}{9}\sum_{p=1}^{9} C_{p,m}(b),\qquad b\in\{0,\ldots,196\}.$$

Here $|G|_E$ is the retained edge count. Use the full 196-edge grid for all patients. Patients with fewer supported edges reach their maximum at a smaller budget. At the same edge count and coverage, complete-path counts can differ, so record them alongside branch and merge counts as descriptive graph properties. With gate ties or pruning, an exact budget can be unattainable. For example, Figure 13 shows an illustrative budget of 30 at which a threshold of 0.79 yields 29 retained edges and 56% coverage. A threshold of 0.70 yields 50 edges and 72% coverage, exceeding that budget. The budget-30 value is therefore 56% in the example.

@image docs/charts/edge-budget-evaluation.png

@caption Figure 13. Illustrative threshold-scan evaluation on the 196-edge budget grid. The right panel magnifies the budget-30 example. Values are hypothetical.

Compare the full patient-averaged coverage curves. If curves cross, report the ranges in which each method offers higher coverage. As a secondary scalar summary, use the trapezoidal area over the common budget grid divided by 196, predefining any restricted budget range. A representative graph for a particular patient is selected from an explicit operating budget appropriate to its use. For equal coverage, choose fewer edges. Report that graph's edge count, complete-path count, original-mass coverage, and the mass removed if the display uses one connected component.

### 8.5 Reference configuration and sensitivity analyses

Table 2 records the checked-in defaults by script. The shared seed is 42. An epoch denotes one optimizer step after all patients contribute. The structure configurations share their head initialization, optimization settings, objective, and evaluation procedure.

**Table 2a. Shared data and architecture settings.**

@table
Setting|dataset.py|encoder.py|patient_aggregator.py|decoder.py
Time scale|100 days|Uses dataset gap|—|Uses same gap scale
Width / hidden size|—|32 state + 32 transition; MLP hidden 32|64 inherited|64 inherited; gap MLP hidden 32
Attention heads / blocks|—|4 / 2|1 cross-attention|1 / 1
FFN / dropout|—|128 / 0.1|— / 0.1|128 / 0.1
Path chunk / summary slots|—|256 paths|8 slots|—

**Table 2b. Training settings.**

@table
Setting|train_ot_reconstruction.py|train_ot_path.py (A)|train_frozen_path.py (B)|train_hybrid_path.py (C)
Shared initialization|Random|Random|Stage 1 best.pt|Same best.pt as B
Shared module updates|All|All|Frozen|All
Optimizer / LR|AdamW / 0.0003|AdamW / 0.001|AdamW / 0.001|AdamW / 0.001
Max epochs|2,000|1,000|1,000|1,000
Structure lambda / initial gate|—|0.1 / 0.9|0.1 / 0.9|0.1 / 0.9
Max interval KL stop|Unset|—|—|—

All four training scripts use AdamW with weight decay 0.0001, betas (0.9, 0.999), epsilon 0.00000001, gradient clipping at 1.0, evaluation every epoch, and early stopping with patience 100 and minimum improvement 0.00001. The Stage 1 scheduler is disabled. B and C share the configured Stage 1 experiment's best checkpoint. Record realized training steps and compute by stage to distinguish the effect of pretraining from its additional cost.

Examine sensitivity to model width, summary slots, and the structure regularizer while holding evaluation budgets fixed. Repeat runs with matched seeds and report patient-level coverage and edge/backbone agreement across runs. Patients are the biological replicates. Seed variability quantifies optimization variability. Within-patient and within-visit cell resampling can assess sensitivity to cell sampling when the shared state vocabulary is fixed or reliably aligned. Compare response groups at the patient level with prespecified graph summaries and supplied group labels.

## 9. Results

## 10. Discussion and limitations

The central hypothesis is that shared constrained representations can favor reproducible motifs across noisy patient-specific OT distributions. Temporal attention captures ordered path context, the mass-aware bottleneck summarizes a distribution without a single coordinate average, and edge decoding ties predictions to that summary. This could regularize structure selection across the observed cohort. It may instead underfit rare patient-specific routes, collapse summary slots, or learn an expensive approximation to direct optimization. These competing possibilities motivate the matched-objective baseline.

The model introduces no independent lineage information. Balanced OT depends on the chosen costs and normalized marginals. Markov chaining chooses a multi-time law rather than observing one. Entropic regularization can make support diffuse, so numerical positivity does not establish biological plausibility. Gates do not calibrate biological certainty. Repeated state occupancy cannot be interpreted as tracking the same physical cell. Missing visits create longer inferred intervals, not measured intermediate behavior.

The objective forces neither a unique trunk nor a tree. Hard thresholding can differ sharply from soft coverage; restricting output to one weak component may exclude a disconnected biological subpopulation. We report the lost mass rather than imply full representation. Learned summaries are invariant to path enumeration order but require aligned state vocabularies. Approximately 25 markers support interpretation; mechanistic annotation still needs verified marker definitions and domain expertise.

A small observed cohort does not establish a foundation model, treatment efficacy, clinical prediction or broad generalization. Shared parameters are a modeling choice, not proof of transferable biology. Clinical labels, data provenance, consent, review-board approval and access restrictions are not supplied in the notebook and must be verified before clinical claims or release. Public figures should use pseudonymous identifiers. This is exploratory population analysis, not a clinical decision rule.

## 11. Conclusion

OT-Transformer compresses a patient's complete OT-derived path distribution into a compact representation from which a temporal graph can be selected. Three training routes isolate reconstruction initialization and subsequent fine-tuning. Complete-path coverage across a common edge-budget grid defines the comparison.

## References

[1] M. Cuturi. Sinkhorn Distances: Lightspeed Computation of Optimal Transportation Distances. Advances in Neural Information Processing Systems 26, pp. 2292-2300, 2013. https://arxiv.org/abs/1306.0895

[2] G. Schiebinger et al. Optimal-Transport Analysis of Single-Cell Gene Expression Identifies Developmental Trajectories in Reprogramming. Cell 176(4), pp. 928-943.e22, 2019. doi:10.1016/j.cell.2019.01.006. https://pubmed.ncbi.nlm.nih.gov/30712874/

[3] H. Lavenant, S. Zhang, Y.-H. Kim, and G. Schiebinger. Toward a Mathematical Theory of Trajectory Inference. The Annals of Applied Probability 34(1A), pp. 428-500, 2024. https://doi.org/10.1214/23-AAP1969

[4] A. Forrow and G. Schiebinger. LineageOT is a unified framework for lineage tracing and trajectory inference. Nature Communications 12, 4940, 2021. https://doi.org/10.1038/s41467-021-25133-1

[5] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention Is All You Need. Advances in Neural Information Processing Systems 30, 2017. https://arxiv.org/abs/1706.03762

[6] J. Lee, Y. Lee, J. Kim, A. Kosiorek, S. Choi, and Y. W. Teh. Set Transformer: A Framework for Attention-based Permutation-Invariant Neural Networks. ICML, PMLR 97, pp. 3744-3753, 2019. https://proceedings.mlr.press/v97/lee19d.html

[7] R. Xiong et al. On Layer Normalization in the Transformer Architecture. ICML, PMLR 119, pp. 10524-10533, 2020. https://proceedings.mlr.press/v119/xiong20b.html

[8] I. Loshchilov and F. Hutter. Decoupled Weight Decay Regularization. ICLR, 2019. https://arxiv.org/abs/1711.05101

[9] M. Dittenbach. The Growing Hierarchical Self-Organizing Map: Uncovering Hierarchical Structure in Data. Diploma thesis, Vienna University of Technology, 2000. https://www.ifs.tuwien.ac.at/~andi/download/thesis/dit_thesis00.pdf

## Appendix A. Probability and optimization properties

### A.1 Normalization and adjacent-plan recovery

Assume all joint plans have compatible marginals. Summing the path formula backward from the final state successively removes normalized $Q$ rows on positive-mass support, leaving the initial marginal, whose sum is one. At visit $t$ the induced state marginal equals the observed marginal by induction: multiplying the previous marginal by $Q$ gives the columns sum of the preceding $P$. Thus the adjacent marginal at ($t$,$i$,j) equals $a_{t,i}Q_{t,ij}=P_{t,ij}$. This proves consistency for our chosen Markov construction, not uniqueness among all compatible multi-time laws.

### A.2 Invariance to path enumeration

Permuting path rows permutes encoded vectors, keys, values and aligned masses together. Attention logits and weights receive the same columns permutation, which cancels in the product with value rows. Therefore patient summaries and downstream outputs are unchanged in deterministic evaluation, up to floating-point summation order. Masses and path identities must remain aligned. This does not imply invariance to reordering visits inside a path.

### A.3 Coverage derivatives and multi-affine structure

$$\frac{\partial\mathcal{L}_{{\rm structure},p}}{\partial g_e}=-\sum_{r:e\in r}w_r\prod_{f\in r,f\ne e}g_f+\frac{\lambda_{\rm structure}}{|\mathcal{E}_p^+|}.$$

An edge receives a stronger retention reward when it supports substantial complete-path mass through other retained edges. The gate-logit gradient additionally multiplies this expression by $g_e(1-g_e)$, so saturated gates may update slowly. The free-gate objective is multi-affine because a temporal path traverses an edge at most once: it is affine in each individual gate with the others fixed. A minimum on the closed gate cube has at least one binary vertex minimizer, since each coordinate can move to a minimizing endpoint without increasing the objective. This supplies neither uniqueness nor an efficient global optimizer. A sigmoid reaches endpoints only in the limit; shared frozen-feature heads restrict feasible gate patterns, so the free-gate result is not an attainability guarantee for neural parameters.

### A.4 Exact coverage without enumerating paths

$$\beta_{0,i}=a_{0,i},\qquad \beta_{t+1,j}=\sum_i\beta_{t,i}Q_{t,ij}g_{t,ij},\qquad C_{\rm soft}=\sum_j\beta_{T-1,j}.$$

Expanding this recursion gives exactly the sum of path mass times gate products. It evaluates coverage in $O(TK^2)$, rather than $O(K^T T)$. Replacing gates with binary selected-edge indicators gives exact hard coverage. This is an optional loss/evaluation acceleration and a strong direct-optimization baseline; the existing implementation uses explicit path products. It does not remove the present encoder's exhaustive path input. A model taking only adjacent plans is a distinct architectural experiment, not an unnoticed replacement of the path formulation.

### A.5 Exact small-instance test

For two states and three visits there are eight temporal edges and 256 binary edge subsets. Enumeration can verify the globally optimal free binary objective and compare it with a trained head's attainable graph. For the six-edge example in Section 7, coverage is 0.825 and objective 0.775 at $\lambda$ = 0.8. These values can be checked by direct path summation and by the forward recursion. Agreement verifies accounting, not neural learning. For full 196-edge graphs, exhaustive enumeration is infeasible and solver optimality must not be assumed.

## Appendix B. Algorithms and reproducibility

### B.1 Preparation algorithm

Input is a cell-marker matrix with cell IDs, patient IDs and numeric day labels, plus clustering and OT settings. Output comprises shared descriptors, patient-specific ordered visits, balanced OT targets, state paths, conditional transitions, complete masses and numerical provenance. (1) Validate markers and metadata, rejecting unparseable days rather than enforcing a calendar. (2) Pool cells for one shared clustering run; record normalization, seed and thresholds. (3) Derive and align state centers, weights and hierarchy. (4) Estimate all patient-adjacent couplings with a common cost. (5) Audit and balance copies to compatible marginals. (6) Enumerate sequences, compute conditional and complete masses, and verify normalization and adjacent-plan recovery. (7) Save manifests and hashes; do not overwrite original raw OT files.

### B.2 Stage 1 algorithm

Initialize shared parameters and the OT head. At each epoch zero gradients, then for every patient encode the complete positive-mass path set, aggregate with aligned weights, construct every temporal-edge query, decode features and interval-normalized plans, and backpropagate that patient loss divided by cohort size. Clip accumulated gradients and perform one AdamW step. Evaluate updated parameters with dropout disabled and save the best reconstruction checkpoint and logs. Record reconstruction diagnostics for that checkpoint. An epoch is one full-cohort accumulated update.

### B.3 Stage 2 algorithm

Initialize the shared network randomly for A or restore the Stage 1 checkpoint for B and C. Initialize a fresh structure head in each method. B caches decoder edge features with the shared network frozen. A and C recompute them with gradients enabled. Each epoch accumulates cohort-average coverage-complexity gradients and updates the trainable modules once. Restore the best structure checkpoint, sweep each patient's gates, prune incomplete fragments, and compute hard coverage as a function of the retained-edge budget. For a selected operating budget, designate a backbone and optionally keep its connected component for presentation.

### B.4 Computational cost and memory

Let $N=K^T$, $d$ denote width, $M$ summary slots, $B$ encoder depth, and $L=(T-1)K^2$. Path attention costs $O(NB(T^2d+Td^2))$; summary attention costs $O(MNd)$ after projections; decoder attention costs $O(LMd)$ plus projections and FFNs. Include width-dependent matrix projections in runtime accounting. There is no $N$-by-$N$ attention. A full [16,807,5,64] float32 token tensor alone occupies approximately 20.5 MiB, excluding gradients, $Q$/$K$/$V$, FFN activations and optimizer states.

The implementation chunks encoding in groups of 256 paths. This reduces operator sizes but does not guarantee bounded total training activation memory: autograd retains all chunk graphs until backpropagation of the patient loss. Profile named hardware, peak memory and wall time. Activation checkpointing or recomputed streaming aggregation would be additional engineering. Frozen Stage 2 permits caching [196,64] features per patient, approximately 49 KiB in float32, excluding metadata. Increasing $M$ expands the patient bottleneck without multiplying path length, while increasing depth increases per-path compute.

### B.5 Repository mapping

@table
Module|Responsibility
prepare_data.py|Balanced copies, shared states, per-patient paths and metadata
dataset.py|Aligned tensors, validation, positive-path filtering and device transfer
encoder.py|Path token embedding and contextual visit encoding
patient_aggregator.py|Mean pooling and mass-aware patient summaries
decoder.py|Temporal-edge query construction and contextual edge representations
train_ot_reconstruction.py|Stage 1 OT head, training loop and checkpoints
train_ot_path.py|Method A, direct structure training
train_frozen_path.py|Method B, structure head on frozen pretrained features
train_hybrid_path.py|Method C, end-to-end structure training initialized from Stage 1

These modules are under transformer/code/. Prepared inputs are under transformer/data/CART_0320-0.5-0.5/, with shared descriptors and one folder per patient. Record the commit, dependencies, seed, data manifest, state ordering, checkpoint identity, and evaluation rules for each run.

### B.6 Experimental reporting record

For each configuration report parameter count, reconstruction statistics by patient/interval, training budget actually consumed, final coverage, edge count, branch/merge counts, invalid-graph rate, component-removal mass, seed dispersion, resampling stability, runtime and peak memory. For each baseline report identical graph cleaning and matched complexity. For group analysis document label provenance, patient counts, prespecified graph statistic, effect size and uncertainty. Do not select a favorable seed or exclude failed patients after seeing group differences.

## Appendix C. Configuration study and reproducibility release

The checked-in configuration defines the reference architecture for the configuration study. Model width, summary capacity, encoder depth, regularization, and structure-selection thresholds are varied under fixed patient inclusion and preprocessing. Each configuration is identified by its settings, random seed, checkpoint, data manifest, and evaluation record. Comparisons retain the same patient weighting and graph-cleaning rules.

The selected-model release combines parameter settings, learning curves, reconstruction metrics, structural frontiers, stability summaries, and annotated patient outputs. The release distinguishes analytical demonstrations, numerical preparation diagnostics, and fitted-model measurements. Parameter selection is based on fidelity and structural stability; patient-group labels are reserved for the subsequent descriptive comparison.
