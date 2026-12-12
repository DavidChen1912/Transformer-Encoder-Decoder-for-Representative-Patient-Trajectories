"""Generate the standalone figures for the manuscript and Transformer guide."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import PercentFormatter


OUT = Path(__file__).resolve().parents[1] / "charts"
INK = "#172d43"
MUTED = "#475e75"
BLUE = "#245ba2"
TEAL = "#117466"
RUST = "#a04a19"
BLUE_BG = "#edf4ff"
TEAL_BG = "#e8f7f3"
RUST_BG = "#fff4e8"
GRAY_BG = "#f0f3f6"
GRAY = "#67798b"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def canvas(width, height, xmax, ymax):
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    ax.set(xlim=(0, xmax), ylim=(0, ymax))
    ax.axis("off")
    return fig, ax


def card(ax, x, y, w, h, title, detail="", color=BLUE, fill=BLUE_BG, size=12):
    ax.add_patch(FancyBboxPatch(
        (x-w/2, y-h/2), w, h, boxstyle="round,pad=0.025,rounding_size=0.11",
        ec=color, fc=fill, lw=1.15,
    ))
    ax.text(x, y+(h*0.16 if detail else 0), title, ha="center", va="center",
            color=INK, size=size, weight="bold", linespacing=1.15)
    if detail:
        ax.text(x, y-h*0.21, detail, ha="center", va="center",
                color=color, size=size-1)


def arrow(ax, start, end, color=MUTED, dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=12, lw=1.4, color=color,
        linestyle=(0, (4, 3)) if dashed else "solid", shrinkA=0, shrinkB=0,
    ))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=260, facecolor="white")
    plt.close(fig)


def flow_route(ax, points, color=MUTED, style="solid"):
    for start, end in zip(points, points[1:-1]):
        ax.plot([start[0], end[0]], [start[1], end[1]], color=color,
                linestyle=style, lw=1.35, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(
        points[-2], points[-1], arrowstyle="-|>", mutation_scale=11,
        lw=1.35, color=color, linestyle=style, shrinkA=0, shrinkB=0,
    ))


def study_overview():
    fig, ax = canvas(10.5, 4.0, 12, 5.82)
    columns = (2.05, 6, 9.95)
    stages = [
        (5.22, "Shared cell states", "Pooled scGHSOM clustering", BLUE, BLUE_BG),
        (4.14, "Optimal transport", "Adjacent plans and weighted paths", RUST, RUST_BG),
        (3.06, "Transformer encoder-decoder", "Per-patient temporal-edge features", "#99700e", "#fff5cf"),
    ]
    for y, title, detail, color, fill in stages:
        card(ax, 6, y, 5.0, .76, title, detail, color, fill, size=11.5)
    for upper, lower in zip(stages, stages[1:]):
        arrow(ax, (6, upper[0]-.41), (6, lower[0]+.41), BLUE)
    ax.plot([6, 6], [2.65, 1.98], color=BLUE, lw=1.25)
    ax.hlines(1.98, columns[0], columns[-1], color=BLUE, lw=1.25)
    for x, title, detail in zip(
        columns,
        ("A   Direct end-to-end", "B   Pretrain and freeze", "C   Pretrain and fine-tune"),
        ("Train from random initialization", "Update the structure head only", "Update shared modules and head"),
    ):
        arrow(ax, (x, 1.98), (x, 1.61), BLUE)
        card(ax, x, 1.08, 3.64, .96, title, detail, TEAL, TEAL_BG, size=11)
    ax.text(6, .23, "Compare complete-path mass coverage at matched edge budgets",
            ha="center", va="center", size=11, weight="bold")
    save(fig, "study-overview")


def tensor_flow():
    fig, ax = canvas(10.5, 7.2, 12.8, 10.1)
    forward, backward = "#28669e", "#ac393c"
    yellow, yellow_bg = "#99700e", "#fff5cf"
    center, width = 6.4, 4.72
    left, right = center-width/2-.04, center+width/2+.04
    rows = [
        (9.13, "Embedding + positional encoding", r"$[N_p,\,5,\,64]$", BLUE, BLUE_BG),
        (8.23, "Encoder block 1", r"$[N_p,\,5,\,64]$", BLUE, BLUE_BG),
        (7.33, "Encoder block 2", r"$[N_p,\,5,\,64]$  contextual tokens", BLUE, BLUE_BG),
        (6.43, "Mean pooling over visits", r"$[N_p,\,64]$  path vectors", RUST, RUST_BG),
        (5.53, "Mass-aware patient aggregation", "[8, 64]  patient summary", RUST, RUST_BG),
        (4.42, "Cross-attention decoder block", "[196, 64]  edge features", yellow, yellow_bg),
    ]
    ax.text(center, 9.89, "One patient: paths, state IDs, and transitions", ha="center",
            va="center", size=11, weight="bold")
    arrow(ax, (center, 9.73), (center, 9.49), forward)
    for y, label, shape, color, fill in rows:
        card(ax, center, y, width, .65, label, shape, color, fill, size=11.4)
    for (upper, *_), (lower, *_) in zip(rows, rows[1:]):
        arrow(ax, (center, upper-.36), (center, lower+.36), forward)

    card(ax, 2.84, 5.53, 2.14, .65, "Full-path masses", r"$[N_p]$", RUST, RUST_BG, size=10)
    arrow(ax, (3.95, 5.53), (left, 5.53), forward)
    card(ax, 10.43, 4.42, 2.76, .65, "Temporal-edge queries", "[196, 64]", yellow, yellow_bg, size=10)
    arrow(ax, (9.00, 4.42), (right, 4.42), forward)

    card(ax, center, 3.18, width, .80, "OT reconstruction head",
         "[196, 1]", TEAL, TEAL_BG, size=11.3)
    card(ax, center, 1.18, width, .88, "Structure head",
         "[196, 1]", TEAL, TEAL_BG, size=11.3)
    arrow(ax, (center, 4.06), (center, 3.62), forward)
    ax.text(center+.16, 3.85, "B / C  Stage 1", size=9.7, color=TEAL, va="center")
    flow_route(ax, [(5.12, 4.06), (5.12, 3.79), (3.44, 3.79),
                    (3.44, 1.18), (left, 1.18)], forward)
    ax.text(3.26, 2.24, "A\nDirect to\nstructure", size=10, color=forward, ha="right",
            va="center", weight="bold", linespacing=1.25)

    flow_route(ax, [(center, 2.74), (center, 1.66)], forward)
    ax.text(center+.17, 2.21, "B / C  Stage 2\nLoad shared checkpoint",
            va="center", color=MUTED, size=9.8, linespacing=1.3)

    dash = (0, (4, 2.2))
    flow_route(ax, [(left, 3.18), (3.76, 3.18), (3.76, 4.15), (.74, 4.15), (.74, 8.23), (left, 8.23)], backward, dash)
    ax.text(.96, 7.66, "B / C\nStage 1 KL gradient", color=backward, weight="bold",
            size=10, va="center", linespacing=1.25)
    flow_route(ax, [(right, 1.01), (12.26, 1.01), (12.26, 8.23), (right, 8.23)], backward, dash)
    ax.text(12.03, 7.66, "A / C\nStructure gradient", color=backward, weight="bold",
            size=10, ha="right", va="center", linespacing=1.25)
    flow_route(ax, [(right, 1.13), (9.72, 1.13), (9.72, 1.47), (right, 1.47)], backward, dash)
    ax.text(9.11, 1.74, "B  Head only", color=backward, weight="bold", size=9.8)
    for x, label, color, style in [
        (3.0, "Forward pass", forward, "solid"),
        (7.18, "Backpropagation", backward, dash),
    ]:
        flow_route(ax, [(x, .28), (x+.68, .28)], color, style)
        ax.text(x+.82, .28, label, va="center", size=10, color=INK)
    save(fig, "tensor-flow")


def gradient_accumulation():
    fig, ax = canvas(10.5, 3.25, 12, 3.75)
    for x, title, index in [(2, "Patient 1", 1), (6, "Patient 2", 2), (10, "Patient 9", 9)]:
        card(ax, x, 3.04, 2.84, .88, title, rf"Backpropagate $\mathcal{{L}}_{{{index}}}/9$")
        arrow(ax, (x, 2.56), (x, 2.11), TEAL)
    ax.text(8, 3.05, "···", ha="center", va="center", size=22, color=MUTED)
    card(ax, 6, 1.60, 10.84, .90, "Accumulate gradients with fixed weights",
         r"$\nabla\mathcal{L}_1/9+\nabla\mathcal{L}_2/9+\cdots+\nabla\mathcal{L}_9/9$",
         TEAL, TEAL_BG)
    arrow(ax, (6, 1.12), (6, .91), TEAL)
    card(ax, 6, .47, 7.85, .78, "Clip gradients and take one AdamW step", color=RUST, fill=RUST_BG)
    save(fig, "patient-gradient-accumulation")


def evaluation_curve():
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    budgets = [0, 15, 25, 29, 34, 50, 78, 106, 155, 196]
    coverage = [0, .16, .48, .56, .63, .72, .82, .91, .97, 1.]
    for ax in axes:
        ax.step(budgets, coverage, where="post", color=BLUE, lw=2.4)
        ax.set_xlabel("Retained-edge budget")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#dce5ee", lw=.85)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a4b3c1")
        ax.axvline(30, color=TEAL, lw=1.2, linestyle="--")
    axes[0].set(xlim=(0, 196), ylim=(0, 1.05), xticks=[0, 30, 60, 100, 150, 196],
                title="All 196 edge budgets", ylabel="Complete-path mass covered")
    axes[1].set(xlim=(22, 56), ylim=(.40, .80), xticks=[25, 30, 34, 40, 50],
                title="Budget 30 in detail")
    ax = axes[1]
    ax.scatter([29, 50], [.56, .72], s=42, c=[TEAL, RUST], zorder=5)
    ax.annotate("29 edges · 56%\nThreshold 0.79", (29, .56), (25, .66),
                arrowprops={"arrowstyle": "->", "color": TEAL}, color=TEAL, size=10)
    ax.annotate("50 edges · 72%\nThreshold 0.70", (50, .72), (41, .56),
                arrowprops={"arrowstyle": "->", "color": RUST}, color=RUST, size=10)
    save(fig, "edge-budget-evaluation")


def objective_figures():
    formulas = [
        ("structure-objective", r"\mathcal{L}_{\rm structure}=\frac{1}{P}\sum_p[\mathcal{L}_{{\rm cov},p}+\lambda_{\rm structure}\mathcal{L}_{{\rm cmp},p}]",
         "Balance complete-path coverage with edge complexity."),
        ("coverage-loss", r"\mathcal{L}_{{\rm cov},p}=\sum_r w_{p,r}(1-c_{p,r})",
         "Penalize the original mass of paths that are not fully retained."),
        ("complexity-loss", r"\mathcal{L}_{{\rm cmp},p}=\frac{1}{|\mathcal{E}_p^+|}\sum_{e\in\mathcal{E}_p^+}g_{p,e}",
         "Penalize average retention over positive-mass temporal edges."),
    ]
    with plt.rc_context({"mathtext.fontset": "stix", "font.family": "STIXGeneral"}):
        for name, formula, note in formulas:
            fig = plt.figure(figsize=(400 / 72, .68))
            fig.text(.5, .70, "$"+formula+"$", ha="center", va="center",
                     fontsize=11.5, color="black")
            fig.text(.5, .20, note, ha="center", va="center", fontsize=9, color=MUTED)
            save(fig, name)



def guide_figures():
    """Generate the Transformer guide's module diagrams."""
    (OUT / "transformer-guide").mkdir(parents=True, exist_ok=True)

    fig, ax = canvas(10.5, 2.8, 12, 3.5)
    card(ax, 2.1, 2.65, 3.8, .90, "8 learned summary queries", "[8, 64]  supplies queries", RUST, RUST_BG, size=11)
    card(ax, 2.1, 1.30, 3.8, .90, "Mean-pooled path vectors", "[N, 64]  supplies keys and values", RUST, RUST_BG, size=11)
    card(ax, 6.16, 1.98, 3.40, .96, "Mass-aware cross-attention", "Scores [8, N] + log path mass", RUST, RUST_BG, size=11)
    card(ax, 10.09, 1.98, 3.22, .96, "Patient summaries", "[8, 64]", RUST, RUST_BG, size=11)
    arrow(ax, (4.02, 2.65), (4.42, 2.20), BLUE)
    arrow(ax, (4.02, 1.30), (4.42, 1.76), BLUE)
    arrow(ax, (7.91, 1.98), (8.44, 1.98), BLUE)
    save(fig, "transformer-guide/patient-aggregation")

    yellow, yellow_bg = "#99700e", "#fff5cf"
    fig, ax = canvas(10.5, 2.8, 12, 3.5)
    card(ax, 2.1, 2.65, 3.8, .90, "Temporal-edge queries", "[196, 64]  one per possible edge", yellow, yellow_bg, size=11)
    card(ax, 2.1, 1.30, 3.8, .90, "Patient summaries", "[8, 64]  supplies keys and values", yellow, yellow_bg, size=11)
    card(ax, 6.16, 1.98, 3.40, .96, "Decoder block", "Cross-attention + FFN", yellow, yellow_bg, size=11)
    card(ax, 10.09, 1.98, 3.22, .96, "Contextual edge features", "[196, 64]  input to both heads", yellow, yellow_bg, size=11)
    arrow(ax, (4.02, 2.65), (4.42, 2.20), BLUE)
    arrow(ax, (4.02, 1.30), (4.42, 1.76), BLUE)
    arrow(ax, (7.91, 1.98), (8.44, 1.98), BLUE)
    save(fig, "transformer-guide/edge-decoder")

    fig, ax = canvas(10.5, 1.32, 12, 1.7)
    steps = [
        ("Edge features", "[196, 64]"),
        ("Linear projection", "[196, 1] logits"),
        ("Log-softmax", "[4, 49] across 49 pairs"),
        ("Joint OT + KL", "[4, 7, 7] log probabilities"),
    ]
    xs = (1.43, 4.47, 7.51, 10.55)
    for x, (title, shape) in zip(xs, steps):
        card(ax, x, .86, 2.66, 1.05, title, shape, TEAL, TEAL_BG, size=11)
    for left, right in zip(xs, xs[1:]):
        arrow(ax, (left+1.37, .86), (right-1.37, .86), BLUE)
    save(fig, "transformer-guide/ot-reconstruction")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    tensor_flow()
    study_overview()
    gradient_accumulation()
    evaluation_curve()
    objective_figures()
    guide_figures()
