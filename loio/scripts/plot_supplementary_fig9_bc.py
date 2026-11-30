"""Generate only the B/C data panels of Supplementary Figure 9."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from evaluate import load_predictions


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "loio/data/results"
OUTPUT = ROOT / "results/figures/revision"
TARGETS = ("fusion2", "fusion3", "lumos1", "qe_hf3", "qe_hf4", "qe_plus")
LABELS = ("Fusion2", "Fusion3", "Lumos1", "QE-HF3", "QE-HF4", "QE-Plus")
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
SEEDS = (42, 100, 2026)
LINESTYLES = ("-", "--", ":")
WIDTH = 7.2


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7, "axes.linewidth": 0.75,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def read_data():
    predictions = load_predictions(DATA / "predictions.csv")
    rows = []
    for target in TARGETS:
        for seed in SEEDS:
            group = predictions[(predictions.target == target) & (predictions.seed == seed)]
            if len(group) != 120 or set(group.evaluation_group) != set(range(1, 6)):
                raise ValueError("Incomplete held-out instrument or reporting groups")
            sizes = group.groupby("evaluation_group").size()
            if not sizes.eq(24).all():
                raise ValueError("Each reporting group must contain 24 runs")
            full_auc = roc_auc_score(group.y_true, group.logit)
            group_auc = np.mean([
                roc_auc_score(part.y_true, part.logit)
                for _, part in group.groupby("evaluation_group")
            ])
            rows.append({"target": target, "seed": seed,
                         "full_auc": full_auc, "group_auc": group_auc})
    aucs = pd.DataFrame(rows)
    summary = aucs.groupby("target").agg(
        full_mean=("full_auc", "mean"), full_sd=("full_auc", "std"),
        group_mean=("group_auc", "mean"), group_sd=("group_auc", "std"),
    ).loc[list(TARGETS)]
    expected = pd.read_csv(DATA / "metrics_by_instrument.csv", float_precision="round_trip").set_index("target")
    for actual, column in (
        ("full_mean", "auroc_full_instrument"),
        ("full_sd", "auroc_full_instrument_seed_sd"),
        ("group_mean", "auroc_mean_reporting_groups"),
        ("group_sd", "auroc_mean_reporting_groups_seed_sd"),
    ):
        np.testing.assert_allclose(summary[actual], expected.loc[list(TARGETS), column], rtol=0, atol=1e-12)
    return predictions, aucs, summary


def panel_header(ax, letter, title):
    ax.text(-0.15, 1.17, letter, transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top")
    ax.set_title(title, loc="left", fontweight="bold", pad=24)


def draw_b(ax, predictions, summary):
    panel_header(ax, "B", "ROC on held-out instruments")
    ax.plot([0, 1], [0, 1], linestyle=(0, (3, 3)), color="#9CA3AF", linewidth=0.8)
    for target, color in zip(TARGETS, COLORS):
        for seed, style in zip(SEEDS, LINESTYLES):
            group = predictions[(predictions.target == target) & (predictions.seed == seed)]
            fpr, tpr, _ = roc_curve(group.y_true, group.logit)
            ax.plot(fpr, tpr, color=color, linestyle=style, linewidth=1.0, alpha=0.85)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate")
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#E5E7EB", linewidth=0.5)
    seed_handles = [Line2D([0], [0], color="#4B5563", linestyle=style,
                           linewidth=1, label=f"Seed {seed}")
                    for seed, style in zip(SEEDS, LINESTYLES)]
    seed_legend = ax.legend(handles=seed_handles, loc="lower left",
                            bbox_to_anchor=(0, 1.015, 1, 0.08), mode="expand",
                            ncol=3, frameon=False, borderaxespad=0,
                            handlelength=1.6, handletextpad=0.45)
    ax.add_artist(seed_legend)
    instrument_handles = [
        Line2D([0], [0], color=color, linewidth=1.5,
               label=f"{label}  {summary.loc[target, 'full_mean']:.4f}")
        for target, label, color in zip(TARGETS, LABELS, COLORS)
    ]
    ax.legend(handles=instrument_handles, loc="upper left", bbox_to_anchor=(0, -0.19),
              ncol=2, frameon=False, borderaxespad=0, columnspacing=0.9,
              handlelength=1.5, handletextpad=0.45, labelspacing=0.65)


def draw_c(ax, aucs, summary):
    panel_header(ax, "C", "AUC across training seeds")
    ax.text(0, 1.035, "Mean ± SD of three seeds", transform=ax.transAxes,
            fontsize=7.5, va="bottom", color="#4B5563")
    y = np.arange(6)[::-1]
    styles = (
        ("full", "#2166AC", "o", 0.12, "Full target (120 runs)"),
        ("group", "#D97706", "s", -0.12, "Mean of 5 reporting groups"),
    )
    handles = []
    for name, color, marker, offset, label in styles:
        for position, target in zip(y, TARGETS):
            values = aucs.loc[aucs.target == target, f"{name}_auc"]
            ax.scatter(values, np.full(3, position + offset), s=12,
                       color=color, alpha=0.25, linewidths=0, zorder=2)
        ax.errorbar(summary[f"{name}_mean"], y + offset,
                    xerr=summary[f"{name}_sd"], fmt=marker, markersize=4.8,
                    markeredgecolor="white", markeredgewidth=0.5,
                    color=color, elinewidth=1, capsize=2, zorder=3)
        handles.append(Line2D([0], [0], color=color, marker=marker,
                              linestyle="none", markersize=5, label=label))
    ax.set_yticks(y, LABELS)
    ax.set(xlim=(0.90, 1.005), ylim=(-0.5, 5.5), xlabel="AUROC")
    ax.set_xticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.19),
              frameon=False, borderaxespad=0, labelspacing=0.7, handletextpad=0.5)
    ax.text(0, -0.32, "Pale points: individual training seeds", transform=ax.transAxes,
            va="top", fontsize=7, color="#4B5563")


def add_bc_panels(fig, predictions, aucs, summary):
    """Use equal physical axes sizes and the same baseline for both panels."""
    width, height = fig.get_size_inches()
    ax_b = fig.add_axes([0.60 / width, 1.12 / height, 2.65 / width, 2.65 / height])
    ax_c = fig.add_axes([4.08 / width, 1.12 / height, 2.65 / width, 2.65 / height])
    draw_b(ax_b, predictions, summary)
    draw_c(ax_c, aucs, summary)
    return ax_b, ax_c


def main():
    configure_style()
    predictions, aucs, summary = read_data()
    fig = plt.figure(figsize=(WIDTH, 4.5))
    add_bc_panels(fig, predictions, aucs, summary)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "Supplementary_Figure_9_BC.pdf")
    fig.savefig(OUTPUT / "Supplementary_Figure_9_BC.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
