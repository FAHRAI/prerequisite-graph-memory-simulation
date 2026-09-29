"""Figures 1 and 2 of the paper: learner trajectories in the primary omitted-prerequisite cell."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CELL = "H18_r0.05_omitted"
ARMS = [
    ("gi_k2_dw0.25", "GI, shared", "#D55E00", "-", "o"),
    ("reset_gi_k2_dw0.25", "GI, reset", "#D55E00", "--", "s"),
    ("average_dw0.25", "Averaging, shared", "#0072B2", "-", "o"),
    ("reset_average_dw0.25", "Averaging, reset", "#0072B2", "--", "s"),
]
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 220,
}


def _draw(ax, trajectories, metric):
    x = list(range(1, 11))
    for arm, label, color, style, marker in ARMS:
        series = trajectories[f"{CELL}|{arm}"][metric]
        ax.plot(
            x,
            [v["mean"] for v in series],
            label=label,
            color=color,
            linestyle=style,
            marker=marker,
            markersize=4,
            linewidth=1.6,
        )
        ax.fill_between(x, [v["lo"] for v in series], [v["hi"] for v in series], color=color, alpha=0.10)
    ax.set_xticks(x)
    ax.set_xlabel("Learner position in cohort")
    ax.grid(axis="y", color="0.88", linewidth=0.6)


def make_all(results_dir, figures_dir):
    results = json.loads((Path(results_dir) / "analysis.json").read_text())
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    trajectories = results["learner_trajectories"]
    footnote = (
        f"N={results['worlds']:,} independent worlds; H=18, prerequisite rate=0.05, k=2, DW=0.25.\n"
        "Bands: pointwise 95% Monte Carlo intervals. Positions are dependent; bands are not paired-contrast intervals."
    )

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    _draw(ax, trajectories, "mastered")
    ax.set_ylabel("Terminal mastery (%)")
    ax.set_title("Omitted prerequisite: learner mastery")
    ax.legend(loc="best", ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.89, bottom=0.24)
    fig.text(0.10, 0.04, footnote, fontsize=8, va="bottom")
    fig.savefig(figures_dir / "learner_mastery_omitted.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.7), sharey=True)
    for ax, metric, title in zip(
        axes, ("truth_before", "truth_after"), ("Before learner", "After learner"), strict=True
    ):
        _draw(ax, trajectories, metric)
        ax.set_title(title)
        ax.set_ylim(-1, 101)
    axes[0].set_ylabel("Mean posterior probability of true graph (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.96), frameon=False, fontsize=9)
    fig.suptitle("Omitted prerequisite: retained graph information", y=1.005, fontsize=12)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.81, bottom=0.25, wspace=0.13)
    fig.text(0.08, 0.04, footnote, fontsize=8, va="bottom")
    fig.savefig(figures_dir / "graph_posterior_omitted.png", bbox_inches="tight")
    plt.close(fig)
