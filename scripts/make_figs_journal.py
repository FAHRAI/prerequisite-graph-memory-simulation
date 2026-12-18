"""Figures 1 and 2 for the journal version, redrawn from the released results/analysis.json (no new simulation):
no in-figure titles or notes (the captions carry them), print-size fonts, labels as in the text."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "analysis.json"
OUT = ROOT / "figures" / "journal"
CELL = "H18_r0.05_omitted"
ARMS = [
    ("gi_k2_dw0.25", "GI, shared", "0.0", "-", "o"),
    ("reset_gi_k2_dw0.25", "GI, reset", "0.0", "--", "o"),
    ("average_dw0.25", "Averaging, shared", "0.5", "-", "s"),
    ("reset_average_dw0.25", "Averaging, reset", "0.5", "--", "s"),
]
plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.dpi": 400,
})


def draw(ax, trajectories, metric):
    x = list(range(1, 11))
    for arm, label, color, style, marker in ARMS:
        series = trajectories[f"{CELL}|{arm}"][metric]
        ax.plot(x, [v["mean"] for v in series], label=label, color=color, linestyle=style, marker=marker,
                markersize=4, linewidth=1.5, markerfacecolor="white" if style == "--" else color)
        ax.fill_between(x, [v["lo"] for v in series], [v["hi"] for v in series], color=color, alpha=0.12,
                        linewidth=0)
    ax.set_xticks(x)
    ax.set_xlabel("Learner position in the cohort")
    ax.grid(axis="y", color="0.85", linewidth=0.5)


def main():
    res = json.loads(RESULTS.read_text())
    tr = res["learner_trajectories"]
    OUT.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.27, 3.0))
    draw(ax, tr, "mastered")
    ax.set_ylabel("Terminal mastery, %")
    ax.legend(loc="lower right", ncol=2, frameon=False, fontsize=10, columnspacing=0.6, handlelength=1.8,
              handletextpad=0.3, borderaxespad=0.1)
    ax.set_ylim(38.0, 47.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig1_learner_mastery.png", metadata={"Software": None})
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(3.27, 5.0), sharex=True)
    for ax, metric, title in zip(axes, ("truth_before", "truth_after"), ("a) at learner entry", "b) at learner exit")):
        draw(ax, tr, metric)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 60)
        ax.set_ylabel("True-graph probability, %")
    axes[0].set_xlabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10, columnspacing=0.6,
               handlelength=1.8, handletextpad=0.3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.91))
    fig.savefig(OUT / "fig2_graph_posterior.png", metadata={"Software": None})
    plt.close(fig)
    print("worlds", res.get("worlds"))
    for metric in ("mastered", "truth_before", "truth_after"):
        for arm, label, *_ in ARMS:
            s = tr[f"{CELL}|{arm}"][metric]
            print(metric, label, round(s[0]["mean"], 3), round(s[1]["mean"], 3), round(s[-1]["mean"], 3))


if __name__ == "__main__":
    sys.exit(main())
