"""Shared figure style, so that every chart looks the same."""
import matplotlib
matplotlib.use("Agg")                       # draw to files, no window needed
import matplotlib.pyplot as plt

from src.config import FIGURES

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # colour-blind-safe set
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titlecolor": INK,
    "legend.frameon": False,
})


def save(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=160)
    plt.close(fig)


def interval_panels(table, panels: dict, labels: dict, title: str, name: str, xlim=(0, 1)) -> None:
    """One panel per metric: a dot per system, with its confidence interval as a line."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.3), sharey=True)
    heights = {system: len(labels) - 1 - i for i, system in enumerate(labels)}
    for ax, (metric, panel_title) in zip(axes, panels.items()):
        part = table[(table["metric"] == metric) & table["system"].isin(labels)]
        for row in part.itertuples():
            y = heights[row.system]
            ax.hlines(y, row.ci_low, row.ci_high, color=BLUE, linewidth=2)
            ax.plot(row.value, y, "o", color=BLUE, markersize=8, markeredgecolor="white")
            ax.text(row.value, y + 0.2, f"{row.value:.2f}", ha="center", color=INK)
        ax.set_yticks(list(heights.values()), list(labels.values()))
        ax.set(title=panel_title, xlim=xlim, ylim=(-0.5, len(labels) - 0.3))
        ax.grid(axis="x", visible=True)
        ax.grid(axis="y", visible=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    save(fig, name)
