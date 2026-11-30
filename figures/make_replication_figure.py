"""Replication figure of the Phase One report: CAPID replication, published vs. the authors' saved
predictions vs. our own runs of their code.

Every number is copied from ../results/kaggle_results_2026-11-30.md (Kaggle
Version 2, Tesla T4, CAPID repository at commit e14c93d, their pinned packages).
Published values: Tables 2 and 3 of the CAPID paper. No randomness: the figure is a
plot of fixed numbers.

    python3 make_replication_figure.py   # writes fig_replication_run.pdf next to this script
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "fig_replication_run.pdf"

# (row label, published, authors' saved predictions, our run)
ROWS = [
    ("Test, 8B, span F1",       0.9603, 0.9608, 0.9618),
    ("Test, 8B, relevance",     0.9306, 0.9306, 0.9336),
    ("Test, 3B, span F1",       0.9608, 0.9535, 0.9551),  # published 3B row = copy of 8B row
    ("Test, 3B, relevance",     0.9306, 0.9079, 0.9318),
    ("Reddit, 8B, span F1",     0.8159, 0.8159, 0.8038),
    ("Reddit, 8B, relevance",   0.7994, 0.7994, 0.7795),
    ("Reddit, 3B, span F1",     0.7973, 0.7973, 0.7584),
    ("Reddit, 3B, relevance",   0.7195, 0.7195, 0.6700),
]
SERIES = [  # validated categorical slots 1-3 (dataviz palette), plus a marker shape each
    ("Published (paper)", "#2a78d6", "o", 0),
    ("Authors' saved predictions", "#eb6834", "s", 1),
    ("Our run of their code", "#1baf7a", "D", 2),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7.5,
    "pdf.fonttype": 42,
    "axes.linewidth": 0.6,
})

fig, ax = plt.subplots(figsize=(3.45, 2.75))
n = len(ROWS)
ys = list(range(n))[::-1]
offsets = (-0.22, 0.0, 0.22)
for (name, color, marker, col), off in zip(SERIES, offsets):
    xs = [r[col + 1] for r in ROWS]
    ax.scatter(xs, [y + off for y in ys], s=16, marker=marker, color=color,
               edgecolor="white", linewidth=0.5, zorder=3, label=name)
for y, r in zip(ys, ROWS):
    lo, hi = min(r[1:]), max(r[1:])
    ax.plot([lo, hi], [y, y], color="#bbbbb5", linewidth=0.8, zorder=1)

ax.set_yticks(ys)
ax.set_yticklabels([r[0] for r in ROWS])
ax.set_xlim(0.65, 1.0)
ax.set_xlabel("Score (0 to 1, averaged over samples)")
ax.axhline(3.5, color="#999990", linewidth=0.5, linestyle=(0, (3, 2)))
ax.grid(axis="x", color="#e4e3df", linewidth=0.5)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=2, width=0.5)
# the published 3B test row is a copy of the 8B row: flag it next to the marker
ax.annotate("copy of 8B row", xy=(0.9608, ys[2] - 0.22), xytext=(0.84, ys[2] - 0.05),
            fontsize=6.3, color="#444441",
            arrowprops=dict(arrowstyle="-", color="#888884", linewidth=0.5))
ax.legend(loc="lower right", frameon=False, fontsize=6.6, handletextpad=0.3,
          borderaxespad=0.2)
fig.tight_layout(pad=0.3)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".png"), dpi=200)
print("wrote", OUT)
