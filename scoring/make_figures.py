#!/usr/bin/env python3
"""Make the two IEEE one-column figures from outputs/results.json.

Usage (isolated interpreter):
    python3 -I make_figures.py --results <results.json> --figdir <dir> --previews <dir>

Writes <figdir>/fig_replication.pdf and <figdir>/fig_leakage.pdf (vector) and a
PNG preview of each in <previews>. Only numpy + matplotlib are used.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

COL_W = 3.5  # IEEE column width, inches

# Okabe-Ito colour-blind-safe colours (validated: CVD dE >= 21 between the pair)
BLUE, ORANGE, VERMILLION, GREY = "#0072B2", "#E69F00", "#D55E00", "#6E6E6E"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 0,
    "hatch.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, editable text
    "savefig.dpi": 300,
})

ROW_LABEL = {
    "gpt41mini": "GPT-4.1-mini", "presidio": "Presidio",
    "llama8b_base": "Llama-3.1-8B", "llama8b_ft": "Llama-3.1-8B FT",
    "llama3b_ft": "Llama-3.2-3B FT", "ngong8b": "Ngong et al. 8B",
    "ngong3b": "Ngong et al. 3B",
}


def save(fig, figdir, previews, name):
    pdf = os.path.join(figdir, f"{name}.pdf")
    png = os.path.join(previews, f"{name}.png")
    # fixed metadata so reruns give byte-identical PDFs
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None,
                               "Creator": None, "Producer": None})
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return pdf, png


def trunc4(x):
    import math
    return math.floor(x * 10000 + 1e-9) / 10000


# --------------------------------------------------------------------------
# Figure 1: published minus reproduced, every cell of Tables 2-4, per model
# --------------------------------------------------------------------------
def fig_replication(res, figdir, previews):
    P = res["published"]
    metrics = res["metrics"]
    order = res["model_order"]
    y_of = {m: len(order) - 1 - i for i, m in enumerate(order)}
    # cell: (model, table, diff in pp, matched?)
    cells = []
    for tab, ds in (("T2", "test"), ("T3", "reddit")):
        for m in order:
            for k, metric in enumerate(metrics):
                pub = P["tables"][ds][m][k]
                if pub is None:
                    continue
                rep = res["tables"][ds][m][metric]
                d = pub - rep
                cells.append((m, tab, 100 * d, abs(d) <= 0.00005 + 1e-12))
    for ty, pubs in P["table4"].items():
        for j, m in enumerate(("llama8b_ft", "gpt41mini")):
            pub = pubs[j]
            rep = res["table4"][m]["micro_by_gold_type"].get(ty)
            if pub is None or rep is None:
                continue
            ok = abs(pub - trunc4(rep)) < 1e-9 or abs(pub - round(rep, 4)) < 1e-9
            cells.append((m, "T4", 100 * (pub - rep), ok))

    style = {"T2": ("o", -0.25), "T3": ("^", 0.0), "T4": ("s", 0.25)}
    fill = {"T2": VERMILLION, "T3": ORANGE, "T4": BLUE}

    fig, ax = plt.subplots(figsize=(COL_W, 2.6))
    fig.subplots_adjust(left=0.275, right=0.875, top=0.815, bottom=0.15)
    ax.axvline(0, color="0.55", lw=0.6, zorder=0)
    for y in range(len(order) - 1):
        ax.axhline(y + 0.5, color="0.88", lw=0.5, zorder=0)
    for m, tab, d, ok in cells:
        mk, dy = style[tab]
        kw = dict(marker=mk, s=13, linewidths=0.6, zorder=3)
        if ok:
            ax.scatter(d, y_of[m] + dy, facecolors="none", edgecolors=GREY, **kw)
        else:
            ax.scatter(d, y_of[m] + dy, facecolors=fill[tab], edgecolors="black", **kw)

    # direct labels for the three mismatch groups
    ax.text(0.40, y_of["llama3b_ft"] + 0.2, "printed row = the 8B file’s values",
            fontsize=8, va="center", ha="left")
    ax.text(0.12, y_of["llama8b_ft"] - 0.27, "Span R, F1: one sample differs",
            fontsize=8, va="center", ha="left")
    ax.text(0.12, y_of["llama8b_ft"] + 0.27, "“relationship”: older gold",
            fontsize=8, va="center", ha="left")
    ax.text(0.12, y_of["gpt41mini"] + 0.12, "“relationship”: older gold",
            fontsize=8, va="center", ha="left")

    ax.set_yticks([y_of[m] for m in order])
    ax.set_yticklabels([ROW_LABEL[m] for m in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(-0.45, 2.65)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.set_xlabel("Published − reproduced (percentage points)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # right-hand column: matched / compared cells per model
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks([y_of[m] for m in order])
    lab = []
    for m in order:
        mm = [c for c in cells if c[0] == m]
        lab.append(f"{sum(c[3] for c in mm)}/{len(mm)}")
    ax2.set_yticklabels(lab)
    ax2.tick_params(axis="y", length=0, pad=2)
    for s in ("top", "right", "left", "bottom"):
        ax2.spines[s].set_visible(False)
    ax2.text(1.0, 1.0, "cells\nmatched", transform=ax2.transAxes, ha="left",
             va="bottom", fontsize=8, linespacing=0.95)

    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=GREY, mew=0.6, ms=3.8,
               label="Table 2 (test)"),
        Line2D([], [], ls="", marker="^", mfc="none", mec=GREY, mew=0.6, ms=3.8,
               label="Table 3 (Reddit)"),
        Line2D([], [], ls="", marker="s", mfc="none", mec=GREY, mew=0.6, ms=3.8,
               label="Table 4 (Reddit, per type)"),
        Line2D([], [], ls="", marker="o", mfc=VERMILLION, mec="black", mew=0.6,
               ms=3.8, label="filled = mismatch"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.995),
               ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.0,
               borderaxespad=0.1, labelspacing=0.25)
    return save(fig, figdir, previews, "fig_replication")


# --------------------------------------------------------------------------
# Figure 2: leak rate per model, test vs Reddit, bootstrap 95% CI
# --------------------------------------------------------------------------
def fig_leakage(res, figdir, previews):
    order = res["leak_order"]
    label = dict(ROW_LABEL)
    label["llama8b_base"] = "Llama-3.1-8B (base)"
    label["presidio"] = "Presidio (masks all)"
    n = len(order)
    h = 0.36
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    fig.subplots_adjust(left=0.305, right=0.97, top=0.865, bottom=0.165)
    series = (("test", "CAPID test", BLUE, None, -h / 2),
              ("reddit", "Reddit", ORANGE, "/////", h / 2))
    for ds, name, col, hatch, dy in series:
        ys, xs, lo, hi = [], [], [], []
        for i, m in enumerate(order):
            r = res["leak"][ds][m]["leak_string"]
            ys.append(n - 1 - i + dy * -1)
            xs.append(100 * r["rate"])
            lo.append(100 * (r["rate"] - r["ci95"][0]))
            hi.append(100 * (r["ci95"][1] - r["rate"]))
        n_low = res["leak"][ds][order[0]]["n_low"]
        ax.barh(ys, xs, height=h * 0.92, color=col, hatch=hatch, edgecolor="black",
                linewidth=0.5, label=f"{name} ({n_low} low-relevance PII)", zorder=2)
        # white halo under each error bar keeps it legible over the hatching
        ax.errorbar(xs, ys, xerr=[lo, hi], fmt="none", ecolor="white",
                    elinewidth=2.0, capsize=1.6, capthick=2.0, zorder=3)
        ax.errorbar(xs, ys, xerr=[lo, hi], fmt="none", ecolor="black",
                    elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=4)
    ax.set_yticks([n - 1 - i for i in range(n)])
    ax.set_yticklabels([label[m] for m in order])
    ax.axhline(n - 2.5, color="0.6", lw=0.5, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(0, 70)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks(range(0, 71, 10))
    ax.grid(axis="x", color="0.9", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Low-relevance PII reaching the LLM (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=1,
               frameon=False, handlelength=1.6, handleheight=0.9,
               borderaxespad=0.1, labelspacing=0.3)
    ax.text(1.0, 1.02, "error bars: 95% bootstrap CI", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8)
    return save(fig, figdir, previews, "fig_leakage")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--figdir", required=True)
    ap.add_argument("--previews", required=True)
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True)
    os.makedirs(a.previews, exist_ok=True)
    with open(a.results, encoding="utf-8") as f:
        res = json.load(f)
    for fn in (fig_replication, fig_leakage):
        for p in fn(res, a.figdir, a.previews):
            print("wrote", p)


if __name__ == "__main__":
    main()
