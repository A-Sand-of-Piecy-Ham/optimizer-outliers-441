"""Figures 1 and 2 of the CS 441 report, from the JSON results in runs/twins.

Fig 1: outlier statistics at each block output, per arm (one thin line per seed).
Fig 2: the rotation benefit P per model on the three evaluation texts.

Needs only matplotlib and numpy, no GPU or checkpoints:
    uv run --no-project --with matplotlib --with numpy python studies/twins/figures.py
Writes docs/fig1_outliers.png and docs/fig2_P.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS, DOCS = ROOT / "runs/twins", ROOT / "docs"

# Categorical slots in fixed order (dataviz reference palette, light mode).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

# Arm label -> (color, which result file holds its outlier stats, how to pick its rows).
ARMS = [
    ("AdamW / channel", BLUE), ("AdamW / scalar", ORANGE),
    ("Muon / channel", AQUA), ("Muon / scalar", YELLOW),
    ("D1: Muon, AdamW's decay", MAGENTA), ("D2: AdamW, Muon's decay", GREEN),
    ("F: OrthoAdam", VIOLET),
]


def load(name: str) -> list[dict]:
    d = json.loads((RUNS / f"{name}.json").read_text())
    return d["models"] if isinstance(d, dict) and "models" in d else d


def outlier_rows() -> dict[str, list[dict]]:
    """Group per-model outlier stats by arm label."""
    main = load("results") + load("models_s2_3")
    arms = {f"{o.replace('adamw', 'AdamW').replace('muon', 'Muon')} / {g}":
            [r for r in main if r["opt"] == o and r["gain"] == g]
            for o in ("adamw", "muon") for g in ("channel", "scalar")}
    arms["D1: Muon, AdamW's decay"] = load("models_wd0.005_s0_1")
    arms["D2: AdamW, Muon's decay"] = load("models_wd2_s0")
    arms["F: OrthoAdam"] = load("models_s0") + load("models_s1")
    return arms


def style(ax, ylabel: str) -> None:
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)


def fig1() -> None:
    arms = outlier_rows()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    blocks = np.arange(1, 7)
    for ax, key, ylabel in ((axes[0], "kurtosis", "Excess kurtosis across channels"),
                            (axes[1], "top4_share", "Top-4 channels' share of squared norm")):
        for label, color in ARMS:
            for i, r in enumerate(arms[label]):
                ax.plot(blocks, [l[key] for l in r["layers"]], color=color, linewidth=2,
                        alpha=0.85, marker="o", markersize=4, label=label if i == 0 else None)
        style(ax, ylabel)
        ax.set_xlabel("Block output", color=INK)
        ax.set_xticks(blocks)
    axes[0].set_yscale("symlog", linthresh=1)
    axes[1].axhline(0.116, color=INK2, linestyle="--", linewidth=1)
    axes[1].text(4.5, 0.104, "isotropic floor (4/256 of channels, Gaussian)", color=INK2,
                 ha="center", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8,
               loc="outside lower center", ncol=4)
    fig.suptitle("Figure 1. Outlier channels follow the Adam update rule (validation set, one line per seed)",
                 color=INK, fontsize=10)
    fig.savefig(DOCS / "fig1_outliers.png", dpi=200)


def fig2() -> None:
    texts = [("Validation (chat)", BLUE, ["quant_p", "quant_p_adamw_channel_w512_s0_muon_channel_w512_s0"]),
             ("Six novels", ORANGE, ["quant_p_text_books"]),
             ("Author's writing", AQUA, ["quant_p_text_own"])]
    groups = [("AdamW\nchannel", lambda m: m.startswith("adamw_channel_s")),
              ("AdamW\nscalar", lambda m: m.startswith("adamw_scalar_s")),
              ("Muon\nchannel", lambda m: m.startswith("muon_channel_s")),
              ("Muon\nscalar", lambda m: m.startswith("muon_scalar_s")),
              ("D1", lambda m: "wd0.005" in m), ("D2", lambda m: "wd2" in m),
              ("OrthoAdam", lambda m: m.startswith("orthoadam")),
              ("AdamW\nwidth 512", lambda m: m == "adamw_channel_w512_s0"),
              ("Muon\nwidth 512", lambda m: m == "muon_channel_w512_s0")]
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for k, (label, color, files) in enumerate(texts):
        rows = [r for f in files for r in json.loads((RUNS / f"{f}.json").read_text())["rows"]]
        for g, (_, pick) in enumerate(groups):
            ps = [r["P"] for r in rows if pick(r["model"])]
            ax.scatter(np.full(len(ps), g + (k - 1) * 0.22), ps, s=36, color=color,
                       edgecolor="white", linewidth=1, zorder=3, label=label if g == 0 else None)
    ax.axhline(0, color=INK2, linewidth=1)
    ax.set_xticks(range(len(groups)), [g for g, _ in groups], color=INK)
    style(ax, "P = log(KL unrotated / KL rotated)")
    ax.legend(frameon=False, fontsize=8, title="Evaluation text", title_fontsize=8)
    ax.set_title("Figure 2. Rotation benefit P under int4, one dot per model and text "
                 "(P near 0: rotation has nothing to fix)", color=INK, fontsize=10)
    fig.savefig(DOCS / "fig2_P.png", dpi=200)


if __name__ == "__main__":
    fig1()
    fig2()
