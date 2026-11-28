"""Figures. Every figure shows aggregate values or anonymous points; no document names or text."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, GREY = "#3b6ea8", "#c8742c", "#8a8f98"
CLUSTER_COLOURS = ["#3b6ea8", "#c8742c", "#4f9a6a", "#9a4f8f", "#b5a33c", "#5a5a5a"]


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)


def score_tables(competency: pd.DataFrame, theme: pd.DataFrame, path: Path, title: str) -> Path:
    """Stacked horizontal bars of category x LLM alignment score (the original's two tables)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, table, label in [(axes[0], competency, "core competencies"), (axes[1], theme, "win themes")]:
        t = table.iloc[::-1]
        ax.barh(t.index, t["High"], color=BLUE, label="High")
        ax.barh(t.index, t["Medium"], left=t["High"], color=GREY, label="Medium")
        ax.set_xlabel(f"Number of {label}")
        _style(ax)
    axes[0].legend(frameon=False, loc="lower right", title="LLM alignment rating")
    fig.suptitle(title)
    return _save(fig, path)


def llm_group_counts(
    counts: dict[str, int], coverage: dict[str, float], unit: str, path: Path, title: str, colour: str = BLUE
) -> Path:
    """Horizontal bars of the original GPT-4 grouping, annotated with how many inputs the model assigned."""
    items = sorted(counts.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(8.5, 0.55 * len(items) + 1.9))
    bars = ax.barh([k for k, _ in items], [v for _, v in items], color=colour)
    for bar, (_, v) in zip(bars, items, strict=True):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=9)
    ax.set_xlabel(f"Number of {unit} (as assigned by GPT-4)")
    _style(ax)
    note = (
        f"GPT-4 assigned {coverage['assigned']} of {coverage['inputs']} {unit} "
        f"({coverage['coverage']:.0%}); unassigned inputs are not shown. LLM-generated grouping."
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.01, note, fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def pca_scatter(
    scores: pd.DataFrame, labels: np.ndarray, high: np.ndarray, evr: list[float], path: Path, title: str
) -> Path:
    """PC1 vs PC2, coloured by cluster, filled markers for LLM "High" ratings. Points are unlabeled."""
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for c in sorted(set(labels)):
        m = labels == c
        colour = CLUSTER_COLOURS[c % len(CLUSTER_COLOURS)]
        ax.scatter(
            scores.loc[m & ~high, "PC1"],
            scores.loc[m & ~high, "PC2"],
            facecolors="none",
            edgecolors=colour,
            s=55,
            label=f"Cluster {c} (n={m.sum()})",
        )
        ax.scatter(scores.loc[m & high, "PC1"], scores.loc[m & high, "PC2"], color=colour, s=55)
    ax.scatter([], [], color="black", s=55, label='filled = LLM rating "High"')
    ax.set_xlabel(f"PC1 ({evr[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.0%} of variance)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title)
    return _save(fig, path)


def silhouette_curve(silhouette_by_k: dict[int, float], selected: int, path: Path, title: str) -> Path:
    """Silhouette score by number of clusters, with the selected k marked."""
    ks, vals = list(silhouette_by_k), list(silhouette_by_k.values())
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(ks, vals, marker="o", color=BLUE)
    ax.axvline(selected, color=ORANGE, ls="--", lw=1, label=f"selected k = {selected}")
    ax.axhspan(0, 0.25, color=GREY, alpha=0.12, label="< 0.25: no substantial structure")
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")
    ax.set_ylim(0, max(0.5, max(vals) + 0.05))
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(title)
    return _save(fig, path)


def profile_heatmap(profiles: pd.DataFrame, path: Path, title: str) -> Path:
    """Cluster centroids in standardised units (rows: features, columns: clusters)."""
    data = profiles.T
    fig, ax = plt.subplots(figsize=(2.2 + 1.1 * data.shape[1], 0.38 * len(data) + 1.4))
    lim = float(np.nanmax(np.abs(data.to_numpy()))) or 1.0
    im = ax.imshow(data.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(data.shape[1]), [f"Cluster {c}" for c in data.columns])
    ax.set_yticks(range(len(data)), data.index)
    for (i, j), v in np.ndenumerate(data.to_numpy()):
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="mean z-score", shrink=0.7)
    ax.set_title(title)
    return _save(fig, path)


def group_comparison(table: pd.DataFrame, path: Path, title: str) -> Path:
    """Rank-biserial effect size per feature for 'High'-rated vs other proposals, with q-values."""
    t = table.sort_values("rank_biserial")
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1.4))
    colours = [BLUE if q < 0.05 else GREY for q in t["q_value"]]
    ax.barh(t.index, t["rank_biserial"], color=colours)
    for i, (rb, q) in enumerate(zip(t["rank_biserial"], t["q_value"], strict=True)):
        ax.text(
            rb + (0.02 if rb >= 0 else -0.02),
            i,
            f"q={q:.2f}",
            va="center",
            ha="left" if rb >= 0 else "right",
            fontsize=7,
        )
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel('Rank-biserial correlation (positive = higher in LLM-"High" proposals)')
    ax.set_xlim(-1, 1)
    _style(ax)
    ax.set_title(title)
    return _save(fig, path)


def correlation_matrix(features: pd.DataFrame, path: Path, title: str) -> Path:
    """Spearman correlation between features."""
    corr = features.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
    fig.colorbar(im, ax=ax, label="Spearman correlation", shrink=0.8)
    ax.set_title(title)
    return _save(fig, path)
