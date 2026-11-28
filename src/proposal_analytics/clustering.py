"""Clustering and pattern discovery.

ORIGINAL: the "clusters" were LLM groupings of free text (see
:func:`proposal_analytics.qualitative_analysis.group_items`); their printed counts are parsed by
:func:`parse_group_counts`.

EXTENSION: K-means over standardised numeric features, model selection by silhouette score, agreement with Ward
hierarchical clustering, cluster profiles, and an exploratory test of whether clusters differ in the LLM alignment
rating. With about 50 proposals, all of them winners, every result here is exploratory.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def parse_group_counts(printed: str) -> dict[str, int]:
    """Parse the original's printed "<group name> | <n> proposals|competencies" lines."""
    return {m.group(1).strip(): int(m.group(2)) for m in re.finditer(r"^(.+?)\s*\|\s*(\d+)\s+\w+\s*$", printed, re.M)}


def kmeans_labels(X: np.ndarray, k: int, random_state: int = 42) -> np.ndarray:
    """K-means labels with a fixed seed and 20 initialisations."""
    return KMeans(n_clusters=k, n_init=20, random_state=random_state).fit_predict(X)


@dataclass(frozen=True)
class ModelSelection:
    """Silhouette score per k and the selected k."""

    silhouette_by_k: dict[int, float]
    best_k: int


def select_k(
    X: np.ndarray, k_range: tuple[int, ...], random_state: int = 42, tolerance: float = 0.01
) -> ModelSelection:
    """Choose k by silhouette score, preferring the smallest k within ``tolerance`` of the best (parsimony)."""
    scores = {k: float(silhouette_score(X, kmeans_labels(X, k, random_state))) for k in k_range if k < len(X)}
    best = max(scores.values())
    return ModelSelection(scores, min(k for k, s in scores.items() if s >= best - tolerance))


def compare_groups(features: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Per-feature Mann-Whitney U test between two groups, with rank-biserial effect size and BH-FDR q-values.

    ``group`` is boolean (e.g. LLM rating "High" vs not). Exploratory: many features, small groups.
    """
    from scipy.stats import false_discovery_control, mannwhitneyu

    g = group.reindex(features.index).astype(bool)
    rows = []
    for col in features.columns:
        a, b = features.loc[g, col].dropna(), features.loc[~g, col].dropna()
        if a.empty or b.empty or features[col].nunique() < 2:
            continue  # constant or empty: no test possible
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        rows.append(
            {
                "feature": col,
                "mean_group": a.mean(),
                "mean_rest": b.mean(),
                "rank_biserial": 2 * u / (len(a) * len(b)) - 1,
                "p_value": p,
            }
        )
    out = pd.DataFrame(rows).set_index("feature")
    out["q_value"] = false_discovery_control(out["p_value"].to_numpy())
    return out.sort_values("p_value").round(4)


def ward_agreement(X: np.ndarray, labels: np.ndarray) -> float:
    """Adjusted Rand index between K-means labels and Ward hierarchical clustering with the same k."""
    k = len(set(labels))
    return float(adjusted_rand_score(labels, AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)))


def cluster_profiles(standardized: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """Mean standardised value of each feature per cluster (cluster centroids in z-units)."""
    return standardized.groupby(labels).mean().rename_axis("cluster")


def top_drivers(profiles: pd.DataFrame, n: int = 3) -> dict[int, list[tuple[str, float]]]:
    """Features with the largest absolute centroid values per cluster."""
    return {
        int(c): [
            (f, round(float(v), 2)) for f, v in row.reindex(row.abs().sort_values(ascending=False).index)[:n].items()
        ]
        for c, row in profiles.iterrows()
    }


def alignment_association(labels: np.ndarray, high: np.ndarray) -> dict[str, object]:
    """Exploratory association between cluster membership and an LLM "High" rating.

    For two clusters, Fisher's exact test on the 2x2 table; for more, each cluster is tested against the rest and
    the smallest p-value is Bonferroni-adjusted. Returns the contingency counts and p-value.
    """
    table = pd.crosstab(labels, high.astype(bool)).reindex(columns=[False, True], fill_value=0)
    pvals = []
    for c in table.index:
        inside = table.loc[c].to_numpy()
        outside = table.drop(index=c).sum().to_numpy()
        pvals.append(float(fisher_exact([inside, outside])[1]))
    p = min(pvals) if len(table) == 2 else min(1.0, min(pvals) * len(table))
    return {
        "high_rate_by_cluster": {int(c): round(float(table.loc[c, True] / table.loc[c].sum()), 3) for c in table.index},
        "cluster_sizes": {int(c): int(table.loc[c].sum()) for c in table.index},
        "p_value": round(p, 4),
        "test": "Fisher exact" + ("" if len(table) == 2 else " (one-vs-rest, Bonferroni)"),
    }
