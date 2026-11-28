"""Evaluation and POST-HOC REPRODUCIBILITY VALIDATION.

None of these checks existed in the original notebook. They assess (A) the qualitative LLM stage, (B) the
quantitative extension and (C) reproducibility.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from proposal_analytics.clustering import kmeans_labels
from proposal_analytics.feature_engineering import ORIGINAL_COMPETENCY_MAP, categorize_original
from proposal_analytics.qualitative_analysis import ProposalRecord

# --- A. qualitative stage -----------------------------------------------------------------------------------------


def grouping_coverage(n_inputs: int, group_counts: dict[str, int]) -> dict[str, float]:
    """Share of inputs that an LLM grouping actually assigned to a group."""
    assigned = sum(group_counts.values())
    return {"inputs": n_inputs, "assigned": assigned, "coverage": round(assigned / n_inputs, 3) if n_inputs else 0.0}


def schema_report(records: list[ProposalRecord]) -> dict[str, int]:
    """Counts of structural deviations in the LLM outputs (expected: exactly 3 items per list)."""
    return {
        "records": len(records),
        "past_performance_not_3": sum(len(r.past_performance) != 3 for r in records),
        "core_competencies_not_3": sum(len(r.core_competencies) != 3 for r in records),
        "non_proposals_scored": sum(r.kind != "proposal" and r.alignment_score is not None for r in records),
        "low_scores": sum(r.alignment_score == "Low" for r in records),
    }


def keyword_map_audit(records: list[ProposalRecord]) -> dict[str, int]:
    """How many competencies the original keyword map sends to "IT" only through substring or 'audit' matches."""
    comps = [c for r in records for c in r.core_competencies]
    it = [c for c in comps if categorize_original(c, ORIGINAL_COMPETENCY_MAP) == "IT and Digital Services"]
    via_audit = [c for c in it if "audit" in c.lower()]
    genuine = [c for c in it if re.search(r"\b(it|digital|cyber\w*|tech\w*)\b", c, re.I)]
    return {
        "competencies": len(comps),
        "classified_it": len(it),
        "it_via_audit_keyword": len(via_audit),
        "it_via_substring_only": len([c for c in it if c not in via_audit and c not in genuine]),
    }


# --- B. quantitative stage ----------------------------------------------------------------------------------------


def bootstrap_stability(X: np.ndarray, k: int, rounds: int = 200, random_state: int = 42) -> dict[str, float]:
    """Mean adjusted Rand index between full-data K-means labels and labels refit on bootstrap resamples."""
    rng = np.random.default_rng(random_state)
    reference = kmeans_labels(X, k, random_state)
    scores = []
    for _ in range(rounds):
        idx = rng.choice(len(X), size=len(X), replace=True)
        boot = kmeans_labels(X[idx], k, int(rng.integers(1_000_000)))
        scores.append(adjusted_rand_score(reference[idx], boot))
    return {
        "mean_ari": round(float(np.mean(scores)), 3),
        "p05_ari": round(float(np.percentile(scores, 5)), 3),
        "rounds": rounds,
    }


def seed_stability(X: np.ndarray, k: int, seeds: range = range(20)) -> float:
    """Minimum adjusted Rand index between seed-0 labels and labels from other seeds."""
    ref = kmeans_labels(X, k, seeds[0])
    return round(min(float(adjusted_rand_score(ref, kmeans_labels(X, k, s))) for s in seeds), 3)


def scaling_sensitivity(features: pd.DataFrame, k: int, random_state: int = 42) -> float:
    """Adjusted Rand index between clusterings of standardised and min-max-scaled features."""
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    a = kmeans_labels(StandardScaler().fit_transform(features), k, random_state)
    b = kmeans_labels(MinMaxScaler().fit_transform(features), k, random_state)
    return round(float(adjusted_rand_score(a, b)), 3)


def leave_one_feature_out(standardized: pd.DataFrame, k: int, random_state: int = 42) -> dict[str, float]:
    """Adjusted Rand index of the clustering when each feature is removed in turn (feature robustness)."""
    ref = kmeans_labels(standardized.to_numpy(), k, random_state)
    return {
        col: round(
            float(adjusted_rand_score(ref, kmeans_labels(standardized.drop(columns=col).to_numpy(), k, random_state))),
            3,
        )
        for col in standardized.columns
    }
