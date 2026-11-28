"""Feature engineering (original and extension), PCA, clustering and evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from proposal_analytics.clustering import (
    alignment_association,
    compare_groups,
    kmeans_labels,
    parse_group_counts,
    select_k,
)
from proposal_analytics.dimensionality import run_pca, standardize
from proposal_analytics.evaluation import (
    bootstrap_stability,
    grouping_coverage,
    keyword_map_audit,
    schema_report,
    seed_stability,
)
from proposal_analytics.feature_engineering import (
    ORIGINAL_COMPETENCY_MAP,
    THEME_CATEGORIES,
    categorize_original,
    category_flags,
    llm_derived_features,
    original_competency_table,
    original_theme_table,
    rfp_vocabulary,
    text_features,
)
from proposal_analytics.qualitative_analysis import ProposalRecord


def _rec(doc_id, comps, theme, score, kind="proposal") -> ProposalRecord:
    return ProposalRecord(doc_id, "Summary with 3 numbers 10 20.", ["a", "b", "c"], comps, theme, score, "", kind)


RECORDS = [
    _rec("P01", ["Management consulting", "Quality assurance", "Financial audits"], "Proven track record", "High"),
    _rec("P02", ["Software development", "Cybersecurity", "Program management"], "Client satisfaction", "Medium"),
    _rec("S01", ["Pricing"], "Unique value", "Medium", kind="supporting"),
]


def test_original_keyword_map_reproduces_its_substring_issues() -> None:
    assert categorize_original("Quality assurance", ORIGINAL_COMPETENCY_MAP) == "IT and Digital Services"  # qual-it-y
    assert categorize_original("Software development", ORIGINAL_COMPETENCY_MAP) == "Project and Program Management"
    assert categorize_original("Financial audits", ORIGINAL_COMPETENCY_MAP) == "IT and Digital Services"
    assert categorize_original("Pricing", ORIGINAL_COMPETENCY_MAP) == "Other"


def test_original_tables_count_every_competency_and_theme() -> None:
    comp = original_competency_table(RECORDS)
    assert int(comp.to_numpy().sum()) == 7 and list(comp.columns) == ["High", "Medium", "Low"]
    theme = original_theme_table(RECORDS)
    assert theme.loc["Experience and Expertise", "High"] == 1
    assert theme.loc["Quality and Client Satisfaction", "Medium"] == 1
    assert theme.loc["Confidential and Proprietary Services", "Medium"] == 1


def test_corrected_categories_use_word_boundaries() -> None:
    assert category_flags("Quality assurance", THEME_CATEGORIES)["theme_client_quality"] == 1
    feats = llm_derived_features(RECORDS[0])
    assert feats["comp_it_digital"] == 0.0  # "Quality" no longer counts as IT
    assert feats["comp_audit_financial"] == 1 / 3 and feats["theme_experience"] == 1.0
    assert feats["quantified_claims_per_100w"] > 0


def test_text_features_and_rfp_vocabulary() -> None:
    terms = rfp_vocabulary("Proposals evaluated on experience, methodology, experience and personnel qualifications.")
    assert "experience" in terms and "and" not in terms
    f = text_features("Our experience includes 25 projects and a methodology.", pages=2, rfp_terms=terms)
    assert f["pages"] == 2 and 0 < f["rfp_term_coverage"] < 1 and f["numeric_density_per_1000w"] > 0


def _blobs(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centres = np.array([[0, 0, 0], [6, 6, 0], [0, 6, 6]])
    data = np.vstack([c + rng.normal(0, 0.5, (15, 3)) for c in centres])
    return pd.DataFrame(data, columns=["a", "b", "c"], index=[f"P{i:02d}" for i in range(45)])


def test_standardise_pca_and_cluster_selection_on_clear_structure() -> None:
    df = _blobs().assign(constant=1.0)
    z = standardize(df)
    assert "constant" not in z.columns and np.allclose(z.mean(), 0)
    pca = run_pca(z)
    assert np.isclose(pca.explained_variance_ratio.sum(), 1.0)
    sel = select_k(z.to_numpy(), (2, 3, 4, 5))
    assert sel.best_k == 3 and sel.silhouette_by_k[3] > 0.6
    labels = kmeans_labels(z.to_numpy(), 3)
    assert np.array_equal(labels, kmeans_labels(z.to_numpy(), 3))  # deterministic with fixed seed
    assert bootstrap_stability(z.to_numpy(), 3, rounds=20)["mean_ari"] > 0.9
    assert seed_stability(z.to_numpy(), 3, range(5)) > 0.9


def test_parsimony_prefers_smallest_k_within_tolerance() -> None:
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(40, 4))
    sel = select_k(noise, (2, 3, 4, 5, 6), tolerance=1.0)
    assert sel.best_k == 2


def test_group_comparison_and_association() -> None:
    df = _blobs()
    high = pd.Series(df["a"] > 3, index=df.index)
    table = compare_groups(df.assign(constant=1.0), high)
    assert "constant" not in table.index and table.loc["a", "q_value"] < 0.01
    assoc = alignment_association(kmeans_labels(df.to_numpy(), 2), high.to_numpy())
    assert set(assoc) == {"high_rate_by_cluster", "cluster_sizes", "p_value", "test"}


def test_qualitative_stage_checks() -> None:
    assert grouping_coverage(161, {"A": 40, "B": 38}) == {"inputs": 161, "assigned": 78, "coverage": 0.484}
    report = schema_report(RECORDS)
    assert report["core_competencies_not_3"] == 1 and report["non_proposals_scored"] == 1
    audit = keyword_map_audit(RECORDS)
    assert audit["it_via_audit_keyword"] == 1 and audit["it_via_substring_only"] == 1
    assert parse_group_counts("Name A | 22 proposals\nName B & C |  8 proposals") == {"Name A": 22, "Name B & C": 8}


def test_llm_group_chart_states_coverage(tmp_path) -> None:
    from proposal_analytics import visualization as viz

    path = viz.llm_group_counts(
        {"Group A": 5, "Group B": 2},
        {"inputs": 10, "assigned": 7, "coverage": 0.7},
        "competencies",
        tmp_path / "groups.png",
        "Test chart",
    )
    assert path.is_file() and path.stat().st_size > 5000
