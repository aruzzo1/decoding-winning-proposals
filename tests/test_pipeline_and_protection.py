"""End-to-end synthetic pipeline, data protection, and (when available) reproduction on the private corpus."""

from __future__ import annotations

import subprocess

import pandas as pd
import pytest

from proposal_analytics.config import (
    PRIVATE_PROPOSALS_DIR,
    PRIVATE_RECOVERED_OUTPUTS,
    PRIVATE_RFP_DIR,
    PROJECT_ROOT,
    Settings,
)
from proposal_analytics.document_loader import discover_documents
from proposal_analytics.embeddings import HashingEmbedder
from proposal_analytics.pipeline import analyse_features, build_features, index_corpus, load_records, run_llm_analysis
from proposal_analytics.privacy import find_private_strings, generalise
from proposal_analytics.retrieval import retrieve, retrieve_criteria
from proposal_analytics.synthetic import SYNTHETIC_LABEL

SETTINGS = Settings(bootstrap_rounds=20)


def _index(synthetic_corpus):
    proposals, rfp, records = synthetic_corpus
    docs = discover_documents(proposals[0].parent)
    return docs, index_corpus(docs, [rfp], HashingEmbedder(), SETTINGS), records


def test_synthetic_data_is_labelled(synthetic_corpus) -> None:
    _, _, records = synthetic_corpus
    assert all(r.alignment_justification.startswith("SYNTHETIC") for r in records)
    _docs, corpus, _ = _index(synthetic_corpus)
    assert all(SYNTHETIC_LABEL in d.pages[0] for d in corpus.documents.values())


def test_retrieval_returns_evaluation_criteria(synthetic_corpus) -> None:
    _, corpus, _ = _index(synthetic_corpus)
    hits = retrieve(corpus.rfp_store, HashingEmbedder(), SETTINGS.criteria_query, 3)
    assert "Evaluation criteria" in hits[0][0].text  # the criteria page ranks first
    assert "past performance" in retrieve_criteria(corpus.rfp_store, HashingEmbedder(), SETTINGS.criteria_query, 2)
    with pytest.raises(ValueError):
        retrieve(corpus.rfp_store, HashingEmbedder(), "  ", 1)


def test_end_to_end_features_and_clustering(synthetic_corpus) -> None:
    _, corpus, records = _index(synthetic_corpus)
    features, info = build_features(corpus, records, HashingEmbedder(), SETTINGS)
    assert info["included"] == len(records) and not features.isna().any().any()
    high = pd.Series({r.doc_id: r.alignment_score == "High" for r in records})
    result = analyse_features(features, high, SETTINGS)
    assert result.summary["selected_k"] in SETTINGS.k_range
    assert sum(result.summary["cluster_sizes"].values()) == len(features)
    assert result.profiles.shape == (result.summary["selected_k"], result.standardized.shape[1])


def test_original_llm_workflow_runs_with_fake_model(synthetic_corpus, fake_llm) -> None:
    docs, corpus, _ = _index(synthetic_corpus)
    records, groups = run_llm_analysis(docs, corpus, fake_llm, HashingEmbedder(), SETTINGS)
    assert len(records) == len(docs) and all(r.alignment_score == "High" for r in records)
    assert set(groups) == {"themes", "competencies"} and "Group A" in groups["themes"]
    extraction_prompt = next(p for p in fake_llm.prompts if "extract the following metadata" in p)
    assert len(extraction_prompt) < SETTINGS.proposal_char_limit + 2000  # proposal text truncated to 10,000 chars


def test_generalise_and_private_string_scan(tmp_path) -> None:
    pairs = [["Exampleland Agency", "[issuing agency]"], ["Exampleland", "[issuing jurisdiction]"]]
    assert generalise("Commitment to Exampleland and the Exampleland Agency", pairs) == (
        "Commitment to [issuing jurisdiction] and the [issuing agency]"
    )
    assert generalise("unchanged text", []) == "unchanged text"
    f = tmp_path / "out.json"
    f.write_text('{"group": "Client Satisfaction", "note": "Acme Corp"}', encoding="utf-8")
    assert find_private_strings([f], ["TSF", "Acme Corp"]) == {str(f): ["Acme Corp"]}  # whole words only


def test_customer_terms_absent_by_default(tmp_path) -> None:
    from proposal_analytics.privacy import customer_terms

    assert customer_terms(tmp_path / "missing.json") == {"generalise": [], "jurisdiction_keywords": []}


@pytest.mark.parametrize(
    "path",
    [
        "data/private/Old RFP/x.pdf",
        "data/private/recovered_v10_outputs.json",
        "data/private/chroma/c.sqlite3",
        "data/private/feature_matrix.csv",
        "Old_RFP_Props.zip",
        "proposal.pdf",
        ".env",
        "outputs/private/x.csv",
    ],
)
def test_private_paths_are_git_ignored(path: str) -> None:
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=PROJECT_ROOT)
    assert result.returncode == 0, f"{path} is not git-ignored"


private = pytest.mark.skipif(
    not (PRIVATE_PROPOSALS_DIR.is_dir() and PRIVATE_RECOVERED_OUTPUTS.is_file()), reason="private corpus not present"
)


@pytest.mark.private
@private
def test_private_corpus_reproduces_original_counts_and_tables() -> None:
    from proposal_analytics.chunking import chunk_pages
    from proposal_analytics.feature_engineering import original_competency_table, original_theme_table
    from proposal_analytics.text_extraction import extract_pdf

    docs = discover_documents(PRIVATE_PROPOSALS_DIR)
    assert len(docs) == 54 and sum(d.kind == "proposal" for d in docs) == 51
    assert sum(len(chunk_pages(d.doc_id, extract_pdf(d.path).pages)) for d in docs) == 1355
    assert sum(len(chunk_pages("R", extract_pdf(p).pages)) for p in PRIVATE_RFP_DIR.glob("*.pdf")) == 152
    records = load_records(PRIVATE_RECOVERED_OUTPUTS)
    comp, theme = original_competency_table(records), original_theme_table(records)
    assert comp.loc["Management Consulting"].tolist() == [12, 63, 0]  # printed in the original notebook
    assert comp.loc["Emergency and Risk Management"].tolist() == [2, 1, 0]
    assert theme.loc["Experience and Expertise"].tolist() == [9, 34, 0]
    assert sum(r.alignment_score == "High" for r in records) == 10


def test_live_openai_validation_refuses_without_key(monkeypatch) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("v", PROJECT_ROOT / "scripts" / "validate_openai_synthetic.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "openai_available", lambda: False)
    monkeypatch.setattr("sys.argv", ["validate_openai_synthetic.py"])
    assert module.main() == 1  # no API call is attempted without a key
