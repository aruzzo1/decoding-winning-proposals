"""Reproduce the original results and run the quantitative extension on the PRIVATE corpus.

Needs the authorised corpus in data/private/ (see data/README.md). Writes private intermediates only under
data/private/ and AGGREGATE results and figures to outputs/.

    python scripts/analyze_proposals.py --recover-from "path/to/original_notebook.ipynb"   # first run
    python scripts/analyze_proposals.py                       # later runs reuse the recovered outputs
    python scripts/analyze_proposals.py --rerun-llm           # re-run GPT-4 extraction (OPENAI_API_KEY, cost)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from proposal_analytics import visualization as viz
from proposal_analytics.clustering import compare_groups, parse_group_counts
from proposal_analytics.config import (
    FIGURE_DIR,
    PRIVATE_DIR,
    PRIVATE_FEATURES,
    PRIVATE_ID_MAP,
    PRIVATE_INDEX_DIR,
    PRIVATE_PROPOSALS_DIR,
    PRIVATE_RECOVERED_OUTPUTS,
    PRIVATE_RFP_DIR,
    RESULTS_DIR,
    Settings,
)
from proposal_analytics.dimensionality import run_pca
from proposal_analytics.document_loader import discover_documents, save_id_map
from proposal_analytics.embeddings import get_embedder
from proposal_analytics.evaluation import grouping_coverage, keyword_map_audit, schema_report
from proposal_analytics.feature_engineering import original_competency_table, original_theme_table
from proposal_analytics.pipeline import analyse_features, build_features, index_corpus, load_records, run_llm_analysis
from proposal_analytics.privacy import generalise
from proposal_analytics.recovered_outputs import notebook_cell_text, recover_records

logger = logging.getLogger("analyze")
GROUP_COUNTS = PRIVATE_DIR / "recovered_group_counts.json"
# Cells of the original notebook holding the printed outputs (see docs/methodology.md).
CELL_RECORDS, CELL_THEME_GROUPS, CELL_COMPETENCY_GROUPS = 30, 18, 20


def recover(notebook: Path, docs) -> None:
    """Parse the original notebook's printed outputs into private JSON files."""
    records = recover_records(
        notebook_cell_text(notebook, CELL_RECORDS), {d.original_key: (d.doc_id, d.kind) for d in docs}
    )
    PRIVATE_RECOVERED_OUTPUTS.write_text(json.dumps([r.to_dict() for r in records], indent=2), encoding="utf-8")
    groups = {
        "themes": parse_group_counts(notebook_cell_text(notebook, CELL_THEME_GROUPS)),
        "competencies": parse_group_counts(notebook_cell_text(notebook, CELL_COMPETENCY_GROUPS)),
    }
    GROUP_COUNTS.write_text(json.dumps(groups, indent=2), encoding="utf-8")
    logger.info("Recovered %d records and the original LLM grouping counts", len(records))


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recover-from", type=Path, help="original notebook (.ipynb) to recover GPT-4 outputs from")
    parser.add_argument("--embedder", choices=["local", "openai", "hashing"], default="local")
    parser.add_argument("--rerun-llm", action="store_true", help="re-run the GPT-4 workflow (needs OPENAI_API_KEY)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    settings = Settings()

    try:
        docs = discover_documents(PRIVATE_PROPOSALS_DIR)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    save_id_map(docs, PRIVATE_ID_MAP)
    if args.recover_from:
        recover(args.recover_from, docs)
    if not PRIVATE_RECOVERED_OUTPUTS.is_file():
        logger.error("No recovered outputs. Run once with --recover-from <original notebook>.")
        return 1
    records = load_records(PRIVATE_RECOVERED_OUTPUTS)

    embedder = get_embedder(args.embedder, settings.embedding_model)
    corpus = index_corpus(docs, sorted(PRIVATE_RFP_DIR.glob("*.pdf")), embedder, settings, PRIVATE_INDEX_DIR)

    if args.rerun_llm:
        from proposal_analytics.qualitative_analysis import OpenAIChat

        rerun, groups = run_llm_analysis(docs, corpus, OpenAIChat(settings.chat_model), embedder, settings)
        (PRIVATE_DIR / "rerun_outputs.json").write_text(
            json.dumps({"records": [r.to_dict() for r in rerun], "groups": groups}, indent=2), encoding="utf-8"
        )
        logger.info("Re-run complete: %s", Counter(r.alignment_score for r in rerun))

    # --- ORIGINAL results, reproduced from the recovered GPT-4 outputs ---------------------------------------------
    comp_table, theme_table = original_competency_table(records), original_theme_table(records)
    group_counts = json.loads(GROUP_COUNTS.read_text(encoding="utf-8")) if GROUP_COUNTS.is_file() else {}
    n_themes = sum(bool(r.win_theme) for r in records)
    n_comps = sum(len(r.core_competencies) for r in records)
    original = {
        "documents": dict(Counter(d.kind for d in docs)),
        "chunks_all_documents": sum(len(c) for c in corpus.chunks.values()),
        "pages_all_documents": sum(len(d.pages) for d in corpus.documents.values()),
        "rfp_chunks": len(corpus.rfp_chunks),
        "alignment_score_distribution": dict(Counter(r.alignment_score for r in records)),
        "alignment_by_document_kind": {
            f"{k}:{s}": n for (k, s), n in Counter((r.kind, r.alignment_score) for r in records).items()
        },
        "competency_table": comp_table.to_dict(orient="index"),
        "theme_table": theme_table.to_dict(orient="index"),
        "llm_theme_groups": {generalise(k): v for k, v in group_counts.get("themes", {}).items()},
        "llm_competency_groups": {generalise(k): v for k, v in group_counts.get("competencies", {}).items()},
        "llm_theme_group_coverage": grouping_coverage(n_themes, group_counts.get("themes", {})),
        "llm_competency_group_coverage": grouping_coverage(n_comps, group_counts.get("competencies", {})),
        "schema_report": schema_report(records),
        "keyword_map_audit": keyword_map_audit(records),
        "scanned_documents": sum(d.text_page_fraction < settings.min_text_fraction for d in corpus.documents.values()),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "original_reproduction.json").write_text(json.dumps(original, indent=2), encoding="utf-8")
    viz.score_tables(
        comp_table,
        theme_table,
        FIGURE_DIR / "original_score_tables.png",
        "Original Analysis - Reproduced: keyword categories vs GPT-4 rating (LLM judgement)",
    )
    if original["llm_theme_groups"]:
        viz.llm_group_counts(
            original["llm_theme_groups"],
            original["llm_theme_group_coverage"],
            "win themes",
            FIGURE_DIR / "original_llm_theme_groups.png",
            "Original Analysis - Reproduced: GPT-4 clusters by win theme",
        )
    if original["llm_competency_groups"]:
        viz.llm_group_counts(
            original["llm_competency_groups"],
            original["llm_competency_group_coverage"],
            "core competencies",
            FIGURE_DIR / "original_llm_competency_groups.png",
            "Original Analysis - Reproduced: GPT-4 clusters by core competency",
            colour=viz.ORANGE,
        )

    # --- EXTENSION: quantitative features, PCA, clustering ----------------------------------------------------------
    features, info = build_features(corpus, records, embedder, settings)
    features.to_csv(PRIVATE_FEATURES)  # PRIVATE: per-proposal feature table
    high = pd.Series({r.doc_id: r.alignment_score == "High" for r in records})
    analysis = analyse_features(features, high, settings)
    comparison = compare_groups(features, high)
    summary = {
        **analysis.summary,
        "embedder": args.embedder,
        "feature_build": {
            "included": info["included"],
            "excluded_scanned": len(info["excluded"]),
            "rfp_terms": info["rfp_terms"],
            "criteria_chunks": info["criteria_chunks"],
        },
    }
    (RESULTS_DIR / "extension_analysis.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    comparison.to_csv(RESULTS_DIR / "high_vs_medium_comparison.csv")

    z_high = high.reindex(analysis.standardized.index).to_numpy()
    evr = run_pca(analysis.standardized).explained_variance_ratio
    k = summary["selected_k"]
    viz.pca_scatter(
        analysis.pca_scores,
        analysis.labels,
        z_high,
        list(evr),
        FIGURE_DIR / "pca_clusters.png",
        f"Quantitative Extension: PCA + K-means (k={k}), real corpus; weak, unstable structure",
    )
    viz.silhouette_curve(
        summary["silhouette_by_k"],
        k,
        FIGURE_DIR / "silhouette_by_k.png",
        "Quantitative Extension: silhouette by k (real corpus)",
    )
    viz.profile_heatmap(
        analysis.profiles, FIGURE_DIR / "cluster_profiles.png", "Quantitative Extension: cluster profiles (exploratory)"
    )
    viz.group_comparison(
        comparison,
        FIGURE_DIR / "high_vs_medium_effects.png",
        'Quantitative Extension: "High" vs "Medium" GPT-4 rating (none significant after FDR)',
    )
    viz.correlation_matrix(
        features, FIGURE_DIR / "feature_correlation.png", "Quantitative Extension: feature correlations (Spearman)"
    )
    logger.info(
        "k=%d, silhouette %.3f, bootstrap ARI %.2f; outputs in %s",
        k,
        summary["silhouette_by_k"][k],
        summary["bootstrap_stability"]["mean_ari"],
        RESULTS_DIR,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
