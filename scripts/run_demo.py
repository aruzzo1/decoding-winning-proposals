"""End-to-end demonstration on SYNTHETIC DEMONSTRATION DATA (no private corpus, no API key needed).

Generates fictional proposals and a fictional RFP, then runs ingestion, chunking, RAG retrieval of evaluation
criteria, feature construction, PCA and clustering, and writes figures prefixed ``synthetic_``. The synthetic data
has planted structure; its results demonstrate the mechanics only.

    python scripts/run_demo.py                     # local embedder
    python scripts/run_demo.py --embedder hashing  # no model download
    python scripts/run_demo.py --llm               # also run the original GPT-4 prompts on the synthetic PDFs
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

from proposal_analytics import visualization as viz
from proposal_analytics.clustering import compare_groups
from proposal_analytics.config import FIGURE_DIR, RESULTS_DIR, SYNTHETIC_DIR, SYNTHETIC_RECORDS, Settings
from proposal_analytics.dimensionality import run_pca
from proposal_analytics.document_loader import discover_documents
from proposal_analytics.embeddings import get_embedder, openai_available
from proposal_analytics.pipeline import analyse_features, build_features, index_corpus, run_llm_analysis
from proposal_analytics.retrieval import retrieve
from proposal_analytics.synthetic import SYNTHETIC_LABEL, make_synthetic_corpus

logger = logging.getLogger("demo")


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedder", choices=["local", "hashing", "openai"], default="local")
    parser.add_argument("--llm", action="store_true", help="run the original GPT-4 prompts (needs OPENAI_API_KEY)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    settings = Settings(bootstrap_rounds=100)

    proposal_paths, rfp_path, records = make_synthetic_corpus(SYNTHETIC_DIR)
    SYNTHETIC_RECORDS.write_text(
        json.dumps({"label": SYNTHETIC_LABEL, "records": [r.to_dict() for r in records]}, indent=2), encoding="utf-8"
    )
    docs = discover_documents(proposal_paths[0].parent)
    embedder = get_embedder(args.embedder, settings.embedding_model)
    corpus = index_corpus(docs, [rfp_path], embedder, settings)

    hits = retrieve(corpus.rfp_store, embedder, settings.criteria_query, settings.criteria_k)
    logger.info("RAG: criteria query retrieved %d RFP chunks; top chunk page %d", len(hits), hits[0][0].page)

    if args.llm:
        if not openai_available():
            logger.error("--llm needs OPENAI_API_KEY in .env")
            return 1
        from proposal_analytics.qualitative_analysis import OpenAIChat

        llm_records, groups = run_llm_analysis(docs, corpus, OpenAIChat(settings.chat_model), embedder, settings)
        logger.info(
            "LLM analysis: %d records; theme groups %s",
            len(llm_records),
            {k: len(v) for k, v in groups["themes"].items()},
        )

    features, _info = build_features(corpus, records, embedder, settings)
    high = pd.Series({r.doc_id: r.alignment_score == "High" for r in records})
    analysis = analyse_features(features, high, settings)
    s = analysis.summary
    result = {
        "label": SYNTHETIC_LABEL,
        "documents": len(docs),
        "chunks": sum(len(c) for c in corpus.chunks.values()),
        "rfp_chunks": len(corpus.rfp_chunks),
        "features": list(features.columns),
        **{
            k: s[k]
            for k in (
                "selected_k",
                "silhouette_by_k",
                "cluster_sizes",
                "ward_agreement_ari",
                "bootstrap_stability",
                "pca_explained_variance_ratio",
                "top_drivers",
            )
        },
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "synthetic_demo.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    evr = run_pca(analysis.standardized).explained_variance_ratio
    viz.pca_scatter(
        analysis.pca_scores,
        analysis.labels,
        high.reindex(features.index).to_numpy(),
        list(evr),
        FIGURE_DIR / "synthetic_pca_clusters.png",
        "SYNTHETIC CONTROL (planted types): PCA + K-means",
    )
    viz.profile_heatmap(
        analysis.profiles,
        FIGURE_DIR / "synthetic_cluster_profiles.png",
        "SYNTHETIC CONTROL (planted types): cluster profiles",
    )
    compare_groups(features, high)  # exercised for completeness; synthetic labels are random
    logger.info(
        "Synthetic demo: k=%d, silhouette %.3f; outputs in %s",
        s["selected_k"],
        s["silhouette_by_k"][s["selected_k"]],
        RESULTS_DIR,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
