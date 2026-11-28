"""SOFTWARE VALIDATION: live OpenAI end-to-end run on SYNTHETIC DEMONSTRATION DATA only.

Checks that the current implementation can take synthetic documents through ingestion, OpenAI embedding, retrieval,
the original GPT-4 qualitative prompts, structured (schema-validated) output and quantitative feature conversion.
No historical proposal or RFP is used or sent anywhere. The result is a software check, not a research finding.

Needs OPENAI_API_KEY in the git-ignored .env (never printed or logged). Cost: a few cents.

The historical analysis used ``gpt-4``, which OpenAI has since retired for this workflow (requests return 404). New
runs use the current default, ``gpt-4o`` (override with OPENAI_CHAT_MODEL or --chat-model). This affects only this
software check; the historical results are reproduced from the recovered original GPT-4 outputs.

    python scripts/validate_openai_synthetic.py
    python scripts/validate_openai_synthetic.py --chat-model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys

from proposal_analytics.config import HISTORICAL_CHAT_MODEL, RESULTS_DIR, SYNTHETIC_DIR, Settings
from proposal_analytics.document_loader import discover_documents
from proposal_analytics.embeddings import OpenAIEmbedder, openai_available
from proposal_analytics.feature_engineering import llm_derived_features
from proposal_analytics.pipeline import index_corpus, run_llm_analysis
from proposal_analytics.qualitative_analysis import OpenAIChat
from proposal_analytics.retrieval import retrieve
from proposal_analytics.synthetic import SYNTHETIC_LABEL, make_synthetic_corpus

logger = logging.getLogger("validate_openai")
N_DOCUMENTS = 3


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chat-model", default=None, help="chat model (default: OPENAI_CHAT_MODEL or gpt-4o)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpcore", "openai", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if not openai_available():
        logger.error("OPENAI_API_KEY is not set in .env (see .env.example)")
        return 1
    settings = Settings()
    proposal_paths, rfp_path, _ = make_synthetic_corpus(SYNTHETIC_DIR / "openai_check", n=N_DOCUMENTS)
    docs = discover_documents(proposal_paths[0].parent)
    embedder = OpenAIEmbedder(settings.embedding_model)
    chat_model = args.chat_model or settings.chat_model
    llm = OpenAIChat(chat_model)

    checks: dict[str, bool] = {}
    corpus = index_corpus(docs, [rfp_path], embedder, settings)
    checks["ingestion"] = len(corpus.documents) == N_DOCUMENTS and corpus.rfp_store.count() > 0
    hits = retrieve(corpus.rfp_store, embedder, settings.criteria_query, settings.criteria_k)
    checks["retrieval_returns_criteria_page"] = bool(hits) and "Evaluation criteria" in hits[0][0].text
    records, groups = run_llm_analysis(docs, corpus, llm, embedder, settings)
    checks["llm_structured_output_valid"] = len(records) == N_DOCUMENTS  # every record passed schema validation
    checks["llm_rating_in_scale"] = all(r.alignment_score in ("High", "Medium", "Low") for r in records)
    checks["llm_grouping_returned"] = bool(groups["themes"]) and bool(groups["competencies"])
    features = [llm_derived_features(r) for r in records]
    checks["feature_conversion"] = len(features) == N_DOCUMENTS and all(len(f) == 10 for f in features)

    result = {
        "type": "SOFTWARE VALIDATION - not a research finding",
        "data": SYNTHETIC_LABEL,
        "date": dt.date.today().isoformat(),
        "models": {
            "embedding": settings.embedding_model,
            "chat": chat_model,
            "historical_chat_model": HISTORICAL_CHAT_MODEL,
            "note": "the original gpt-4 is retired by OpenAI (404); validation uses a current model",
        },
        "documents": N_DOCUMENTS,
        "retrieved_rfp_pages": [c.page for c, _ in hits],
        "checks": checks,
        "passed": all(checks.values()),
        "synthetic_llm_outputs": [
            {
                "doc_id": r.doc_id,
                "core_competencies": r.core_competencies,
                "win_theme": r.win_theme,
                "alignment_score": r.alignment_score,
            }
            for r in records
        ],
        "llm_groups": {kind: {name: len(members) for name, members in g.items()} for kind, g in groups.items()},
        "llm_derived_features": features,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "openai_synthetic_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, ok in checks.items():
        logger.info("%-34s %s", name, "PASS" if ok else "FAIL")
    logger.info("Overall: %s", "PASS" if result["passed"] else "FAIL")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
