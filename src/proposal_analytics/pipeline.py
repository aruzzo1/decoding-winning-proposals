"""End-to-end workflows: ingestion and RAG indexing, original-result reproduction, and the quantitative extension."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from proposal_analytics.chunking import Chunk, chunk_pages
from proposal_analytics.clustering import (
    alignment_association,
    cluster_profiles,
    kmeans_labels,
    select_k,
    top_drivers,
    ward_agreement,
)
from proposal_analytics.config import Settings
from proposal_analytics.dimensionality import run_pca, standardize
from proposal_analytics.document_loader import SourceDocument
from proposal_analytics.embeddings import Embedder
from proposal_analytics.evaluation import (
    bootstrap_stability,
    leave_one_feature_out,
    scaling_sensitivity,
    seed_stability,
)
from proposal_analytics.feature_engineering import (
    build_feature_matrix,
    cosine,
    llm_derived_features,
    rfp_vocabulary,
    text_features,
)
from proposal_analytics.qualitative_analysis import ProposalRecord
from proposal_analytics.retrieval import retrieve
from proposal_analytics.text_extraction import ExtractedDocument, extract_many
from proposal_analytics.vector_store import ChunkStore

logger = logging.getLogger(__name__)


def load_records(path: Path) -> list[ProposalRecord]:
    """Load structured qualitative records (recovered original outputs or synthetic stand-ins)."""
    return [ProposalRecord(**d).validate() for d in json.loads(path.read_text(encoding="utf-8"))]


@dataclass
class IndexedCorpus:
    """Extracted documents, their chunks and the RFP collection."""

    documents: dict[str, ExtractedDocument]  # doc_id -> text
    chunks: dict[str, list[Chunk]]  # doc_id -> chunks
    rfp_store: ChunkStore
    rfp_chunks: list[Chunk]


def index_corpus(
    proposals: list[SourceDocument],
    rfp_paths: list[Path],
    embedder: Embedder,
    settings: Settings,
    persist_dir: Path | None = None,
) -> IndexedCorpus:
    """Extract and chunk proposals and RFP documents; embed the RFP chunks into a Chroma collection."""
    extracted = extract_many([d.path for d in proposals])
    documents = {d.doc_id: extracted[d.path] for d in proposals if d.path in extracted}
    chunks = {i: chunk_pages(i, doc.pages, settings.chunk_size, settings.chunk_overlap) for i, doc in documents.items()}
    rfp_docs = extract_many(rfp_paths)
    rfp_chunks = [
        c
        for n, path in enumerate(sorted(rfp_docs, key=lambda p: p.name), start=1)
        for c in chunk_pages(f"R{n:02d}", rfp_docs[path].pages, settings.chunk_size, settings.chunk_overlap)
    ]
    store = ChunkStore("rfp", embedder.name, persist_dir)
    store.reset()
    store.add(rfp_chunks, embedder.embed([c.text for c in rfp_chunks]))
    logger.info(
        "Indexed %d proposals (%d chunks) and %d RFP chunks",
        len(documents),
        sum(map(len, chunks.values())),
        len(rfp_chunks),
    )
    return IndexedCorpus(documents, chunks, store, rfp_chunks)


def build_features(
    corpus: IndexedCorpus, records: list[ProposalRecord], embedder: Embedder, settings: Settings
) -> tuple[pd.DataFrame, dict[str, object]]:
    """EXTENSION: numeric feature matrix for proposals with enough extractable text.

    Returns the matrix and a summary of which documents were excluded and why.
    """
    hits = retrieve(corpus.rfp_store, embedder, settings.criteria_query, settings.criteria_k)
    criteria_text = "\n".join(c.text for c, _ in hits)
    criteria_vec = np.mean(np.asarray(embedder.embed([c.text for c, _ in hits])), axis=0)
    terms = rfp_vocabulary(criteria_text)

    by_id = {r.doc_id: r for r in records}
    rows, ids, excluded = [], [], {}
    for doc_id, doc in corpus.documents.items():
        record = by_id.get(doc_id)
        if record is None or record.kind != "proposal":
            continue
        if doc.text_page_fraction < settings.min_text_fraction:
            excluded[doc_id] = f"text layer on {doc.text_page_fraction:.0%} of pages (scanned)"
            continue
        chunk_texts = [c.text for c in corpus.chunks[doc_id] if c.text.strip()]
        doc_vec = np.mean(np.asarray(embedder.embed(chunk_texts)), axis=0)
        rows.append(
            {
                **llm_derived_features(record),
                **text_features(doc.full_text, len(doc.pages), terms),
                "rfp_semantic_similarity": cosine(doc_vec, criteria_vec),
            }
        )
        ids.append(doc_id)
    info = {"included": len(ids), "excluded": excluded, "rfp_terms": len(terms), "criteria_chunks": len(hits)}
    return build_feature_matrix(rows, ids), info


@dataclass
class ClusterAnalysis:
    """Results of the EXTENSION quantitative analysis (aggregate values only)."""

    standardized: pd.DataFrame
    labels: np.ndarray
    summary: dict[str, object]
    pca_scores: pd.DataFrame
    pca_loadings: pd.DataFrame
    profiles: pd.DataFrame


def analyse_features(features: pd.DataFrame, high: pd.Series, settings: Settings) -> ClusterAnalysis:
    """Standardise, run PCA, select k by silhouette, cluster, profile, and validate the clusters."""
    z = standardize(features)
    X = z.to_numpy()
    pca = run_pca(z, random_state=settings.random_state)
    selection = select_k(X, settings.k_range, settings.random_state)
    k = selection.best_k
    labels = kmeans_labels(X, k, settings.random_state)
    profiles = cluster_profiles(z, labels)
    summary = {
        "n_documents": len(z),
        "n_features": z.shape[1],
        "pca_explained_variance_ratio": [round(float(v), 3) for v in pca.explained_variance_ratio[:5]],
        "pca_cumulative_3": round(float(pca.explained_variance_ratio[:3].sum()), 3),
        "silhouette_by_k": {int(kk): round(v, 3) for kk, v in selection.silhouette_by_k.items()},
        "selected_k": k,
        "cluster_sizes": {int(c): int((labels == c).sum()) for c in sorted(set(labels))},
        "ward_agreement_ari": round(ward_agreement(X, labels), 3),
        "bootstrap_stability": bootstrap_stability(X, k, settings.bootstrap_rounds, settings.random_state),
        "seed_stability_min_ari": seed_stability(X, k),
        "scaling_sensitivity_ari": scaling_sensitivity(features[z.columns], k, settings.random_state),
        "leave_one_feature_out_ari": leave_one_feature_out(z, k, settings.random_state),
        "top_drivers": top_drivers(profiles),
        "alignment_association": alignment_association(labels, high.reindex(z.index).to_numpy()),
        "pc1_top_loadings": pca.loadings["PC1"].abs().sort_values(ascending=False).head(5).round(3).to_dict(),
        "pc2_top_loadings": pca.loadings["PC2"].abs().sort_values(ascending=False).head(5).round(3).to_dict(),
    }
    return ClusterAnalysis(z, labels, summary, pca.scores, pca.loadings, profiles)


def run_llm_analysis(
    proposals: list[SourceDocument], corpus: IndexedCorpus, llm, embedder: Embedder, settings: Settings
) -> tuple[list[ProposalRecord], dict[str, dict[str, list[str]]]]:
    """Re-run the original qualitative workflow with a chat model (GPT-4 originally).

    Stage 1 extracts metadata from the first ``proposal_char_limit`` characters of every document; stage 5 rates
    each LLM summary against the RFP criteria retrieved once with the fixed query; stage 2 groups win themes and
    competencies. Failures are logged and skipped, as in the original loop.
    """
    from proposal_analytics.qualitative_analysis import SchemaError, extract_metadata, group_items, score_alignment
    from proposal_analytics.retrieval import retrieve_criteria

    criteria = retrieve_criteria(corpus.rfp_store, embedder, settings.criteria_query, settings.criteria_k)
    records = []
    for doc in proposals:
        text = corpus.documents.get(doc.doc_id)
        if text is None:
            continue
        try:
            record = extract_metadata(
                llm, doc.doc_id, text.truncated(settings.proposal_char_limit), settings.temperature
            )
            record.kind = doc.kind
            score_alignment(llm, record, criteria, settings.temperature)
            records.append(record)
        except SchemaError as exc:
            logger.warning("Skipping %s: %s", doc.doc_id, exc)
    groups = {
        "themes": group_items(llm, [r.win_theme for r in records if r.win_theme], "themes", settings.temperature),
        "competencies": group_items(
            llm, [c for r in records for c in r.core_competencies], "competencies", settings.temperature
        ),
    }
    return records, groups
