"""Paths and parameters. Defaults reproduce the original notebook unless marked EXTENSION."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# PRIVATE (git-ignored): the original corpus, recovered LLM outputs and anything derived from proposal text.
PRIVATE_DIR = PROJECT_ROOT / "data" / "private"
PRIVATE_PROPOSALS_DIR = PRIVATE_DIR / "Old RFP" / "Old Technical Proposals that Won"
PRIVATE_RFP_DIR = PRIVATE_DIR / "Old RFP" / "Guidance"
PRIVATE_RECOVERED_OUTPUTS = PRIVATE_DIR / "recovered_v10_outputs.json"
PRIVATE_ID_MAP = PRIVATE_DIR / "anonymous_id_map.json"
PRIVATE_FEATURES = PRIVATE_DIR / "feature_matrix.csv"
PRIVATE_INDEX_DIR = PRIVATE_DIR / "chroma"

# PUBLIC: synthetic demonstration data and aggregate outputs.
SYNTHETIC_DIR = PROJECT_ROOT / "data" / "synthetic"
SYNTHETIC_RECORDS = PROJECT_ROOT / "examples" / "synthetic_llm_outputs.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESULTS_DIR = OUTPUT_DIR / "results"

SCORE_LEVELS: tuple[str, ...] = ("High", "Medium", "Low")

#: Model provenance. The ORIGINAL historical analysis (2025) used ``gpt-4``; its outputs are reproduced from the
#: recovered results, not re-run. OpenAI has since retired ``gpt-4`` for this workflow, so new or live runs default
#: to ``gpt-4o`` (the model the original notebook's own connectivity check called). Override with OPENAI_CHAT_MODEL.
HISTORICAL_CHAT_MODEL = "gpt-4"
DEFAULT_CHAT_MODEL = "gpt-4o"


@dataclass(frozen=True)
class Settings:
    """Pipeline parameters."""

    # Chunking: LangChain CharacterTextSplitter(chunk_size=500, chunk_overlap=100), per PDF page.
    chunk_size: int = 500
    chunk_overlap: int = 100
    # Characters of each proposal sent to the metadata-extraction prompt (original: first 10,000).
    proposal_char_limit: int = 10_000
    # Characters of the concatenated RFP guidance sent to the procurement-summary prompt (original: 15,000).
    rfp_char_limit: int = 15_000
    # Retrieval of RFP evaluation criteria: one fixed query, k=5 (original).
    criteria_query: str = "What are the RFP's evaluation criteria?"
    criteria_k: int = 5
    # Models. Historical analysis: HISTORICAL_CHAT_MODEL (gpt-4) at temperature 0.3 for extraction, grouping and
    # scoring, 0.5 for the RFP summary. New/live runs: DEFAULT_CHAT_MODEL (gpt-4o) unless OPENAI_CHAT_MODEL is set;
    # the prompts and temperatures are unchanged.
    chat_model: str = field(default_factory=lambda: os.getenv("OPENAI_CHAT_MODEL", DEFAULT_CHAT_MODEL))
    embedding_model: str = field(default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-ada-002"))
    temperature: float = 0.3
    rfp_summary_temperature: float = 0.5
    # EXTENSION: quantitative analysis.
    random_state: int = 42
    k_range: tuple[int, ...] = (2, 3, 4, 5, 6)
    bootstrap_rounds: int = 200
    min_text_fraction: float = 0.5  # documents with less extractable text are excluded from text features
