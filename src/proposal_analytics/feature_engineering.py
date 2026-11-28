"""From qualitative LLM output to quantitative features.

ORIGINAL (reproduced verbatim): keyword maps that turn each free-text core competency and win theme into a category,
then contingency tables of category against the LLM alignment score (High / Medium / Low).

Issues identified during reproducibility reconstruction (kept in the ORIGINAL functions, corrected in the
EXTENSION ones; see ``docs/methodology.md``):

* matching is by substring, so ``"it"`` matches "w-it-h", "qual-it-y", "capabil-it-ies" and ``"pm"`` matches
  "develo-pm-ent", sending many competencies to "IT and Digital Services" or "Project and Program Management";
* ``"audit"`` is mapped to "IT and Digital Services";
* the first matching keyword in dictionary order wins, so the result depends on key order.

EXTENSION (planned in the original notebook's own workflow, implemented in this reconstruction): a numeric feature
matrix per proposal, combining LLM-derived features (category shares, theme indicators, quantified claims) with
deterministic text features (length, numeric density, RFP-term coverage, embedding similarity to RFP criteria).
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from proposal_analytics.config import SCORE_LEVELS
from proposal_analytics.qualitative_analysis import ProposalRecord

# --- ORIGINAL keyword maps (verbatim, including their issues) -----------------------------------------------------

ORIGINAL_COMPETENCY_MAP: dict[str, str] = {
    "management": "Management Consulting",
    "strategy": "Management Consulting",
    "consulting": "Management Consulting",
    "project": "Project and Program Management",
    "program": "Project and Program Management",
    "pm": "Project and Program Management",
    "it": "IT and Digital Services",
    "digital": "IT and Digital Services",
    "cyber": "IT and Digital Services",
    "tech": "IT and Digital Services",
    "audit": "IT and Digital Services",
    "emergency": "Emergency and Risk Management",
    "disaster": "Emergency and Risk Management",
    "resilien": "Emergency and Risk Management",
    "covid": "Emergency and Risk Management",
    "recovery": "Emergency and Risk Management",
}

ORIGINAL_THEME_MAP: dict[str, str] = {
    "experience": "Experience and Expertise",
    "expertise": "Experience and Expertise",
    "track record": "Experience and Expertise",
    "quality": "Quality and Client Satisfaction",
    "satisfaction": "Quality and Client Satisfaction",
    "client": "Quality and Client Satisfaction",
    "innovative": "Innovative and Agile Solutions",
    "agile": "Innovative and Agile Solutions",
    "solution": "Innovative and Agile Solutions",
    "confidential": "Confidential and Proprietary Services",
    "proprietary": "Confidential and Proprietary Services",
    "unique": "Confidential and Proprietary Services",
}


def categorize_original(text: str, mapping: dict[str, str]) -> str:
    """The original rule: first keyword (in dict order) found as a substring, else ``"Other"``."""
    lower = text.lower()
    for keyword, category in mapping.items():
        if keyword in lower:
            return category
    return "Other"


def score_table(pairs: list[tuple[str, str | None]], index_name: str) -> pd.DataFrame:
    """Contingency table of category x alignment score (the original's tabulated outputs), sorted by "High"."""
    counts: dict[str, Counter] = {}
    for category, score in pairs:
        if score in SCORE_LEVELS:
            counts.setdefault(category, Counter())[score] += 1
    df = pd.DataFrame({c: [counts[c][s] for s in SCORE_LEVELS] for c in counts}, index=list(SCORE_LEVELS)).T
    df.index.name = index_name
    return df.sort_values("High", ascending=False, kind="stable")


def original_competency_table(records: list[ProposalRecord]) -> pd.DataFrame:
    """Reproduces "Core Competency Evaluation Table": every competency of every record, original categories."""
    pairs = [
        (categorize_original(c, ORIGINAL_COMPETENCY_MAP), r.alignment_score)
        for r in records
        for c in r.core_competencies
    ]
    return score_table(pairs, "Core Competency")


def original_theme_table(records: list[ProposalRecord]) -> pd.DataFrame:
    """Reproduces "Win Theme Evaluation Table": one normalised theme per record, original categories."""
    pairs = [(categorize_original(r.win_theme, ORIGINAL_THEME_MAP), r.alignment_score) for r in records if r.win_theme]
    return score_table(pairs, "Win Theme")


# --- EXTENSION: corrected categories and numeric features ---------------------------------------------------------

COMPETENCY_CATEGORIES: dict[str, str] = {
    "consulting": r"\b(management|strateg\w*|consult\w*|advisory|organi[sz]ational|process)\b",
    "program_mgmt": r"\b(project|program|portfolio|pmo)\b",
    "it_digital": r"\b(it|information technology|digital|cyber\w*|technolog\w*|software|data|systems?)\b",
    "audit_financial": r"\b(audit\w*|financ\w*|accounting|budget\w*|fiscal)\b",
    "emergency_risk": r"\b(emergency|disaster|resilien\w*|covid|recovery|risk)\b",
}

THEME_CATEGORIES: dict[str, str] = {
    "theme_experience": r"\b(experience\w*|expertise|track record|proven|years)\b",
    "theme_client_quality": r"\b(quality|satisf\w*|client\w*|customer\w*)\b",
    "theme_innovation": r"\b(innovat\w*|agile|novel|proprietary|unique)\b",
    "theme_jurisdiction": r"\b(state|local|statewide|communit\w*)\b",
}

_NUMBER = re.compile(r"\b\d[\d,.]*\b")
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")


def theme_categories() -> dict[str, str]:
    """Theme patterns; the jurisdiction pattern is extended with private customer keywords (see ``privacy.py``)."""
    from proposal_analytics.privacy import customer_terms

    extra = [re.escape(k) for k in customer_terms()["jurisdiction_keywords"]]
    if not extra:
        return dict(THEME_CATEGORIES)
    return {**THEME_CATEGORIES, "theme_jurisdiction": rf"\b(state|local|statewide|communit\w*|{'|'.join(extra)})\b"}


def category_flags(text: str, categories: dict[str, str]) -> dict[str, int]:
    """Word-boundary matches, multi-label (a text may belong to several categories)."""
    return {name: int(bool(re.search(pattern, text, re.IGNORECASE))) for name, pattern in categories.items()}


def llm_derived_features(record: ProposalRecord) -> dict[str, float]:
    """Features computed deterministically from the record's LLM-generated fields."""
    comps = record.core_competencies or [""]
    shares = {
        f"comp_{name}": float(np.mean([category_flags(c, {name: pat})[name] for c in comps]))
        for name, pat in COMPETENCY_CATEGORIES.items()
    }
    claims = " ".join([record.summary, *record.past_performance])
    words = max(1, len(_WORD.findall(claims)))
    return {
        **shares,
        **{k: float(v) for k, v in category_flags(record.win_theme, theme_categories()).items()},
        "quantified_claims_per_100w": 100.0 * len(_NUMBER.findall(claims)) / words,
    }


def text_features(full_text: str, pages: int, rfp_terms: set[str]) -> dict[str, float]:
    """Deterministic features of the source document text."""
    words = _WORD.findall(full_text.lower())
    n = max(1, len(words))
    vocab = set(words)
    return {
        "log_words": float(np.log1p(len(words))),
        "pages": float(pages),
        "numeric_density_per_1000w": 1000.0 * len(_NUMBER.findall(full_text)) / n,
        "rfp_term_coverage": (len(rfp_terms & vocab) / len(rfp_terms)) if rfp_terms else np.nan,
    }


STOPWORDS = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "will",
        "shall",
        "must",
        "have",
        "been",
        "their",
        "which",
        "these",
        "such",
        "other",
        "each",
        "into",
        "than",
        "then",
        "they",
        "them",
        "were",
        "what",
        "when",
        "where",
        "also",
        "only",
        "more",
        "most",
        "must",
        "under",
        "over",
        "upon",
        "being",
        "both",
        "does",
        "done",
        "each",
        "your",
        "about",
        "after",
        "before",
        "during",
        "between",
        "through",
        "within",
        "without",
        "would",
        "could",
        "should",
        "there",
        "here",
        "those",
        "whose",
    ]
)


def rfp_vocabulary(criteria_text: str, top_n: int = 40) -> set[str]:
    """The ``top_n`` most frequent content words (4+ letters, not stopwords) of the retrieved RFP criteria."""
    words = [w for w in _WORD.findall(criteria_text.lower()) if len(w) >= 4 and w not in STOPWORDS]
    return {w for w, _ in Counter(words).most_common(top_n)}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two vectors."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / denom) if denom else np.nan


def build_feature_matrix(rows: list[dict[str, float]], ids: list[str]) -> pd.DataFrame:
    """Assemble per-document feature dicts into a DataFrame indexed by anonymous ID."""
    return pd.DataFrame(rows, index=pd.Index(ids, name="doc_id")).astype(float)
