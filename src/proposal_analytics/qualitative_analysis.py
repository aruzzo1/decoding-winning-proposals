"""LLM-based qualitative analysis: the original six prompts, verbatim, and schema validation of their outputs.

Original stages (historical model ``gpt-4``; new runs default to ``gpt-4o``, see ``config.DEFAULT_CHAT_MODEL``):

1. :data:`METADATA_PROMPT` (temperature 0.3): from the first 10,000 characters of each PDF, extract a summary, top-3
   past performances, top-3 core competencies and a main win theme, as strict JSON.
2. :data:`WIN_THEME_GROUPING_PROMPT` / :data:`COMPETENCY_GROUPING_PROMPT` (0.3): the LLM groups all win themes
   (3-4 groups) or all competencies (3-4 groups) and assigns members. This is the original's "clustering".
3. :data:`SUMMARY_OF_SUMMARIES_PROMPT` + :data:`EXECUTIVE_SUMMARY_PROMPT` (0.3): a cross-proposal synthesis.
4. :data:`RFP_BLUEPRINT_PROMPT` (0.5): an "evaluation blueprint" from the first 15,000 characters of the RFP files.
5. :data:`ALIGNMENT_PROMPT` (0.3): each proposal's *LLM summary* is rated High / Medium / Low against the retrieved
   RFP criteria, with a justification.

Every rating and grouping here is an LLM judgement, not a measurement; see ``docs/methodology.md``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from proposal_analytics.config import DEFAULT_CHAT_MODEL, SCORE_LEVELS

METADATA_PROMPT = """
You are an expert government proposal analyst. Given the following proposal text, extract the following metadata:

1. Summary (in 300 words or less)
2. Top 3 Past Performances
3. Top 3 Claimed Core Competencies
4. Main Win Theme (in 25 words or less)

Respond in the following strict JSON format:
{{
  "summary": "...",
  "past_performance": ["...", "...", "..."],
  "core_competencies": ["...", "...", "..."],
  "win_theme": "..."
}}

Proposal Text:
{proposal_text}
"""

WIN_THEME_GROUPING_PROMPT = """
You are a strategic proposal analyst. Given a list of win themes, your job is to:

1. Group them into 3 to 4 common categories.
2. Label each cluster with a short descriptive name (e.g., "Agile Delivery", "Proven Leadership").
3. Assign each original win theme to one of the clusters.
4. Output in this exact format (as JSON):

{{
  "clusters": [
    {{
      "name": "Cluster A Name",
      "members": ["win theme 1", "win theme 2", ...]
    }},
    ...
  ]
}}

Themes:
{themes}
"""

COMPETENCY_GROUPING_PROMPT = """
You are a government proposal analyst. Given a list of proposal core competencies, do the following:

1. Group them into 3 to 4 high-level clusters (e.g., "Program Management", "IT Services", etc.).
2. Name each cluster concisely.
3. Assign each original competency to one of the clusters.
4. Respond in this exact format (JSON):

{{
  "clusters": [
    {{
      "name": "Cluster A Name",
      "members": ["competency 1", "competency 2", ...]
    }},
    ...
  ]
}}

Competencies:
{competencies}
"""

SUMMARY_OF_SUMMARIES_PROMPT = """
You are an expert summarizer. Given the list of proposal summaries below, write one concise
summary of no more than 300 words capturing common themes.

Summaries:
{summaries}
"""

EXECUTIVE_SUMMARY_PROMPT = """
You are a government contracting strategist. Based on the provided data across 54 proposals, write
a comprehensive executive summary (≤ 1000 words). Format the output to wrap at 100 characters max
per line. Include these sections:

- MAJOR WIN THEMES
- COMMON CORE COMPETENCIES
- TYPICAL PAST PERFORMANCES
- KEY DIFFERENTIATORS

DATA:
{compiled_data}
"""

RFP_BLUEPRINT_PROMPT = """
You are a government procurement analyst preparing an evaluation guide. Based on the full RFP
and addendums below, write a 1000-word executive summary titled:

"Evaluation Blueprint: What the Issuer Wants and How to Win"

Break the summary into the following sections:

1. Objectives of the Procurement
2. Critical Elements the Issuer Seeks
3. What a Winning Proposal Looks Like

Ensure every line is wrapped to no more than 100 characters. Be precise and strategic. Do not simply regurgitate procurement rules; the purpose is to give bidders creative guidance on how to begin to construct a winning proposal.

RFP TEXT:
{rfp_text}
"""  # noqa: E501

ALIGNMENT_PROMPT = """
You are an evaluator assessing how well a proposal addresses an RFP's evaluation criteria. You are a tough to medium grader.

RFP CRITERIA:
{rfp_criteria}

PROPOSAL SUMMARY:
{proposal_summary}

Scoring Guidance:
- "High" = Fully addresses criteria with clear strengths
- "Medium" = Adequately addresses criteria
- "Low" = Minimally addresses criteria

Respond ONLY in the following strict JSON format:
{{
  "score": "High" | "Medium" | "Low",
  "justification": "<1–3 sentence explanation (≤ 100 words)>"
}}
"""  # noqa: E501


class ChatModel(Protocol):
    """Anything that turns a prompt into text (OpenAI client or a test double)."""

    def complete(self, prompt: str, temperature: float) -> str:
        """Return the model's reply."""
        ...


class OpenAIChat:
    """OpenAI chat completion, one user message per call (as LangChain's ``LLMChain.run`` sent).

    ``model`` defaults to the current runnable default (``gpt-4o``); the historical analysis used ``gpt-4``.
    """

    def __init__(self, model: str = DEFAULT_CHAT_MODEL) -> None:
        from proposal_analytics.embeddings import openai_client

        self.model, self._client = model, openai_client()

    def complete(self, prompt: str, temperature: float) -> str:
        """Send ``prompt`` and return the reply text."""
        r = self._client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}], temperature=temperature
        )
        return (r.choices[0].message.content or "").strip()


class SchemaError(ValueError):
    """Raised when an LLM reply does not match the expected structure."""


def parse_json_reply(reply: str) -> dict[str, Any]:
    """Parse a JSON object from an LLM reply, tolerating code fences and surrounding text."""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    if not match:
        raise SchemaError("No JSON object in reply")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise SchemaError(f"Invalid JSON: {exc}") from exc


@dataclass
class ProposalRecord:
    """Structured qualitative analysis of one document (the original's per-proposal JSON)."""

    doc_id: str
    summary: str
    past_performance: list[str]
    core_competencies: list[str]
    win_theme: str
    alignment_score: str | None = None  # "High" | "Medium" | "Low" (LLM judgement)
    alignment_justification: str = ""
    kind: str = "proposal"
    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> ProposalRecord:
        """Check types and values; raises :class:`SchemaError`."""
        if not isinstance(self.summary, str) or not isinstance(self.win_theme, str):
            raise SchemaError(f"{self.doc_id}: summary and win_theme must be strings")
        for name in ("past_performance", "core_competencies"):
            value = getattr(self, name)
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise SchemaError(f"{self.doc_id}: {name} must be a list of strings")
        if self.alignment_score is not None and self.alignment_score not in SCORE_LEVELS:
            raise SchemaError(f"{self.doc_id}: alignment_score must be one of {SCORE_LEVELS}")
        return self

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form."""
        return asdict(self)


def extract_metadata(llm: ChatModel, doc_id: str, proposal_text: str, temperature: float = 0.3) -> ProposalRecord:
    """Stage 1: summary, past performance, core competencies and win theme for one proposal."""
    data = parse_json_reply(llm.complete(METADATA_PROMPT.format(proposal_text=proposal_text), temperature))
    return ProposalRecord(
        doc_id=doc_id,
        summary=data.get("summary", ""),
        past_performance=list(data.get("past_performance", [])),
        core_competencies=list(data.get("core_competencies", [])),
        win_theme=data.get("win_theme", ""),
    ).validate()


def score_alignment(llm: ChatModel, record: ProposalRecord, rfp_criteria: str, temperature: float = 0.3) -> None:
    """Stage 5: rate the record's LLM summary against the RFP criteria (in place)."""
    data = parse_json_reply(
        llm.complete(ALIGNMENT_PROMPT.format(rfp_criteria=rfp_criteria, proposal_summary=record.summary), temperature)
    )
    record.alignment_score = data.get("score")
    record.alignment_justification = data.get("justification", "")
    record.validate()


def group_items(llm: ChatModel, items: list[str], kind: str, temperature: float = 0.3) -> dict[str, list[str]]:
    """Stage 2: LLM grouping of win themes (``kind="themes"``) or competencies (``kind="competencies"``).

    Returns ``{group name: members}``. Members are whatever strings the model returned; they need not match the
    inputs, and inputs can be omitted (see :func:`proposal_analytics.evaluation.grouping_coverage`).
    """
    template = WIN_THEME_GROUPING_PROMPT if kind == "themes" else COMPETENCY_GROUPING_PROMPT
    listing = "\n".join(f"- {item}" for item in items)
    data = parse_json_reply(llm.complete(template.format(**{kind: listing}), temperature))
    clusters = data.get("clusters")
    if not isinstance(clusters, list):
        raise SchemaError("Grouping reply has no 'clusters' list")
    return {str(c.get("name", "")): [str(m) for m in c.get("members", [])] for c in clusters}
