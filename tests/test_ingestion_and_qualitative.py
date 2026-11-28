"""Document loading, extraction, chunking, prompts, schema validation and recovery of original outputs."""

from __future__ import annotations

from pathlib import Path

import pytest

from proposal_analytics.chunking import chunk_pages
from proposal_analytics.document_loader import clean_name, discover_documents, is_technical_proposal
from proposal_analytics.qualitative_analysis import (
    ALIGNMENT_PROMPT,
    METADATA_PROMPT,
    ProposalRecord,
    SchemaError,
    extract_metadata,
    group_items,
    parse_json_reply,
    score_alignment,
)
from proposal_analytics.recovered_outputs import parse_printed_records, recover_records
from proposal_analytics.text_extraction import ExtractionError, extract_pdf
from tests.conftest import write_text_pdf


def test_clean_name_matches_original_rule() -> None:
    assert clean_name("Acme & Partners - Technical Proposal.pdf") == "Acme_&_Partners-Technical_Proposal.pdf"
    assert clean_name("Example Group -Technical Proposal.pdf") == "Example_Group-Technical_Proposal.pdf"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Acme - Technical Proposal.pdf", True),
        ("Acme Technical Proposal.pdf", True),
        ("MCS - Example Corp .pdf", True),
        ("Pricing Sheet.pdf", False),
        ("Vendor List.pdf", False),
        ("Labor Categories.pdf", False),
    ],
)
def test_proposal_classification(name: str, expected: bool) -> None:
    assert is_technical_proposal(name) is expected


def test_discovery_uses_original_order_and_anonymous_ids(tmp_path: Path) -> None:
    for name in ["beta - Technical Proposal.pdf", "Alpha - Technical Proposal.pdf", "Price Sheet.pdf"]:
        write_text_pdf(tmp_path / name, ["x"])
    docs = discover_documents(tmp_path)
    assert [d.original_key for d in docs] == ["Alpha-Technical_Proposal", "Price_Sheet", "beta-Technical_Proposal"]
    assert [d.doc_id for d in docs] == ["P01", "S01", "P02"]  # case-sensitive sort, as os.listdir+sorted
    with pytest.raises(FileNotFoundError):
        discover_documents(tmp_path / "missing")


def test_extraction_and_scanned_page_fraction(tmp_path: Path) -> None:
    doc = extract_pdf(write_text_pdf(tmp_path / "a.pdf", ["Real text on page one " * 5, ""]))
    assert len(doc.pages) == 2 and doc.text_page_fraction == 0.5
    assert doc.truncated(10) == doc.full_text[:10]
    (tmp_path / "bad.pdf").write_bytes(b"not a pdf")
    with pytest.raises(ExtractionError):
        extract_pdf(tmp_path / "bad.pdf")


def test_character_splitter_keeps_pages_whole_without_blank_lines() -> None:
    # Reproduction note: pypdf text has no "\n\n", so the 500-character splitter yields one chunk per page.
    long_page = "line of proposal text\n" * 60
    chunks = chunk_pages("P01", [long_page, "short"])
    assert [c.page for c in chunks] == [1, 2] and len(chunks[0].text) > 500
    split = chunk_pages("P01", ["para one " * 40 + "\n\n" + "para two " * 40])
    assert len(split) == 2 and split[0].chunk_id == "P01:p1:c0"


def test_original_prompts_are_verbatim() -> None:
    assert "You are an expert government proposal analyst." in METADATA_PROMPT
    assert "Main Win Theme (in 25 words or less)" in METADATA_PROMPT
    assert "You are a tough to medium grader." in ALIGNMENT_PROMPT
    assert ALIGNMENT_PROMPT.format(rfp_criteria="C", proposal_summary="S").count('"score"') == 1


def test_json_reply_parsing_and_schema_validation() -> None:
    assert parse_json_reply('text ```json\n{"a": 1}\n``` text') == {"a": 1}
    with pytest.raises(SchemaError):
        parse_json_reply("no json here")
    with pytest.raises(SchemaError):
        ProposalRecord("P01", "s", "not a list", [], "t").validate()  # type: ignore[arg-type]
    with pytest.raises(SchemaError):
        ProposalRecord("P01", "s", [], [], "t", alignment_score="Excellent").validate()


def test_llm_stages_with_fake_model(fake_llm) -> None:
    record = extract_metadata(fake_llm, "P01", "proposal text")
    assert record.core_competencies[0] == "Management consulting"
    score_alignment(fake_llm, record, "criteria text")
    assert record.alignment_score == "High"
    assert "PROPOSAL SUMMARY:\nA fictional summary" in fake_llm.prompts[-1]  # the LLM summary is what gets scored
    groups = group_items(fake_llm, ["t1", "t2", "t3"], "themes")
    assert groups == {"Group A": ["t1", "t3"], "Group B": ["t2"]}


PRINTED = """Available Proposals:
 0: Alpha-Technical_Proposal

====================================================================================================
[0] Alpha-Technical_Proposal
====================================================================================================

Summary:
Alpha provides consulting with a long-
standing record across 12 agencies.

Past Performance:
 - Project one for an agency
   continued line
 - Project two

Core Competencies:
 - Strategy

Win Theme:
Proven delivery.

RFP Evaluation Score:
High

Justification:
Fully addresses the criteria.
"""


def test_recovery_parser_unwraps_text_and_lists() -> None:
    ((_, key, fields),) = parse_printed_records(PRINTED)
    assert key == "Alpha-Technical_Proposal"
    assert fields["summary"] == "Alpha provides consulting with a long-standing record across 12 agencies."
    assert fields["past_performance"] == ["Project one for an agency continued line", "Project two"]
    records = recover_records(PRINTED, {"Alpha-Technical_Proposal": ("P01", "proposal")})
    assert records[0].doc_id == "P01" and records[0].alignment_score == "High"
    with pytest.raises(KeyError):
        recover_records(PRINTED, {})


def test_model_provenance_and_override(monkeypatch) -> None:
    from proposal_analytics.config import DEFAULT_CHAT_MODEL, HISTORICAL_CHAT_MODEL, Settings

    assert HISTORICAL_CHAT_MODEL == "gpt-4" and DEFAULT_CHAT_MODEL == "gpt-4o"
    monkeypatch.delenv("OPENAI_CHAT_MODEL", raising=False)
    assert Settings().chat_model == "gpt-4o"
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    assert Settings().chat_model == "gpt-4o-mini"
