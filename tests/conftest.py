"""Shared fixtures: synthetic corpus (fictional) and a scripted fake LLM."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from proposal_analytics.synthetic import make_synthetic_corpus


@pytest.fixture(scope="session")
def synthetic_corpus(tmp_path_factory: pytest.TempPathFactory):
    """Synthetic proposal PDFs, RFP PDF and stand-in records."""
    return make_synthetic_corpus(tmp_path_factory.mktemp("synthetic"), n=12, seed=3)


class FakeLLM:
    """Returns well-formed JSON for each original prompt type; records prompts."""

    def __init__(self, score: str = "High") -> None:
        self.score = score
        self.prompts: list[str] = []

    def complete(self, prompt: str, temperature: float) -> str:
        self.prompts.append(prompt)
        if "extract the following metadata" in prompt:
            return json.dumps(
                {
                    "summary": "A fictional summary with 12 projects.",
                    "past_performance": ["A", "B", "C"],
                    "core_competencies": ["Management consulting", "Data analytics", "Financial audits"],
                    "win_theme": "Proven experience and innovative delivery",
                }
            )
        if "assessing how well a proposal" in prompt:
            return f'```json\n{{"score": "{self.score}", "justification": "Fictional."}}\n```'
        items = re.findall(r"^- (.+)$", prompt, re.M)
        return json.dumps(
            {"clusters": [{"name": "Group A", "members": items[::2]}, {"name": "Group B", "members": items[1::2]}]}
        )


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


def write_text_pdf(path: Path, pages: list[str]) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_textbox(pymupdf.Rect(40, 40, 560, 780), text, fontsize=10)
    doc.save(path)
    doc.close()
    return path
