"""Recover the original GPT-4 outputs from the saved notebook.

The original stored each proposal's analysis in JSON files inside a Colab session; those files were not kept. Its
"Users' Choice Redeaux" cell, however, printed every field for all 54 documents (summary, past performance, core
competencies, win theme, RFP evaluation score and justification), and that output was saved in the notebook. This
module parses it back into :class:`~proposal_analytics.qualitative_analysis.ProposalRecord` objects so that the
downstream analysis can be reproduced exactly, without re-running (non-deterministic) GPT-4 calls.

Recovery is lossless except for line-wrapping whitespace introduced by ``textwrap`` at 100 characters.

The recovered records contain proposal content and bidder names; they are PRIVATE and written only under
``data/private/``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from proposal_analytics.qualitative_analysis import ProposalRecord

_SECTIONS = ("Summary", "Past Performance", "Core Competencies", "Win Theme", "RFP Evaluation Score", "Justification")
_BLOCK = re.compile(r"\n=+\n\[(\d+)\] (.+?)\n=+\n")


def _unwrap(lines: list[str]) -> str:
    """Join textwrap-wrapped lines; a line ending in a hyphen was broken at that hyphen."""
    text = ""
    for line in (ln.strip() for ln in lines):
        if not line:
            continue
        text = text + line if (not text or text.endswith("-")) else f"{text} {line}"
    return text


def _items(lines: list[str]) -> list[str]:
    """Bulleted list items (``" - "`` prefix, continuation lines indented)."""
    items: list[list[str]] = []
    for line in lines:
        if line.startswith(" - "):
            items.append([line[3:]])
        elif items and line.strip():
            items[-1].append(line)
    return [_unwrap(i) for i in items]


def parse_printed_records(text: str) -> list[tuple[int, str, dict[str, str | list[str]]]]:
    """Parse the printed output into ``(index, original key, fields)`` tuples."""
    parts = _BLOCK.split(text)
    records = []
    for i in range(1, len(parts), 3):
        index, key, body = int(parts[i]), parts[i + 1].strip(), parts[i + 2]
        sections = re.split(r"\n(" + "|".join(map(re.escape, _SECTIONS)) + r"):\n", "\n" + body)
        fields = {sections[j]: sections[j + 1].split("\n") for j in range(1, len(sections) - 1, 2)}
        records.append(
            (
                index,
                key,
                {
                    "summary": _unwrap(fields.get("Summary", [])),
                    "past_performance": _items(fields.get("Past Performance", [])),
                    "core_competencies": _items(fields.get("Core Competencies", [])),
                    "win_theme": _unwrap(fields.get("Win Theme", [])),
                    "score": _unwrap(fields.get("RFP Evaluation Score", [])),
                    "justification": _unwrap(fields.get("Justification", [])),
                },
            )
        )
    return records


def notebook_cell_text(notebook: Path, cell_index: int) -> str:
    """Concatenated text outputs of one notebook cell."""
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    return "".join("".join(o["text"]) for o in nb["cells"][cell_index].get("outputs", []) if "text" in o)


def recover_records(text: str, key_to_id: dict[str, tuple[str, str]]) -> list[ProposalRecord]:
    """Build validated records, replacing original file keys with anonymous IDs.

    Parameters
    ----------
    text
        The printed output of the original "Users' Choice Redeaux" cell.
    key_to_id
        Original cleaned file key -> ``(anonymous id, kind)`` from :func:`proposal_analytics.document_loader`.
    """
    records = []
    for _, key, f in parse_printed_records(text):
        if key not in key_to_id:
            raise KeyError(f"Recovered record {key!r} has no matching corpus document")
        doc_id, kind = key_to_id[key]
        score = f["score"] if f["score"] in ("High", "Medium", "Low") else None
        records.append(
            ProposalRecord(
                doc_id,
                f["summary"],
                f["past_performance"],
                f["core_competencies"],
                f["win_theme"],
                score,
                f["justification"],
                kind,
            ).validate()
        )
    return records
