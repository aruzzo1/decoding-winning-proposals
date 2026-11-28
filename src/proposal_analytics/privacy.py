"""Public-output safeguards: customer-specific terms, name generalisation, and scanning outputs for private strings.

Customer-specific terms (the issuing jurisdiction and agency) are deliberately NOT written in the code. They are read
from ``data/private/customer_terms.json`` (git-ignored), for example::

    {
      "generalise": [["Exampleland Agency", "[issuing agency]"], ["Exampleland", "[issuing jurisdiction]"]],
      "jurisdiction_keywords": ["exampleland"]
    }

Without that file, no names are generalised and no extra jurisdiction keywords are used.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

from proposal_analytics.config import PRIVATE_DIR

CUSTOMER_TERMS_FILE = PRIVATE_DIR / "customer_terms.json"


@cache
def customer_terms(path: Path = CUSTOMER_TERMS_FILE) -> dict[str, list]:
    """Load private customer-specific terms; empty lists when the file is absent."""
    if not path.is_file():
        return {"generalise": [], "jurisdiction_keywords": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {"generalise": data.get("generalise", []), "jurisdiction_keywords": data.get("jurisdiction_keywords", [])}


def generalise(text: str, replacements: list[list[str]] | None = None) -> str:
    """Replace customer-specific names (longest first, whole words, case-insensitive) with placeholders."""
    pairs = replacements if replacements is not None else customer_terms()["generalise"]
    for term, placeholder in sorted(pairs, key=lambda p: -len(p[0])):
        text = re.sub(rf"\b{re.escape(term)}\b", placeholder, text, flags=re.IGNORECASE)
    return text


def find_private_strings(paths: list[Path], forbidden: list[str]) -> dict[str, list[str]]:
    """Map each file to the forbidden strings (e.g. bidder names) it contains, case-insensitively, as whole words."""
    hits = {}
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="ignore")
        found = [f for f in forbidden if re.search(rf"(?<![A-Za-z0-9]){re.escape(f)}(?![A-Za-z0-9])", text, re.I)]
        if found:
            hits[str(path)] = found
    return hits
