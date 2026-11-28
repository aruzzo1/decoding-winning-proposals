"""Corpus discovery, document classification and anonymous identifiers.

The original notebook unzipped the archive, rewrote every file and folder name with :func:`clean_name`, renamed the
proposal folder to ``Props54`` and analysed all 54 PDFs in it. Here files are read in place (nothing is renamed), and
each document is classified as a technical proposal or a supporting document: three of the 54 files are not proposals
(a price sheet, a company/service list and a job-title list), yet the original analysed and scored them as proposals.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


def clean_name(name: str) -> str:
    """The original filename normalisation: no spaces around hyphens, remaining spaces become underscores."""
    name = re.sub(r"\s*-\s*", "-", name)
    return name.replace(" ", "_")


_PROPOSAL_PATTERN = re.compile(r"(?i)technical[ _-]*proposal|^MCS\b")


def is_technical_proposal(filename: str) -> bool:
    """True for technical proposals ("... Technical Proposal.pdf" or the two "MCS - ..." responses)."""
    return bool(_PROPOSAL_PATTERN.search(Path(filename).stem))


@dataclass(frozen=True)
class SourceDocument:
    """A PDF in the corpus, with its anonymous identifier."""

    doc_id: str  # anonymous, e.g. "P07" (proposals) or "S02" (supporting documents)
    path: Path
    kind: str  # "proposal" or "supporting"

    @property
    def original_key(self) -> str:
        """The name the original notebook used for this file (cleaned stem), used to join recovered outputs."""
        return Path(clean_name(self.path.name)).stem


def original_sort_key(path: Path) -> str:
    """Order used by the original notebook: ``sorted(os.listdir(...))`` on cleaned names (case-sensitive)."""
    return clean_name(path.name)


def discover_documents(folder: Path) -> list[SourceDocument]:
    """List the PDFs in ``folder`` in the original order and assign anonymous identifiers.

    Raises
    ------
    FileNotFoundError
        If the folder does not exist or contains no PDF.
    """
    if not folder.is_dir():
        raise FileNotFoundError(f"Corpus folder not found: {folder}. See data/README.md.")
    pdfs = sorted(folder.glob("*.pdf"), key=original_sort_key)
    if not pdfs:
        raise FileNotFoundError(f"No PDF files in {folder}")
    docs, n_prop, n_supp = [], 0, 0
    for path in pdfs:
        if is_technical_proposal(path.name):
            n_prop += 1
            docs.append(SourceDocument(f"P{n_prop:02d}", path, "proposal"))
        else:
            n_supp += 1
            docs.append(SourceDocument(f"S{n_supp:02d}", path, "supporting"))
    return docs


def save_id_map(docs: list[SourceDocument], path: Path) -> None:
    """Write the anonymous-ID-to-file mapping. PRIVATE: the target must be git-ignored."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{**asdict(d), "path": d.path.name, "original_key": d.original_key} for d in docs]
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
