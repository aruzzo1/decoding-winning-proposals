"""SYNTHETIC DEMONSTRATION DATA.

Fictional proposals and a fictional RFP, generated deterministically, so that the full pipeline (ingestion,
chunking, retrieval, feature construction, clustering, figures) runs without the private corpus. Firms, clients and
figures are invented. The proposals are built from three archetypes, so the data contains planted structure: results
on it demonstrate the mechanics only and are never findings.

The structured records returned alongside the PDFs stand in for the LLM extraction step; they are generated, not
produced by a model.
"""

from __future__ import annotations

import random
from pathlib import Path

import pymupdf

from proposal_analytics.qualitative_analysis import ProposalRecord

SYNTHETIC_LABEL = "SYNTHETIC DEMONSTRATION DATA - fictional content, not a real proposal"

ARCHETYPES = {
    "advisory": {
        "competencies": [
            "Management consulting",
            "Organizational strategy",
            "Process improvement",
            "Change management advisory",
        ],
        "theme": "Decades of proven experience delivering management consulting for public agencies",
        "sentences": [
            "Our consultants redesign agency processes and organizational structures.",
            "We facilitate strategic planning workshops with agency leadership.",
            "Our change management advisory approach builds stakeholder buy-in.",
        ],
    },
    "technology": {
        "competencies": [
            "IT modernization",
            "Digital transformation",
            "Data analytics platforms",
            "Cybersecurity assessment",
        ],
        "theme": "Innovative, agile technology solutions that modernize citizen services",
        "sentences": [
            "We modernize legacy systems with cloud platforms and agile delivery.",
            "Our data analytics dashboards give leaders real-time performance insight.",
            "Cybersecurity assessments protect sensitive agency data.",
        ],
    },
    "assurance": {
        "competencies": [
            "Financial audits",
            "Performance audits",
            "Budget and fiscal analysis",
            "Internal controls review",
        ],
        "theme": "High-quality, client-focused audit services that ensure accountability",
        "sentences": [
            "Our auditors evaluate internal controls and compliance with fiscal policy.",
            "Performance audits measure program outcomes against statutory goals.",
            "We deliver financial statement audits on time and within budget.",
        ],
    },
}

RFP_TEXT = [
    "SYNTHETIC RFP - Fictional Exampleland Public Services Agency. Request for Proposals for "
    "Management Consulting and Audit Services.",
    "Evaluation criteria. Proposals will be evaluated on: (1) understanding of the agency's needs and the scope of "
    "services; (2) qualifications and experience of the firm and key personnel; (3) relevant past performance with "
    "government clients; (4) the proposed methodology and work plan; (5) ability to provide services across the "
    "jurisdiction.",
    "Scoring. Each criterion is scored by an evaluation committee. Responses must address every criterion. Pricing "
    "is evaluated separately.",
]


def make_synthetic_records(n: int = 18, seed: int = 7) -> list[tuple[ProposalRecord, list[str]]]:
    """Generate ``n`` synthetic records and the page texts of the matching proposals."""
    rng = random.Random(seed)
    names = list(ARCHETYPES)
    out = []
    for i in range(n):
        arch = ARCHETYPES[names[i % len(names)]]
        firm = f"Synthetic Firm {i + 1:02d}"
        comps = rng.sample(arch["competencies"], 3)
        years = rng.randint(8, 40)
        projects = rng.randint(20, 400)
        pages = [
            f"{SYNTHETIC_LABEL}\n{firm} - Technical Proposal\nWin theme: {arch['theme']}.",
            *(
                " ".join(rng.sample(arch["sentences"], len(arch["sentences"])))
                + f" Over {years} years we completed {projects} engagements for {rng.randint(3, 30)} agencies."
                for _ in range(rng.randint(2, 4))
            ),
        ]
        record = ProposalRecord(
            doc_id=f"P{i + 1:02d}",
            summary=f"{firm} proposes {comps[0].lower()} services, citing {years} years and {projects} projects.",
            past_performance=[
                f"Engagement {j + 1} for a fictional agency ({rng.randint(1, 9)} years)" for j in range(3)
            ],
            core_competencies=comps,
            win_theme=arch["theme"],
            alignment_score="High" if rng.random() < 0.25 else "Medium",
            alignment_justification="SYNTHETIC: generated label, not an evaluation.",
        ).validate()
        out.append((record, pages))
    return out


def write_pdf(path: Path, pages: list[str]) -> Path:
    """Write page texts to a simple PDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 560, 780), text, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()
    return path


def make_synthetic_corpus(out_dir: Path, n: int = 18, seed: int = 7) -> tuple[list[Path], Path, list[ProposalRecord]]:
    """Write synthetic proposal PDFs and a synthetic RFP; return their paths and the stand-in records."""
    items = make_synthetic_records(n, seed)
    proposals = [
        write_pdf(out_dir / "proposals" / f"Synthetic Firm {i + 1:02d} - Technical Proposal.pdf", pages)
        for i, (_, pages) in enumerate(items)
    ]
    rfp = write_pdf(out_dir / "rfp" / "Synthetic RFP.pdf", RFP_TEXT)
    return proposals, rfp, [r for r, _ in items]
