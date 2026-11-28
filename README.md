# Decoding Winning Proposals

### From Qualitative RAG Analysis to Quantitative Pattern Discovery

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Lint: ruff](https://img.shields.io/badge/lint-ruff-informational)

> **PORTFOLIO TAKEAWAY:** From qualitative AI analysis to quantitative hypothesis testing of what winning proposals
> have in common.

Decoding Winning Proposals explores whether qualitative insights generated from successful proposals can be
operationalized as quantitative variables and subjected to statistical and machine-learning analysis. The project
combines RAG, LLM-based qualitative extraction, feature engineering, dimensionality reduction, clustering, stability
analysis and hypothesis testing to distinguish apparent patterns from reproducible structure.

**This is not simply a RAG project.** Its distinguishing contribution is the analytical transition:

```text
unstructured proposals
  → RAG / LLM qualitative analysis
  → structured characteristics
  → quantitative feature vectors
  → PCA / clustering / statistical analysis
  → hypothesis testing and interpretation
```

## Overview

The project has two layers, kept separate throughout the code, documentation and figures:

| | **Original Analysis — Reproduced** | **Quantitative Extension — New Analysis** |
|---|---|---|
| What | RFP criteria retrieval; GPT-4 extraction of summaries, past performance, core competencies and win themes; GPT-4 High / Medium / Low ratings; GPT-generated grouping; keyword-category comparisons | Structured feature engineering; standardisation; PCA; K-means; silhouette analysis; cluster stability (bootstrap, seeds, scaling, Ward agreement); statistical comparison with multiple-testing correction; a synthetic control |
| When | 2025 notebook | This reconstruction (a post-hoc quantitative extension and reproducibility analysis) |
| Status | Reproduced exactly from the recovered GPT-4 outputs | New; implements an analytical direction contemplated in the original work but not completed there |

The original implementation did **not** perform numerical feature engineering, PCA, K-means or statistical cluster
validation; those are part of the extension only.

The corpus is **51 winning technical proposals** (plus 3 supporting documents) from a **public-sector procurement
for management consulting and audit services**, and the procurement's RFP with its addenda. The documents are private
and de-identified; this repository contains code, methodology, aggregate results and synthetic demonstration data.

## Business / Research Problem

Proposal evaluation is criterion-based, human and mostly opaque: winners learn that they won, rarely why. Past
winning proposals are the best available evidence of what a customer rewards, but they are long (16-55 pages here),
inconsistently structured, and few. Reviewing them by hand produces impressions, not measurements.

> Can qualitative characteristics extracted from winning proposals with RAG and an LLM be turned into quantitative
> features that show (a) what winners have in common, (b) whether winners fall into stable types, and (c) whether
> any characteristic separates proposals an LLM rated "High" from those it rated "Medium"?

Part (c) tests the "good vs. great" hypothesis; it is a hypothesis, not a demonstrated result. See
[`docs/research_question.md`](docs/research_question.md).

## Why RAG Alone Is Not Enough

RAG answers "what does this proposal say about X?". It does not answer "how often do winners do X?", "do winners fall
into types?" or "is X associated with a stronger rating beyond chance?". A qualitative LLM synthesis also hides its own
gaps: in the original analysis, GPT-4's grouping of core competencies silently assigned only **78 of 161** inputs to
any group. Counting, clustering and testing need structured features, and they make such gaps visible.

## Analytical Hypothesis

If winning proposals share measurable characteristics, and if they differ in systematic ways, then features derived
from LLM-extracted characteristics and from the text should (1) show clear commonalities, (2) form stable clusters,
and (3) differ between LLM-"High" and LLM-"Medium" proposals beyond what chance and multiple testing explain. The
analysis is exploratory and non-causal; every proposal in the corpus won.

## Architecture

```mermaid
flowchart LR
    A[Proposal + RFP PDFs<br/>private] --> B[Text extraction<br/>+ chunking]
    B --> C[(Chroma<br/>RFP index)]
    C -->|evaluation criteria| D[GPT-4 qualitative analysis<br/>ORIGINAL]
    B --> D
    D --> E[Structured records<br/>recovered exactly]
    E --> F[Category x rating tables<br/>ORIGINAL - REPRODUCED]
    E --> G[15 numeric features<br/>EXTENSION]
    B --> G
    C --> G
    G --> H[Standardise · PCA · K-means<br/>stability · tests  EXTENSION]
    S[Synthetic control<br/>planted types] --> H
    F & H --> J[Aggregate results<br/>+ anonymous figures]
```

Details: [`docs/architecture.md`](docs/architecture.md).

## Proposal Corpus

| | Count |
|---|---|
| Documents in the "won" folder | 54 |
| Technical proposals | 51 (48 with a usable text layer) |
| Supporting documents analysed as proposals by the original (price sheet, company list, labour-category list) | 3 |
| Pages / chunks (original chunking) | 1,527 / 1,355 |
| RFP documents (solicitation, addenda, Q&A addenda) / chunks | 9 / 152 |

Bidders appear only as anonymous IDs; the issuing jurisdiction and agency are not identified. Policy:
[`data/README.md`](data/README.md).

## RAG and Qualitative Analysis

**Original Analysis — Reproduced.** The original workflow, with its prompts kept verbatim
([`docs/methodology.md`](docs/methodology.md)):

1. **Index.** PDFs are split per page (`CharacterTextSplitter`, 500/100) and embedded (OpenAI) into Chroma.
2. **Retrieve.** The query *"What are the RFP's evaluation criteria?"* retrieves five RFP chunks.
3. **Extract.** GPT-4 reads the first 10,000 characters of each proposal and returns strict JSON: summary, top-3
   past performances, top-3 core competencies, main win theme.
4. **Rate.** GPT-4 rates each summary **High / Medium / Low** against the retrieved criteria.
5. **Group.** GPT-4 groups all win themes and all competencies into 3-4 named groups.

The ratings and all extracted characteristics are **LLM-generated judgements**, not evaluator scores.

**Models.**

| | Model | Notes |
|---|---|---|
| Historical analysis (2025, all original results) | `gpt-4` | Outputs recovered exactly; not re-run. `gpt-4` has since been retired for this workflow. |
| Current default for new, reproducibility and demo runs | `gpt-4o` | Same prompts and temperatures; override with `OPENAI_CHAT_MODEL` in `.env`. Outputs from a different model are new results, not reproductions. |
| Embeddings | `text-embedding-ada-002` (OpenAI) or local `all-MiniLM-L6-v2` | Override with `OPENAI_EMBEDDING_MODEL`. |

## From Qualitative Evidence to Quantitative Features

**Quantitative Extension.**

| Qualitative output (LLM) | Quantitative feature |
|---|---|
| "Management consulting", "Performance audits", "IT modernization" | shares of competencies by category (consulting, program management, IT/digital, audit/financial, emergency/risk) |
| "Decades of proven experience serving public-sector agencies" | theme indicators (experience, client/quality, innovation, jurisdiction) |
| LLM summary and past performance with figures | quantified claims per 100 words |
| Proposal text vs retrieved criteria (RAG) | RFP-term coverage, embedding similarity to the criteria |
| Proposal text | length, pages, numeric density |
| GPT-4 alignment rating | binary outcome "High" (kept out of the clustering inputs) |

## Feature Engineering

15 features per proposal in four groups: **competency emphasis** (5 shares), **win-theme positioning** (4
indicators), **substantiation** (quantified claims, numeric density) and **length / RFP alignment** (log words,
pages, RFP-term coverage, semantic similarity). Ten are computed deterministically from LLM-generated fields; five
from the source text and RFP. Each is defined in [`docs/feature_dictionary.md`](docs/feature_dictionary.md). The
original keyword maps are reproduced as they were for the original tables; the extension uses corrected
word-boundary rules.

## Clustering and Pattern Discovery

**Quantitative Extension.** The questions move from *"What does this proposal say?"* to *"What measurable
characteristics recur across successful proposals?"* to *"Do those characteristics form stable types, or separate
LLM-'High' from LLM-'Medium' proposals?"*

1. Standardise the 15 features; PCA.
2. K-means for k = 2-6; choose k by silhouette, preferring the smallest k within 0.01 of the best.
3. Check stability: Ward agreement, 200 bootstrap resamples, 20 seeds, min-max vs z-score scaling,
   leave-one-feature-out.
4. Test cluster vs LLM rating (Fisher's exact) and each feature, "High" vs "Medium" (Mann-Whitney U, rank-biserial
   effect size, Benjamini-Hochberg correction).
5. Run the identical pipeline on a **synthetic control** with deliberately planted types.

## Results

### Original Analysis — Reproduced

*Observed results; the ratings and groupings are LLM-generated judgements.*

* GPT-4 rated **10 documents High, 44 Medium, 0 Low** (including the 3 supporting documents, all rated Medium).
* **Qualitative commonalities:** 43 of 54 win themes fall in the original "Experience and Expertise" category, and
  management consulting is by far the most common competency category (75 of 161 competencies).
* **GPT-4 clusters by win theme** (LLM-generated grouping): *Extensive Experience & Proven Track Record* 22,
  *High-Quality & Client-Focused Services* 14, *Specialized Expertise & Innovative Approach* 9, *Deep Understanding &
  Commitment to [issuing jurisdiction]* 8. GPT-4 assigned 53 of 54 win themes.
* **GPT-4 clusters by core competency** (LLM-generated grouping): *Management Consulting and Strategy* 37, *Project and
  Program Management* 15, *IT and Digital Services* 10, *Audit and Financial Services* 9, *Emergency and Disaster
  Management* 7. GPT-4 assigned only **78 of 161** competencies; the original chart did not show that the rest were
  dropped, and the reproduced chart states it.

These charts restate what GPT-4 grouped; they are descriptive, not statistical clusters, and they echo the
commonality seen in the keyword tables: experience-led positioning and management-consulting offers dominate.

| GPT-4 clusters by win theme | GPT-4 clusters by core competency |
|---|---|
| ![Win-theme clusters](outputs/figures/original_llm_theme_groups.png) | ![Core-competency clusters](outputs/figures/original_llm_competency_groups.png) |

![Original Analysis — Reproduced: keyword categories](outputs/figures/original_score_tables.png)

### Quantitative Extension — real corpus (48 proposals, 15 features)

*Statistical results, followed by an exploratory interpretation.*

* **Cluster structure is weak.** Silhouette scores are 0.10-0.12 for every k from 2 to 6 (values below 0.25 are
  conventionally read as no substantial structure).
* **The selected two-cluster split is unstable.** Mean bootstrap ARI 0.39 (5th percentile -0.05); agreement with
  Ward clustering 0.37; minimum agreement across seeds 0.43; agreement between scaling choices 0.43.
* **Clusters do not track the LLM rating:** 21% LLM-"High" in each cluster (Fisher p = 1.0).
* **High vs. Medium is not robustly separated.** No feature reaches q < 0.05 after Benjamini-Hochberg correction.
  The largest nominal differences are document length (rank-biserial 0.53, p = 0.011, q = 0.16) and the share of
  IT/digital competencies (0.38, p = 0.022, q = 0.17); they are leads for future work, not findings.

| PCA with K-means (anonymous points) | Silhouette by k |
|---|---|
| ![PCA](outputs/figures/pca_clusters.png) | ![Silhouette](outputs/figures/silhouette_by_k.png) |

| Cluster profiles (exploratory) | "High" vs "Medium" effect sizes |
|---|---|
| ![Profiles](outputs/figures/cluster_profiles.png) | ![Effects](outputs/figures/high_vs_medium_effects.png) |

### Synthetic control

*A software and method control, not a finding about proposals.*

The same pipeline, run on 18 fictional proposals generated from three deliberately planted archetypes, recovers
substantially stronger structure: silhouette 0.59-0.60 for k = 3-4, Ward agreement 1.0, mean bootstrap ARI 0.83.
The weak real-data result therefore cannot simply be attributed to a pipeline that is incapable of finding
clusters. The comparison shows only that the method can detect clear planted structure; it does not show what
structure, if any, a larger or different proposal corpus would have.

| Synthetic control: PCA with K-means | Synthetic control: cluster profiles |
|---|---|
| ![Synthetic PCA](outputs/figures/synthetic_pca_clusters.png) | ![Synthetic profiles](outputs/figures/synthetic_cluster_profiles.png) |

### Interpretation

Qualitative commonalities among the successful proposals were identified, converted into measurable features, and
tested for stable latent types and for differences between LLM-"High" and LLM-"Medium" proposals.

**The quantitative extension found limited evidence for stable latent proposal types in this corpus. Synthetic
controls demonstrated that the pipeline was capable of identifying meaningful structure when such structure was
present.**

Failing to confirm a hypothesised pattern is itself informative: what these winners share is much clearer than how
they differ, and with 48 proposals from one procurement, all winners, and an LLM-generated rating as the only quality
signal, the data support description of commonalities, not a typology or a "good vs. great" recipe.

## Evaluation

[`docs/evaluation.md`](docs/evaluation.md) separates three questions (post-hoc quantitative extension and
reproducibility analysis):

* **A. RAG and qualitative stage:** schema conformance (54/54 parsed; 6 with irregular list lengths), LLM grouping
  coverage (themes 98%, competencies 48%), keyword-rule audit, retrieval behaviour.
* **B. Quantitative stage:** PCA variance, silhouette, stability, sensitivity, multiple-testing correction, and the
  synthetic control.
* **C. Reproducibility and software validation:** exact reproduction of the original counts, outputs and tables;
  fixed seeds; 40 tests; a live OpenAI end-to-end check on synthetic data only.

[`docs/methodology.md`](docs/methodology.md) lists ten issues identified during reproducibility reconstruction (for
example, the "500-character" chunks were effectively whole pages, and the RFP summary saw about 540 characters of the
solicitation itself).

## Software Engineering and Reproducibility

* Typed, documented package in `src/proposal_analytics/`; the notebook is a walkthrough only.
* Original behaviour preserved in named functions (`ORIGINAL_COMPETENCY_MAP`, `original_competency_table`, verbatim
  prompts); extension code labelled separately.
* De-identification by design: anonymous IDs, customer-specific terms kept in a git-ignored private file, a
  name-scanning check, and tests that private paths are git-ignored.
* Deterministic preprocessing, fixed seeds, `ruff` lint and format, 40 tests (one runs only with the private corpus).
* `OPENAI_API_KEY` only from a git-ignored `.env`; historical proposals are never re-sent to an API.
* Live software validation (`scripts/validate_openai_synthetic.py`, synthetic data only): ingestion, OpenAI
  embeddings, retrieval, GPT structured output, schema validation and feature conversion all PASS
  (`outputs/results/openai_synthetic_validation.json`). This is a software check, not a research finding.

## How to Run

Requires Python 3.12. From the project folder (Windows PowerShell shown):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Synthetic control and demonstration (no private corpus, no API key):

```powershell
python scripts/run_demo.py                     # ingestion, retrieval, features, PCA, clustering, figures
python scripts/ingest_corpus.py --synthetic    # ingestion and RFP index only
pytest
ruff check .
ruff format --check .
```

Live OpenAI software validation on synthetic data (needs `OPENAI_API_KEY` in `.env`; a few cents):

```powershell
python scripts/validate_openai_synthetic.py
```

With an authorised corpus in `data/private/` ([`data/README.md`](data/README.md)):

```powershell
python scripts/ingest_corpus.py
python scripts/analyze_proposals.py --recover-from "path\to\original_notebook.ipynb"   # first run
python scripts/analyze_proposals.py                                                  # later runs
```

Walkthrough notebook: [`notebooks/decoding_winning_proposals.ipynb`](notebooks/decoding_winning_proposals.ipynb).
In VS Code, open the project folder; `.vscode/settings.json` selects `.venv` for the terminal, tests and notebooks.

## Repository Structure

```text
├── README.md, pyproject.toml, requirements.txt, .env.example, .gitignore, .gitattributes
├── src/proposal_analytics/
│   ├── config.py, document_loader.py, text_extraction.py, chunking.py
│   ├── embeddings.py, vector_store.py, retrieval.py           RAG
│   ├── qualitative_analysis.py, recovered_outputs.py          LLM stages, original outputs
│   ├── feature_engineering.py                                 qualitative -> quantitative
│   ├── dimensionality.py, clustering.py, evaluation.py        PCA, clustering, validation
│   ├── visualization.py, synthetic.py, privacy.py, pipeline.py
├── scripts/            ingest_corpus.py, analyze_proposals.py, run_demo.py, validate_openai_synthetic.py
├── notebooks/          decoding_winning_proposals.ipynb
├── tests/              40 tests
├── docs/               research_question, methodology, feature_dictionary, evaluation, architecture, project_background
├── examples/           synthetic_llm_outputs.json (SYNTHETIC)
├── outputs/            figures/ and results/ (aggregate only)
└── data/               README.md; private/ and synthetic/ are git-ignored
```

## Limitations

* **One procurement, winners only, small n.** No losing proposals; 48 usable proposals; no external validity.
* **The only quality signal is an LLM judgement** of an LLM summary of the first 10,000 characters, not an
  evaluator's score, and it is partly circular with the LLM-derived features.
* **The original retrieval was not proposal-specific:** every proposal was rated against the same five RFP chunks.
* **Keyword-based categories** are coarse, even after correction.
* **Three scanned proposals** lack a text layer and were excluded from the extension.
* **Non-deterministic, retired LLM:** the historical analysis is reproduced from recovered outputs, not re-run.
  OpenAI has since retired `gpt-4` for this workflow (requests now return 404), so it could not be re-run with its
  original model in any case.

## Future Work

* Section-aware extraction and per-criterion retrieval with page citations.
* Calibrating LLM ratings against human evaluator scores where available.
* A corpus with winning and losing proposals, ideally across procurements, to test differentiators properly.
* Topic modelling as an alternative to keyword categories; OCR for scanned proposals.

## Project Background

This project applies years of government contracting, systems-engineering and proposal-development experience to an
AI-enabled analysis of proposal quality. It explores how qualitative characteristics extracted through RAG and LLM
analysis can be transformed into quantitative features for statistical pattern discovery. The first version was
built in 2025 during advanced AI study; this repository reconstructs, verifies and extends it. See
[`docs/project_background.md`](docs/project_background.md).

## Copyright

Copyright © 2026 Amelia Ruzzo. All rights reserved.

No open-source license is granted. The proposal and RFP documents analysed remain the property of their respective
owners and are not redistributed.
