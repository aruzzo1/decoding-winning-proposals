# Architecture

```mermaid
flowchart TD
    subgraph PRIVATE["data/private (git-ignored)"]
        P[Proposal PDFs] --> X[Text extraction<br/>pypdf, per page]
        R[RFP + addenda PDFs] --> XR[Text extraction]
    end
    X --> C[Chunking<br/>CharacterTextSplitter 500/100]
    XR --> CR[Chunking]
    CR --> E[Embeddings<br/>OpenAI ada-002 or local MiniLM]
    E --> V[(Chroma: RFP chunks)]
    Q["Fixed query: What are the RFP's<br/>evaluation criteria? (k=5)"] --> V
    V --> CRIT[Retrieved criteria]

    X -->|first 10,000 chars| L1[GPT-4: summary, past performance,<br/>core competencies, win theme]
    L1 --> L5[GPT-4: High / Medium / Low<br/>vs retrieved criteria]
    CRIT --> L5
    L1 --> L2[GPT-4: group themes / competencies]
    L1 --> REC[(Structured records<br/>recovered from original run)]
    L5 --> REC

    REC --> O1[ORIGINAL: keyword categories<br/>x rating tables]
    REC --> F[EXTENSION: LLM-derived features]
    X --> T[EXTENSION: text features]
    CRIT --> T
    C --> T
    F --> M[Feature matrix<br/>48 x 15, private]
    T --> M
    M --> Z[Standardise] --> PCA[PCA] --> K[K-means k=2..6<br/>silhouette, Ward, bootstrap]
    K --> G[Cluster profiles<br/>vs LLM rating]
    M --> H[High vs Medium<br/>Mann-Whitney + FDR]
    G --> OUT[outputs/: aggregate results + figures]
    H --> OUT
    O1 --> OUT
```

## Modules (`src/proposal_analytics/`)

| Module | Role | Origin |
|---|---|---|
| `config.py` | Paths (private vs public) and parameters | - |
| `document_loader.py` | Corpus discovery in original order, proposal vs supporting classification, anonymous IDs | Original + correction (R1) |
| `text_extraction.py` | pypdf page text, scanned-page detection | Original + check (R2) |
| `chunking.py` | `CharacterTextSplitter(500, 100)` per page | Original |
| `embeddings.py` | OpenAI / local / hashing embedders; credentials from `.env` | Original + local backend |
| `vector_store.py` | Chroma collections (squared L2) | Original |
| `retrieval.py` | Fixed-query criteria retrieval | Original |
| `qualitative_analysis.py` | The six original prompts, verbatim; JSON parsing; record schema | Original |
| `recovered_outputs.py` | Parse the original run's printed GPT-4 outputs | Reconstruction |
| `feature_engineering.py` | Original keyword maps and tables; extension features | Original + extension |
| `dimensionality.py` | Standardisation, PCA | Extension |
| `clustering.py` | LLM group counts (original); K-means, Ward, group tests (extension) | Both |
| `evaluation.py` | Post-hoc validation | Added |
| `visualization.py` | Aggregate, anonymous figures | Added |
| `synthetic.py` | SYNTHETIC DEMONSTRATION DATA | Added |
| `privacy.py` | Generalise customer names; scan outputs for private strings | Added |
| `pipeline.py` | Ingestion, LLM workflow, feature build, analysis | - |

## Entry points

| Script | Data | Writes |
|---|---|---|
| `scripts/run_demo.py` | Synthetic | `outputs/figures/synthetic_*.png`, `outputs/results/synthetic_demo.json`, `examples/synthetic_llm_outputs.json` |
| `scripts/ingest_corpus.py` | Private or `--synthetic` | Private Chroma index; prints aggregate counts |
| `scripts/analyze_proposals.py` | Private | `data/private/*` (private); aggregate `outputs/results/*.json`, `outputs/figures/*.png` (including the reproduced GPT-4 cluster charts) |

## Data boundary

Anything containing proposal text, bidder names or per-proposal values is written under `data/private/`. Public
outputs are counts, tables of counts, centroids, test statistics and unlabeled scatter points; customer names in LLM
group labels are generalised. `tests/test_pipeline_and_protection.py` checks that private paths are git-ignored.
