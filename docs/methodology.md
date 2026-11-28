# Methodology

## 1. Sources

| Source | Status |
|---|---|
| Original notebook (Google Colab, 2025; 35 cells) | Primary implementation source. Python version not recorded. |
| HTML export of the same notebook | Compared cell by cell: all 15 code cells identical; same execution counts; same printed outputs. The only difference is the `pip install` log. The HTML adds the rendered figures. |
| Corpus archive | 63 PDFs: 54 in a "won" proposals folder (51 technical proposals, 3 supporting documents) and 9 RFP guidance documents (solicitation, numbered addenda, Q&A addenda). |
| An earlier archive of per-proposal JSON files | From an earlier version that sampled 5 chunks per proposal and stored free text, with no RFP rating. Not used: it does not match the analysed notebook. |

## 2. Original Analysis — Reproduced: what the original implemented

| Aspect | Original |
|---|---|
| Libraries | LangChain (community wrappers, `LLMChain`, `PromptTemplate`), `langchain-openai`, Chroma, pypdf (`PyPDFLoader`), matplotlib, pandas, tabulate. Many more were installed (sentence-transformers, KeyBERT, FAISS, Weaviate, Gradio, Streamlit, ...) but not used. |
| LLM | `gpt-4` via `ChatOpenAI`, temperature 0.3 (0.5 for the RFP summary). A connectivity cell called `gpt-4o`; `gpt-4o-mini` was declared but unused. |
| Embeddings / vector store | `OpenAIEmbeddings()` defaults into two persistent Chroma databases: proposals (1,355 chunks) and RFP (152 chunks). |
| Parsing / chunking | `PyPDFLoader` per page; `CharacterTextSplitter(chunk_size=500, chunk_overlap=100)`. |
| Metadata | File name only; no page, section or bidder metadata was used downstream. |
| Qualitative stages | (1) per-proposal extraction of summary, 3 past performances, 3 core competencies, win theme (strict JSON) from the first 10,000 characters; (2) LLM grouping of all win themes and of all competencies into 3-4 named groups; (3) a cross-proposal executive summary; (4) an "evaluation blueprint" from the RFP; (5) a High / Medium / Low rating of each proposal's LLM summary against retrieved RFP criteria, with a justification. |
| Retrieval | One fixed query, "What are the RFP's evaluation criteria?", k = 5, against the RFP database. The proposal database was never queried. |
| Quantitative stage | Keyword maps assigning each competency and win theme to a category; contingency tables of category x rating; bar charts of LLM group sizes. |
| Not implemented | Numerical feature engineering, embedding similarity, PCA, K-means, silhouette analysis, statistical cluster validation, topic modelling and statistical tests. These appear only in the notebook's planning notes; they were not performed. |
| Original results | Ratings: 10 High, 44 Medium, 0 Low. Competency table: Management Consulting 12/63, Other 7/28, Project and Program Management 5/19, IT and Digital Services 4/20, Emergency and Risk Management 2/1 (High/Medium). Win-theme table: Experience and Expertise 9/34, Other 1/6, Quality and Client Satisfaction 0/4. LLM theme groups 22/8/14/9; LLM competency groups 37/9/15/10/7 (shown as two bar charts, reproduced in `outputs/figures/original_llm_*_groups.png`). |

## 3. Issues identified during reproducibility reconstruction

Re-running the original logic against the same corpus surfaced the issues below. They are typical of exploratory
notebook work and do not change the soundness of the idea. Where they affect results, the reconstruction keeps the
original behaviour in clearly named functions (so the original numbers reproduce exactly) and uses a corrected
version in the extension.

| # | Issue | Effect |
|---|---|---|
| R1 | 3 of the 54 analysed documents are not proposals (a price sheet, a company-by-service list, a job-title list). | Each was summarised and rated "Medium" like a proposal. The extension excludes them. |
| R2 | 3 proposals are largely scanned images (text on 5%, 25% and 33% of pages). | GPT-4 analysed little real text for them. The extension excludes them from text-based features (n = 48). |
| R3 | `CharacterTextSplitter` splits only on blank lines, which pypdf text lacks. | The "500-character chunks" were effectively whole pages (1,355 chunks from 1,527 pages). Reproduced, documented. |
| R4 | The RFP summary used the first 15,000 characters of the guidance files concatenated in file-name order. | Three short addenda filled about 14,460 characters, so the "evaluation blueprint" saw only about 540 characters of the solicitation itself. |
| R5 | Criteria retrieval used one fixed query inside the loop. | Every proposal was rated against the same five RFP chunks; retrieval was not proposal-specific. |
| R6 | Ratings were computed on each proposal's 300-word LLM summary, which came from the first 10,000 characters. | The rating judges a summary of the opening pages, not the proposal. |
| R7 | GPT-4's competency grouping assigned only 78 of 161 competencies; the theme grouping assigned 53 of 54. | The competency bar chart silently omitted 52% of its inputs. |
| R8 | Keyword maps match substrings: `"it"` matches "qual-it-y", "w-it-h"; `"pm"` matches "develo-pm-ent". | 9 of the 24 competencies counted as "IT and Digital Services" got there only through such substrings. |
| R9 | `"audit"` is mapped to "IT and Digital Services". | 7 audit competencies were counted as IT (the LLM's own grouping had a separate audit group). |
| R10 | Every rating is High or Medium; none is Low. | The outcome variable is binary in practice and imbalanced (10 vs 44). |

## 4. Reconstruction

| Original step | Reconstruction | Equivalence |
|---|---|---|
| Unzip, rename files and folders | Read in place; `clean_name` reproduces the renaming to keep the original order and keys | Same documents, same order |
| `PyPDFLoader` per page | `pypdf.PdfReader(...).pages[i].extract_text()` | Same extractor |
| `CharacterTextSplitter(500, 100)` | Same class from `langchain-text-splitters` | Same chunks: 1,355 and 152, verified |
| `OpenAIEmbeddings` + Chroma | `openai` client (`text-embedding-ada-002`) or local `all-MiniLM-L6-v2`, into Chroma (squared L2) | Same store and distance; embedder selectable |
| Six `LLMChain` prompts | Same prompt text (`qualitative_analysis.py`), `openai` client, same temperatures | Same prompts; outputs remain non-deterministic |
| Per-proposal JSON in the Colab session | **Recovered** from the notebook's saved printout of all 54 records (`recovered_outputs.py`) | Exact text up to line-wrapping whitespace |
| Keyword maps and tables | `ORIGINAL_*_MAP`, `original_competency_table`, `original_theme_table` | Tables reproduce exactly |

The original GPT-4 calls were **not** re-run: they cost money, GPT-4 outputs vary between runs, and the original
outputs could be recovered exactly. OpenAI has since retired `gpt-4` for this workflow (requests now return 404), so
an identical re-run is no longer possible.

**Model provenance.** Historical model: `gpt-4` (all original results). Current default for new, reproducibility
and demo runs: `gpt-4o`, set in `config.DEFAULT_CHAT_MODEL` and overridable with `OPENAI_CHAT_MODEL`. The prompts
and temperatures are unchanged; outputs from a different model are new results, not reproductions.

## 5. Qualitative analysis: how documents become characteristics

1. **Extraction.** For each document, the first 10,000 characters go to `METADATA_PROMPT`, which asks for a summary
   (≤ 300 words), the top 3 past performances, top 3 claimed core competencies and the main win theme (≤ 25 words)
   as strict JSON. Consistency comes only from the fixed prompt and schema; there is no evaluator rubric beyond it.
2. **Rating.** Each summary is rated High / Medium / Low against the five RFP chunks retrieved for the fixed
   criteria query. The prompt asks for a "tough to medium grader" and a ≤ 100-word justification.
3. **Grouping.** All win themes (and separately all competencies) are listed in one prompt and the model returns
   3-4 named groups with members.
4. **Synthesis.** A two-step executive summary across proposals and an RFP "evaluation blueprint" (not used
   quantitatively; not reproduced in public outputs because they paraphrase private content).

These are LLM judgements. The model sees only part of each document, is not calibrated against human evaluators,
and can drop or rename items. Using them as quantitative inputs, as both the original and the extension do, treats
model outputs as data; that is stated wherever they are used.

## 6. Quantitative Extension — New Analysis

A post-hoc quantitative extension and reproducibility analysis, implemented in this reconstruction. It implements an
analytical direction contemplated in the original work but not completed there, and is labelled EXTENSION
throughout the code, outputs and figures.

1. **Features** (15 per proposal; [`feature_dictionary.md`](feature_dictionary.md)): 10 derived deterministically
   from the LLM fields (competency-category shares, win-theme indicators, quantified-claim rate) with corrected,
   word-boundary category rules; 5 from the source text and the RFP (length, pages, numeric density, RFP-term
   coverage, embedding similarity to the retrieved criteria).
2. **Population.** 48 proposals: 51 minus 3 mostly scanned (R2). Supporting documents excluded (R1).
3. **Standardisation** to z-scores (constant features dropped).
4. **PCA** (full SVD) for structure and plotting.
5. **K-means** (20 initialisations, seed 42) for k = 2...6; k chosen by silhouette, preferring the smallest k
   within 0.01 of the best (parsimony).
6. **Validation** (POST-HOC REPRODUCIBILITY VALIDATION): agreement with Ward hierarchical clustering, bootstrap
   stability (200 resamples), seed stability, sensitivity to min-max instead of z-score scaling, leave-one-feature-out
   robustness.
7. **Pattern tests.** Fisher's exact test of cluster vs LLM "High" rating; per-feature Mann-Whitney U tests of
   "High" vs "Medium" with rank-biserial effect sizes and Benjamini-Hochberg q-values.
8. **Synthetic control.** The identical pipeline is run on fictional proposals generated from three planted
   archetypes (`synthetic.py`), to check that it can detect structure when structure exists.

Everything that touches proposal text runs locally; the embedding similarity uses the local MiniLM model by default,
so no proposal text leaves the machine in the extension.

## 7. Limitations of the method

* One procurement, all winners, n = 48 after exclusions: low power, no external validity.
* The outcome (High vs Medium) is an LLM judgement of an LLM summary, partly circular with the LLM-derived features.
* Category rules are keyword-based; the corrected rules are more precise than the original but still coarse.
* Text features treat each PDF as a flat string; no section structure is used.
* Exploratory analysis of 15 features with multiple tests; nothing here is confirmatory.
