# Evaluation

The original notebook had no evaluation. Everything on this page is a **post-hoc quantitative extension and
reproducibility analysis** added in the reconstruction, organised in three parts. No benchmark claim is made.

Labels used below: *observed* (a count from the data), *LLM judgement* (a GPT-4 output), *statistical* (a test or
stability measure), *exploratory* (an interpretation), *synthetic control* (fictional data with planted structure).

## A. RAG and qualitative analysis

| Check | Result | Source |
|---|---|---|
| Retrieval relevance | The fixed criteria query retrieves RFP chunks; on synthetic data the evaluation-criteria page ranks first (tested). On the real RFP the same five chunks were used for every proposal (issue R5), so retrieval relevance varies by RFP, not by proposal. | `test_retrieval_returns_evaluation_criteria` |
| Citation / grounding | The original asked for no citations, and its ratings judge an LLM summary of the first 10,000 characters (R6). Grounding in the source was not checked by the original and cannot be verified from its outputs. | [`methodology.md`](methodology.md) |
| Schema conformance of LLM output | 54/54 records parsed. 4 have fewer than 3 past performances; 2 have a competency count other than 3. | `outputs/results/original_reproduction.json` |
| Coverage of LLM grouping | Win themes: 53 of 54 assigned (98%). Core competencies: **78 of 161 assigned (48%)**. The reproduced charts (`original_llm_theme_groups.png`, `original_llm_competency_groups.png`) state this coverage; the original charts did not. | same |
| Consistency of category rules | Of 24 competencies the original map labels "IT and Digital Services", 7 are audits and 9 match only through substrings (R8-R9). | same |
| Rating distribution | 10 High, 44 Medium, 0 Low; all 3 non-proposals rated Medium (R1, R10). | same |
| Unsupported-claim handling | None in the original. Not re-run: re-running GPT-4 would give different outputs, and the original outputs were recovered exactly. | - |

## B. Quantitative analysis (extension; 48 proposals, 15 features)

From `outputs/results/extension_analysis.json`:

| Measure | Value | Reading |
|---|---|---|
| PCA explained variance (PC1-PC3) | 18.3%, 12.7%, 10.8% (cumulative 41.8%) | Variation is spread across many directions; no dominant axis |
| Silhouette, k = 2...6 | 0.116, 0.114, 0.105, 0.097, 0.116 | Well below 0.25: no substantial cluster structure |
| Selected k | 2 (parsimony; k = 6 ties at 0.116) | |
| Cluster sizes | 29 / 19 | |
| Agreement with Ward clustering (ARI) | 0.37 | Weak |
| Bootstrap stability (mean ARI, 5th percentile) | 0.39, -0.05 | Unstable |
| Seed stability (minimum ARI over 20 seeds) | 0.43 | Sensitive to initialisation |
| Scaling sensitivity (z-score vs min-max, ARI) | 0.43 | Sensitive to scaling |
| Leave-one-feature-out (lowest ARI) | 0.28 (without `theme_client_quality`) | Split rests partly on a few binary theme flags |
| Cluster vs LLM "High" rating | 20.7% vs 21.1% High; Fisher p = 1.0 | No association |
| Per-feature "High" vs "Medium" | No q < 0.05. Largest effects: `log_words` (rank-biserial 0.53, p = 0.011, q = 0.16), `comp_it_digital` (0.38, p = 0.022, q = 0.17), `pages` (0.41, p = 0.051, q = 0.25) | Hypotheses only |

### Synthetic control experiment

| | Real corpus (48 proposals) | Synthetic control (18 fictional proposals, 3 planted types) |
|---|---|---|
| Best silhouette | 0.116 | 0.601 (k = 4); 0.585 at k = 3 |
| Ward agreement (ARI) | 0.37 | 1.00 |
| Bootstrap stability (mean ARI) | 0.39 | 0.83 |

The real corpus shows weak, unstable clustering; the control contains deliberately planted types, and the identical
pipeline recovers substantially stronger structure there. The weak real-data result therefore should not simply be
attributed to a clustering pipeline incapable of finding structure. The comparison does not establish that real
proposals have no types: the control is small, clean and constructed, and real differences may be subtler than these
features capture.

**Interpretation (exploratory).** The quantitative extension found limited evidence for stable latent proposal types
in this corpus. Synthetic controls demonstrated that the pipeline was capable of identifying meaningful structure
when such structure was present.

## C. Reproducibility

| Item | Status |
|---|---|
| Original chunk counts | Reproduced exactly: 1,355 proposal chunks, 152 RFP chunks (`test_private_corpus_reproduces_original_counts_and_tables`) |
| Original GPT-4 outputs | Recovered exactly from the saved notebook output for all 54 documents |
| Original tables | Reproduced exactly (competency and win-theme tables, 10/44/0 rating distribution) |
| Original LLM group sizes | Taken from the notebook output (group memberships were not printed and cannot be recovered) |
| Deterministic preprocessing | Text extraction, chunking, features: deterministic |
| Random seeds | K-means seed 42 with 20 initialisations; bootstrap generator seed 42; PCA full SVD |
| Embeddings | Local MiniLM model, deterministic on a given machine; OpenAI embeddings selectable |
| Test coverage | 40 tests, including one that runs only when the private corpus is present |
| LLM stages | Code paths tested with a scripted fake model. The historical corpus is not re-run. A live OpenAI end-to-end check runs on synthetic data only (`scripts/validate_openai_synthetic.py`; result in `outputs/results/openai_synthetic_validation.json`). This is a software validation, not a research finding. Run with `gpt-4o` because the original `gpt-4` is retired (404); all six checks (ingestion, retrieval of the criteria page, schema-valid structured output, rating scale, grouping, feature conversion) PASS. |

## Not evaluated

* Agreement of the GPT-4 rating with human evaluators (no evaluator scores available).
* Retrieval quality on real proposal text, since the original never queried the proposal store.
* Any comparison with losing proposals (none in the corpus).
