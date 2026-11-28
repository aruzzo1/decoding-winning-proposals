# Feature dictionary

## Original features (reproduced)

The original converted LLM output into two **categorical** variables per document and one **ordinal** outcome. All
three come from GPT-4 output; the category rules are the original keyword maps (with issues R8-R9 in
[`methodology.md`](methodology.md)).

| Feature | Meaning | Source of evidence | Type / values | Transformation | LLM-derived? | Missing values |
|---|---|---|---|---|---|---|
| Competency category | Category of each of a proposal's (usually 3) core competencies | LLM-extracted competency strings | Categorical: Management Consulting, Project and Program Management, IT and Digital Services, Emergency and Risk Management, Other | First keyword in map order found as a substring | Yes (input) / deterministic (rule) | No match: "Other" |
| Win-theme category | Category of the proposal's main win theme | LLM-extracted win theme | Categorical: Experience and Expertise, Quality and Client Satisfaction, Innovative and Agile Solutions, Confidential and Proprietary Services, Other | As above | Yes / deterministic | Empty theme: skipped |
| RFP alignment rating | How well the proposal's LLM summary addresses the retrieved RFP criteria | LLM summary + 5 retrieved RFP chunks | Ordinal: High, Medium, Low (observed: High, Medium) | None | Yes | Parse failure: document skipped |

## Extension features (15 per proposal)

Built by `feature_engineering.py`. "LLM-derived" means computed deterministically from LLM-generated text, so it
inherits the model's selection and wording. All features are standardised (z-scores) before PCA and clustering.

| Feature | Meaning | Source of evidence | Type / range | Transformation | LLM-derived? | Missing values | Interpretation |
|---|---|---|---|---|---|---|---|
| `comp_consulting` | Emphasis on management consulting / strategy / process | Competency strings | Share, 0-1 | Fraction of competencies matching a word-boundary pattern | Yes | No competencies: 0 | Higher = consulting-led offer |
| `comp_program_mgmt` | Emphasis on project / program management | Competency strings | Share, 0-1 | As above | Yes | As above | Delivery-management emphasis |
| `comp_it_digital` | Emphasis on IT, data, digital, cyber | Competency strings | Share, 0-1 | As above (whole-word "IT") | Yes | As above | Technology-led offer |
| `comp_audit_financial` | Emphasis on audit, finance, budgeting | Competency strings | Share, 0-1 | As above (audit no longer mapped to IT) | Yes | As above | Assurance-led offer |
| `comp_emergency_risk` | Emphasis on emergency, disaster, resilience, risk | Competency strings | Share, 0-1 | As above | Yes | As above | Emergency-management capability |
| `theme_experience` | Win theme invokes experience, expertise, track record | Win theme | Binary 0/1 | Word-boundary match (multi-label) | Yes | Empty theme: 0 | Credibility through history |
| `theme_client_quality` | Win theme invokes quality, client or customer focus | Win theme | Binary 0/1 | As above | Yes | As above | Service-quality positioning |
| `theme_innovation` | Win theme invokes innovation, agility, uniqueness | Win theme | Binary 0/1 | As above | Yes | As above | Differentiation by novelty |
| `theme_jurisdiction` | Win theme invokes the jurisdiction, local presence or community | Win theme | Binary 0/1 | As above | Yes | As above | Local commitment positioning |
| `quantified_claims_per_100w` | How much the extracted summary and past performance cite numbers | LLM summary + past-performance items | Rate, ≥ 0 | Numeric tokens per 100 words | Yes | Empty text: 0 | Quantitative substantiation, as captured by the LLM |
| `log_words` | Document length | Source PDF text | log(1 + words) | Natural log | No | Excluded if scanned | Longer, fuller responses |
| `pages` | Page count | Source PDF | Count | None | No | n/a | Length including graphics |
| `numeric_density_per_1000w` | How much the proposal itself uses numbers | Source PDF text | Rate, ≥ 0 | Numeric tokens per 1,000 words | No | Excluded if scanned | Quantitative substantiation in the source |
| `rfp_term_coverage` | Use of the RFP's evaluation vocabulary | Source text + 40 most frequent content words of the 5 retrieved RFP criteria chunks | Share, 0-1 | Fraction of those terms present | No | Excluded if scanned | Echoing the client's language |
| `rfp_semantic_similarity` | Semantic closeness to the evaluation criteria | Proposal chunks + retrieved criteria chunks | Cosine, about 0.5-0.75 here | Cosine between mean chunk embedding and mean criteria embedding (local MiniLM) | No | Excluded if scanned | "On target" overall, per the original plan |

**Outcome used for comparison (not a clustering input):** `high` = 1 if the original GPT-4 rating is "High", else 0.
It is kept out of the clustering features so that clusters can be compared with it.

**Exclusions:** supporting documents (3) and proposals with a text layer on fewer than half their pages (3), so the
extension uses 48 proposals.

**Privacy:** the per-proposal matrix is written only to `data/private/feature_matrix.csv` (git-ignored). Public
outputs contain aggregates of it.
