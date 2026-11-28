# Research question

## The original objective

The original notebook stated its goal as:

> Identify common attributes in winning proposals that directly correlate with the requirements and evaluation
> criteria outlined in the RFP. Outcome: a repeatable strategy or framework for writing high-scoring,
> selection-worthy proposals.

It planned a workflow from text extraction through LLM alignment scoring, "RFP-aware" feature engineering
(section lengths, alignment scores, RFP-keyword coverage, embedding similarity), clustering and topic modelling, to
a "winning proposal blueprint". It implemented the first half of that plan: LLM extraction of qualitative
characteristics, LLM grouping of those characteristics, an LLM rating of each proposal's alignment with the RFP's
evaluation criteria, and contingency tables of characteristics against that rating. See
[`methodology.md`](methodology.md).

## The question this repository answers

> Among the winning technical proposals to one public-sector procurement, can qualitative characteristics extracted with
> LLM/RAG methods, together with deterministic text measures, be turned into quantitative features that reveal
> (a) characteristics shared across winners, (b) distinct types of winning proposal, and (c) characteristics
> associated with a stronger LLM-assessed alignment to the RFP's evaluation criteria?

Part (a) is the **Original Analysis — Reproduced**. Parts (b) and (c) are the **Quantitative Extension — New
Analysis**: an analytical direction contemplated in the original work (its planning notes describe feature
engineering and clustering) but not completed there. Part (c) is the "good vs. great" hypothesis; it is tested,
not assumed.

Every proposal in the corpus **won**. The data therefore cannot answer "what separates winners from losers". The
only within-corpus variation in quality available is an LLM judgement (High / Medium) of how well each proposal's
LLM summary addresses the retrieved RFP criteria. That rating is a model output, not an evaluator's score.

## Why proposal evaluation is difficult

* **Evaluation is criterion-based and human.** Source-selection decisions weigh many criteria with evaluator
  judgement and are rarely published with reasons.
* **Documents are long and heterogeneous.** Proposals here run 16-55 pages, with different structure, and some
  are scanned images with no text layer.
* **Outcomes are coarse.** "Won" says nothing about why or by how much; there is no losing set here.
* **Samples are small.** One procurement yields dozens of documents, not thousands.

## Why qualitative analysis alone is insufficient

An LLM can summarise one proposal well, and can even synthesise "common win themes" across many. But an LLM
synthesis gives no counts, no measure of how consistent a pattern is, no way to test whether a characteristic
relates to an outcome, and no check on whether the model silently dropped inputs. In the original analysis, GPT-4's
grouping of core competencies assigned only 78 of 161 competencies (48%) to any group; nothing in a qualitative
summary would reveal that.

## Why quantitative structure is useful

Turning characteristics into features makes them countable, comparable and testable:

* frequencies show what is common across winners rather than what a summary emphasises;
* standardised features allow clustering, so "types" of proposal can be looked for and their stability measured;
* group comparisons with multiple-testing correction separate patterns from noise;
* the same pipeline can be rerun and checked.

## How the project bridges generative AI and statistical analysis

```text
LLM / RAG (qualitative)                       Statistics / ML (quantitative)
-----------------------                       ------------------------------
summary, competencies, win theme   ──►  category shares, theme indicators, quantified-claim rate
LLM rating vs retrieved RFP criteria ──►  binary "High" label (an LLM judgement, used as an outcome)
source text + RFP criteria (RAG)   ──►  length, numeric density, RFP-term coverage, embedding similarity
                                           │
                                           ▼
                        standardisation ► PCA ► K-means / Ward ► stability ► group tests
```

## Short answer

* **(a) Shared characteristics: yes.** Winners overwhelmingly present management-consulting competencies and
  experience-and-track-record win themes (43 of 54 themes fall in the original "Experience and Expertise"
  category).
* **(b) Stable types: limited evidence.** Silhouette scores are 0.10-0.12 for every k from 2 to 6, and the
  two-cluster split is unstable under resampling (mean bootstrap ARI 0.39). In a synthetic control with planted
  types, the same pipeline finds substantially stronger structure (silhouette about 0.60, bootstrap ARI 0.83), so
  the weak real-data result is not simply a limitation of the pipeline.
* **(c) High vs. Medium: not robustly separated.** No feature survives multiple-testing correction; the closest are
  proposal length and the share of IT/digital competencies (q = 0.16 and 0.17). These are leads, not findings.

The quantitative extension found limited evidence for stable latent proposal types in this corpus. Synthetic
controls demonstrated that the pipeline was capable of identifying meaningful structure when such structure was
present. Failing to confirm the hypothesised pattern is itself an informative result.

Details: [`../README.md#results`](../README.md#results) and [`evaluation.md`](evaluation.md).
