# Project background

This project applies years of government contracting, systems-engineering and proposal-development experience to an
AI-enabled analysis of proposal quality. It explores how qualitative characteristics extracted through RAG and LLM
analysis can be transformed into quantitative features for statistical pattern discovery.

## Origin

Proposal teams routinely study past winning proposals to understand what a customer rewards. Done by hand, that
review is slow and impressionistic: a reader forms a view of "what winners say" without counts, consistency checks
or any test of whether a pattern is real.

The first implementation, built in 2025 as a Google Colab notebook during advanced AI study, used GPT-4 and a
retrieval step over the RFP to extract structured characteristics from 54 documents in a public-sector
procurement's winning-proposal archive, group them, and rate each proposal's alignment with the RFP's evaluation criteria.

## This repository

This repository is a reproducible reconstruction of that work:

* the original analysis is reproduced **exactly**: chunk counts, the recovered GPT-4 outputs for all 54 documents,
  and the original contingency tables;
* issues found during reconstruction are documented and, where they matter, corrected in clearly separated code;
* the quantitative feature engineering and clustering that the original planned but did not implement are added as
  a labelled extension, with post-hoc validation;
* the private corpus stays private: the repository publishes code, methodology, aggregate results and synthetic
  demonstration data only.

## What this project is not

* It does not reveal or redistribute any proposal, bidder or customer information.
* It is not a proposal-scoring product, and its LLM ratings are not evaluator scores.
* It is not sponsored or endorsed by any government agency, contractor or educational institution.

## Author

Amelia Ruzzo. Copyright © 2026 Amelia Ruzzo. All rights reserved.
