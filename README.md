# Evidence-Grounded RAG for Financial Assistance on Separate Hospital and Physician Bills
## Overview

This repository contains the code, evaluation outputs, paper, and supporting materials for an NLP research project on retrieval-augmented generation (RAG) for hospital financial-assistance question answering.

The project studies a setting in which questions may require different forms of evidence, including financial-assistance policy text, eligibility information, application requirements, hospital-specific discounts, provider-participation records, and evidence from multiple sources.

The system combines dense and BM25 retrieval, reciprocal rank fusion, structured evidence units, deterministic evidence-aware routing, exact provider lookup, and cross-source evidence composition.

This repository represents a research prototype and is not a validated patient-facing financial or healthcare service.

Research Evaluation
The evaluation uses a prospectively specified benchmark of 60 questions across eight financial-assistance categories:

Eligibility
Application
Policy scope and exclusions
Hospital discounts
Provider covered
Provider not covered
Provider unverified or ambiguous
Cross-source / multi-evidence reasoning
Three small local language models are evaluated under identical frozen evidence conditions:

Llama 3.2 3B
Qwen2.5 3B
Phi-3 Mini 3.8B
Generation is evaluated using correctness, grounding, completeness, and abstention measures. Retrieval is evaluated separately through Dense, BM25, Hybrid RRF, and the complete evidence-aware architecture.

Main Findings
The complete architecture achieved 73.3% complete required-evidence success, compared with 43.3% for Dense retrieval, 38.3% for BM25, and 40.0% for Hybrid RRF at k=5.

The largest retrieval gains occurred on provider-required and cross-source questions. Dense retrieval remained competitive on several non-provider document-based questions.

Phi-3 Mini had the highest descriptive correctness, grounding, and completeness scores, while Llama 3.2 had the highest correct-abstention rate. After Holm correction, the pairwise model comparisons did not establish overall statistical superiority of one generator.

Repository Contents
src/          Core RAG, retrieval, evaluation, statistical-analysis,
              figure-generation, and supplementary-material scripts.

results/      Frozen evaluation and retrieval-ablation outputs used
              in the analysis.

paper/        Final paper, supplementary benchmark, bibliography,
              and paper figures.

slides/       Final project presentation.

data/         Documentation for obtaining and preparing the source
              financial-assistance documents.

USER_MANUAL.md
              Detailed installation, execution, evaluation, and
              reproduction instructions.


              Quick Start
1. Create a Python environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
2. Install Python dependencies
python -m pip install -r requirements.txt
3. Install Ollama

Ollama is required to run the three local language models used in the study.

The evaluated model identifiers are:

llama3.2:3b
qwen2.5:3b
phi3:mini

See USER_MANUAL.md for the complete setup and reproduction workflow.

Reproducibility

The repository includes scripts and frozen outputs for:

evidence-unit construction;
dense, BM25, and Hybrid RRF retrieval;
provider lookup and evidence-aware routing;
retrieval ablation;
three-model generation comparison;
scoring and statistical analysis;
retrieval-depth visualisation; and
generation of the complete 60-question supplementary benchmark.

The frozen result files used for the paper are retained separately from earlier exploratory outputs.

Paper and Supplement

The paper/ directory contains the final project paper and the supplementary benchmark containing all 60 evaluation questions.

Documentation

Detailed usage instructions are provided in:

USER_MANUAL.md


# Intended Use

This repository is provided for research and educational use. The system should not be used to determine an individual's eligibility for financial assistance or to make healthcare, legal, or financial decisions without verification against current official sources.

# Author
Josephat Kunesha
University of New Haven
