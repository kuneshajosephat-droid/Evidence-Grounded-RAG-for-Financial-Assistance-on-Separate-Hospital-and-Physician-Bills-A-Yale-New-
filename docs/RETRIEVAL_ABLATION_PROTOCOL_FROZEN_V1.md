Retrieval Ablation Protocol V1
Status
Frozen before running the retrieval ablation experiment.

Research Question
Does the evidence-aware retrieval architecture improve the retrieval of prospectively required evidence compared with standard dense, BM25, and hybrid RRF retrieval?

A secondary question examines how evidence retrieval changes as the retrieval depth increases.

Benchmark
The experiment uses the frozen 60-question benchmark:

data/expanded_benchmark_60_v1.csv

Questions, categories, reference answers, and required evidence are not modified after observing ablation results.

Condition A: Dense-Only Retrieval
Dense retrieval uses the same embedding model and FAISS index as the frozen V1 system.

Candidate depth: 20.

The architecture-ablation comparison evaluates Dense@5.

The retrieval-depth analysis evaluates:

Dense@1 Dense@3 Dense@5 Dense@10 Dense@20

Dense-only retrieval does not use BM25, RRF, intent routing, structured lookups, provider-list lookup, or cross-source evidence aggregation.

Condition B: BM25-Only Retrieval
BM25 uses the same evidence corpus and tokenisation as the frozen V1 system.

Candidate depth: 20.

The architecture-ablation comparison evaluates BM25@5.

The retrieval-depth analysis evaluates:

BM25@1 BM25@3 BM25@5 BM25@10 BM25@20

BM25-only retrieval does not use dense retrieval, RRF, intent routing, structured lookups, provider-list lookup, or cross-source evidence aggregation.

Condition C: Hybrid Reciprocal Rank Fusion
The hybrid condition combines dense and BM25 candidates using the frozen V1 Reciprocal Rank Fusion implementation.

Dense candidate depth: 20. BM25 candidate depth: 20. RRF k: 60.

The architecture-ablation comparison evaluates Hybrid-RRF@5.

The retrieval-depth analysis evaluates:

Hybrid-RRF@1 Hybrid-RRF@3 Hybrid-RRF@5 Hybrid-RRF@10 Hybrid-RRF@20

This condition does not add specialised structured lookups, provider-list lookup, intent-directed evidence retrieval, or cross-source evidence aggregation.

Condition D: Full Evidence-Aware Architecture
The full architecture is represented by the already frozen main experiment:

data/expanded_retrieval_results_frozen_v1.csv

The condition includes the V1 specialised retrieval architecture, including structured evidence retrieval, provider-list lookup, intent-directed retrieval, hybrid retrieval where applicable, and cross-source evidence aggregation.

The full architecture is not rerun for this ablation.

Architecture-Ablation Comparison
The primary controlled comparison is:

Dense@5 BM25@5 Hybrid-RRF@5 Full Architecture V1

The common top-five evidence budget for the generic retrievers prevents differences from being caused simply by returning more retrieved evidence.

Retrieval-Depth Analysis
The generic retrieval methods are additionally evaluated at:

k = 1, 3, 5, 10, and 20.

The purpose is to determine whether relevant evidence appears early in the ranking or only after substantially increasing retrieval depth.

The maximum analysed depth is 20 because the frozen V1 Dense and BM25 candidate depths are each 20.

Evaluation Metrics
The ablation uses the prospectively defined required_evidence field in the frozen benchmark.

Primary metrics are:

Required-evidence success
Mean evidence completeness
Hit@k
Evidence completeness equals:

number of required evidence components retrieved / number of prospectively required evidence components.

Required-evidence success equals 1 only when all required evidence components are retrieved.

Provider-list requirements are not considered satisfied by generic document retrieval. Exact provider-list lookup is treated as a specialised component of the full architecture.

Category Analysis
Results are reported overall and by benchmark category.

Particular attention is given to:

eligibility questions;
application questions;
policy scope and exclusions;
hospital discounts;
provider classification;
unverified or ambiguous provider questions;
cross-source and multi-evidence questions.
Experimental Integrity
The frozen benchmark is not modified after observing ablation results.

The full architecture's frozen V1 results are not regenerated or replaced.

The purpose of the experiment is to measure the contribution of the retrieval architecture rather than to tune baselines after observing their performance.