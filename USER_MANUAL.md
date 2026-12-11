# User Manual
Evidence-Grounded RAG for Financial Assistance on Separate Hospital and Physician Bills
This manual describes how to set up, run, and reproduce the main components of the project. The repository is intended for students and researchers interested in retrieval-augmented generation, evidence-aware retrieval, and healthcare financial-assistance question answering.

Important: This project is a research prototype. It is not a patient-facing service and should not be used to make healthcare, legal, or financial decisions.

1. System Overview
The system answers financial-assistance questions using retrieved evidence rather than relying only on a language model's internal knowledge.

The final architecture combines:

dense semantic retrieval;
BM25 lexical retrieval;
reciprocal rank fusion;
source-grounded structured evidence;
deterministic evidence-aware routing;
exact provider lookup; and
cross-source evidence composition.
Retrieval and generation are evaluated separately so that missing evidence can be distinguished from errors made when a language model uses available evidence.

2. Requirements
The project was developed using Python 3.10.

Install the Python dependencies from:
The generation experiments also require Ollama and the following local models:

llama3.2:3b
qwen2.5:3b
phi3:mini
3. Installation

Clone the repository and enter the project directory.

Create a virtual environment:

python -m venv .venv

Activate it on Windows PowerShell:

.\.venv\Scripts\Activate.ps1

Install the Python dependencies:

python -m pip install -r requirements.txt

Verify that Ollama is installed separately and that the three evaluated models are available locally.

4. Source Documents

The research uses public Yale New Haven Health financial-assistance materials, including:

the Financial Assistance Program Policy;
the Plain-Language Summary and Application; and
the Financial Assistance Programs and Eligibility Guidelines.

Provider-participation information is also required for provider-specific evaluation.

The repository does not need to redistribute the original third-party documents. See data/README.md for the expected local source-document setup.

5. Benchmark

The final benchmark contains 60 questions across eight predefined categories:

Category	Questions
Eligibility	10
Application	8
Policy Scope / Exclusions	10
Hospital Discounts	6
Provider Covered	6
Provider Not Covered	6
Provider Unverified / Ambiguous	8
Cross-source / Multi-evidence Reasoning	6
Total	60

The combined benchmark is stored in:

data/expanded_benchmark_60_v1.csv

The paper supplement also provides the complete benchmark with question IDs and reference answers.

6. Evidence Construction

The system uses original document chunks together with source-grounded derived evidence units.

The final evidence collection contains:

35 original document chunks
14 derived evidence units
49 total evidence units

Document processing uses a maximum chunk size of 220 words and a 40-word overlap.

Relevant scripts include:

src/ingest.py
src/build_evidence_units.py
src/build_evidence_index.py
7. Retrieval

Dense retrieval uses:

sentence-transformers/all-MiniLM-L6-v2

with 384-dimensional normalised embeddings indexed using FAISS.

Lexical retrieval uses BM25.

Hybrid retrieval combines Dense and BM25 rankings using reciprocal rank fusion.

The evidence-aware pipeline additionally uses deterministic routing, structured evidence, provider lookup, and cross-source evidence composition.

Final implementation modules include:

src/intent_parser_final_v1.py
src/provider_lookup_final_v1.py
src/evidence_service_final_v1.py
src/retrieve_evidence_final_v1.py
8. Retrieval Ablation

The retrieval experiment compares:

Dense
BM25
Hybrid RRF
Full evidence-aware architecture

Generic retrieval is evaluated at:

k = 1, 3, 5, 10, 20

The final retrieval-ablation script is:

src/run_retrieval_ablation_final_v1.py

Statistical comparison of retrieval methods is performed with:

src/test_retrieval_ablation_differences_final_v1.py

Selected final outputs are stored under:

results/
9. Language Model Evaluation

Three local language models are evaluated:

Llama 3.2 3B
Qwen2.5 3B
Phi-3 Mini 3.8B

The Ollama identifiers used in the experiment are:

llama3.2:3b
qwen2.5:3b
phi3:mini

Generation settings are:

temperature = 0.0
seed = 42
num_predict = 300

All three models receive the same frozen evidence and evidence-constrained prompt.

The final comparison script is:

src/run_expanded_model_comparison_final_v1.py
10. Response Evaluation

Responses are evaluated on three 0-2 dimensions:

Correctness
Grounding
Completeness
 

The evaluation also records:

correct abstention
unnecessary abstention
provider classification

The final scoring workflow includes:

src/prepare_expanded_scoring_sheet_final_v1.py
src/score_expanded_blinded_final_v1.py
src/analyse_expanded_model_results_final_v1.py

The scoring protocol is documented separately in the project documentation.

11. Statistical Analysis

Paired statistical tests are used because the same benchmark questions are evaluated across systems.

The analysis uses:

Wilcoxon signed-rank tests for ordinal scores;
exact McNemar tests for paired binary outcomes;
Holm correction for multiple pairwise comparisons; and
rank-biserial effect sizes for Wilcoxon comparisons.

Final scripts include:

src/test_expanded_model_differences_final_v1.py
src/test_retrieval_ablation_differences_final_v1.py
12. Reproducing the Retrieval-Depth Figure

Run:

python .\src\plot_retrieval_depth.py

The figure is written to:

Documents/retrieval_depth_success.png

The figure reports complete required-evidence success for Dense, BM25, and Hybrid RRF as retrieval depth increases.

13. Reproducing the Supplementary Benchmark

Run:

python .\src\build_supplementary_benchmark.py

The script reads the frozen scored benchmark, keeps one row per unique question, verifies that all 60 questions and eight expected category counts are present, and creates:

Documents/supplementary.tex
14. Key Result Files

Important frozen result files include:

results/expanded_model_comparison_summary_v1.csv
results/expanded_model_conditional_summary_v1.csv
results/expanded_model_provider_summary_v1.csv
results/expanded_model_pairwise_tests_v1.csv
results/expanded_model_mcnemar_tests_v1.csv
results/expanded_model_scoring_blinded_scored_v1.csv
 
results/retrieval_ablation_architecture_comparison_v1.csv
results/retrieval_ablation_category_summary_v1.csv
results/retrieval_ablation_depth_summary_v1.csv
results/retrieval_ablation_subset_summary_v1.csv
results/retrieval_ablation_mcnemar_tests_v1.csv
results/retrieval_ablation_wilcoxon_tests_v1.csv

These files provide the main numerical outputs reported in the paper.

15. Paper and Supplement

The final project paper is stored under:

paper/

The supplementary benchmark contains the complete set of 60 evaluation questions.

16. Troubleshooting
Matplotlib is missing

If figure generation reports:

ModuleNotFoundError: No module named 'matplotlib'

install the project requirements again:

python -m pip install -r requirements.txt
Ollama model is unavailable

Confirm that Ollama is installed and that the required model has been downloaded locally before running the model-comparison scripts.

Source documents are missing

Confirm that the expected public financial-assistance source documents and provider lists have been placed in the local document locations described in data/README.md.

Generated index is missing

Rebuild the evidence units and index using the evidence-construction scripts before running retrieval.

17. Intended Use and Limitations

This project was developed for research and educational use.

The benchmark is based on financial-assistance evidence from one multi-hospital healthcare system, and policies and provider records may change over time. Results should therefore not be interpreted as validating the system for real patient-facing use.

The project should not be used to determine financial-assistance eligibility or provider coverage without checking current official sources.


By:
Josephat Kunesha
University of New Haven
