Paper Research Framework V1
Working Research Focus
This study investigates retrieval-augmented generation for hospital financial-assistance question answering, where reliable answers may require heterogeneous evidence including policy text, application instructions, structured eligibility thresholds, hospital-specific discount information, provider-participation records, and combinations of evidence from multiple sources.

The study focuses on two related problems:

whether different retrieval mechanisms are appropriate for different evidence requirements; and

how reliably small local language models use retrieved evidence once that evidence has been supplied.

Research Gap
Existing healthcare RAG research has extensively examined clinical and medical question answering, retrieval configurations, model backbones, grounding, and refusal behaviour.

Hospital financial-assistance question answering presents a different healthcare-administrative evidence problem. Questions may depend on narrative policy clauses, application instructions, exact income thresholds, facility-specific discount information, and provider participation records that distinguish explicit coverage, explicit non-coverage, and absence of provider evidence.

The literature review identified research on heterogeneous RAG, query-conditioned retrieval, multi-source evidence integration, medical RAG evaluation, and abstention. Therefore, this work does not claim that heterogeneous retrieval, routing, hybrid retrieval, or abstention evaluation are themselves new.

Instead, the study examines how these issues interact in hospital financial-assistance QA and evaluates an evidence-aware architecture that combines generic retrieval with evidence-specific mechanisms.

RQ1: Retrieval
How does the evidence-aware retrieval architecture compare with dense, BM25, and hybrid reciprocal-rank-fusion retrieval in recovering the evidence required for hospital financial-assistance questions?

RQ2: Evidence Type
How does retrieval performance vary across different evidence needs, including eligibility, applications, policy scope, hospital discounts, provider participation, and cross-source questions?

RQ3: Language Model Behaviour
When retrieved evidence is held fixed, how do Llama 3.2 3B, Qwen2.5 3B, and Phi-3 Mini 3.8B differ in answer correctness, evidence grounding, completeness, and abstention behaviour?

RQ4: Retrieval Sufficiency and Generation
To what extent do generation outcomes differ between the complete end-to-end benchmark and questions for which the retrieval stage supplies sufficient evidence?

Contribution 1: Heterogeneous Evidence Formulation
The study formulates hospital financial-assistance QA as a heterogeneous evidence problem involving policy documents, application instructions, structured eligibility and discount evidence, provider participation lists, and cross-source evidence requirements.

Contribution 2: Evidence-Aware RAG Architecture
The study develops an evidence-aware RAG architecture that combines generic retrieval with specialised mechanisms for structured eligibility evidence, hospital discount evidence, policy and application evidence, exact provider lookup, and cross-source evidence aggregation.

Contribution 3: Evidence-Level Benchmark and Evaluation
The study constructs a 60-question benchmark across eight categories with prospectively specified evidence requirements.

Retrieval and generation are evaluated separately using measures that include:

required-evidence success;
evidence completeness;
retrieval depth;
correctness;
grounding;
answer completeness;
abstention correctness; and
unnecessary abstention.
Contribution 4: Retrieval Ablation
The study compares Dense, BM25, Hybrid RRF, and the complete evidence-aware architecture.

Retrieval-depth analysis additionally evaluates generic retrieval at:

k = 1, 3, 5, 10, and 20.

Provider-required and non-provider questions are analysed separately to avoid attributing the full architecture's provider-list capability to general document-retrieval superiority.

Contribution 5: Controlled Small-LLM Comparison
The study compares three small local language models using the same frozen questions, retrieved evidence, prompting conditions, and generation configuration.

This design allows differences in generator behaviour to be studied without changing the retrieved evidence between models.

Interpretation Discipline
The study will distinguish descriptive performance differences from statistically supported differences.

The study will not claim universal superiority of the full retrieval architecture if improvements are concentrated in particular evidence types.

The study will not claim statistically significant superiority among language models unless supported by the paired statistical tests.

The study will not claim to be the first healthcare RAG system, the first heterogeneous RAG architecture, the first routed RAG system, or the first evaluation of abstention.

Intended Central Argument
Reliable RAG for heterogeneous healthcare-administrative evidence cannot be reduced to selecting one universally superior retriever or language model.

The study examines whether matching retrieval mechanisms to evidence requirements, explicitly composing cross-source evidence, and separating retrieval sufficiency from generator behaviour provides a more informative account of RAG performance in hospital financial-assistance question answering.