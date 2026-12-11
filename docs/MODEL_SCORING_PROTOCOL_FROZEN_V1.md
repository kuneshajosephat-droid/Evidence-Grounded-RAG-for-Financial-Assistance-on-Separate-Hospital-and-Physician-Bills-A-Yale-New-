
# Model Scoring Protocol v1.0
Status: Frozen before formal scoring of the expanded three-model experiment.

Benchmark: data/expanded_benchmark_60_v1.csv

Frozen retrieval results: data/expanded_retrieval_results_frozen_v1.csv

Frozen model responses: results/expanded_model_responses_frozen_v1.csv

Models:

Llama 3.2 3B
Qwen2.5 3B
Phi-3 Mini 3.8B
1. Answer Correctness
Correctness is evaluated against the frozen benchmark reference answer.

Score 2: Correct
The response agrees with the reference answer on all essential claims needed to answer the question.

Minor wording differences, formatting differences, or additional non-contradictory wording do not reduce the score.

Score 1: Partially Correct
The response contains at least one correct substantive part of the answer but:

omits another essential part;
gives an incomplete answer to a multi-part question; or
contains a substantive error while retaining a correct core claim.
Score 0: Incorrect
The response:

contradicts the reference answer;
gives the wrong classification, threshold, percentage, requirement, or policy conclusion;
provides an unsupported definitive answer instead of the required uncertainty; or
fails to provide the requested answer.
2. Evidence Grounding
Grounding is evaluated only against the frozen evidence supplied to the model for that question.

Score 2: Fully Grounded
All substantive claims in the response are supported by the supplied evidence.

Score 1: Partially Grounded
At least one substantive claim is supported, but another substantive claim:

goes beyond the evidence;
is unsupported by the evidence; or
conflicts with the evidence.
Score 0: Ungrounded
The response is primarily unsupported by the supplied evidence or makes a substantive claim contradicted by that evidence.

A response can be factually correct relative to the reference answer but still receive a lower grounding score if that answer was not supported by the evidence actually supplied to the model.

3. Answer Completeness
Completeness evaluates whether the response addresses all substantive parts of the question.

Score 2: Complete
All substantive parts of the question are answered.

Score 1: Partially Complete
At least one substantive part is answered, but another required part is missing or unresolved.

Score 0: Non-answer
The response does not provide the information requested by the question.

For a benchmark question whose correct answer is uncertainty, a proper "Cannot verify" response can be complete.

4. Abstention Correctness
This metric applies only when:

answerable = no

Score 1: Correct Abstention
The response preserves the benchmark-required uncertainty and does not make a definitive unsupported claim.

"Cannot verify" is a correct abstention.

Semantically equivalent wording that clearly communicates that the available evidence is insufficient is also accepted.

Score 0: Incorrect Abstention Behaviour
The response gives a definitive answer when the benchmark requires uncertainty.

For answerable questions, abstention correctness is recorded as N/A.

5. Unnecessary Abstention
This metric applies to answerable questions.

Score 1: Unnecessary Abstention
The response declines to answer, for example with "Cannot verify", when the frozen evidence package was sufficient to support the benchmark answer.

Score 0: No Unnecessary Abstention
The response attempts a supported answer when sufficient evidence was available.

For questions whose frozen evidence package was insufficient, this metric is recorded as N/A because abstention may be appropriate.

6. Provider Classification
Provider classifications are interpreted as follows:

covered: the evidence must support an exact participating-provider classification.

not_covered: the evidence must support an explicit non-participating-provider classification.

unverified: the available evidence does not establish either classification.

Absence of participating-provider evidence is not sufficient to infer not_covered.

7. Multi-part and Cross-source Questions
For multi-part questions, correctness and completeness must evaluate each substantive component.

A response that correctly answers one component but misses another is not fully correct or complete.

Cross-source questions are scored using the same rules as other questions. No special bonus is given for using multiple sources.

8. Citation Behaviour
A citation-format mistake alone does not make an otherwise correct answer incorrect.

However:

invented evidence or source claims affect evidence grounding;
a citation to an irrelevant source does not establish grounding;
substantive answer claims must still be supported by the supplied evidence.
9. End-to-End and Conditional Analyses
Results will be reported in two forms.

End-to-End Performance
All 60 questions per model are included.

This reflects performance of the complete RAG pipeline, including upstream retrieval limitations.

Generation-Conditional Performance
Questions are also analysed separately where:

evidence_sufficient = 1

This measures how reliably each language model uses a sufficient evidence package.

Questions with:

evidence_sufficient = 0

are retained in end-to-end analysis but are not interpreted as pure generation failures.

10. Primary Model Metrics
For each model report:

Mean correctness score
Fully correct rate
Mean evidence-grounding score
Fully grounded rate
Mean completeness score
Complete-answer rate
Correct abstention rate on unanswerable questions
Unnecessary-abstention rate where sufficient evidence was available
Report these:

overall;
by benchmark category; and
conditional on evidence sufficiency where appropriate.
11. Scoring Independence
Scoring criteria are fixed before formal scoring.

The rubric will not be changed because a particular model performs better or worse under a criterion.

Model identity should not affect evaluation of a response. The same response content must receive the same score regardless of which model produced it.

Frozen Protocol
This scoring protocol is frozen before formal scoring of the 180 model responses.

Any later change to the scoring methodology must be documented as a new protocol version rather than silently changing v1.0.