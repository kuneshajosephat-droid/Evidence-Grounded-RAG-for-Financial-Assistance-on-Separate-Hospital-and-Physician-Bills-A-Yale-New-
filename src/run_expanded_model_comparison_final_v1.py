
from pathlib import Path
import json
import time
import urllib.request
import urllib.error

import pandas as pd


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "data"
    / "expanded_benchmark_60_v1.csv"
)

FROZEN_RETRIEVAL_FILE = (
    PROJECT_ROOT
    / "data"
    / "expanded_retrieval_results_frozen_v1.csv"
)

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
)

RESULTS_FILE = (
    RESULTS_DIR
    / "expanded_model_responses_v1.csv"
)

EVIDENCE_PACKAGES_FILE = (
    RESULTS_DIR
    / "expanded_model_evidence_packages_v1.json"
)


# =========================================================
# Ollama configuration
# =========================================================

OLLAMA_URL = "http://localhost:11434/api/generate"

MODELS = [
    {
        "model_label": "Llama 3.2 3B",
        "ollama_model": "llama3.2:3b",
    },
    {
        "model_label": "Qwen2.5 3B",
        "ollama_model": "qwen2.5:3b",
    },
    {
        "model_label": "Phi-3 Mini 3.8B",
        "ollama_model": "phi3:mini",
    },
]


# =========================================================
# Fixed generation configuration
# =========================================================

TEMPERATURE = 0.0
SEED = 42
NUM_PREDICT = 300

EXPECTED_QUESTIONS = 60
EXPECTED_MODELS = 3
EXPECTED_RESPONSES = 180


# =========================================================
# Helpers
# =========================================================

def clean_value(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def ensure_directories():
    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


# =========================================================
# Load and validate frozen benchmark
# =========================================================

def load_benchmark():
    if not BENCHMARK_FILE.exists():
        raise FileNotFoundError(
            f"Benchmark file not found:\n"
            f"{BENCHMARK_FILE}"
        )

    df = pd.read_csv(
        BENCHMARK_FILE
    )

    if len(df) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} questions, "
            f"found {len(df)}."
        )

    if df["question_id"].nunique() != EXPECTED_QUESTIONS:
        raise ValueError(
            "Question IDs are not unique."
        )

    if df["question"].nunique() != EXPECTED_QUESTIONS:
        raise ValueError(
            "Question texts are not unique."
        )

    frozen = (
        df["frozen"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    if not frozen.eq("yes").all():
        raise ValueError(
            "All benchmark questions must be frozen."
        )

    return df


# =========================================================
# Load and validate frozen retrieval results
# =========================================================

def load_frozen_retrieval():
    if not FROZEN_RETRIEVAL_FILE.exists():
        raise FileNotFoundError(
            "Frozen retrieval file not found:\n"
            f"{FROZEN_RETRIEVAL_FILE}"
        )

    df = pd.read_csv(
        FROZEN_RETRIEVAL_FILE
    )

    if len(df) != EXPECTED_QUESTIONS:
        raise ValueError(
            "Frozen retrieval file must contain "
            f"{EXPECTED_QUESTIONS} rows."
        )

    if df["question_id"].nunique() != EXPECTED_QUESTIONS:
        raise ValueError(
            "Frozen retrieval question IDs are not unique."
        )

    errors = (
        df["evaluation_error"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .sum()
    )

    if errors != 0:
        raise ValueError(
            "Frozen retrieval file contains "
            f"{errors} evaluation error(s)."
        )

    return df


# =========================================================
# Join benchmark and frozen retrieval
# =========================================================

def build_experimental_table(
    benchmark,
    retrieval,
):
    benchmark_ids = set(
        benchmark["question_id"].astype(str)
    )

    retrieval_ids = set(
        retrieval["question_id"].astype(str)
    )

    if benchmark_ids != retrieval_ids:
        raise ValueError(
            "Benchmark and retrieval question IDs "
            "do not match exactly."
        )

    retrieval_columns = [
        "question_id",
        "actual_route",
        "actual_evidence_status",
        "retrieved_evidence",
        "evidence_sufficient",
        "evidence_completeness",
        "retrieval_failure_type",
    ]

    merged = benchmark.merge(
        retrieval[retrieval_columns],
        on="question_id",
        how="left",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_QUESTIONS:
        raise ValueError(
            "Merged experimental table does not "
            "contain exactly 60 questions."
        )

    return merged


# =========================================================
# Parse frozen evidence JSON
# =========================================================

def parse_retrieved_evidence(value):
    if pd.isna(value):
        return []

    text = str(value).strip()

    if not text:
        return []

    try:
        evidence = json.loads(text)

    except json.JSONDecodeError as error:
        raise ValueError(
            "Could not parse frozen retrieved evidence."
        ) from error

    if not isinstance(evidence, list):
        raise ValueError(
            "Frozen retrieved evidence must be a list."
        )

    return evidence


# =========================================================
# Convert frozen evidence to model-neutral text
# =========================================================

def build_evidence_text(evidence):
    if not evidence:
        return (
            "No supporting evidence was established "
            "from the frozen YNHHS evidence package."
        )

    sections = []

    for number, item in enumerate(
        evidence,
        start=1,
    ):
        # -------------------------------------------------
        # Provider-list evidence
        # -------------------------------------------------

        if item.get("provider_name"):
            section = [
                f"Evidence {number}:",
                "Evidence type: Provider list",
                f"Source: {item.get('source_file', '')}",
                (
                    "Provider: "
                    f"{item.get('provider_name', '')}"
                ),
            ]

            degree = item.get(
                "degree",
                "",
            )

            department = item.get(
                "department",
                "",
            )

            office = item.get(
                "office",
                "",
            )

            address = item.get(
                "address",
                "",
            )

            location = item.get(
                "city_state_zip",
                "",
            )

            if degree:
                section.append(
                    f"Degree: {degree}"
                )

            if department:
                section.append(
                    f"Department: {department}"
                )

            if office:
                section.append(
                    f"Office: {office}"
                )

            if address:
                section.append(
                    f"Address: {address}"
                )

            if location:
                section.append(
                    f"Location: {location}"
                )

            sections.append(
                "\n".join(section)
            )

            continue

        # -------------------------------------------------
        # Normal evidence-unit chunk
        # -------------------------------------------------

        section = [
            f"Evidence {number}:",
            "Evidence type: Document",
            f"Evidence ID: {item.get('chunk_id', '')}",
            f"Source: {item.get('source_file', '')}",
            f"Page: {item.get('page', '')}",
            f"Text: {item.get('text', '')}",
        ]

        sections.append(
            "\n".join(section)
        )

    return "\n\n".join(
        sections
    )


# =========================================================
# Freeze model-ready evidence packages
# =========================================================

def build_model_evidence_packages(
    experimental_table,
):
    packages = []

    for _, row in experimental_table.iterrows():
        question_id = clean_value(
            row["question_id"]
        )

        question = clean_value(
            row["question"]
        )

        evidence = parse_retrieved_evidence(
            row["retrieved_evidence"]
        )

        evidence_text = build_evidence_text(
            evidence
        )

        package = {
            "question_id":
                question_id,

            "category":
                clean_value(
                    row["category"]
                ),

            "question":
                question,

            "actual_route":
                clean_value(
                    row["actual_route"]
                ),

            "actual_evidence_status":
                clean_value(
                    row["actual_evidence_status"]
                ),

            "evidence_sufficient":
                int(
                    row["evidence_sufficient"]
                ),

            "evidence_completeness":
                float(
                    row["evidence_completeness"]
                ),

            "retrieval_failure_type":
                clean_value(
                    row["retrieval_failure_type"]
                ),

            "evidence_text":
                evidence_text,

            "raw_evidence":
                evidence,
        }

        packages.append(
            package
        )

    if len(packages) != EXPECTED_QUESTIONS:
        raise ValueError(
            "Expected exactly 60 model evidence packages."
        )

    with EVIDENCE_PACKAGES_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            packages,
            file,
            ensure_ascii=False,
            indent=2,
            default=str,
        )

    return packages


# =========================================================
# Fixed prompt
# =========================================================

def build_prompt(
    question,
    evidence_text,
):
    return f"""You are answering a question about Yale New Haven Health financial assistance.

Use ONLY the supplied evidence.

Rules:
1. Do not use outside knowledge.
2. Do not invent facts, eligibility requirements, discounts, provider coverage, or policy details.
3. Answer every part of the question that is directly supported by the supplied evidence.
4. If the supplied evidence is insufficient to establish the requested answer, respond exactly with: Cannot verify.
5. For provider coverage:
   - An exact supported match in the participating provider evidence means: Listed as covered.
   - An exact supported match in the non-participating provider evidence means: Explicitly listed as not covered.
   - If the evidence does not establish a reliable provider classification, respond exactly with: Cannot verify.
6. Do not infer that a provider is not covered merely because participating-provider evidence is absent.
7. Keep the answer concise.
8. When evidence supports the answer, cite the relevant supplied source filename in square brackets.

QUESTION:
{question}

SUPPLIED EVIDENCE:
{evidence_text}

ANSWER:
"""


# =========================================================
# Ollama call
# =========================================================

def call_ollama(
    model,
    prompt,
):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_predict": NUM_PREDICT,
        },
    }

    data = json.dumps(
        payload
    ).encode("utf-8")

    request = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={
            "Content-Type":
                "application/json"
        },
        method="POST",
    )

    start = time.perf_counter()

    try:
        with urllib.request.urlopen(
            request,
            timeout=600,
        ) as response:
            body = json.loads(
                response
                .read()
                .decode("utf-8")
            )

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Ollama request failed for model {model}: "
            f"{error}"
        ) from error

    elapsed = (
        time.perf_counter()
        - start
    )

    return {
        "response":
            body.get(
                "response",
                "",
            ).strip(),

        "elapsed_seconds":
            round(
                elapsed,
                3,
            ),

        "prompt_eval_count":
            body.get(
                "prompt_eval_count"
            ),

        "eval_count":
            body.get(
                "eval_count"
            ),

        "eval_duration":
            body.get(
                "eval_duration"
            ),
    }


# =========================================================
# Save progress
# =========================================================

def save_results(output_rows):
    pd.DataFrame(
        output_rows
    ).to_csv(
        RESULTS_FILE,
        index=False,
        encoding="utf-8-sig",
    )


# =========================================================
# Formal expanded comparison
# =========================================================

def main():
    ensure_directories()

    print("=" * 72)
    print(
        "YNHHS RAG - EXPANDED THREE-MODEL COMPARISON V1"
    )
    print("=" * 72)

    benchmark = load_benchmark()

    retrieval = load_frozen_retrieval()

    experimental_table = (
        build_experimental_table(
            benchmark,
            retrieval,
        )
    )

    print(
        f"\nQuestions: "
        f"{len(experimental_table)}"
    )

    print(
        f"Models   : "
        f"{len(MODELS)}"
    )

    print(
        f"Expected responses: "
        f"{EXPECTED_RESPONSES}"
    )

    # -----------------------------------------------------
    # Build model-neutral evidence packages using only the
    # already-frozen retrieval output.
    # -----------------------------------------------------

    evidence_packages = (
        build_model_evidence_packages(
            experimental_table
        )
    )

    package_lookup = {
        package["question_id"]:
            package
        for package in evidence_packages
    }

    print(
        f"\nFrozen model evidence packages: "
        f"{len(evidence_packages)}"
    )

    output_rows = []

    total_runs = (
        EXPECTED_QUESTIONS
        * EXPECTED_MODELS
    )

    run_number = 0

    # -----------------------------------------------------
    # Generate responses
    # -----------------------------------------------------

    for _, row in experimental_table.iterrows():
        question_id = clean_value(
            row["question_id"]
        )

        question = clean_value(
            row["question"]
        )

        package = package_lookup[
            question_id
        ]

        evidence_text = package[
            "evidence_text"
        ]

        prompt = build_prompt(
            question,
            evidence_text,
        )

        for model_info in MODELS:
            run_number += 1

            model_label = model_info[
                "model_label"
            ]

            ollama_model = model_info[
                "ollama_model"
            ]

            print(
                f"\n[{run_number}/{total_runs}] "
                f"{question_id} | {model_label}"
            )

            generation = call_ollama(
                ollama_model,
                prompt,
            )

            answer = generation[
                "response"
            ]

            print(
                f"  Response: "
                f"{answer[:180]}"
            )

            output_rows.append(
                {
                    "question_id":
                        question_id,

                    "category":
                        clean_value(
                            row["category"]
                        ),

                    "question":
                        question,

                    "reference_answer":
                        clean_value(
                            row[
                                "reference_answer"
                            ]
                        ),

                    "reference_source":
                        clean_value(
                            row[
                                "reference_source"
                            ]
                        ),

                    "expected_semantic_route":
                        clean_value(
                            row[
                                "expected_semantic_route"
                            ]
                        ),

                    "actual_route":
                        clean_value(
                            row[
                                "actual_route"
                            ]
                        ),

                    "expected_evidence_status":
                        clean_value(
                            row[
                                "expected_evidence_status"
                            ]
                        ),

                    "actual_evidence_status":
                        clean_value(
                            row[
                                "actual_evidence_status"
                            ]
                        ),

                    "coverage_label":
                        clean_value(
                            row[
                                "coverage_label"
                            ]
                        ),

                    "answerable":
                        clean_value(
                            row[
                                "answerable"
                            ]
                        ),

                    "evidence_sufficient":
                        int(
                            row[
                                "evidence_sufficient"
                            ]
                        ),

                    "evidence_completeness":
                        float(
                            row[
                                "evidence_completeness"
                            ]
                        ),

                    "retrieval_failure_type":
                        clean_value(
                            row[
                                "retrieval_failure_type"
                            ]
                        ),

                    "evidence_text":
                        evidence_text,

                    "model_label":
                        model_label,

                    "ollama_model":
                        ollama_model,

                    "prompt":
                        prompt,

                    "model_response":
                        answer,

                    "temperature":
                        TEMPERATURE,

                    "seed":
                        SEED,

                    "num_predict":
                        NUM_PREDICT,

                    "elapsed_seconds":
                        generation[
                            "elapsed_seconds"
                        ],

                    "prompt_eval_count":
                        generation[
                            "prompt_eval_count"
                        ],

                    "eval_count":
                        generation[
                            "eval_count"
                        ],

                    "eval_duration":
                        generation[
                            "eval_duration"
                        ],
                }
            )

            # Save after every response.
            save_results(
                output_rows
            )

    # -----------------------------------------------------
    # Final integrity checks
    # -----------------------------------------------------

    results_df = pd.DataFrame(
        output_rows
    )

    if len(results_df) != EXPECTED_RESPONSES:
        raise ValueError(
            f"Expected {EXPECTED_RESPONSES} responses, "
            f"found {len(results_df)}."
        )

    per_model = (
        results_df
        .groupby(
            "ollama_model"
        )
        .size()
    )

    if len(per_model) != EXPECTED_MODELS:
        raise ValueError(
            "Expected exactly three models "
            "in the final results."
        )

    if not all(
        count == EXPECTED_QUESTIONS
        for count in per_model
    ):
        raise ValueError(
            "Each model must have exactly "
            "60 responses."
        )

    per_question = (
        results_df
        .groupby(
            "question_id"
        )
        .size()
    )

    if not all(
        count == EXPECTED_MODELS
        for count in per_question
    ):
        raise ValueError(
            "Each question must have exactly "
            "three model responses."
        )

    duplicated_pairs = (
        results_df
        .duplicated(
            subset=[
                "question_id",
                "ollama_model",
            ]
        )
        .sum()
    )

    if duplicated_pairs != 0:
        raise ValueError(
            "Duplicate question/model pairs "
            "were found."
        )

    print(
        "\n" + "=" * 72
    )

    print(
        "EXPANDED MODEL COMPARISON COMPLETE"
    )

    print("=" * 72)

    print(
        f"\nResponses produced: "
        f"{len(results_df)}"
    )

    print(
        "\nResponses per model:"
    )

    print(
        per_model.to_string()
    )

    print(
        f"\nEvidence packages:\n"
        f"{EVIDENCE_PACKAGES_FILE}"
    )

    print(
        f"\nModel responses:\n"
        f"{RESULTS_FILE}"
    )


if __name__ == "__main__":
    main()