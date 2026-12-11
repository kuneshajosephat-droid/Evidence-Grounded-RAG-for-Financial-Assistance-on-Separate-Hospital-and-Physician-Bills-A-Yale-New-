from pathlib import Path
import json

import pandas as pd

from retrieve_evidence_final_v1 import (
    FINAL_TOP_K,
    DENSE_CANDIDATES,
    BM25_CANDIDATES,
    RRF_K,
    load_evidence_retriever,
    dense_search,
    bm25_search,
    fuse_results,
)


# =========================================================
# Project paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_FILE = (
    PROJECT_ROOT
    / "data"
    / "expanded_benchmark_60_v1.csv"
)

FULL_ARCHITECTURE_FILE = (
    PROJECT_ROOT
    / "data"
    / "expanded_retrieval_results_frozen_v1.csv"
)

DETAIL_FILE = (
    PROJECT_ROOT
    / "results"
    / "retrieval_ablation_detailed_v1.csv"
)

DEPTH_SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "retrieval_ablation_depth_summary_v1.csv"
)

CATEGORY_SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "retrieval_ablation_category_summary_v1.csv"
)

ARCHITECTURE_COMPARISON_FILE = (
    PROJECT_ROOT
    / "results"
    / "retrieval_ablation_architecture_comparison_v1.csv"
)

SUMMARY_JSON_FILE = (
    PROJECT_ROOT
    / "results"
    / "retrieval_ablation_summary_v1.json"
)


# =========================================================
# Frozen experiment settings
# =========================================================

EXPECTED_QUESTIONS = 60

DEPTHS = [
    1,
    3,
    5,
    10,
    20,
]

GENERIC_METHODS = [
    "dense",
    "bm25",
    "hybrid_rrf",
]

FULL_METHOD = (
    "full_architecture_v1"
)


# =========================================================
# Frozen evidence aliases
# =========================================================

EVIDENCE_ID_ALIASES = {
    "structured_discount_lawrence_memorial_hospital":
        "structured_discount_lawrence_plus_memorial_hospital",

    "financial_assistance_policy_agb":
        "financial_assistance_policy_p003_c002",

    "structured_discount_table":
        "eligibility_guidelines_p001_c001",
}


# These requirements depend on deterministic provider-list
# lookup and cannot be satisfied by generic indexed-document
# retrieval alone.

PROVIDER_REQUIREMENTS = {
    "provider_lookup",
    "provider_lookup_both_lists",
}


# =========================================================
# General helpers
# =========================================================

def clean_value(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def split_required_evidence(value):
    if pd.isna(value):
        return []

    return [
        item.strip()
        for item in str(value).split(";")
        if item.strip()
    ]


def resolve_required_component(component):
    return EVIDENCE_ID_ALIASES.get(
        component,
        component,
    )


def is_provider_requirement(component):
    return component in PROVIDER_REQUIREMENTS


def json_list(values):
    return json.dumps(
        list(values),
        ensure_ascii=False,
    )


def safe_mean(series):
    numeric = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if numeric.empty:
        return None

    return float(
        numeric.mean()
    )


# =========================================================
# Load and validate benchmark
# =========================================================

def load_benchmark():
    if not BENCHMARK_FILE.exists():
        raise FileNotFoundError(
            f"Benchmark file not found:\n"
            f"{BENCHMARK_FILE}"
        )

    benchmark = pd.read_csv(
        BENCHMARK_FILE
    )

    required_columns = {
        "question_id",
        "category",
        "question",
        "required_evidence",
        "frozen",
    }

    missing_columns = (
        required_columns
        - set(benchmark.columns)
    )

    if missing_columns:
        raise ValueError(
            "Benchmark is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if len(benchmark) != EXPECTED_QUESTIONS:
        raise ValueError(
            f"Expected {EXPECTED_QUESTIONS} questions, "
            f"found {len(benchmark)}."
        )

    if benchmark["question_id"].nunique() != EXPECTED_QUESTIONS:
        raise ValueError(
            "Benchmark question IDs are not unique."
        )

    if benchmark["question"].nunique() != EXPECTED_QUESTIONS:
        raise ValueError(
            "Benchmark questions are not unique."
        )

    frozen_values = (
        benchmark["frozen"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if not frozen_values.eq("yes").all():
        raise ValueError(
            "All benchmark questions must be frozen."
        )

    return benchmark


# =========================================================
# Load frozen full-architecture results
# =========================================================

def load_full_architecture_results():
    if not FULL_ARCHITECTURE_FILE.exists():
        raise FileNotFoundError(
            "Frozen full-architecture result file "
            f"not found:\n{FULL_ARCHITECTURE_FILE}"
        )

    full = pd.read_csv(
        FULL_ARCHITECTURE_FILE
    )

    required_columns = {
        "question_id",
        "category",
        "question",
        "required_evidence",
        "required_evidence_hit",
        "required_components_total",
        "required_components_retrieved",
        "evidence_completeness",
        "hit_at_5",
        "evidence_sufficient",
        "retrieved_chunk_ids",
        "retrieved_evidence",
        "evaluation_error",
    }

    missing_columns = (
        required_columns
        - set(full.columns)
    )

    if missing_columns:
        raise ValueError(
            "Frozen full-architecture results are "
            "missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if len(full) != EXPECTED_QUESTIONS:
        raise ValueError(
            "Frozen full-architecture results must "
            f"contain {EXPECTED_QUESTIONS} rows."
        )

    if full["question_id"].nunique() != EXPECTED_QUESTIONS:
        raise ValueError(
            "Frozen full-architecture question IDs "
            "are not unique."
        )

    errors = (
        full["evaluation_error"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
        .sum()
    )

    if errors != 0:
        raise ValueError(
            "Frozen full-architecture results contain "
            f"{errors} evaluation error(s)."
        )

    return full


# =========================================================
# Convert ranked result IDs to chunk IDs
# =========================================================

def ranked_chunk_ids(
    ranked_results,
    metadata,
):
    chunk_ids = []

    for item in ranked_results:
        vector_id = item.get(
            "vector_id"
        )

        if vector_id is None:
            continue

        evidence = metadata[
            int(vector_id)
        ]

        chunk_id = evidence.get(
            "chunk_id"
        )

        if chunk_id:
            chunk_ids.append(
                str(chunk_id)
            )

    return chunk_ids


# =========================================================
# Evaluate one generic retrieval ranking at one depth
# =========================================================

def evaluate_generic_ranking(
    question_id,
    category,
    question,
    required_components,
    method,
    depth,
    ranked_ids,
):
    retrieved_ids = list(
        ranked_ids[:depth]
    )

    retrieved_set = set(
        retrieved_ids
    )

    component_results = []

    for component in required_components:
        resolved = resolve_required_component(
            component
        )

        if is_provider_requirement(component):
            retrieved = False

        else:
            retrieved = (
                resolved
                in retrieved_set
            )

        component_results.append(
            {
                "required_component":
                    component,

                "resolved_component":
                    resolved,

                "provider_requirement":
                    is_provider_requirement(
                        component
                    ),

                "retrieved":
                    bool(retrieved),
            }
        )

    total_components = len(
        component_results
    )

    retrieved_components = sum(
        int(item["retrieved"])
        for item in component_results
    )

    if total_components > 0:
        evidence_completeness = (
            retrieved_components
            / total_components
        )

        required_evidence_success = int(
            retrieved_components
            == total_components
        )

    else:
        evidence_completeness = None
        required_evidence_success = None

    non_provider_requirements = {
        resolve_required_component(
            component
        )
        for component in required_components
        if not is_provider_requirement(
            component
        )
    }

    # Hit@k measures whether at least one indexed evidence
    # requirement was retrieved. It is not applicable when
    # all required evidence components are provider lookups.

    if non_provider_requirements:
        hit_at_k = int(
            bool(
                non_provider_requirements
                .intersection(
                    retrieved_set
                )
            )
        )

    else:
        hit_at_k = None

    return {
        "question_id":
            question_id,

        "category":
            category,

        "question":
            question,

        "method":
            method,

        "k":
            depth,

        "required_evidence":
            ";".join(
                required_components
            ),

        "resolved_required_evidence":
            json_list(
                [
                    resolve_required_component(
                        component
                    )
                    for component
                    in required_components
                ]
            ),

        "retrieved_chunk_ids":
            json_list(
                retrieved_ids
            ),

        "required_components_total":
            total_components,

        "required_components_retrieved":
            retrieved_components,

        "evidence_completeness":
            evidence_completeness,

        "required_evidence_success":
            required_evidence_success,

        "hit_at_k":
            hit_at_k,

        "component_results":
            json.dumps(
                component_results,
                ensure_ascii=False,
            ),

        "source":
            "generic_retrieval_ablation",
    }


# =========================================================
# Convert frozen full architecture into common format
# =========================================================

def convert_full_architecture_results(
    benchmark,
    full,
):
    benchmark_ids = set(
        benchmark[
            "question_id"
        ].astype(str)
    )

    full_ids = set(
        full[
            "question_id"
        ].astype(str)
    )

    if benchmark_ids != full_ids:
        raise ValueError(
            "Benchmark and frozen full-architecture "
            "question IDs do not match."
        )

    rows = []

    for _, row in full.iterrows():
        required_components = (
            split_required_evidence(
                row["required_evidence"]
            )
        )

        hit_at_5 = pd.to_numeric(
            pd.Series(
                [
                    row["hit_at_5"]
                ]
            ),
            errors="coerce",
        ).iloc[0]

        if pd.isna(hit_at_5):
            hit_value = None
        else:
            hit_value = int(
                hit_at_5
            )

        retrieved_ids = clean_value(
            row["retrieved_chunk_ids"]
        )

        rows.append(
            {
                "question_id":
                    clean_value(
                        row["question_id"]
                    ),

                "category":
                    clean_value(
                        row["category"]
                    ),

                "question":
                    clean_value(
                        row["question"]
                    ),

                "method":
                    FULL_METHOD,

                "k":
                    FINAL_TOP_K,

                "required_evidence":
                    clean_value(
                        row["required_evidence"]
                    ),

                "resolved_required_evidence":
                    clean_value(
                        row.get(
                            "resolved_required_evidence",
                            "",
                        )
                    ),

                "retrieved_chunk_ids":
                    retrieved_ids,

                "required_components_total":
                    int(
                        row[
                            "required_components_total"
                        ]
                    ),

                "required_components_retrieved":
                    int(
                        row[
                            "required_components_retrieved"
                        ]
                    ),

                "evidence_completeness":
                    float(
                        row[
                            "evidence_completeness"
                        ]
                    ),

                "required_evidence_success":
                    int(
                        row[
                            "required_evidence_hit"
                        ]
                    ),

                "hit_at_k":
                    hit_value,

                "component_results":
                    clean_value(
                        row.get(
                            "component_results",
                            "",
                        )
                    ),

                "source":
                    "frozen_full_architecture_v1",
            }
        )

    return rows


# =========================================================
# Overall depth summary
# =========================================================

def build_depth_summary(
    detailed,
):
    generic = detailed[
        detailed["method"]
        .isin(
            GENERIC_METHODS
        )
    ].copy()

    rows = []

    for (
        method,
        depth,
    ), group in generic.groupby(
        [
            "method",
            "k",
        ],
        sort=False,
    ):
        rows.append(
            {
                "method":
                    method,

                "k":
                    int(depth),

                "questions":
                    int(len(group)),

                "required_evidence_success_rate":
                    safe_mean(
                        group[
                            "required_evidence_success"
                        ]
                    ),

                "mean_evidence_completeness":
                    safe_mean(
                        group[
                            "evidence_completeness"
                        ]
                    ),

                "hit_at_k":
                    safe_mean(
                        group[
                            "hit_at_k"
                        ]
                    ),

                "hit_at_k_applicable_questions":
                    int(
                        pd.to_numeric(
                            group[
                                "hit_at_k"
                            ],
                            errors="coerce",
                        )
                        .notna()
                        .sum()
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# =========================================================
# Architecture comparison summary at k=5
# =========================================================

def build_architecture_comparison(
    detailed,
):
    comparison = detailed[
        (
            detailed["k"].eq(
                FINAL_TOP_K
            )
        )
        &
        (
            detailed["method"].isin(
                GENERIC_METHODS
                + [
                    FULL_METHOD
                ]
            )
        )
    ].copy()

    rows = []

    method_order = (
        GENERIC_METHODS
        + [
            FULL_METHOD
        ]
    )

    for method in method_order:
        group = comparison[
            comparison["method"]
            .eq(method)
        ]

        if group.empty:
            raise ValueError(
                "Missing architecture-ablation rows "
                f"for method: {method}"
            )

        rows.append(
            {
                "method":
                    method,

                "k":
                    FINAL_TOP_K,

                "questions":
                    int(len(group)),

                "required_evidence_success_rate":
                    safe_mean(
                        group[
                            "required_evidence_success"
                        ]
                    ),

                "mean_evidence_completeness":
                    safe_mean(
                        group[
                            "evidence_completeness"
                        ]
                    ),

                "hit_at_5":
                    safe_mean(
                        group[
                            "hit_at_k"
                        ]
                    ),

                "hit_at_5_applicable_questions":
                    int(
                        pd.to_numeric(
                            group[
                                "hit_at_k"
                            ],
                            errors="coerce",
                        )
                        .notna()
                        .sum()
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# =========================================================
# Category-level summary
# =========================================================

def build_category_summary(
    detailed,
):
    comparison = detailed[
        detailed["k"].eq(
            FINAL_TOP_K
        )
    ].copy()

    return (
        comparison
        .groupby(
            [
                "method",
                "category",
            ],
            sort=False,
        )
        .agg(
            questions=(
                "question_id",
                "count",
            ),

            required_evidence_success_rate=(
                "required_evidence_success",
                "mean",
            ),

            mean_evidence_completeness=(
                "evidence_completeness",
                "mean",
            ),

            hit_at_5=(
                "hit_at_k",
                "mean",
            ),
        )
        .reset_index()
    )


# =========================================================
# Create JSON summary
# =========================================================

def dataframe_records(dataframe):
    return json.loads(
        dataframe.to_json(
            orient="records",
            double_precision=10,
        )
    )


# =========================================================
# Main experiment
# =========================================================

def main():
    print("=" * 72)
    print("YNHHS RAG - RETRIEVAL ABLATION V1")
    print("=" * 72)

    benchmark = load_benchmark()

    full_architecture = (
        load_full_architecture_results()
    )

    (
        metadata,
        index,
        model,
        bm25,
        config,
    ) = load_evidence_retriever()

    print(
        f"\nBenchmark questions: "
        f"{len(benchmark)}"
    )

    print(
        f"Evidence units: "
        f"{len(metadata)}"
    )

    print(
        f"Dense candidates: "
        f"{DENSE_CANDIDATES}"
    )

    print(
        f"BM25 candidates: "
        f"{BM25_CANDIDATES}"
    )

    print(
        f"RRF k: "
        f"{RRF_K}"
    )

    print(
        f"Depths: "
        f"{DEPTHS}"
    )

    detailed_rows = []

    # -----------------------------------------------------
    # Generic retrieval conditions
    # -----------------------------------------------------

    for row_number, row in benchmark.iterrows():
        question_id = clean_value(
            row["question_id"]
        )

        category = clean_value(
            row["category"]
        )

        question = clean_value(
            row["question"]
        )

        required_components = (
            split_required_evidence(
                row["required_evidence"]
            )
        )

        print(
            f"\n[{row_number + 1:02d}/"
            f"{EXPECTED_QUESTIONS}] "
            f"{question_id}"
        )

        dense_results = dense_search(
            question,
            index,
            model,
        )

        bm25_results = bm25_search(
            question,
            bm25,
            len(metadata),
        )

        fused_results = fuse_results(
            dense_results,
            bm25_results,
        )

        dense_ids = ranked_chunk_ids(
            dense_results,
            metadata,
        )

        bm25_ids = ranked_chunk_ids(
            bm25_results,
            metadata,
        )

        hybrid_ids = ranked_chunk_ids(
            fused_results,
            metadata,
        )

        method_rankings = {
            "dense":
                dense_ids,

            "bm25":
                bm25_ids,

            "hybrid_rrf":
                hybrid_ids,
        }

        for method, ranking in (
            method_rankings.items()
        ):
            for depth in DEPTHS:
                result = evaluate_generic_ranking(
                    question_id=
                        question_id,

                    category=
                        category,

                    question=
                        question,

                    required_components=
                        required_components,

                    method=
                        method,

                    depth=
                        depth,

                    ranked_ids=
                        ranking,
                )

                detailed_rows.append(
                    result
                )

        print(
            "  Dense@5 success: "
            f"{detailed_rows[-13]['required_evidence_success']}"
        )

        print(
            "  BM25@5 success : "
            f"{detailed_rows[-8]['required_evidence_success']}"
        )

        print(
            "  RRF@5 success  : "
            f"{detailed_rows[-3]['required_evidence_success']}"
        )

    # -----------------------------------------------------
    # Frozen full architecture
    # -----------------------------------------------------

    full_rows = (
        convert_full_architecture_results(
            benchmark,
            full_architecture,
        )
    )

    detailed_rows.extend(
        full_rows
    )

    detailed = pd.DataFrame(
        detailed_rows
    )

    expected_generic_rows = (
        EXPECTED_QUESTIONS
        * len(GENERIC_METHODS)
        * len(DEPTHS)
    )

    expected_total_rows = (
        expected_generic_rows
        + EXPECTED_QUESTIONS
    )

    if len(detailed) != expected_total_rows:
        raise ValueError(
            f"Expected {expected_total_rows} detailed "
            f"rows, found {len(detailed)}."
        )

    # -----------------------------------------------------
    # Summaries
    # -----------------------------------------------------

    depth_summary = build_depth_summary(
        detailed
    )

    architecture_comparison = (
        build_architecture_comparison(
            detailed
        )
    )

    category_summary = (
        build_category_summary(
            detailed
        )
    )

    # -----------------------------------------------------
    # Save outputs
    # -----------------------------------------------------

    DETAIL_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    detailed.to_csv(
        DETAIL_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    depth_summary.to_csv(
        DEPTH_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    category_summary.to_csv(
        CATEGORY_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    architecture_comparison.to_csv(
        ARCHITECTURE_COMPARISON_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "benchmark_questions":
            EXPECTED_QUESTIONS,

        "generic_methods":
            GENERIC_METHODS,

        "depths":
            DEPTHS,

        "dense_candidates":
            DENSE_CANDIDATES,

        "bm25_candidates":
            BM25_CANDIDATES,

        "rrf_k":
            RRF_K,

        "architecture_comparison":
            dataframe_records(
                architecture_comparison
            ),

        "depth_summary":
            dataframe_records(
                depth_summary
            ),
    }

    with SUMMARY_JSON_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    # -----------------------------------------------------
    # Print primary results
    # -----------------------------------------------------

    print(
        "\n" + "=" * 72
    )

    print(
        "ARCHITECTURE ABLATION AT K=5"
    )

    print("=" * 72)

    print(
        architecture_comparison
        .round(4)
        .to_string(
            index=False
        )
    )

    print(
        "\n" + "=" * 72
    )

    print(
        "GENERIC RETRIEVAL DEPTH SUMMARY"
    )

    print("=" * 72)

    print(
        depth_summary
        .round(4)
        .to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    for path in [
        DETAIL_FILE,
        DEPTH_SUMMARY_FILE,
        CATEGORY_SUMMARY_FILE,
        ARCHITECTURE_COMPARISON_FILE,
        SUMMARY_JSON_FILE,
    ]:
        print(path)


if __name__ == "__main__":
    main()