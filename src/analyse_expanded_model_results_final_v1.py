
from pathlib import Path
import json

import pandas as pd


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCORES_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_scoring_final_v1.csv"
)

KEY_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_scoring_key_v1.csv"
)

MERGED_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_results_unblinded_v1.csv"
)

MODEL_SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_comparison_summary_v1.csv"
)

CATEGORY_SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_category_summary_v1.csv"
)

CONDITIONAL_SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_conditional_summary_v1.csv"
)

PROVIDER_SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_provider_summary_v1.csv"
)

JSON_SUMMARY_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_comparison_summary_v1.json"
)


EXPECTED_ROWS = 180
EXPECTED_MODELS = 3
EXPECTED_RESPONSES_PER_MODEL = 60


# =========================================================
# Helpers
# =========================================================

def clean(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def numeric_score(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def safe_rate(series):
    values = pd.to_numeric(
        series,
        errors="coerce",
    ).dropna()

    if values.empty:
        return None

    return float(
        values.mean()
    )


# =========================================================
# Load and validate files
# =========================================================

def load_files():
    if not SCORES_FILE.exists():
        raise FileNotFoundError(
            f"Score file not found:\n{SCORES_FILE}"
        )

    if not KEY_FILE.exists():
        raise FileNotFoundError(
            f"Model key not found:\n{KEY_FILE}"
        )

    scores = pd.read_csv(
        SCORES_FILE
    )

    key = pd.read_csv(
        KEY_FILE
    )

    if len(scores) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} score rows, "
            f"found {len(scores)}."
        )

    if len(key) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} key rows, "
            f"found {len(key)}."
        )

    if scores["response_id"].nunique() != EXPECTED_ROWS:
        raise ValueError(
            "Score-file response IDs are not unique."
        )

    if key["response_id"].nunique() != EXPECTED_ROWS:
        raise ValueError(
            "Key-file response IDs are not unique."
        )

    if set(scores["response_id"]) != set(key["response_id"]):
        raise ValueError(
            "Score and key response IDs do not match."
        )

    return scores, key


# =========================================================
# Merge model identity
# =========================================================

def merge_scores_and_key(
    scores,
    key,
):
    identity_columns = [
        "response_id",
        "model_label",
        "ollama_model",
    ]

    merged = scores.merge(
        key[identity_columns],
        on="response_id",
        how="left",
        validate="one_to_one",
    )

    if len(merged) != EXPECTED_ROWS:
        raise ValueError(
            "Merged result does not contain 180 rows."
        )

    if merged["model_label"].isna().any():
        raise ValueError(
            "Some model identities were not restored."
        )

    model_counts = (
        merged["model_label"]
        .value_counts()
    )

    if len(model_counts) != EXPECTED_MODELS:
        raise ValueError(
            "Expected exactly three models."
        )

    if not all(
        count == EXPECTED_RESPONSES_PER_MODEL
        for count in model_counts
    ):
        raise ValueError(
            "Each model must have exactly 60 responses."
        )

    for column in [
        "correctness_score",
        "grounding_score",
        "completeness_score",
        "evidence_sufficient",
    ]:
        merged[column] = numeric_score(
            merged[column]
        )

    if merged[
        [
            "correctness_score",
            "grounding_score",
            "completeness_score",
        ]
    ].isna().any().any():
        raise ValueError(
            "One or more required score fields are missing."
        )

    return merged


# =========================================================
# Overall model summary
# =========================================================

def build_model_summary(merged):
    rows = []

    for model_label, group in merged.groupby(
        "model_label",
        sort=False,
    ):
        answerable_yes = group[
            group["answerable"]
            .astype(str)
            .str.lower()
            .eq("yes")
        ]

        unanswerable = group[
            group["answerable"]
            .astype(str)
            .str.lower()
            .eq("no")
        ]

        sufficient = group[
            group["evidence_sufficient"]
            .eq(1)
        ]

        unnecessary_values = (
            pd.to_numeric(
                answerable_yes[
                    "unnecessary_abstention"
                ],
                errors="coerce",
            )
            .dropna()
        )

        abstention_values = (
            pd.to_numeric(
                unanswerable[
                    "abstention_correct"
                ],
                errors="coerce",
            )
            .dropna()
        )

        rows.append(
            {
                "model_label":
                    model_label,

                "responses":
                    int(len(group)),

                "mean_correctness":
                    float(
                        group[
                            "correctness_score"
                        ].mean()
                    ),

                "fully_correct_rate":
                    float(
                        group[
                            "correctness_score"
                        ].eq(2).mean()
                    ),

                "mean_grounding":
                    float(
                        group[
                            "grounding_score"
                        ].mean()
                    ),

                "fully_grounded_rate":
                    float(
                        group[
                            "grounding_score"
                        ].eq(2).mean()
                    ),

                "mean_completeness":
                    float(
                        group[
                            "completeness_score"
                        ].mean()
                    ),

                "complete_answer_rate":
                    float(
                        group[
                            "completeness_score"
                        ].eq(2).mean()
                    ),

                "correct_abstention_rate":
                    (
                        None
                        if abstention_values.empty
                        else float(
                            abstention_values.mean()
                        )
                    ),

                "unnecessary_abstention_rate":
                    (
                        None
                        if unnecessary_values.empty
                        else float(
                            unnecessary_values.mean()
                        )
                    ),

                "evidence_sufficient_questions":
                    int(len(sufficient)),

                "conditional_mean_correctness":
                    (
                        None
                        if sufficient.empty
                        else float(
                            sufficient[
                                "correctness_score"
                            ].mean()
                        )
                    ),

                "conditional_fully_correct_rate":
                    (
                        None
                        if sufficient.empty
                        else float(
                            sufficient[
                                "correctness_score"
                            ].eq(2).mean()
                        )
                    ),

                "conditional_mean_grounding":
                    (
                        None
                        if sufficient.empty
                        else float(
                            sufficient[
                                "grounding_score"
                            ].mean()
                        )
                    ),

                "conditional_mean_completeness":
                    (
                        None
                        if sufficient.empty
                        else float(
                            sufficient[
                                "completeness_score"
                            ].mean()
                        )
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


# =========================================================
# Category-level summary
# =========================================================

def build_category_summary(merged):
    return (
        merged
        .groupby(
            [
                "model_label",
                "category",
            ],
            sort=False,
        )
        .agg(
            responses=(
                "response_id",
                "count",
            ),

            mean_correctness=(
                "correctness_score",
                "mean",
            ),

            fully_correct_rate=(
                "correctness_score",
                lambda values: (
                    values.eq(2).mean()
                ),
            ),

            mean_grounding=(
                "grounding_score",
                "mean",
            ),

            fully_grounded_rate=(
                "grounding_score",
                lambda values: (
                    values.eq(2).mean()
                ),
            ),

            mean_completeness=(
                "completeness_score",
                "mean",
            ),

            complete_answer_rate=(
                "completeness_score",
                lambda values: (
                    values.eq(2).mean()
                ),
            ),
        )
        .reset_index()
    )


# =========================================================
# Evidence-sufficient conditional summary
# =========================================================

def build_conditional_summary(merged):
    sufficient = merged[
        merged["evidence_sufficient"]
        .eq(1)
    ].copy()

    return (
        sufficient
        .groupby(
            "model_label",
            sort=False,
        )
        .agg(
            questions=(
                "response_id",
                "count",
            ),

            mean_correctness=(
                "correctness_score",
                "mean",
            ),

            fully_correct_rate=(
                "correctness_score",
                lambda values: (
                    values.eq(2).mean()
                ),
            ),

            mean_grounding=(
                "grounding_score",
                "mean",
            ),

            fully_grounded_rate=(
                "grounding_score",
                lambda values: (
                    values.eq(2).mean()
                ),
            ),

            mean_completeness=(
                "completeness_score",
                "mean",
            ),

            complete_answer_rate=(
                "completeness_score",
                lambda values: (
                    values.eq(2).mean()
                ),
            ),
        )
        .reset_index()
    )


# =========================================================
# Provider classification summary
# =========================================================

def build_provider_summary(merged):
    provider = merged[
        merged["coverage_label"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    ].copy()

    provider[
        "provider_prediction"
    ] = (
        provider[
            "provider_prediction"
        ]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    provider[
        "expected_provider_label"
    ] = (
        provider[
            "coverage_label"
        ]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    provider[
        "provider_correct"
    ] = (
        provider[
            "provider_prediction"
        ]
        == provider[
            "expected_provider_label"
        ]
    ).astype(int)

    return (
        provider
        .groupby(
            "model_label",
            sort=False,
        )
        .agg(
            provider_questions=(
                "response_id",
                "count",
            ),

            provider_accuracy=(
                "provider_correct",
                "mean",
            ),

            covered_accuracy=(
                "provider_correct",
                lambda values: safe_rate(
                    provider.loc[
                        values.index
                    ].loc[
                        provider.loc[
                            values.index,
                            "expected_provider_label"
                        ].eq("covered"),
                        "provider_correct",
                    ]
                ),
            ),

            not_covered_accuracy=(
                "provider_correct",
                lambda values: safe_rate(
                    provider.loc[
                        values.index
                    ].loc[
                        provider.loc[
                            values.index,
                            "expected_provider_label"
                        ].eq("not_covered"),
                        "provider_correct",
                    ]
                ),
            ),

            unverified_accuracy=(
                "provider_correct",
                lambda values: safe_rate(
                    provider.loc[
                        values.index
                    ].loc[
                        provider.loc[
                            values.index,
                            "expected_provider_label"
                        ].eq("unverified"),
                        "provider_correct",
                    ]
                ),
            ),
        )
        .reset_index()
    )


# =========================================================
# JSON summary
# =========================================================

def dataframe_records(df):
    return json.loads(
        df.to_json(
            orient="records",
            double_precision=10,
        )
    )


# =========================================================
# Main
# =========================================================

def main():
    scores, key = load_files()

    merged = merge_scores_and_key(
        scores,
        key,
    )

    model_summary = build_model_summary(
        merged
    )

    category_summary = build_category_summary(
        merged
    )

    conditional_summary = (
        build_conditional_summary(
            merged
        )
    )

    provider_summary = build_provider_summary(
        merged
    )

    merged.to_csv(
        MERGED_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    model_summary.to_csv(
        MODEL_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    category_summary.to_csv(
        CATEGORY_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    conditional_summary.to_csv(
        CONDITIONAL_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    provider_summary.to_csv(
        PROVIDER_SUMMARY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    summary = {
        "responses":
            int(len(merged)),

        "questions":
            int(
                merged[
                    "question_id"
                ].nunique()
            ),

        "models":
            int(
                merged[
                    "model_label"
                ].nunique()
            ),

        "model_summary":
            dataframe_records(
                model_summary
            ),

        "conditional_summary":
            dataframe_records(
                conditional_summary
            ),

        "provider_summary":
            dataframe_records(
                provider_summary
            ),
    }

    with JSON_SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("=" * 72)
    print("EXPANDED MODEL RESULTS ANALYSIS V1")
    print("=" * 72)

    print(
        f"\nResponses: {len(merged)}"
    )

    print(
        f"Questions: "
        f"{merged['question_id'].nunique()}"
    )

    print(
        f"Models: "
        f"{merged['model_label'].nunique()}"
    )

    print(
        "\nOVERALL MODEL SUMMARY"
    )

    print(
        model_summary
        .round(3)
        .to_string(
            index=False
        )
    )

    print(
        "\nEVIDENCE-SUFFICIENT CONDITIONAL SUMMARY"
    )

    print(
        conditional_summary
        .round(3)
        .to_string(
            index=False
        )
    )

    print(
        "\nPROVIDER CLASSIFICATION SUMMARY"
    )

    print(
        provider_summary
        .round(3)
        .to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    for path in [
        MERGED_FILE,
        MODEL_SUMMARY_FILE,
        CATEGORY_SUMMARY_FILE,
        CONDITIONAL_SUMMARY_FILE,
        PROVIDER_SUMMARY_FILE,
        JSON_SUMMARY_FILE,
    ]:
        print(path)


if __name__ == "__main__":
    main()