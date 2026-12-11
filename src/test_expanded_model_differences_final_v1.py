from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_results_unblinded_v1.csv"
)

PAIRWISE_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_pairwise_tests_v1.csv"
)

MCNEMAR_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_mcnemar_tests_v1.csv"
)


# =========================================================
# Configuration
# =========================================================

MODELS = [
    "Llama 3.2 3B",
    "Qwen2.5 3B",
    "Phi-3 Mini 3.8B",
]

ORDINAL_METRICS = [
    "correctness_score",
    "grounding_score",
    "completeness_score",
]

ALPHA = 0.05


# =========================================================
# Helpers
# =========================================================

def holm_adjust(p_values):
    """
    Holm adjustment for multiple pairwise comparisons.

    Returns adjusted p-values in the original order.
    """

    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    number = len(p_values)

    order = np.argsort(
        p_values
    )

    adjusted_sorted = np.empty(
        number,
        dtype=float,
    )

    running_maximum = 0.0

    for rank, original_index in enumerate(
        order
    ):
        multiplier = (
            number - rank
        )

        candidate = min(
            1.0,
            multiplier
            * p_values[original_index],
        )

        running_maximum = max(
            running_maximum,
            candidate,
        )

        adjusted_sorted[rank] = (
            running_maximum
        )

    adjusted = np.empty(
        number,
        dtype=float,
    )

    for sorted_position, original_index in enumerate(
        order
    ):
        adjusted[original_index] = (
            adjusted_sorted[
                sorted_position
            ]
        )

    return adjusted


def rank_biserial_from_differences(
    differences,
):
    """
    Paired rank-biserial effect size.

    Positive values favour model A.
    Negative values favour model B.
    """

    differences = np.asarray(
        differences,
        dtype=float,
    )

    differences = differences[
        differences != 0
    ]

    if len(differences) == 0:
        return 0.0

    absolute = np.abs(
        differences
    )

    ranks = pd.Series(
        absolute
    ).rank(
        method="average"
    ).to_numpy()

    positive_sum = ranks[
        differences > 0
    ].sum()

    negative_sum = ranks[
        differences < 0
    ].sum()

    denominator = (
        positive_sum
        + negative_sum
    )

    if denominator == 0:
        return 0.0

    return float(
        (
            positive_sum
            - negative_sum
        )
        / denominator
    )


def paired_metric_table(
    data,
    metric,
    only_sufficient=False,
):
    subset = data.copy()

    if only_sufficient:
        subset = subset[
            subset[
                "evidence_sufficient"
            ].eq(1)
        ]

    pivot = subset.pivot(
        index="question_id",
        columns="model_label",
        values=metric,
    )

    missing_models = (
        set(MODELS)
        - set(pivot.columns)
    )

    if missing_models:
        raise ValueError(
            f"Missing model columns for {metric}: "
            f"{sorted(missing_models)}"
        )

    return (
        pivot[MODELS]
        .dropna()
    )


# =========================================================
# Ordinal pairwise Wilcoxon tests
# =========================================================

def run_wilcoxon_tests(data):
    rows = []

    for scope, only_sufficient in [
        ("all_questions", False),
        ("evidence_sufficient_only", True),
    ]:
        for metric in ORDINAL_METRICS:
            pivot = paired_metric_table(
                data=data,
                metric=metric,
                only_sufficient=
                    only_sufficient,
            )

            for model_a, model_b in combinations(
                MODELS,
                2,
            ):
                values_a = pivot[
                    model_a
                ].to_numpy(
                    dtype=float
                )

                values_b = pivot[
                    model_b
                ].to_numpy(
                    dtype=float
                )

                differences = (
                    values_a
                    - values_b
                )

                nonzero_count = int(
                    np.count_nonzero(
                        differences
                    )
                )

                if nonzero_count == 0:
                    statistic = 0.0
                    p_value = 1.0

                else:
                    test = wilcoxon(
                        differences,
                        zero_method="wilcox",
                        alternative="two-sided",
                        method="auto",
                    )

                    statistic = float(
                        test.statistic
                    )

                    p_value = float(
                        test.pvalue
                    )

                rows.append(
                    {
                        "scope":
                            scope,

                        "metric":
                            metric,

                        "model_a":
                            model_a,

                        "model_b":
                            model_b,

                        "paired_questions":
                            int(len(pivot)),

                        "mean_a":
                            float(
                                values_a.mean()
                            ),

                        "mean_b":
                            float(
                                values_b.mean()
                            ),

                        "mean_difference_a_minus_b":
                            float(
                                differences.mean()
                            ),

                        "nonzero_pairs":
                            nonzero_count,

                        "wilcoxon_statistic":
                            statistic,

                        "p_value":
                            p_value,

                        "rank_biserial_effect":
                            rank_biserial_from_differences(
                                differences
                            ),
                    }
                )

    results = pd.DataFrame(
        rows
    )

    # Adjust the three model-comparison p-values separately
    # within each scope and metric.
    results[
        "p_value_holm"
    ] = np.nan

    for (
        scope,
        metric,
    ), indices in results.groupby(
        [
            "scope",
            "metric",
        ]
    ).groups.items():
        indices = list(
            indices
        )

        adjusted = holm_adjust(
            results.loc[
                indices,
                "p_value",
            ].to_numpy()
        )

        results.loc[
            indices,
            "p_value_holm",
        ] = adjusted

    results[
        "significant_holm_0_05"
    ] = (
        results[
            "p_value_holm"
        ]
        < ALPHA
    )

    return results


# =========================================================
# Exact McNemar tests on fully correct outcomes
# =========================================================

def run_mcnemar_tests(data):
    rows = []

    for scope, only_sufficient in [
        ("all_questions", False),
        ("evidence_sufficient_only", True),
    ]:
        pivot = paired_metric_table(
            data=data,
            metric="correctness_score",
            only_sufficient=only_sufficient,
        )

        binary = (
            pivot.eq(2)
            .astype(int)
        )

        for model_a, model_b in combinations(
            MODELS,
            2,
        ):
            a = binary[
                model_a
            ].to_numpy()

            b = binary[
                model_b
            ].to_numpy()

            both_incorrect = int(
                np.sum(
                    (a == 0)
                    & (b == 0)
                )
            )

            a_incorrect_b_correct = int(
                np.sum(
                    (a == 0)
                    & (b == 1)
                )
            )

            a_correct_b_incorrect = int(
                np.sum(
                    (a == 1)
                    & (b == 0)
                )
            )

            both_correct = int(
                np.sum(
                    (a == 1)
                    & (b == 1)
                )
            )

            table = [
                [
                    both_incorrect,
                    a_incorrect_b_correct,
                ],
                [
                    a_correct_b_incorrect,
                    both_correct,
                ],
            ]

            test = mcnemar(
                table,
                exact=True,
                correction=False,
            )

            rows.append(
                {
                    "scope":
                        scope,

                    "model_a":
                        model_a,

                    "model_b":
                        model_b,

                    "paired_questions":
                        int(len(binary)),

                    "both_incorrect":
                        both_incorrect,

                    "a_incorrect_b_correct":
                        a_incorrect_b_correct,

                    "a_correct_b_incorrect":
                        a_correct_b_incorrect,

                    "both_correct":
                        both_correct,

                    "fully_correct_rate_a":
                        float(
                            a.mean()
                        ),

                    "fully_correct_rate_b":
                        float(
                            b.mean()
                        ),

                    "mcnemar_statistic":
                        float(
                            test.statistic
                        ),

                    "p_value":
                        float(
                            test.pvalue
                        ),
                }
            )

    results = pd.DataFrame(
        rows
    )

    results[
        "p_value_holm"
    ] = np.nan

    for scope, indices in results.groupby(
        "scope"
    ).groups.items():
        indices = list(
            indices
        )

        adjusted = holm_adjust(
            results.loc[
                indices,
                "p_value",
            ].to_numpy()
        )

        results.loc[
            indices,
            "p_value_holm",
        ] = adjusted

    results[
        "significant_holm_0_05"
    ] = (
        results[
            "p_value_holm"
        ]
        < ALPHA
    )

    return results


# =========================================================
# Main
# =========================================================

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Unblinded result file not found:\n"
            f"{INPUT_FILE}"
        )

    data = pd.read_csv(
        INPUT_FILE
    )

    if len(data) != 180:
        raise ValueError(
            f"Expected 180 rows, found {len(data)}."
        )

    if data["question_id"].nunique() != 60:
        raise ValueError(
            "Expected 60 unique questions."
        )

    if data["model_label"].nunique() != 3:
        raise ValueError(
            "Expected exactly three models."
        )

    for metric in ORDINAL_METRICS:
        data[metric] = pd.to_numeric(
            data[metric],
            errors="raise",
        )

    data[
        "evidence_sufficient"
    ] = pd.to_numeric(
        data[
            "evidence_sufficient"
        ],
        errors="raise",
    )

    pairwise = run_wilcoxon_tests(
        data
    )

    mcnemar_results = run_mcnemar_tests(
        data
    )

    pairwise.to_csv(
        PAIRWISE_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    mcnemar_results.to_csv(
        MCNEMAR_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("=" * 72)
    print("PAIRED MODEL COMPARISON TESTS V1")
    print("=" * 72)

    display_columns = [
        "scope",
        "metric",
        "model_a",
        "model_b",
        "paired_questions",
        "mean_difference_a_minus_b",
        "p_value",
        "p_value_holm",
        "rank_biserial_effect",
        "significant_holm_0_05",
    ]

    print(
        "\nWILCOXON SIGNED-RANK TESTS"
    )

    print(
        pairwise[
            display_columns
        ]
        .round(4)
        .to_string(
            index=False
        )
    )

    print(
        "\nEXACT MCNEMAR TESTS "
        "FOR FULLY CORRECT RESPONSES"
    )

    print(
        mcnemar_results
        .round(4)
        .to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    print(
        PAIRWISE_FILE
    )

    print(
        MCNEMAR_FILE
    )


if __name__ == "__main__":
    main()