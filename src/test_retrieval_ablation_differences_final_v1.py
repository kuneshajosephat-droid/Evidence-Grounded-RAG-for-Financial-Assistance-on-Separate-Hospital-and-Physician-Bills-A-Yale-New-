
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
    / "retrieval_ablation_detailed_v1.csv"
)

MCNEMAR_FILE = (
    PROJECT_ROOT
    / "results"
    / "retrieval_ablation_mcnemar_tests_v1.csv"
)

WILCOXON_FILE = (
    PROJECT_ROOT
    / "results"
    / "retrieval_ablation_wilcoxon_tests_v1.csv"
)


# =========================================================
# Configuration
# =========================================================

METHODS = [
    "dense",
    "bm25",
    "hybrid_rrf",
    "full_architecture_v1",
]

TOP_K = 5
ALPHA = 0.05


# =========================================================
# Helpers
# =========================================================

def holm_adjust(p_values):
    p_values = np.asarray(
        p_values,
        dtype=float,
    )

    number = len(
        p_values
    )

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
        candidate = min(
            1.0,
            (
                number - rank
            )
            * p_values[
                original_index
            ],
        )

        running_maximum = max(
            running_maximum,
            candidate,
        )

        adjusted_sorted[
            rank
        ] = running_maximum

    adjusted = np.empty(
        number,
        dtype=float,
    )

    for sorted_position, original_index in enumerate(
        order
    ):
        adjusted[
            original_index
        ] = adjusted_sorted[
            sorted_position
        ]

    return adjusted


def rank_biserial_effect(
    differences,
):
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

    ranks = (
        pd.Series(
            absolute
        )
        .rank(
            method="average"
        )
        .to_numpy()
    )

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


def add_provider_flag(data):
    data = data.copy()

    requirements = (
        data[
            "required_evidence"
        ]
        .fillna("")
        .astype(str)
        .str.lower()
    )

    data[
        "provider_required"
    ] = requirements.str.contains(
        "provider_lookup"
    )

    return data


def prepare_top_five(data):
    top_five = data[
        data["k"].eq(
            TOP_K
        )
        &
        data["method"].isin(
            METHODS
        )
    ].copy()

    expected_rows = (
        60
        * len(METHODS)
    )

    if len(top_five) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} top-five rows, "
            f"found {len(top_five)}."
        )

    duplicates = top_five.duplicated(
        subset=[
            "question_id",
            "method",
        ]
    ).sum()

    if duplicates != 0:
        raise ValueError(
            "Duplicate question-method rows were found."
        )

    return top_five


def get_scopes(top_five):
    return {
        "all_questions":
            top_five,

        "non_provider":
            top_five[
                ~top_five[
                    "provider_required"
                ]
            ],

        "provider_required":
            top_five[
                top_five[
                    "provider_required"
                ]
            ],
    }


def pivot_metric(
    scope_data,
    metric,
):
    pivot = scope_data.pivot(
        index="question_id",
        columns="method",
        values=metric,
    )

    missing_methods = (
        set(METHODS)
        - set(pivot.columns)
    )

    if missing_methods:
        raise ValueError(
            f"Missing methods for {metric}: "
            f"{sorted(missing_methods)}"
        )

    return (
        pivot[METHODS]
        .dropna()
    )


# =========================================================
# McNemar tests for complete required evidence
# =========================================================

def run_mcnemar_tests(
    scopes,
):
    rows = []

    for scope_name, scope_data in (
        scopes.items()
    ):
        pivot = pivot_metric(
            scope_data,
            "required_evidence_success",
        )

        binary = pivot.astype(
            int
        )

        for method_a, method_b in combinations(
            METHODS,
            2,
        ):
            a = binary[
                method_a
            ].to_numpy()

            b = binary[
                method_b
            ].to_numpy()

            both_failed = int(
                np.sum(
                    (a == 0)
                    & (b == 0)
                )
            )

            a_failed_b_succeeded = int(
                np.sum(
                    (a == 0)
                    & (b == 1)
                )
            )

            a_succeeded_b_failed = int(
                np.sum(
                    (a == 1)
                    & (b == 0)
                )
            )

            both_succeeded = int(
                np.sum(
                    (a == 1)
                    & (b == 1)
                )
            )

            table = [
                [
                    both_failed,
                    a_failed_b_succeeded,
                ],
                [
                    a_succeeded_b_failed,
                    both_succeeded,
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
                        scope_name,

                    "method_a":
                        method_a,

                    "method_b":
                        method_b,

                    "paired_questions":
                        int(len(binary)),

                    "success_rate_a":
                        float(a.mean()),

                    "success_rate_b":
                        float(b.mean()),

                    "both_failed":
                        both_failed,

                    "a_failed_b_succeeded":
                        a_failed_b_succeeded,

                    "a_succeeded_b_failed":
                        a_succeeded_b_failed,

                    "both_succeeded":
                        both_succeeded,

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

    for scope_name, indices in (
        results.groupby(
            "scope"
        ).groups.items()
    ):
        indices = list(
            indices
        )

        corrected = holm_adjust(
            results.loc[
                indices,
                "p_value",
            ].to_numpy()
        )

        results.loc[
            indices,
            "p_value_holm",
        ] = corrected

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
# Wilcoxon tests for evidence completeness
# =========================================================

def run_wilcoxon_tests(
    scopes,
):
    rows = []

    for scope_name, scope_data in (
        scopes.items()
    ):
        pivot = pivot_metric(
            scope_data,
            "evidence_completeness",
        )

        for method_a, method_b in combinations(
            METHODS,
            2,
        ):
            values_a = pivot[
                method_a
            ].to_numpy(
                dtype=float
            )

            values_b = pivot[
                method_b
            ].to_numpy(
                dtype=float
            )

            differences = (
                values_a
                - values_b
            )

            nonzero_pairs = int(
                np.count_nonzero(
                    differences
                )
            )

            if nonzero_pairs == 0:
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
                        scope_name,

                    "method_a":
                        method_a,

                    "method_b":
                        method_b,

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
                        nonzero_pairs,

                    "wilcoxon_statistic":
                        statistic,

                    "p_value":
                        p_value,

                    "rank_biserial_effect":
                        rank_biserial_effect(
                            differences
                        ),
                }
            )

    results = pd.DataFrame(
        rows
    )

    results[
        "p_value_holm"
    ] = np.nan

    for scope_name, indices in (
        results.groupby(
            "scope"
        ).groups.items()
    ):
        indices = list(
            indices
        )

        corrected = holm_adjust(
            results.loc[
                indices,
                "p_value",
            ].to_numpy()
        )

        results.loc[
            indices,
            "p_value_holm",
        ] = corrected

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
            f"Ablation detail file not found:\n"
            f"{INPUT_FILE}"
        )

    data = pd.read_csv(
        INPUT_FILE
    )

    data = add_provider_flag(
        data
    )

    data[
        "required_evidence_success"
    ] = pd.to_numeric(
        data[
            "required_evidence_success"
        ],
        errors="raise",
    )

    data[
        "evidence_completeness"
    ] = pd.to_numeric(
        data[
            "evidence_completeness"
        ],
        errors="raise",
    )

    top_five = prepare_top_five(
        data
    )

    scopes = get_scopes(
        top_five
    )

    mcnemar_results = (
        run_mcnemar_tests(
            scopes
        )
    )

    wilcoxon_results = (
        run_wilcoxon_tests(
            scopes
        )
    )

    mcnemar_results.to_csv(
        MCNEMAR_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    wilcoxon_results.to_csv(
        WILCOXON_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("=" * 72)
    print("RETRIEVAL ABLATION PAIRED TESTS V1")
    print("=" * 72)

    print(
        "\nEXACT MCNEMAR TESTS: "
        "COMPLETE REQUIRED-EVIDENCE SUCCESS"
    )

    print(
        mcnemar_results
        .round(4)
        .to_string(
            index=False
        )
    )

    print(
        "\nWILCOXON TESTS: "
        "EVIDENCE COMPLETENESS"
    )

    print(
        wilcoxon_results
        .round(4)
        .to_string(
            index=False
        )
    )

    print(
        "\nSaved:"
    )

    print(
        MCNEMAR_FILE
    )

    print(
        WILCOXON_FILE
    )


if __name__ == "__main__":
    main()