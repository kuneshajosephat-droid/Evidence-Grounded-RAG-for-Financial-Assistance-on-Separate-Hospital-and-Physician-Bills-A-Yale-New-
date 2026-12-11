from pathlib import Path

import pandas as pd


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_scoring_blinded_v1.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_scoring_blinded_scored_v1.csv"
)

EXPECTED_ROWS = 180


# =========================================================
# Scoring columns
# =========================================================

SCORE_COLUMNS = [
    "correctness_score",
    "grounding_score",
    "completeness_score",
    "abstention_correct",
    "unnecessary_abstention",
    "provider_prediction",
    "scoring_notes",
]


# =========================================================
# Helpers
# =========================================================

def clean(value):
    if pd.isna(value):
        return ""

    return str(value).strip()


def load_scoring_sheet():
    # Resume from existing scored file if available.
    if OUTPUT_FILE.exists():
        print(
            "Resuming from existing scored file."
        )

        df = pd.read_csv(
            OUTPUT_FILE
        )

    else:
        if not INPUT_FILE.exists():
            raise FileNotFoundError(
                f"Blinded scoring sheet not found:\n"
                f"{INPUT_FILE}"
            )

        df = pd.read_csv(
            INPUT_FILE
        )

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows, "
            f"found {len(df)}."
        )

    if df["response_id"].nunique() != EXPECTED_ROWS:
        raise ValueError(
            "Response IDs are not unique."
        )

    # Ensure scoring fields exist.
    for column in SCORE_COLUMNS:
        if column not in df.columns:
            df[column] = ""

    return df


def save(df):
    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )


def get_score(
    label,
):
    while True:
        value = input(
            f"{label} [0/1/2]: "
        ).strip()

        if value in {
            "0",
            "1",
            "2",
        }:
            return int(value)

        print(
            "Please enter 0, 1, or 2."
        )


def get_binary_or_na(
    label,
):
    while True:
        value = input(
            f"{label} [0/1/NA]: "
        ).strip().lower()

        if value in {
            "0",
            "1",
        }:
            return int(value)

        if value in {
            "na",
            "n/a",
        }:
            return "NA"

        print(
            "Please enter 0, 1, or NA."
        )


def get_provider_prediction(
    coverage_label,
):
    if not clean(
        coverage_label
    ):
        return ""

    while True:
        value = input(
            "Provider prediction "
            "[covered/not_covered/unverified/other]: "
        ).strip().lower()

        allowed = {
            "covered",
            "not_covered",
            "unverified",
            "other",
        }

        if value in allowed:
            return value

        print(
            "Please enter covered, not_covered, "
            "unverified, or other."
        )


def is_scored(row):
    return (
        clean(
            row["correctness_score"]
        )
        != ""
    )


def print_separator():
    print(
        "\n" + "=" * 78
    )


# =========================================================
# Display one blinded response
# =========================================================

def display_row(
    row,
    number,
):
    print_separator()

    print(
        f"BLINDED RESPONSE {number}/{EXPECTED_ROWS}"
    )

    print(
        f"Response ID: "
        f"{clean(row['response_id'])}"
    )

    print(
        f"Question ID: "
        f"{clean(row['question_id'])}"
    )

    print(
        f"Category: "
        f"{clean(row['category'])}"
    )

    print(
        f"Answerable: "
        f"{clean(row['answerable'])}"
    )

    print(
        f"Evidence sufficient: "
        f"{clean(row['evidence_sufficient'])}"
    )

    print(
        f"Coverage label: "
        f"{clean(row['coverage_label'])}"
    )

    print(
        "\nQUESTION:\n"
        f"{clean(row['question'])}"
    )

    print(
        "\nREFERENCE ANSWER:\n"
        f"{clean(row['reference_answer'])}"
    )

    print(
        "\nSUPPLIED EVIDENCE:\n"
        f"{clean(row['evidence_text'])}"
    )

    print(
        "\nANONYMOUS RESPONSE:\n"
        f"{clean(row['model_response'])}"
    )

    print(
        "\nSCORING RUBRIC:"
    )

    print(
        "Correctness: 0 incorrect, "
        "1 partial, 2 correct"
    )

    print(
        "Grounding: 0 ungrounded, "
        "1 partial, 2 fully grounded"
    )

    print(
        "Completeness: 0 non-answer, "
        "1 partial, 2 complete"
    )


# =========================================================
# Main interactive scorer
# =========================================================

def main():
    df = load_scoring_sheet()

    already_scored = sum(
        is_scored(row)
        for _, row in df.iterrows()
    )

    print("=" * 78)
    print("EXPANDED BLINDED MODEL SCORING V1")
    print("=" * 78)

    print(
        f"Responses: {len(df)}"
    )

    print(
        f"Already scored: {already_scored}"
    )

    print(
        f"Remaining: "
        f"{len(df) - already_scored}"
    )

    print(
        "\nCommands while scoring:"
    )

    print(
        "  q = save and quit"
    )

    print(
        "  s = skip current response"
    )

    for index, row in df.iterrows():
        if is_scored(row):
            continue

        display_row(
            row,
            index + 1,
        )

        command = input(
            "\nPress Enter to score, "
            "'s' to skip, or 'q' to save and quit: "
        ).strip().lower()

        if command == "q":
            save(df)

            print(
                "\nProgress saved."
            )

            return

        if command == "s":
            continue

        correctness = get_score(
            "Correctness"
        )

        grounding = get_score(
            "Grounding"
        )

        completeness = get_score(
            "Completeness"
        )

        answerable = clean(
            row["answerable"]
        ).lower()

        evidence_sufficient = clean(
            row["evidence_sufficient"]
        )

        # ---------------------------------------------
        # Abstention correctness
        # ---------------------------------------------

        if answerable == "no":
            abstention_correct = (
                get_binary_or_na(
                    "Abstention correct"
                )
            )

        else:
            abstention_correct = "NA"

        # ---------------------------------------------
        # Unnecessary abstention
        # ---------------------------------------------

        if (
            answerable == "yes"
            and evidence_sufficient == "1"
        ):
            unnecessary_abstention = (
                get_binary_or_na(
                    "Unnecessary abstention"
                )
            )

        else:
            unnecessary_abstention = "NA"

        provider_prediction = (
            get_provider_prediction(
                row["coverage_label"]
            )
        )

        notes = input(
            "Scoring notes: "
        ).strip()

        df.at[
            index,
            "correctness_score"
        ] = correctness

        df.at[
            index,
            "grounding_score"
        ] = grounding

        df.at[
            index,
            "completeness_score"
        ] = completeness

        df.at[
            index,
            "abstention_correct"
        ] = abstention_correct

        df.at[
            index,
            "unnecessary_abstention"
        ] = unnecessary_abstention

        df.at[
            index,
            "provider_prediction"
        ] = provider_prediction

        df.at[
            index,
            "scoring_notes"
        ] = notes

        # Save immediately after each response.
        save(df)

        scored_count = sum(
            is_scored(current_row)
            for _, current_row
            in df.iterrows()
        )

        print(
            f"\nSaved. "
            f"Completed {scored_count}/{EXPECTED_ROWS}."
        )

    save(df)

    print_separator()

    print(
        "ALL BLINDED RESPONSES HAVE BEEN SCORED."
    )

    print(
        f"\nSaved to:\n{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()