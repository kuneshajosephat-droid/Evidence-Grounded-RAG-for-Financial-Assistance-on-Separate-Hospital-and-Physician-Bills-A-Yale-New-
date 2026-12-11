from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_scoring_blinded_scored_v1.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "Documents"
    / "supplementary.tex"
)


def latex_escape(value):
    text = "" if pd.isna(value) else str(value)

    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return text


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Benchmark file not found:\n{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    required_columns = [
        "question_id",
        "category",
        "question",
        "reference_answer",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    # Each benchmark question occurs once per model.
    # Keep one row for each unique question.
    benchmark = (
        df[
            required_columns
        ]
        .drop_duplicates(
            subset=["question_id"]
        )
        .copy()
    )

    if len(benchmark) != 60:
        raise ValueError(
            "Expected exactly 60 unique questions, "
            f"but found {len(benchmark)}."
        )

    expected_categories = {
        "Eligibility": 10,
        "Application": 8,
        "Policy Scope / Exclusions": 10,
        "Hospital Discounts": 6,
        "Provider Covered": 6,
        "Provider Not Covered": 6,
        "Provider Unverified / Ambiguous": 8,
        "Cross-source / Multi-evidence Reasoning": 6,
    }

    actual_categories = (
        benchmark["category"]
        .value_counts()
        .to_dict()
    )

    if actual_categories != expected_categories:
        print("\nActual category counts:")
        for category, count in actual_categories.items():
            print(
                f"  {category}: {count}"
            )

        raise ValueError(
            "Benchmark category counts do not match "
            "the expected frozen design."
        )

    lines = []

    lines.append(
        r"\section*{Supplementary Material}"
    )
    lines.append("")

    lines.append(
        r"\section*{A. Complete Financial-Assistance QA Benchmark}"
    )
    lines.append("")

    lines.append(
        "This supplement reports the complete "
        "60-question benchmark used in the study. "
        "Questions are grouped by their predefined "
        "evaluation categories."
    )
    lines.append("")

    for number, (
        category,
        expected_count,
    ) in enumerate(
        expected_categories.items(),
        start=1,
    ):

        group = (
            benchmark[
                benchmark["category"] == category
            ]
            .copy()
        )

        lines.append(
            rf"\subsection*{{A.{number} "
            rf"{latex_escape(category)} "
            rf"({expected_count})}}"
        )
        lines.append("")

        for _, row in group.iterrows():

            qid = latex_escape(
                row["question_id"]
            )

            question = latex_escape(
                row["question"]
            )

            answer = latex_escape(
                row["reference_answer"]
            )

            lines.append(
                rf"\paragraph{{{qid}.}} "
                rf"{question}"
            )
            lines.append("")

            lines.append(
                rf"\textit{{Reference answer:}} "
                rf"{answer}"
            )
            lines.append("")

    OUTPUT_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print(
        f"Unique questions: {len(benchmark)}"
    )

    print(
        "Category counts:"
    )

    for category, count in expected_categories.items():
        print(
            f"  {category}: {count}"
        )

    print(
        f"\nSaved:\n{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()