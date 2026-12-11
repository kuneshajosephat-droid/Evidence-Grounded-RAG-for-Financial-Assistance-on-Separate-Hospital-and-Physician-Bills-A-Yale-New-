from pathlib import Path
import hashlib

import pandas as pd


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_responses_frozen_v1.csv"
)

BLINDED_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_scoring_blinded_v1.csv"
)

KEY_FILE = (
    PROJECT_ROOT
    / "results"
    / "expanded_model_scoring_key_v1.csv"
)


EXPECTED_ROWS = 180
RANDOM_SEED = 42


# =========================================================
# Stable anonymous response ID
# =========================================================

def create_response_id(
    question_id,
    ollama_model,
):
    value = (
        f"{question_id}|{ollama_model}"
    )

    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:12]

    return f"R_{digest}"


# =========================================================
# Load and validate frozen responses
# =========================================================

def load_responses():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Frozen response file not found:\n"
            f"{INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE
    )

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} responses, "
            f"found {len(df)}."
        )

    if df["question_id"].nunique() != 60:
        raise ValueError(
            "Expected 60 unique questions."
        )

    if df["ollama_model"].nunique() != 3:
        raise ValueError(
            "Expected exactly three models."
        )

    duplicate_pairs = df.duplicated(
        subset=[
            "question_id",
            "ollama_model",
        ]
    ).sum()

    if duplicate_pairs != 0:
        raise ValueError(
            "Duplicate question-model pairs found."
        )

    blank_responses = (
        df["model_response"]
        .fillna("")
        .astype(str)
        .str.strip()
        .eq("")
        .sum()
    )

    if blank_responses != 0:
        raise ValueError(
            f"Found {blank_responses} blank responses."
        )

    return df


# =========================================================
# Create blinded sheet and private identity key
# =========================================================

def main():
    responses = load_responses()

    responses = responses.copy()

    responses["response_id"] = [
        create_response_id(
            question_id=str(question_id),
            ollama_model=str(ollama_model),
        )
        for question_id, ollama_model in zip(
            responses["question_id"],
            responses["ollama_model"],
        )
    ]

    if responses["response_id"].nunique() != EXPECTED_ROWS:
        raise ValueError(
            "Anonymous response IDs are not unique."
        )

    # Private key retaining model identity.
    key_columns = [
        "response_id",
        "question_id",
        "model_label",
        "ollama_model",
    ]

    key = responses[
        key_columns
    ].copy()

    key.to_csv(
        KEY_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    # Columns required for blinded scoring.
    blinded_columns = [
        "response_id",
        "question_id",
        "category",
        "question",
        "reference_answer",
        "evidence_text",
        "evidence_sufficient",
        "answerable",
        "coverage_label",
        "model_response",
    ]

    blinded = responses[
        blinded_columns
    ].copy()

    # Fixed random order established before scoring.
    blinded = (
        blinded
        .sample(
            frac=1,
            random_state=RANDOM_SEED,
        )
        .reset_index(drop=True)
    )

    # Empty scoring fields based on the frozen protocol.
    blinded["correctness_score"] = ""
    blinded["grounding_score"] = ""
    blinded["completeness_score"] = ""
    blinded["abstention_correct"] = ""
    blinded["unnecessary_abstention"] = ""
    blinded["provider_prediction"] = ""
    blinded["scoring_notes"] = ""

    blinded.to_csv(
        BLINDED_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("=" * 72)
    print("EXPANDED BLINDED SCORING SHEET CREATED")
    print("=" * 72)

    print(
        f"Responses: {len(blinded)}"
    )

    print(
        f"Unique response IDs: "
        f"{blinded['response_id'].nunique()}"
    )

    print(
        f"\nBlinded scoring sheet:\n"
        f"{BLINDED_FILE}"
    )

    print(
        f"\nPrivate model key:\n"
        f"{KEY_FILE}"
    )


if __name__ == "__main__":
    main()