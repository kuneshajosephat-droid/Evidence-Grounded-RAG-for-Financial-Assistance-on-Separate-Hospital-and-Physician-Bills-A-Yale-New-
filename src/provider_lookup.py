from pathlib import Path
import re
import unicodedata

import pandas as pd


## Project paths

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "Documents"
DATA_DIR = PROJECT_ROOT / "data"

PARTICIPATING_FILE = (
    DOCUMENTS_DIR
    / "FinancialAssistanceProviderList_Participating_8-2026.xlsx"
)

NON_PARTICIPATING_FILE = (
    DOCUMENTS_DIR
    / "FinancialAssistanceProviderList_Non-Participating_8-2026.xlsx"
)


## Provider name normalisation


def normalize_text(value):
    """
    Normalise text for reliable provider matching.
    """

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    # Normalise accented Unicode characters
    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    # Normalise punctuation and whitespace
    value = value.replace("-", " ")
    value = value.replace(".", " ")
    value = value.replace(",", " ")

    value = re.sub(r"[^a-z0-9\s']", " ", value)
    value = re.sub(r"\s+", " ", value)

    return value.strip()



## Load a provider workbook


def load_provider_file(file_path, expected_status):
    """
    Load and clean one YNHHS provider spreadsheet.
    """

    if not file_path.exists():
        raise FileNotFoundError(
            f"Provider file not found:\n{file_path}"
        )

    df = pd.read_excel(
        file_path,
        engine="openpyxl"
    )

    # Remove accidental whitespace from column names
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    required_columns = {
        "First_Name",
        "Last_Name",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"{file_path.name} is missing columns: "
            f"{sorted(missing)}"
        )

    # Keep original row number for traceability
    df["source_row"] = range(2, len(df) + 2)

    # Fill blank values so later code is predictable
    df = df.fillna("")

    # Create clean provider names
    df["full_name"] = (
        df["First_Name"].astype(str).str.strip()
        + " "
        + df["Last_Name"].astype(str).str.strip()
    ).str.strip()

    df["normalized_name"] = (
        df["full_name"].apply(normalize_text)
    )

    # Make the intended status explicit
    df["coverage_status"] = expected_status

    # Remove completely empty names
    df = df[
        df["normalized_name"] != ""
    ].copy()

    # Remove exact duplicate rows while keeping providers
    # who genuinely have multiple offices or affiliations.
    dedup_columns = [
        column
        for column in [
            "First_Name",
            "Last_Name",
            "Degree",
            "Department_name",
            "Office_name",
            "Address_1",
            "CSZ",
            "coverage_status",
        ]
        if column in df.columns
    ]

    df = df.drop_duplicates(
        subset=dedup_columns
    ).reset_index(drop=True)

    return df


# Load both official provider lists

def load_provider_lists():

    participating = load_provider_file(
        PARTICIPATING_FILE,
        expected_status="covered"
    )

    non_participating = load_provider_file(
        NON_PARTICIPATING_FILE,
        expected_status="not_covered"
    )

    return participating, non_participating


# Format evidence returned for a provider


def format_matches(matches, source_file):
    """
    Convert matching rows to compact evidence records.
    """

    evidence = []

    for _, row in matches.iterrows():

        record = {
            "provider_name": row.get("full_name", ""),
            "degree": row.get("Degree", ""),
            "department": row.get("Department_name", ""),
            "office": row.get("Office_name", ""),
            "address": row.get("Address_1", ""),
            "city_state_zip": row.get("CSZ", ""),
            "source_file": source_file.name,
            "source_row": int(row["source_row"]),
        }

        evidence.append(record)

    return evidence


## Exact provider lookup


def lookup_provider(
    provider_name,
    participating,
    non_participating
):
    """
    Determine provider coverage using exact normalised-name
    matching against both official provider lists.

    Possible results:
        covered
        not_covered
        conflicting
        cannot_verify
    """

    normalized_query = normalize_text(provider_name)

    if not normalized_query:
        return {
            "query": provider_name,
            "normalized_query": normalized_query,
            "status": "cannot_verify",
            "evidence": [],
            "reason": "No usable provider name was supplied.",
        }

    participating_matches = participating[
        participating["normalized_name"]
        == normalized_query
    ]

    non_participating_matches = non_participating[
        non_participating["normalized_name"]
        == normalized_query
    ]

    # Defensive case: provider appears in both lists.
    if (
        len(participating_matches) > 0
        and len(non_participating_matches) > 0
    ):
        evidence = (
            format_matches(
                participating_matches,
                PARTICIPATING_FILE
            )
            + format_matches(
                non_participating_matches,
                NON_PARTICIPATING_FILE
            )
        )

        return {
            "query": provider_name,
            "normalized_query": normalized_query,
            "status": "conflicting",
            "evidence": evidence,
            "reason": (
                "The provider appears in both provider lists. "
                "Coverage cannot be resolved automatically."
            ),
        }

    # Provider found in participating list
    if len(participating_matches) > 0:

        return {
            "query": provider_name,
            "normalized_query": normalized_query,
            "status": "covered",
            "evidence": format_matches(
                participating_matches,
                PARTICIPATING_FILE
            ),
            "reason": (
                "Provider found in the participating "
                "provider list."
            ),
        }

    # Provider found in non-participating list
    if len(non_participating_matches) > 0:

        return {
            "query": provider_name,
            "normalized_query": normalized_query,
            "status": "not_covered",
            "evidence": format_matches(
                non_participating_matches,
                NON_PARTICIPATING_FILE
            ),
            "reason": (
                "Provider found in the non-participating "
                "provider list."
            ),
        }

    # Provider appears in neither list
    return {
        "query": provider_name,
        "normalized_query": normalized_query,
        "status": "cannot_verify",
        "evidence": [],
        "reason": (
            "No exact provider match was found in either "
            "official provider list."
        ),
    }



## Human-readable display


def print_result(result):

    labels = {
        "covered": "LISTED AS COVERED",
        "not_covered": "EXPLICITLY LISTED AS NOT COVERED",
        "conflicting": "CONFLICTING LISTINGS",
        "cannot_verify": "CANNOT VERIFY",
    }

    print("\n" + "=" * 70)
    print("PROVIDER COVERAGE LOOKUP")
    print("=" * 70)

    print(f"Query  : {result['query']}")
    print(
        f"Status : "
        f"{labels.get(result['status'], result['status'])}"
    )
    print(f"Reason : {result['reason']}")

    evidence = result["evidence"]

    if not evidence:
        print("Evidence: none")
        return

    print(f"Matching records: {len(evidence)}")

    # Show at most five records in terminal preview
    for number, record in enumerate(
        evidence[:5],
        start=1
    ):

        print(f"\nMatch {number}")
        print(
            f"  Provider   : "
            f"{record['provider_name']}"
        )
        print(
            f"  Degree     : "
            f"{record['degree']}"
        )
        print(
            f"  Department : "
            f"{record['department']}"
        )
        print(
            f"  Office     : "
            f"{record['office']}"
        )
        print(
            f"  Address    : "
            f"{record['address']}"
        )
        print(
            f"  Location   : "
            f"{record['city_state_zip']}"
        )
        print(
            f"  Source     : "
            f"{record['source_file']}"
        )
        print(
            f"  Excel row  : "
            f"{record['source_row']}"
        )

    if len(evidence) > 5:
        print(
            f"\n... {len(evidence) - 5} "
            f"additional matching record(s)."
        )



## Test the provider lookup

def main():

    print("=" * 70)
    print("YNHHS RAG - PROVIDER LIST PROCESSING")
    print("=" * 70)

    participating, non_participating = (
        load_provider_lists()
    )

    print(
        f"Participating records     : "
        f"{len(participating)}"
    )

    print(
        f"Non-participating records : "
        f"{len(non_participating)}"
    )

    print(
        f"Unique participating names: "
        f"{participating['normalized_name'].nunique()}"
    )

    print(
        f"Unique non-participating names: "
        f"{non_participating['normalized_name'].nunique()}"
    )

   
    ## Automatically select real test cases from the files
   
    participating_test = (
        participating.iloc[0]["full_name"]
    )

    non_participating_test = (
        non_participating.iloc[0]["full_name"]
    )

    test_names = [
        participating_test,
        non_participating_test,
        "Provider Name That Does Not Exist",
    ]

    for name in test_names:

        result = lookup_provider(
            name,
            participating,
            non_participating
        )

        print_result(result)


if __name__ == "__main__":
    main()