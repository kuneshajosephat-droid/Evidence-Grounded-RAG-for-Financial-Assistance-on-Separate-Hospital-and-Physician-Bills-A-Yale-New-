
from pathlib import Path
import json


# =========================================================
# Project paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

INPUT_CHUNKS_FILE = DATA_DIR / "chunks.json"
OUTPUT_UNITS_FILE = DATA_DIR / "evidence_units.json"


# =========================================================
# Source names
# =========================================================

POLICY_SOURCE = (
    "ENG226 YNHHS Financial Assistance "
    "Program Policyapprv 22825 (2).pdf"
)

APPLICATION_SOURCE = (
    "F6304_FAP_Plain_Language_"
    "Summary_and_Application_040125.pdf"
)

ELIGIBILITY_SOURCE = (
    "YNHHS Financial Assistance Programs "
    "and Eligibility Guidelines.pdf"
)


# =========================================================
# Canonical structured facts
# =========================================================

INCOME_ROWS = [
    {
        "family_size": 1,
        "free_care": "$0 - $39,900",
        "discounted_care": "$39,901 - $87,780",
    },
    {
        "family_size": 2,
        "free_care": "$0 - $54,100",
        "discounted_care": "$54,101 - $119,020",
    },
    {
        "family_size": 3,
        "free_care": "$0 - $68,300",
        "discounted_care": "$68,301 - $150,260",
    },
    {
        "family_size": 4,
        "free_care": "$0 - $82,500",
        "discounted_care": "$82,501 - $181,500",
    },
    {
        "family_size": 5,
        "free_care": "$0 - $96,700",
        "discounted_care": "$96,701 - $212,740",
    },
]


DISCOUNT_ROWS = [
    {
        "organisation": "Bridgeport Hospital",
        "discount": "69%",
    },
    {
        "organisation": "Greenwich Hospital",
        "discount": "68%",
    },
    {
        "organisation": "Lawrence + Memorial Hospital",
        "discount": "72%",
    },
    {
        "organisation": "Yale New Haven Hospital",
        "discount": "67%",
    },
    {
        "organisation": "Westerly Hospital",
        "discount": "76%",
    },
    {
        "organisation": "YNHHS Non-Hospital Providers",
        "discount": "65%",
    },
]


# =========================================================
# Load and validate original chunks
# =========================================================

def load_chunks():

    if not INPUT_CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Input chunks not found:\n"
            f"{INPUT_CHUNKS_FILE}"
        )

    with INPUT_CHUNKS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        chunks = json.load(file)

    if not chunks:
        raise ValueError(
            "chunks.json contains no chunks."
        )

    required = {
        "chunk_id",
        "source_id",
        "source_file",
        "page",
        "text",
    }

    for position, chunk in enumerate(chunks):

        missing = required - set(chunk)

        if missing:
            raise ValueError(
                f"Chunk {position} is missing: "
                f"{sorted(missing)}"
            )

    return chunks


# =========================================================
# Helper for source-grounded derived units
# =========================================================

def make_derived_unit(
    unit_id,
    unit_type,
    source_file,
    source_page,
    source_chunk_ids,
    text,
):

    return {
        "chunk_id": unit_id,
        "source_id": "derived_evidence",
        "source_file": source_file,
        "page": source_page,
        "text": text,

        "evidence_unit_type": unit_type,
        "is_derived": True,

        "derivation_method": (
            "Source-faithful restructuring of information "
            "already present in the authoritative document."
        ),

        "source_chunk_ids": source_chunk_ids,
    }


# =========================================================
# Preserve original chunks
# =========================================================

def build_original_units(chunks):

    units = []

    for chunk in chunks:

        unit = dict(chunk)

        unit["evidence_unit_type"] = (
            "original_chunk"
        )

        unit["is_derived"] = False

        unit["derivation_method"] = (
            "Original extracted document chunk."
        )

        unit["source_chunk_ids"] = [
            chunk["chunk_id"]
        ]

        units.append(unit)

    return units


# =========================================================
# Structured income evidence
# =========================================================

def build_income_units():

    units = []

    source_chunk_ids = [
        "eligibility_guidelines_p001_c001",
        "financial_assistance_policy_p008_c001",
    ]

    for row in INCOME_ROWS:

        family_size = row[
            "family_size"
        ]

        text = (
            "YNHHS Financial Assistance income eligibility "
            f"for family size {family_size}. "
            f"Free Care: gross family income "
            f"{row['free_care']}, which qualifies for a "
            "100% discount. "
            f"Discounted Care: gross family income "
            f"{row['discounted_care']}."
        )

        units.append(
            make_derived_unit(
                unit_id=(
                    "structured_income_family_"
                    f"{family_size:02d}"
                ),
                unit_type="income_table_row",
                source_file=ELIGIBILITY_SOURCE,
                source_page=1,
                source_chunk_ids=source_chunk_ids,
                text=text,
            )
        )

    return units


# =========================================================
# Structured hospital-discount evidence
# =========================================================

def normalise_identifier(text):

    return (
        text.lower()
        .replace("&", "and")
        .replace("+", "plus")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("__", "_")
    )


def build_discount_units():

    units = []

    source_chunk_ids = [
        "eligibility_guidelines_p001_c001",
        "financial_assistance_policy_p008_c001",
    ]

    for row in DISCOUNT_ROWS:

        organisation = row[
            "organisation"
        ]

        discount = row[
            "discount"
        ]

        unit_id = (
            "structured_discount_"
            + normalise_identifier(
                organisation
            )
        )

        text = (
            "YNHHS Financial Assistance Discounted Care. "
            f"{organisation} provides a {discount} discount "
            "under the Discounted Care programme. "
            "Discounted Care applies to eligible patients "
            "with gross family income from 251% through "
            "550% of the Federal Poverty Level."
        )

        units.append(
            make_derived_unit(
                unit_id=unit_id,
                unit_type="discount_table_row",
                source_file=ELIGIBILITY_SOURCE,
                source_page=1,
                source_chunk_ids=source_chunk_ids,
                text=text,
            )
        )

    return units


# =========================================================
# Complete application procedure
# =========================================================

def build_application_unit():

    text = (
        "How to apply for YNHHS financial assistance. "
        "Step 1: Complete the application, answer all "
        "questions, and sign and date it. Write N/A when "
        "a question does not apply. "
        "Step 2: Attach proof of income. "
        "Step 3: Submit the completed, signed and dated "
        "application together with proof of income. "
        "The application may be submitted by mail, by fax, "
        "or in person at a listed YNHHS location. "
        "Applications may be obtained online, in person at "
        "a hospital admission or registration area, or by "
        "requesting a free copy from Patient Financial "
        "Services at 855-547-4584."
    )

    return make_derived_unit(
        unit_id=(
            "procedure_financial_assistance_application"
        ),
        unit_type="complete_procedure",
        source_file=APPLICATION_SOURCE,
        source_page=2,
        source_chunk_ids=[
            "summary_and_application_p002_c001",
            "summary_and_application_p002_c002",
            "financial_assistance_policy_p003_c003",
        ],
        text=text,
    )


# =========================================================
# Wage-income proof evidence
# =========================================================

def build_wage_income_unit():

    text = (
        "Proof of wage income for a YNHHS Financial "
        "Assistance application. A patient whose income "
        "comes from wages may provide copies of two (2) "
        "of the most recent pay stubs, OR a letter from "
        "the employer on company letterhead stating how "
        "many hours the patient works and how much the "
        "patient earns per hour before taxes."
    )

    return make_derived_unit(
        unit_id=(
            "application_wage_income_documents"
        ),
        unit_type=(
            "application_supporting_documents"
        ),
        source_file=APPLICATION_SOURCE,
        source_page=2,
        source_chunk_ids=[
            "summary_and_application_p002_c002",
        ],
        text=text,
    )


# =========================================================
# Complete policy coverage/exclusions evidence
# =========================================================

def build_scope_exclusions_unit():

    text = (
        "Scope of the YNHHS Financial Assistance Policy. "
        "The policy applies to emergency and other "
        "medically necessary care, including inpatient "
        "and outpatient services, billed by a YNHHS "
        "Hospital or YNHHS Non-Hospital Provider. "
        "The policy excludes private rooms or private-duty "
        "nurses, services that are not medically necessary "
        "such as elective cosmetic surgery, elective "
        "convenience fees such as television or telephone "
        "charges, and discounts or reductions not expressly "
        "described in the policy."
    )

    return make_derived_unit(
        unit_id=(
            "policy_scope_and_exclusions_complete"
        ),
        unit_type="complete_policy_section",
        source_file=POLICY_SOURCE,
        source_page="1-2",
        source_chunk_ids=[
            "financial_assistance_policy_p001_c002",
            "financial_assistance_policy_p002_c001",
        ],
        text=text,
    )


# =========================================================
# Validate final evidence corpus
# =========================================================

def validate_units(units):

    if not units:
        raise ValueError(
            "No evidence units were created."
        )

    ids = [
        unit["chunk_id"]
        for unit in units
    ]

    duplicate_ids = sorted(
        {
            unit_id
            for unit_id in ids
            if ids.count(unit_id) > 1
        }
    )

    if duplicate_ids:
        raise ValueError(
            "Duplicate evidence unit IDs: "
            f"{duplicate_ids}"
        )

    required = {
        "chunk_id",
        "source_id",
        "source_file",
        "page",
        "text",
        "evidence_unit_type",
        "is_derived",
        "derivation_method",
        "source_chunk_ids",
    }

    for position, unit in enumerate(
        units
    ):

        missing = required - set(
            unit
        )

        if missing:
            raise ValueError(
                f"Evidence unit {position} is missing: "
                f"{sorted(missing)}"
            )

        if not str(
            unit["text"]
        ).strip():

            raise ValueError(
                f"Empty evidence unit: "
                f"{unit['chunk_id']}"
            )

        if (
            unit["is_derived"]
            and not unit[
                "source_chunk_ids"
            ]
        ):

            raise ValueError(
                "Derived evidence unit has no source "
                f"chunk lineage: {unit['chunk_id']}"
            )


# =========================================================
# Main
# =========================================================

def main():

    print("=" * 72)

    print(
        "YNHHS RAG - "
        "BUILD SOURCE-GROUNDED EVIDENCE UNITS"
    )

    print("=" * 72)

    chunks = load_chunks()

    print(
        f"\nOriginal chunks loaded: "
        f"{len(chunks)}"
    )

    original_units = (
        build_original_units(
            chunks
        )
    )

    income_units = (
        build_income_units()
    )

    discount_units = (
        build_discount_units()
    )

    application_unit = (
        build_application_unit()
    )

    wage_income_unit = (
        build_wage_income_unit()
    )

    exclusions_unit = (
        build_scope_exclusions_unit()
    )

    all_units = (
        original_units
        + income_units
        + discount_units
        + [
            application_unit,
            wage_income_unit,
            exclusions_unit,
        ]
    )

    validate_units(
        all_units
    )

    with OUTPUT_UNITS_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_units,
            file,
            ensure_ascii=False,
            indent=2,
        )

    derived_count = sum(
        unit["is_derived"]
        for unit in all_units
    )

    print(
        f"Original evidence units: "
        f"{len(original_units)}"
    )

    print(
        f"Derived evidence units : "
        f"{derived_count}"
    )

    print(
        f"Total evidence units   : "
        f"{len(all_units)}"
    )

    print(
        "\nDerived-unit breakdown:"
    )

    print(
        f"  Income table rows     : "
        f"{len(income_units)}"
    )

    print(
        f"  Discount table rows   : "
        f"{len(discount_units)}"
    )

    print(
        "  Complete procedures   : 1"
    )

    print(
        "  Wage-income documents : 1"
    )

    print(
        "  Complete policy units : 1"
    )

    print(
        f"\nSaved:\n"
        f"{OUTPUT_UNITS_FILE}"
    )


if __name__ == "__main__":
    main()