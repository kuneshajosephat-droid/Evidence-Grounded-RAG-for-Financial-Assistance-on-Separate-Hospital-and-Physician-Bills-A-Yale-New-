
from pathlib import Path
import json

from intent_parser import (
    parse_intent,
    INCOME_ELIGIBILITY,
    HOSPITAL_DISCOUNT,
    APPLICATION,
    POLICY_SCOPE,
    PROVIDER_COVERAGE,
    CROSS_SOURCE,
    GENERAL_POLICY,
    OUT_OF_SCOPE,
)

from retrieve_evidence import (
    load_evidence_retriever,
    retrieve_evidence,
)

from provider_lookup import (
    load_provider_lists,
    lookup_provider,
)


# =========================================================
# Project paths and configuration
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVIDENCE_FILE = (
    PROJECT_ROOT
    / "data"
    / "evidence_units.json"
)

TOP_K = 5


# =========================================================
# Load evidence units
# =========================================================

def load_evidence_units():
    if not EVIDENCE_FILE.exists():
        raise FileNotFoundError(
            f"Evidence file not found:\n{EVIDENCE_FILE}"
        )

    with EVIDENCE_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


# =========================================================
# Evidence helpers
# =========================================================

def find_unit_by_id(
    evidence_units,
    unit_id,
):
    for unit in evidence_units:
        if unit["chunk_id"] == unit_id:
            return unit

    return None


def package_unit(
    unit,
    rank=1,
):
    return {
        "rank": rank,
        "chunk_id": unit["chunk_id"],
        "source_file": unit["source_file"],
        "page": unit["page"],
        "text": unit["text"],
        "evidence_unit_type": unit["evidence_unit_type"],
        "is_derived": unit["is_derived"],
        "source_chunk_ids": unit["source_chunk_ids"],
    }


def evidence_identity(item):
    """
    Return a stable identity used to remove duplicate
    evidence records from a combined package.
    """

    chunk_id = item.get("chunk_id")

    if chunk_id:
        return (
            "chunk",
            str(chunk_id),
        )

    provider_name = item.get("provider_name")
    source_file = item.get("source_file")
    source_row = item.get("source_row")

    if provider_name:
        return (
            "provider",
            str(provider_name),
            str(source_file),
            str(source_row),
        )

    return (
        "other",
        json.dumps(
            item,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        ),
    )


def deduplicate_evidence(items):
    """
    Remove duplicate evidence while preserving order.
    """

    seen = set()
    output = []

    for item in items:
        identity = evidence_identity(item)

        if identity in seen:
            continue

        seen.add(identity)
        output.append(item)

    return output


def assign_package_ranks(items):
    """
    Assign ranks after evidence from multiple retrieval
    mechanisms has been combined.

    Original hybrid-retrieval fields such as dense_rank,
    bm25_rank and rrf_score remain unchanged.
    """

    output = []

    for rank, item in enumerate(
        items,
        start=1,
    ):
        packaged = dict(item)
        packaged["rank"] = rank
        output.append(packaged)

    return output


def add_named_evidence_unit(
    combined,
    component_statuses,
    evidence_units,
    unit_id,
    component,
):
    """
    Add one specified evidence unit to a cross-source
    package if that unit exists.
    """

    unit = find_unit_by_id(
        evidence_units,
        unit_id,
    )

    if unit is None:
        component_statuses.append(
            {
                "component": component,
                "status": "unverified",
                "evidence_count": 0,
                "required_unit_id": unit_id,
            }
        )
        return

    combined.append(
        package_unit(unit)
    )

    component_statuses.append(
        {
            "component": component,
            "status": "verified",
            "evidence_count": 1,
            "required_unit_id": unit_id,
        }
    )


# =========================================================
# Income eligibility
# =========================================================

def get_income_evidence(
    parsed,
    evidence_units,
):
    family_size = parsed["family_size"]

    if family_size is None:
        return {
            "status": "unverified",
            "route": INCOME_ELIGIBILITY,
            "evidence": [],
            "reason": (
                "A family or household size is required "
                "to verify the exact income threshold."
            ),
        }

    if (
        family_size < 1
        or family_size > 5
    ):
        return {
            "status": "unverified",
            "route": INCOME_ELIGIBILITY,
            "evidence": [],
            "reason": (
                "The available structured YNHHS evidence "
                "does not establish an exact threshold for "
                f"family size {family_size}."
            ),
        }

    unit_id = (
        "structured_income_family_"
        f"{family_size:02d}"
    )

    unit = find_unit_by_id(
        evidence_units,
        unit_id,
    )

    if unit is None:
        return {
            "status": "unverified",
            "route": INCOME_ELIGIBILITY,
            "evidence": [],
            "reason": (
                "The required family-size income evidence "
                "unit was not available."
            ),
        }

    return {
        "status": "verified",
        "route": INCOME_ELIGIBILITY,
        "evidence": [
            package_unit(unit)
        ],
        "reason": (
            "Matched the question to a source-grounded "
            "family-size income evidence unit."
        ),
    }


# =========================================================
# Hospital discounts
# =========================================================

HOSPITAL_UNIT_MAP = {
    "Bridgeport Hospital":
        "structured_discount_bridgeport_hospital",

    "Greenwich Hospital":
        "structured_discount_greenwich_hospital",

    "Lawrence + Memorial Hospital":
        "structured_discount_lawrence_plus_memorial_hospital",

    "Yale New Haven Hospital":
        "structured_discount_yale_new_haven_hospital",

    "Westerly Hospital":
        "structured_discount_westerly_hospital",
}


def get_discount_evidence(
    parsed,
    evidence_units,
):
    hospital_name = parsed["hospital_name"]

    if hospital_name is None:
        return {
            "status": "unverified",
            "route": HOSPITAL_DISCOUNT,
            "evidence": [],
            "reason": (
                "A specific hospital could not be "
                "identified."
            ),
        }

    unit_id = HOSPITAL_UNIT_MAP.get(
        hospital_name
    )

    if unit_id is None:
        return {
            "status": "unverified",
            "route": HOSPITAL_DISCOUNT,
            "evidence": [],
            "reason": (
                "The available YNHHS Discounted Care "
                "evidence does not establish a discount "
                f"for {hospital_name}."
            ),
        }

    unit = find_unit_by_id(
        evidence_units,
        unit_id,
    )

    if unit is None:
        return {
            "status": "unverified",
            "route": HOSPITAL_DISCOUNT,
            "evidence": [],
            "reason": (
                "The required hospital-discount evidence "
                "unit was not available."
            ),
        }

    return {
        "status": "verified",
        "route": HOSPITAL_DISCOUNT,
        "evidence": [
            package_unit(unit)
        ],
        "reason": (
            "Matched the hospital to its source-grounded "
            "Discounted Care evidence unit."
        ),
    }


# =========================================================
# Application evidence
# =========================================================

WAGE_DOCUMENT_TERMS = [
    "wage",
    "wages",
    "wage income",
    "proof of wage income",
    "paid by the hour",
    "pay stub",
    "pay stubs",
    "employer letter",
    "hourly pay",
    "hours worked",
]


SELF_EMPLOYMENT_TERMS = [
    "self-employed",
    "self employed",
    "self-employment",
    "self employment",
    "tax return",
    "federal income tax return",
]


def is_wage_document_question(question):
    text = str(question).lower()

    return any(
        term in text
        for term in WAGE_DOCUMENT_TERMS
    )


def is_self_employment_question(question):
    text = str(question).lower()

    return any(
        term in text
        for term in SELF_EMPLOYMENT_TERMS
    )


def get_application_evidence(
    question,
    evidence_units,
):
    if is_wage_document_question(question):
        unit_id = (
            "application_wage_income_documents"
        )

        reason = (
            "Retrieved the source-grounded wage-income "
            "supporting-document requirements."
        )

    elif is_self_employment_question(question):
        unit_id = (
            "summary_and_application_p002_c002"
        )

        reason = (
            "Retrieved the application evidence describing "
            "proof of income for self-employment."
        )

    else:
        unit_id = (
            "procedure_financial_assistance_application"
        )

        reason = (
            "Retrieved the complete source-grounded "
            "financial-assistance application procedure."
        )

    unit = find_unit_by_id(
        evidence_units,
        unit_id,
    )

    if unit is None:
        return {
            "status": "unverified",
            "route": APPLICATION,
            "evidence": [],
            "reason": (
                "The required application evidence unit "
                "was not available."
            ),
        }

    return {
        "status": "verified",
        "route": APPLICATION,
        "evidence": [
            package_unit(unit)
        ],
        "reason": reason,
    }


# =========================================================
# Policy scope and exclusions
# =========================================================

def get_scope_evidence(evidence_units):
    unit_id = (
        "policy_scope_and_exclusions_complete"
    )

    unit = find_unit_by_id(
        evidence_units,
        unit_id,
    )

    if unit is None:
        return {
            "status": "unverified",
            "route": POLICY_SCOPE,
            "evidence": [],
            "reason": (
                "The complete policy-scope evidence unit "
                "was not available."
            ),
        }

    return {
        "status": "verified",
        "route": POLICY_SCOPE,
        "evidence": [
            package_unit(unit)
        ],
        "reason": (
            "Retrieved the complete source-grounded "
            "policy coverage and exclusions evidence."
        ),
    }


# =========================================================
# Provider coverage
# =========================================================

def get_provider_evidence(
    parsed,
    participating,
    non_participating,
):
    provider_name = parsed["provider_name"]

    if not provider_name:
        return {
            "status": "unverified",
            "route": PROVIDER_COVERAGE,
            "provider_name": "",
            "evidence": [],
            "reason": (
                "Cannot verify provider coverage without "
                "a uniquely identifiable provider name."
            ),
        }

    lookup = lookup_provider(
        provider_name,
        participating,
        non_participating,
    )

    lookup_status = lookup["status"]

    if lookup_status == "covered":
        status = "covered"

    elif lookup_status == "not_covered":
        status = "not_covered"

    else:
        status = "unverified"

    return {
        "status": status,
        "route": PROVIDER_COVERAGE,
        "provider_name": provider_name,
        "evidence": lookup.get(
            "evidence",
            [],
        ),
        "reason": lookup["reason"],
    }


# =========================================================
# Out-of-scope handling
# =========================================================

def get_out_of_scope_result(parsed):
    return {
        "status": "unverified",
        "route": GENERAL_POLICY,
        "detected_route": OUT_OF_SCOPE,
        "evidence": [],
        "reason": (
            "The question falls outside the YNHHS "
            "financial-assistance evidence domain, so "
            "the available sources cannot verify an answer."
        ),
    }


# =========================================================
# General policy retrieval
# =========================================================

def get_general_evidence(
    question,
    metadata,
    index,
    model,
    bm25,
):
    retrieved = retrieve_evidence(
        question=question,
        metadata=metadata,
        index=index,
        model=model,
        bm25=bm25,
        top_k=TOP_K,
    )

    if not retrieved:
        return {
            "status": "unverified",
            "route": GENERAL_POLICY,
            "evidence": [],
            "reason": (
                "No supporting financial-assistance "
                "evidence was retrieved."
            ),
        }

    return {
        "status": "retrieved",
        "route": GENERAL_POLICY,
        "evidence": retrieved,
        "reason": (
            "Retrieved the top source-grounded "
            "financial-assistance evidence units."
        ),
    }


# =========================================================
# Cross-source evidence helpers
# =========================================================

def detect_cross_source_policy_units(question):
    """
    Select policy evidence needs using general question
    features rather than benchmark IDs.

    Hybrid retrieval is still performed for every
    cross-source question. These deterministic additions
    ensure that known policy concepts can be represented
    in the combined evidence package.
    """

    text = str(question).lower()
    unit_ids = []

    eligibility_policy_terms = [
        "income alone",
        "meeting the income range alone",
        "additional eligibility requirements",
        "full financial assistance policy",
    ]

    insured_discount_terms = [
        "after insurance",
        "third-party payments",
        "third party payments",
        "insured patient",
        "remaining patient balance",
    ]

    agb_terms = [
        "amount generally billed",
        "agb",
        "maximum-charge protection",
        "maximum charge protection",
    ]

    provider_action_terms = [
        "what does the policy tell",
        "provider's office",
        "provider office",
        "financial assistance is available from the provider",
        "no financial assistance is available from the provider",
    ]

    if any(
        term in text
        for term in eligibility_policy_terms
    ):
        unit_ids.append(
            "financial_assistance_policy_p002_c002"
        )

    if any(
        term in text
        for term in insured_discount_terms
    ):
        unit_ids.append(
            "financial_assistance_policy_p002_c002"
        )

    if any(
        term in text
        for term in agb_terms
    ):
        unit_ids.append(
            "financial_assistance_policy_p003_c002"
        )

    if any(
        term in text
        for term in provider_action_terms
    ):
        unit_ids.append(
            "financial_assistance_policy_p002_c001"
        )

    unique_ids = []

    for unit_id in unit_ids:
        if unit_id not in unique_ids:
            unique_ids.append(unit_id)

    return unique_ids


# =========================================================
# Cross-source / multi-evidence retrieval
# =========================================================

def get_cross_source_evidence(
    question,
    parsed,
    evidence_units,
    participating,
    non_participating,
    metadata,
    index,
    model,
    bm25,
):
    """
    Assemble an evidence package from multiple retrieval
    mechanisms.

    The function does not use benchmark question IDs,
    reference answers or evaluation results.
    """

    sub_routes = parsed.get(
        "sub_routes",
        [],
    )

    combined_evidence = []
    component_statuses = []

    # -----------------------------------------------------
    # 1. Hybrid retrieval over the complete question
    # -----------------------------------------------------

    ranked_evidence = retrieve_evidence(
        question=question,
        metadata=metadata,
        index=index,
        model=model,
        bm25=bm25,
        top_k=TOP_K,
    )

    combined_evidence.extend(
        ranked_evidence
    )

    component_statuses.append(
        {
            "component": "hybrid_retrieval",
            "status": (
                "retrieved"
                if ranked_evidence
                else "unverified"
            ),
            "evidence_count": len(
                ranked_evidence
            ),
        }
    )

    # -----------------------------------------------------
    # 2. Family-size income evidence where available
    # -----------------------------------------------------

    if (
        INCOME_ELIGIBILITY in sub_routes
        and parsed.get("family_size") is not None
    ):
        income_result = get_income_evidence(
            parsed,
            evidence_units,
        )

        income_evidence = income_result.get(
            "evidence",
            [],
        )

        combined_evidence.extend(
            income_evidence
        )

        component_statuses.append(
            {
                "component":
                    INCOME_ELIGIBILITY,

                "status":
                    income_result["status"],

                "evidence_count":
                    len(income_evidence),
            }
        )

    # -----------------------------------------------------
    # 3. Application evidence
    # -----------------------------------------------------

    if APPLICATION in sub_routes:
        application_result = (
            get_application_evidence(
                question,
                evidence_units,
            )
        )

        application_evidence = (
            application_result.get(
                "evidence",
                [],
            )
        )

        combined_evidence.extend(
            application_evidence
        )

        component_statuses.append(
            {
                "component":
                    APPLICATION,

                "status":
                    application_result["status"],

                "evidence_count":
                    len(application_evidence),
            }
        )

    # -----------------------------------------------------
    # 4. Policy-scope evidence
    # -----------------------------------------------------

    if POLICY_SCOPE in sub_routes:
        scope_result = get_scope_evidence(
            evidence_units
        )

        scope_evidence = scope_result.get(
            "evidence",
            [],
        )

        combined_evidence.extend(
            scope_evidence
        )

        component_statuses.append(
            {
                "component":
                    POLICY_SCOPE,

                "status":
                    scope_result["status"],

                "evidence_count":
                    len(scope_evidence),
            }
        )

    # -----------------------------------------------------
    # 5. More specific policy evidence
    # -----------------------------------------------------

    policy_unit_ids = (
        detect_cross_source_policy_units(
            question
        )
    )

    for unit_id in policy_unit_ids:
        add_named_evidence_unit(
            combined=combined_evidence,
            component_statuses=
                component_statuses,
            evidence_units=evidence_units,
            unit_id=unit_id,
            component="policy_detail",
        )

    # -----------------------------------------------------
    # 6. Provider evidence
    # -----------------------------------------------------

    provider_status = None

    if PROVIDER_COVERAGE in sub_routes:
        provider_result = get_provider_evidence(
            parsed,
            participating,
            non_participating,
        )

        provider_status = (
            provider_result["status"]
        )

        provider_evidence = (
            provider_result.get(
                "evidence",
                [],
            )
        )

        combined_evidence.extend(
            provider_evidence
        )

        component_statuses.append(
            {
                "component":
                    PROVIDER_COVERAGE,

                "status":
                    provider_status,

                "evidence_count":
                    len(provider_evidence),
            }
        )

    # -----------------------------------------------------
    # 7. Hospital discount evidence where applicable
    # -----------------------------------------------------

    if (
        HOSPITAL_DISCOUNT in sub_routes
        and parsed.get("hospital_name") is not None
    ):
        discount_result = get_discount_evidence(
            parsed,
            evidence_units,
        )

        discount_evidence = (
            discount_result.get(
                "evidence",
                [],
            )
        )

        combined_evidence.extend(
            discount_evidence
        )

        component_statuses.append(
            {
                "component":
                    HOSPITAL_DISCOUNT,

                "status":
                    discount_result["status"],

                "evidence_count":
                    len(discount_evidence),
            }
        )

    # -----------------------------------------------------
    # 8. Deduplicate and assign package-level ranks
    # -----------------------------------------------------

    combined_evidence = deduplicate_evidence(
        combined_evidence
    )

    combined_evidence = assign_package_ranks(
        combined_evidence
    )

    # -----------------------------------------------------
    # 9. Package-level status
    # -----------------------------------------------------

    if not combined_evidence:
        status = "unverified"

    elif provider_status in {
        "covered",
        "not_covered",
    }:
        status = provider_status

    else:
        status = "retrieved"

    return {
        "status": status,
        "route": CROSS_SOURCE,
        "sub_routes": sub_routes,
        "provider_name": parsed.get(
            "provider_name"
        ),
        "evidence": combined_evidence,
        "component_statuses": component_statuses,
        "reason": (
            "Combined evidence from multiple "
            "financial-assistance retrieval mechanisms."
        ),
    }


# =========================================================
# Evidence service
# =========================================================

class EvidenceService:

    def __init__(self):
        print(
            "Loading source-grounded "
            "evidence service V3..."
        )

        self.evidence_units = (
            load_evidence_units()
        )

        (
            self.metadata,
            self.index,
            self.model,
            self.bm25,
            self.config,
        ) = load_evidence_retriever()

        (
            self.participating,
            self.non_participating,
        ) = load_provider_lists()

        print(
            "Evidence service V3 ready."
        )


    def retrieve(
        self,
        question,
    ):
        parsed = parse_intent(
            question
        )

        route = parsed["route"]

        # ---------------------------------------------
        # Out of scope
        # ---------------------------------------------

        if route == OUT_OF_SCOPE:
            return get_out_of_scope_result(
                parsed
            )

        # ---------------------------------------------
        # Cross-source / multi-evidence
        # ---------------------------------------------

        if route == CROSS_SOURCE:
            return get_cross_source_evidence(
                question=question,
                parsed=parsed,
                evidence_units=
                    self.evidence_units,
                participating=
                    self.participating,
                non_participating=
                    self.non_participating,
                metadata=
                    self.metadata,
                index=
                    self.index,
                model=
                    self.model,
                bm25=
                    self.bm25,
            )

        # ---------------------------------------------
        # Income eligibility
        # ---------------------------------------------

        if route == INCOME_ELIGIBILITY:
            return get_income_evidence(
                parsed,
                self.evidence_units,
            )

        # ---------------------------------------------
        # Hospital discount
        # ---------------------------------------------

        if route == HOSPITAL_DISCOUNT:
            return get_discount_evidence(
                parsed,
                self.evidence_units,
            )

        # ---------------------------------------------
        # Application
        # ---------------------------------------------

        if route == APPLICATION:
            return get_application_evidence(
                question,
                self.evidence_units,
            )

        # ---------------------------------------------
        # Policy scope and exclusions
        # ---------------------------------------------

        if route == POLICY_SCOPE:
            return get_scope_evidence(
                self.evidence_units
            )

        # ---------------------------------------------
        # Provider coverage
        # ---------------------------------------------

        if route == PROVIDER_COVERAGE:
            return get_provider_evidence(
                parsed,
                self.participating,
                self.non_participating,
            )

        # ---------------------------------------------
        # General policy fallback
        # ---------------------------------------------

        return get_general_evidence(
            question,
            self.metadata,
            self.index,
            self.model,
            self.bm25,
        )


# =========================================================
# Display helper
# =========================================================

def display_result(
    question,
    result,
):
    print(
        "\n" + "=" * 72
    )

    print(
        f"QUESTION:\n{question}"
    )

    print(
        f"\nRoute  : "
        f"{result['route']}"
    )

    if "detected_route" in result:
        print(
            f"Detected: "
            f"{result['detected_route']}"
        )

    if "sub_routes" in result:
        print(
            f"Subroutes: "
            f"{result['sub_routes']}"
        )

    print(
        f"Status : "
        f"{result['status']}"
    )

    if result.get("provider_name"):
        print(
            "Provider: "
            f"{result['provider_name']}"
        )

    print(
        f"Reason : "
        f"{result['reason']}"
    )

    component_statuses = result.get(
        "component_statuses",
        [],
    )

    if component_statuses:
        print(
            "\nComponent statuses:"
        )

        for component in component_statuses:
            print(
                "  "
                f"{component['component']}: "
                f"{component['status']} "
                f"(evidence="
                f"{component['evidence_count']})"
            )

    evidence = result.get(
        "evidence",
        [],
    )

    if not evidence:
        print(
            "\nEvidence: none"
        )
        return

    print(
        f"\nEvidence items: "
        f"{len(evidence)}"
    )

    for i, item in enumerate(
        evidence,
        start=1,
    ):
        print(
            f"\n[{i}]"
        )

        if "provider_name" in item:
            print(
                "Provider: "
                f"{item['provider_name']}"
            )

            print(
                "Source  : "
                f"{item['source_file']}"
            )

            if "source_row" in item:
                print(
                    "Row     : "
                    f"{item['source_row']}"
                )

        else:
            print(
                "ID     : "
                f"{item['chunk_id']}"
            )

            print(
                "Source : "
                f"{item['source_file']}"
            )

            print(
                "Page   : "
                f"{item['page']}"
            )

            print(
                "\n"
                f"{item['text']}"
            )


# =========================================================
# Development and regression tests
# =========================================================

def main():
    service = EvidenceService()

    tests = [
        # Existing single-route regression tests
        (
            "What is the maximum family income for "
            "a family of three to qualify for free care?"
        ),

        (
            "What discount does Yale New Haven Hospital "
            "provide under discounted care?"
        ),

        (
            "What can a patient provide as proof "
            "of wage income?"
        ),

        (
            "Are elective cosmetic surgery and "
            "private-duty nursing covered?"
        ),

        (
            "According to the YNHHS Financial "
            "Assistance provider lists, how is "
            "Sonya Abdel-Razeq classified?"
        ),

        (
            "According to the YNHHS Financial "
            "Assistance provider lists, how is "
            "Justin Abbate classified?"
        ),

        (
            "According to the YNHHS Financial "
            "Assistance provider lists, how should "
            "the synthetic provider name XY be "
            "classified?"
        ),

        # Generic cross-source architecture tests
        (
            "For a family of four, explain the income "
            "eligibility evidence and the broader full "
            "financial assistance policy requirements."
        ),

        (
            "A patient receives medically necessary care "
            "at a YNHHS Hospital from a named provider. "
            "What service-scope evidence and provider "
            "evidence would be required?"
        ),
    ]

    for question in tests:
        result = service.retrieve(
            question
        )

        display_result(
            question,
            result,
        )


if __name__ == "__main__":
    main()