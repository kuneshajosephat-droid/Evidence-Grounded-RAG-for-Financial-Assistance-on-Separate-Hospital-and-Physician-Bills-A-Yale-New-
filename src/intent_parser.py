
import re


# =========================================================
# Intent labels
# =========================================================

INCOME_ELIGIBILITY = "income_eligibility"
HOSPITAL_DISCOUNT = "hospital_discount"
APPLICATION = "application"
POLICY_SCOPE = "policy_scope"
PROVIDER_COVERAGE = "provider_coverage"
CROSS_SOURCE = "cross_source"
GENERAL_POLICY = "general_policy"
OUT_OF_SCOPE = "out_of_scope"


# =========================================================
# Normalisation
# =========================================================

def normalise_text(text):
    return " ".join(
        str(text)
        .lower()
        .strip()
        .split()
    )


def phrase_present(text, phrase):
    pattern = (
        r"(?<!\w)"
        + re.escape(phrase)
        + r"(?!\w)"
    )

    return (
        re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )
        is not None
    )


def contains_phrase(text, phrases):
    return any(
        phrase_present(text, phrase)
        for phrase in phrases
    )


# =========================================================
# Family-size extraction
# =========================================================

NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def parse_number(value):
    value = (
        str(value)
        .lower()
        .strip()
    )

    if value in NUMBER_WORDS:
        return NUMBER_WORDS[value]

    try:
        return int(value)

    except ValueError:
        return None


def extract_family_size(text):
    patterns = [
        (
            r"\bfamily\s+of\s+"
            r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b"
        ),

        (
            r"\bfamily\s+size\s+"
            r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b"
        ),

        (
            r"\bhousehold\s+of\s+"
            r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)\b"
        ),

        (
            r"\b"
            r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
            r"[- ]person\s+household\b"
        ),

        (
            r"\b"
            r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
            r"\s+people\s+in\s+(?:my|our|the)\s+family\b"
        ),

        (
            r"\b(?:my|our|the)\s+family\s+has\s+"
            r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
            r"\s+people\b"
        ),

        (
            r"\b(?:my|our|the)\s+household\s+has\s+"
            r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)"
            r"\s+people\b"
        ),
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        if match:
            return parse_number(
                match.group(1)
            )

    return None


# =========================================================
# Hospital extraction
# =========================================================

HOSPITAL_ALIASES = {
    "bridgeport hospital":
        "Bridgeport Hospital",

    "greenwich hospital":
        "Greenwich Hospital",

    "lawrence + memorial hospital":
        "Lawrence + Memorial Hospital",

    "lawrence and memorial hospital":
        "Lawrence + Memorial Hospital",

    "yale new haven hospital":
        "Yale New Haven Hospital",

    "westerly hospital":
        "Westerly Hospital",

    "hartford hospital":
        "Hartford Hospital",
}


def extract_hospital(text):
    for phrase, hospital in HOSPITAL_ALIASES.items():

        if phrase_present(
            text,
            phrase,
        ):
            return hospital

    return None


# =========================================================
# Provider extraction
# =========================================================

PROVIDER_ROLE_TERMS = [
    "provider",
    "physician",
    "doctor",
    "dr",
    "surgeon",
    "specialist",
]


def extract_provider_name(question):
    question = str(question).strip()

    patterns = [
        # care at a YNHHS Hospital from NAME
        (
            r"\bcare\s+at\s+.+?\s+from\s+"
            r"([A-Z][A-Za-z'-]+"
            r"(?:\s+[A-Z][A-Za-z'-]+)+)"
        ),

        # provider list shows NAME as non-participating
        (
            r"\bprovider\s+list\s+shows\s+"
            r"([A-Z][A-Za-z'-]+"
            r"(?:\s+[A-Z][A-Za-z'-]+)+)"
            r"\s+as\s+"
            r"(?:non-participating|participating)"
        ),

        # how is NAME classified?
        (
            r"\bhow\s+is\s+"
            r"(.+?)\s+classified\??$"
        ),

        # how should synthetic NAME be classified?
        (
            r"\bhow\s+should\s+the\s+synthetic\s+provider\s+name\s+"
            r"(.+?)\s+be\s+classified\??$"
        ),

        # synthetic provider name NAME listed as...
        (
            r"\bsynthetic\s+provider\s+name\s+"
            r"(.+?)\s+listed\s+as\b"
        ),

        # generic synthetic provider name
        (
            r"\bsynthetic\s+provider\s+name\s+"
            r"(.+?)(?:\s+be\s+classified)?\??$"
        ),

        # is provider NAME covered
        (
            r"\bis\s+provider\s+"
            r"(.+?)\s+covered\b"
        ),

        # is physician NAME covered
        (
            r"\bis\s+physician\s+"
            r"(.+?)\s+covered\b"
        ),

        # show NAME as covered
        (
            r"\bshow\s+"
            r"(.+?)\s+as\s+covered\b"
        ),

        # NAME listed as participating/non-participating provider
        (
            r"\bis\s+"
            r"(.+?)\s+listed\s+as\s+(?:a\s+)?"
            r"(?:participating|non-participating)\s+provider\b"
        ),

        # is NAME participating
        (
            r"\bis\s+"
            r"(.+?)\s+participating\b"
        ),

        # what coverage classification ... give NAME?
        (
            r"\bclassification\s+does\s+.+?\s+give\s+"
            r"(.+?)\??$"
        ),

        # can NAME be verified as...
        (
            r"\bcan\s+"
            r"(.+?)\s+be\s+verified\s+as\b"
        ),

        # exact list match for NAME
        (
            r"\bmatch\s+for\s+"
            r"(.+?),\s+and\s+if\s+so\b"
        ),

        # NAME covered/not-covered versus cannot verify
        (
            r"\bis\s+"
            r"(.+?)\s+"
            r"(?:listed\s+as\s+covered|"
            r"explicitly\s+listed\s+as\s+not\s+covered)"
            r"\s+or\s+should\s+the\s+status\s+be\s+"
            r"cannot\s+verify\b"
        ),

        # Dr. NAME
        (
            r"\bis\s+dr\.?\s+"
            r"(.+?)\s+covered\b"
        ),

        # doctor NAME
        (
            r"\bis\s+doctor\s+"
            r"(.+?)\s+covered\b"
        ),
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            question,
            flags=re.IGNORECASE,
        )

        if match:

            name = (
                match.group(1)
                .strip(" ?.,")
            )

            prefix = (
                "the synthetic provider name "
            )

            if name.lower().startswith(prefix):
                name = name[
                    len(prefix):
                ].strip()

            return name

    return None


# =========================================================
# Scope detection
# =========================================================

OUT_OF_SCOPE_PATTERNS = [
    "prescription drug",
    "which drug",
    "which medicine",
    "best medicine",
    "best medication",
    "treatment recommendation",
    "diagnose",
    "diagnosis",
    "private health insurance",
    "insurance approve",
    "insurance approval",
    "approve my surgery",
]


def detect_scope(text):

    if contains_phrase(
        text,
        OUT_OF_SCOPE_PATTERNS,
    ):
        return False

    return True


# =========================================================
# Cross-source / multi-evidence detection
# =========================================================

def detect_cross_source_needs(
    text,
    family_size=None,
    hospital_name=None,
    provider_name=None,
):
    """
    Identify questions that require evidence from
    more than one retrieval domain.

    The rules represent general evidence needs and
    do not use benchmark IDs, expected answers, or
    evaluation results.
    """

    needs = []

    # -----------------------------------------------------
    # Income / eligibility
    # -----------------------------------------------------

    income_language = contains_phrase(
        text,
        [
            "income",
            "income range",
            "income limit",
            "earn",
            "earns",
            "earnings",
            "family",
            "household",
            "free care",
            "discounted care",
            "eligibility",
            "eligible",
            "qualify",
            "qualifies",
        ],
    )

    if (
        family_size is not None
        or income_language
    ):
        needs.append(
            INCOME_ELIGIBILITY
        )

    # -----------------------------------------------------
    # Application / documentation
    # -----------------------------------------------------

    application_language = contains_phrase(
        text,
        [
            "application",
            "application requirement",
            "documentation",
            "income document",
            "proof of income",
            "self-employed",
            "self employment",
            "tax return",
            "pay stub",
            "pay stubs",
            "employer letter",
            "submit",
            "submission",
        ],
    )

    if application_language:
        needs.append(
            APPLICATION
        )

    # -----------------------------------------------------
    # Policy scope / policy protections
    # -----------------------------------------------------

    policy_language = contains_phrase(
        text,
        [
            "full financial assistance policy",
            "additional eligibility requirements",
            "income alone",
            "medically necessary",
            "service scope",
            "policy scope",
            "type of care",
            "amount generally billed",
            "agb",
            "maximum-charge protection",
            "maximum charge protection",
            "after insurance",
            "third-party payments",
            "third party payments",
            "what does the policy tell",
            "provider's office",
            "provider office",
        ],
    )

    if policy_language:
        needs.append(
            POLICY_SCOPE
        )

    # -----------------------------------------------------
    # Provider evidence
    # -----------------------------------------------------

    provider_language = (
        provider_name is not None
        or contains_phrase(
            text,
            [
                "provider",
                "physician",
                "doctor",
                "participating",
                "non-participating",
                "not covered",
                "provider list",
                "provider lists",
                "provider evidence",
            ],
        )
    )

    if provider_language:
        needs.append(
            PROVIDER_COVERAGE
        )

    # -----------------------------------------------------
    # Hospital discount
    # -----------------------------------------------------

    hospital_discount_language = (
        hospital_name is not None
        and contains_phrase(
            text,
            [
                "discount percentage",
                "hospital discount",
                "discounted care percentage",
            ],
        )
    )

    if hospital_discount_language:
        needs.append(
            HOSPITAL_DISCOUNT
        )

    # Deduplicate while preserving order
    unique_needs = []

    for need in needs:

        if need not in unique_needs:
            unique_needs.append(
                need
            )

    return unique_needs


# =========================================================
# Main intent parser
# =========================================================

def parse_intent(question):

    text = normalise_text(
        question
    )

    if not text:
        raise ValueError(
            "Question cannot be empty."
        )

    family_size = extract_family_size(
        text
    )

    hospital_name = extract_hospital(
        text
    )

    provider_name = extract_provider_name(
        question
    )

    in_scope = detect_scope(
        text
    )

    cross_source_needs = (
        detect_cross_source_needs(
            text=text,
            family_size=family_size,
            hospital_name=hospital_name,
            provider_name=provider_name,
        )
    )

    # -----------------------------------------------------
    # 1. Out-of-scope
    # -----------------------------------------------------

    if not in_scope:

        return {
            "route":
                OUT_OF_SCOPE,

            "in_scope":
                False,

            "family_size":
                family_size,

            "hospital_name":
                hospital_name,

            "provider_name":
                provider_name,

            "sub_routes":
                [],

            "reason": (
                "Question falls outside the "
                "YNHHS financial-assistance "
                "evidence domain."
            ),
        }

    # -----------------------------------------------------
    # 2. Cross-source / multi-evidence
    # -----------------------------------------------------

    if len(cross_source_needs) >= 2:

        return {
            "route":
                CROSS_SOURCE,

            "in_scope":
                True,

            "family_size":
                family_size,

            "hospital_name":
                hospital_name,

            "provider_name":
                provider_name,

            "sub_routes":
                cross_source_needs,

            "reason": (
                "Question requires evidence from "
                "multiple financial-assistance "
                "domains."
            ),
        }

    # -----------------------------------------------------
    # 3. Provider coverage
    # -----------------------------------------------------

    provider_language = (
        contains_phrase(
            text,
            PROVIDER_ROLE_TERMS,
        )
        or provider_name is not None
    )

    provider_decision_language = (
        contains_phrase(
            text,
            [
                "covered",
                "coverage",
                "participating",
                "non-participating",
                "not covered",
                "provider list",
                "provider lists",
                "financial assistance policy",
                "classified",
                "classification",
                "cannot verify",
            ],
        )
    )

    if (
        provider_language
        and provider_decision_language
    ):

        return {
            "route":
                PROVIDER_COVERAGE,

            "in_scope":
                True,

            "family_size":
                family_size,

            "hospital_name":
                hospital_name,

            "provider_name":
                provider_name,

            "sub_routes":
                [PROVIDER_COVERAGE],

            "reason": (
                "Question asks whether an "
                "individual provider is covered "
                "by the financial-assistance policy."
            ),
        }

    # -----------------------------------------------------
    # 4. Income eligibility
    # -----------------------------------------------------

    income_language = contains_phrase(
        text,
        [
            "income",
            "income limit",
            "income range",
            "earn",
            "earns",
            "earnings",
            "free care",
            "discounted care",
            "qualify",
            "qualifies",
            "eligible",
            "eligibility",
            "household",
            "family",
            "federal poverty level",
        ],
    )

    if (
        family_size is not None
        and income_language
    ):

        return {
            "route":
                INCOME_ELIGIBILITY,

            "in_scope":
                True,

            "family_size":
                family_size,

            "hospital_name":
                hospital_name,

            "provider_name":
                provider_name,

            "sub_routes":
                [INCOME_ELIGIBILITY],

            "reason": (
                "Question asks for financial-assistance "
                "eligibility tied to household or "
                "family size."
            ),
        }

    # -----------------------------------------------------
    # 5. Hospital-specific discount
    # -----------------------------------------------------

    discount_language = (
        contains_phrase(
            text,
            [
                "discount",
                "discounted care",
                "percentage",
                "percent",
            ],
        )
        or "%" in text
    )

    if (
        hospital_name is not None
        and discount_language
    ):

        return {
            "route":
                HOSPITAL_DISCOUNT,

            "in_scope":
                True,

            "family_size":
                family_size,

            "hospital_name":
                hospital_name,

            "provider_name":
                provider_name,

            "sub_routes":
                [HOSPITAL_DISCOUNT],

            "reason": (
                "Question asks for a "
                "hospital-specific Discounted "
                "Care value."
            ),
        }

    # -----------------------------------------------------
    # 6. Application
    # -----------------------------------------------------

    application_language = contains_phrase(
        text,
        [
            "application",
            "financial assistance form",
            "form",
            "paperwork",
            "proof of income",
            "proof of wage income",
            "wages",
            "paid by the hour",
            "pay stub",
            "pay stubs",
            "employer letter",
            "supporting document",
            "supporting documents",
            "self-employed",
            "self employment",
            "benefits",
            "rental income",
            "no income",
            "sign",
            "signed",
            "dated",
            "submit",
            "submission",
            "fax",
            "n/a",
            "not applicable",
        ],
    )

    if application_language:

        return {
            "route":
                APPLICATION,

            "in_scope":
                True,

            "family_size":
                family_size,

            "hospital_name":
                hospital_name,

            "provider_name":
                provider_name,

            "sub_routes":
                [APPLICATION],

            "reason": (
                "Question concerns the "
                "financial-assistance application "
                "or supporting documents."
            ),
        }

    # -----------------------------------------------------
    # 7. Policy scope / exclusions
    # -----------------------------------------------------

    policy_scope_language = contains_phrase(
        text,
        [
            "emergency care",
            "emergency",
            "inpatient",
            "outpatient",
            "medically necessary",
            "elective cosmetic",
            "cosmetic procedure",
            "cosmetic surgery",
            "private room",
            "private-duty",
            "private duty",
            "television",
            "telephone",
            "convenience charge",
            "convenience charges",
            "covered service",
            "covered services",
            "third-party payer",
            "third party payer",
            "emtala",
            "parking fee",
            "excluded",
            "exclusion",
        ],
    )

    if policy_scope_language:

        return {
            "route":
                POLICY_SCOPE,

            "in_scope":
                True,

            "family_size":
                family_size,

            "hospital_name":
                hospital_name,

            "provider_name":
                provider_name,

            "sub_routes":
                [POLICY_SCOPE],

            "reason": (
                "Question concerns care, services, "
                "obligations, or exclusions under "
                "the financial-assistance policy."
            ),
        }

    # -----------------------------------------------------
    # 8. General financial-assistance policy
    # -----------------------------------------------------

    return {
        "route":
            GENERAL_POLICY,

        "in_scope":
            True,

        "family_size":
            family_size,

        "hospital_name":
            hospital_name,

        "provider_name":
            provider_name,

        "sub_routes":
            [GENERAL_POLICY],

        "reason": (
            "Question remains within the "
            "financial-assistance domain but no "
            "specialised structured intent was found."
        ),
    }


# =========================================================
# Parser tests
# =========================================================

def main():

    test_questions = [
        # Original single-domain tests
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
            "According to the YNHHS Financial Assistance "
            "provider lists, how is Sonya Abdel-Razeq "
            "classified?"
        ),
        (
            "According to the YNHHS Financial Assistance "
            "provider lists, how is Justin Abbate "
            "classified?"
        ),
        (
            "According to the YNHHS Financial Assistance "
            "provider lists, how should the synthetic "
            "provider name XY be classified?"
        ),

        # Cross-source / multi-evidence tests
        (
            "A family of four earns $100,000 annually. "
            "Does that income fall within the published "
            "Discounted Care range, and does meeting the "
            "income range alone establish eligibility "
            "under the full Financial Assistance Policy?"
        ),
        (
            "A self-employed applicant falls within the "
            "published income range for financial assistance. "
            "Does the income result alone complete the "
            "application requirement, and what income document "
            "is listed for self-employment?"
        ),
        (
            "A patient receives medically necessary care at "
            "a YNHHS Hospital from Anne Abbate. Does the fact "
            "that the care is medically necessary establish "
            "that the provider is covered under the YNHHS "
            "Financial Assistance Policy?"
        ),
        (
            "A patient receives medically necessary care at "
            "a YNHHS Hospital from Simon Abi-Saleh. What does "
            "the policy establish about the type of care, and "
            "what does the provider evidence establish about "
            "the provider?"
        ),
        (
            "The YNHHS provider list shows Gada Abdelhafiz as "
            "non-participating. Does that establish that no "
            "financial assistance is available from the "
            "provider, and what does the policy tell the "
            "patient to do?"
        ),
        (
            "An insured patient qualifies for Discounted Care. "
            "Does the discount apply before or after insurance "
            "or other third-party payments, and what "
            "maximum-charge protection does the policy provide "
            "for eligible hospital services?"
        ),
    ]

    print("=" * 72)
    print("YNHHS RAG - INTENT PARSER TEST")
    print("=" * 72)

    for question in test_questions:

        result = parse_intent(
            question
        )

        print(
            f"\nQuestion : {question}"
        )

        print(
            f"Route    : "
            f"{result['route']}"
        )

        print(
            f"Subroutes: "
            f"{result.get('sub_routes', [])}"
        )

        print(
            f"Provider : "
            f"{result['provider_name']}"
        )

        print(
            f"Family   : "
            f"{result['family_size']}"
        )

        print(
            f"Hospital : "
            f"{result['hospital_name']}"
        )

        print(
            f"Reason   : "
            f"{result['reason']}"
        )


if __name__ == "__main__":
    main()