
from pathlib import Path
import json
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# =========================================================
# Project paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INDEX_DIR = PROJECT_ROOT / "index"

FAISS_FILE = INDEX_DIR / "evidence_units.faiss"

METADATA_FILE = (
    INDEX_DIR / "evidence_metadata.json"
)

CONFIG_FILE = (
    INDEX_DIR / "evidence_index_config.json"
)


# =========================================================
# Retrieval configuration
# =========================================================

FINAL_TOP_K = 5

DENSE_CANDIDATES = 20
BM25_CANDIDATES = 20

RRF_K = 60


# =========================================================
# BM25 tokenisation
# =========================================================

def tokenize(text):

    text = str(text).lower()

    return re.findall(
        r"[a-z0-9]+(?:\.[0-9]+)?",
        text
    )


# =========================================================
# Load evidence retriever
# =========================================================

def load_evidence_retriever():

    required_files = [
        FAISS_FILE,
        METADATA_FILE,
        CONFIG_FILE,
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found:\n"
                f"{file_path}"
            )

    # -----------------------------------------------------
    # FAISS
    # -----------------------------------------------------

    index = faiss.read_index(
        str(FAISS_FILE)
    )

    # -----------------------------------------------------
    # Metadata
    # -----------------------------------------------------

    with METADATA_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    # -----------------------------------------------------
    # Configuration
    # -----------------------------------------------------

    with CONFIG_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    if index.ntotal != len(metadata):

        raise ValueError(
            "Evidence index/metadata mismatch: "
            f"{index.ntotal} vs {len(metadata)}."
        )

    # -----------------------------------------------------
    # Embedding model
    # -----------------------------------------------------

    model_name = config[
        "embedding_model"
    ]

    print(
        f"Loading embedding model: "
        f"{model_name}"
    )

    model = SentenceTransformer(
        model_name
    )

    # -----------------------------------------------------
    # BM25 over same evidence units
    # -----------------------------------------------------

    print(
        "Building BM25 evidence index..."
    )

    tokenized_corpus = [
        tokenize(
            item["text"]
        )
        for item in metadata
    ]

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    return (
        metadata,
        index,
        model,
        bm25,
        config,
    )


# =========================================================
# Dense retrieval
# =========================================================

def dense_search(
    question,
    index,
    model,
):

    candidate_k = min(
        DENSE_CANDIDATES,
        index.ntotal
    )

    embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embedding = np.asarray(
        embedding,
        dtype="float32"
    )

    scores, ids = index.search(
        embedding,
        candidate_k
    )

    results = []

    for rank, (
        vector_id,
        score
    ) in enumerate(
        zip(
            ids[0],
            scores[0]
        ),
        start=1,
    ):

        if vector_id < 0:
            continue

        results.append(
            {
                "vector_id": int(
                    vector_id
                ),
                "dense_rank": rank,
                "dense_score": float(
                    score
                ),
            }
        )

    return results


# =========================================================
# BM25 retrieval
# =========================================================

def bm25_search(
    question,
    bm25,
    corpus_size,
):

    query_tokens = tokenize(
        question
    )

    scores = bm25.get_scores(
        query_tokens
    )

    candidate_k = min(
        BM25_CANDIDATES,
        corpus_size
    )

    ranked_ids = np.argsort(
        scores
    )[::-1][:candidate_k]

    results = []

    for rank, vector_id in enumerate(
        ranked_ids,
        start=1,
    ):

        results.append(
            {
                "vector_id": int(
                    vector_id
                ),
                "bm25_rank": rank,
                "bm25_score": float(
                    scores[vector_id]
                ),
            }
        )

    return results


# =========================================================
# Reciprocal Rank Fusion
# =========================================================

def fuse_results(
    dense_results,
    bm25_results,
):

    fused = {}

    for item in dense_results:

        vector_id = item[
            "vector_id"
        ]

        fused[vector_id] = {
            "vector_id": vector_id,
            "rrf_score": (
                1.0 /
                (
                    RRF_K
                    + item[
                        "dense_rank"
                    ]
                )
            ),
            "dense_rank": item[
                "dense_rank"
            ],
            "dense_score": item[
                "dense_score"
            ],
            "bm25_rank": None,
            "bm25_score": None,
        }

    for item in bm25_results:

        vector_id = item[
            "vector_id"
        ]

        if vector_id not in fused:

            fused[vector_id] = {
                "vector_id": vector_id,
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            }

        fused[vector_id][
            "bm25_rank"
        ] = item["bm25_rank"]

        fused[vector_id][
            "bm25_score"
        ] = item["bm25_score"]

        fused[vector_id][
            "rrf_score"
        ] += (
            1.0 /
            (
                RRF_K
                + item[
                    "bm25_rank"
                ]
            )
        )

    return sorted(
        fused.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["vector_id"],
        ),
    )


# =========================================================
# Final evidence retrieval
# =========================================================

def retrieve_evidence(
    question,
    metadata,
    index,
    model,
    bm25,
    top_k=FINAL_TOP_K,
):

    question = str(
        question
    ).strip()

    if not question:

        raise ValueError(
            "Question cannot be empty."
        )

    dense_results = dense_search(
        question,
        index,
        model
    )

    bm25_results = bm25_search(
        question,
        bm25,
        len(metadata)
    )

    fused = fuse_results(
        dense_results,
        bm25_results
    )

    final_results = []

    for final_rank, item in enumerate(
        fused[:top_k],
        start=1,
    ):

        evidence = metadata[
            item["vector_id"]
        ]

        final_results.append(
            {
                "rank": final_rank,

                "vector_id": item[
                    "vector_id"
                ],

                "chunk_id": evidence[
                    "chunk_id"
                ],

                "source_file": evidence[
                    "source_file"
                ],

                "page": evidence[
                    "page"
                ],

                "text": evidence[
                    "text"
                ],

                "evidence_unit_type": (
                    evidence[
                        "evidence_unit_type"
                    ]
                ),

                "is_derived": evidence[
                    "is_derived"
                ],

                "source_chunk_ids": (
                    evidence[
                        "source_chunk_ids"
                    ]
                ),

                "rrf_score": item[
                    "rrf_score"
                ],

                "dense_rank": item[
                    "dense_rank"
                ],

                "bm25_rank": item[
                    "bm25_rank"
                ],
            }
        )

    return final_results


# =========================================================
# Print results
# =========================================================

def print_results(
    question,
    results
):

    print(
        "\n" + "=" * 72
    )

    print("QUERY")

    print("=" * 72)

    print(question)

    print(
        "\n" + "=" * 72
    )

    print(
        "SOURCE-GROUNDED "
        f"EVIDENCE TOP {len(results)}"
    )

    print("=" * 72)

    for result in results:

        print(
            f"\nRank {result['rank']}"
        )

        print(
            f"Evidence ID : "
            f"{result['chunk_id']}"
        )

        print(
            f"Type        : "
            f"{result['evidence_unit_type']}"
        )

        print(
            f"Derived     : "
            f"{result['is_derived']}"
        )

        print(
            f"Source      : "
            f"{result['source_file']}"
        )

        print(
            f"Page        : "
            f"{result['page']}"
        )

        print(
            f"RRF score   : "
            f"{result['rrf_score']:.6f}"
        )

        print(
            f"Dense rank  : "
            f"{result['dense_rank']}"
        )

        print(
            f"BM25 rank   : "
            f"{result['bm25_rank']}"
        )

        if result["is_derived"]:

            print(
                "Source chunks: "
                + ", ".join(
                    result[
                        "source_chunk_ids"
                    ]
                )
            )

        print("\nEvidence:")

        print(
            result["text"]
        )

        print(
            "\n" + "-" * 72
        )


# =========================================================
# Initial test
# =========================================================

def main():

    print("=" * 72)

    print(
        "YNHHS RAG - "
        "SOURCE-GROUNDED EVIDENCE RETRIEVAL"
    )

    print("=" * 72)

    (
        metadata,
        index,
        model,
        bm25,
        config,
    ) = load_evidence_retriever()

    print(
        f"\nEvidence units available: "
        f"{index.ntotal}"
    )

    print(
        f"Dense candidates       : "
        f"{DENSE_CANDIDATES}"
    )

    print(
        f"BM25 candidates        : "
        f"{BM25_CANDIDATES}"
    )

    print(
        f"RRF k                  : "
        f"{RRF_K}"
    )

    print(
        f"Final Top-K            : "
        f"{FINAL_TOP_K}"
    )

    # -----------------------------------------------------
    # Test one known previous miss
    # -----------------------------------------------------

    question = (
        "What is the maximum family income "
        "for a family of three to qualify "
        "for free care?"
    )

    results = retrieve_evidence(
        question,
        metadata,
        index,
        model,
        bm25,
        top_k=FINAL_TOP_K,
    )

    print_results(
        question,
        results
    )


if __name__ == "__main__":
    main()