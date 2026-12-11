
from pathlib import Path
import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# =========================================================
# Project paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = PROJECT_ROOT / "index"

EVIDENCE_FILE = DATA_DIR / "evidence_units.json"

FAISS_FILE = INDEX_DIR / "evidence_units.faiss"
METADATA_FILE = INDEX_DIR / "evidence_metadata.json"
CONFIG_FILE = INDEX_DIR / "evidence_index_config.json"

INDEX_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =========================================================
# Embedding configuration
# =========================================================

MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)


# =========================================================
# Load evidence units
# =========================================================

def load_evidence_units():

    if not EVIDENCE_FILE.exists():

        raise FileNotFoundError(
            f"Evidence file not found:\n"
            f"{EVIDENCE_FILE}\n\n"
            "Run src/build_evidence_units.py first."
        )

    with EVIDENCE_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        units = json.load(file)

    if not units:

        raise ValueError(
            "evidence_units.json contains no units."
        )

    required_fields = {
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

    for position, unit in enumerate(units):

        missing = (
            required_fields
            - set(unit)
        )

        if missing:

            raise ValueError(
                f"Evidence unit {position} "
                f"is missing fields: "
                f"{sorted(missing)}"
            )

        if not str(
            unit["text"]
        ).strip():

            raise ValueError(
                "Empty evidence text for "
                f"{unit['chunk_id']}"
            )

    return units


# =========================================================
# Build embeddings
# =========================================================

def create_embeddings(
    units,
    model
):

    texts = [
        unit["text"]
        for unit in units
    ]

    embeddings = model.encode(
        texts,
        batch_size=16,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return np.asarray(
        embeddings,
        dtype="float32"
    )


# =========================================================
# Build FAISS index
# =========================================================

def create_faiss_index(
    embeddings
):

    if embeddings.ndim != 2:

        raise ValueError(
            "Embeddings must be a "
            "2-dimensional matrix."
        )

    dimension = (
        embeddings.shape[1]
    )

    index = faiss.IndexFlatIP(
        dimension
    )

    index.add(
        embeddings
    )

    return index


# =========================================================
# Build aligned metadata
# =========================================================

def build_metadata(units):

    metadata = []

    for vector_id, unit in enumerate(
        units
    ):

        metadata.append(
            {
                "vector_id": vector_id,

                "chunk_id": unit[
                    "chunk_id"
                ],

                "source_id": unit[
                    "source_id"
                ],

                "source_file": unit[
                    "source_file"
                ],

                "page": unit[
                    "page"
                ],

                "text": unit[
                    "text"
                ],

                "evidence_unit_type": unit[
                    "evidence_unit_type"
                ],

                "is_derived": unit[
                    "is_derived"
                ],

                "derivation_method": unit[
                    "derivation_method"
                ],

                "source_chunk_ids": unit[
                    "source_chunk_ids"
                ],
            }
        )

    return metadata


# =========================================================
# Validate alignment
# =========================================================

def verify_index(
    index,
    metadata
):

    if index.ntotal != len(
        metadata
    ):

        raise ValueError(
            "Index/metadata mismatch: "
            f"{index.ntotal} vectors vs "
            f"{len(metadata)} records."
        )

    ids = [
        item["chunk_id"]
        for item in metadata
    ]

    if len(ids) != len(
        set(ids)
    ):

        raise ValueError(
            "Duplicate chunk IDs found "
            "in evidence metadata."
        )


# =========================================================
# Main
# =========================================================

def main():

    print("=" * 72)

    print(
        "YNHHS RAG - BUILD "
        "SOURCE-GROUNDED EVIDENCE INDEX"
    )

    print("=" * 72)

    # -----------------------------------------------------
    # Load evidence units
    # -----------------------------------------------------

    units = (
        load_evidence_units()
    )

    print(
        f"\nEvidence units loaded: "
        f"{len(units)}"
    )

    original_count = sum(
        not unit["is_derived"]
        for unit in units
    )

    derived_count = sum(
        unit["is_derived"]
        for unit in units
    )

    print(
        f"Original units       : "
        f"{original_count}"
    )

    print(
        f"Derived units        : "
        f"{derived_count}"
    )

    # -----------------------------------------------------
    # Load model
    # -----------------------------------------------------

    print(
        f"\nEmbedding model:\n"
        f"{MODEL_NAME}"
    )

    print(
        "\nLoading embedding model..."
    )

    model = SentenceTransformer(
        MODEL_NAME
    )

    # -----------------------------------------------------
    # Create embeddings
    # -----------------------------------------------------

    print(
        "\nCreating evidence embeddings..."
    )

    embeddings = create_embeddings(
        units,
        model
    )

    print(
        f"Embedding matrix: "
        f"{embeddings.shape}"
    )

    # -----------------------------------------------------
    # Build index
    # -----------------------------------------------------

    print(
        "\nBuilding evidence FAISS index..."
    )

    index = create_faiss_index(
        embeddings
    )

    # -----------------------------------------------------
    # Metadata
    # -----------------------------------------------------

    metadata = build_metadata(
        units
    )

    verify_index(
        index,
        metadata
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    faiss.write_index(
        index,
        str(FAISS_FILE)
    )

    with METADATA_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            ensure_ascii=False,
            indent=2
        )

    config = {
        "embedding_model": MODEL_NAME,
        "normalised_embeddings": True,
        "similarity": (
            "cosine_via_inner_product"
        ),
        "vector_dimension": int(
            embeddings.shape[1]
        ),
        "number_of_vectors": int(
            index.ntotal
        ),
        "original_evidence_units": int(
            original_count
        ),
        "derived_evidence_units": int(
            derived_count
        ),
        "source_file": (
            "data/evidence_units.json"
        ),
    }

    with CONFIG_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            indent=2
        )

    # -----------------------------------------------------
    # Summary
    # -----------------------------------------------------

    print(
        "\n" + "=" * 72
    )

    print(
        "EVIDENCE INDEX COMPLETE"
    )

    print("=" * 72)

    print(
        f"Vectors indexed : "
        f"{index.ntotal}"
    )

    print(
        f"Vector dimension: "
        f"{embeddings.shape[1]}"
    )

    print(
        "\nSaved:"
    )

    print(
        FAISS_FILE
    )

    print(
        METADATA_FILE
    )

    print(
        CONFIG_FILE
    )


if __name__ == "__main__":
    main()