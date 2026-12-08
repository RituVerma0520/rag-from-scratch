
"""Encode searchable retrieval units and user queries."""

from copy import deepcopy

from src.embeddings.model_loader import (
    EmbeddingModelBundle
)

from src.embeddings.model_profiles import (
    EmbeddingModelProfile,
    get_model_profile
)

from src.embeddings.input_formatter import (
    format_embedding_inputs
)

from src.embeddings.embedding_generator import (
    generate_text_embeddings
)

from src.embeddings.embedding_identity import (
    build_profile_embedding_identity,
    calculate_embedding_fingerprint,
    calculate_text_fingerprint
)


RETRIEVAL_EMBEDDING_SCHEMA_VERSION = "1.0.0"


def encode_retrieval_inputs(
    texts: list[str],
    input_role: str,
    bundle: EmbeddingModelBundle,
    profile: EmbeddingModelProfile
) -> dict:
    """Encode raw inputs using a compatible model profile."""

    identity = build_profile_embedding_identity(
        bundle,
        profile
    )

    fingerprint = calculate_embedding_fingerprint(
        identity
    )

    formatted_texts = format_embedding_inputs(
        texts,
        input_role=input_role,
        profile=profile
    )

    result = generate_text_embeddings(
        formatted_texts,
        bundle
    )

    if result["embedding_count"] != len(texts):

        raise ValueError(
            "Embedding count does not match input count"
        )

    if len(result["token_counts"]) != len(texts):

        raise ValueError(
            "Token count records do not match inputs"
        )

    if not result["validation"]["passed"]:

        raise ValueError(
            "Retrieval embedding validation failed"
        )

    return {
        **result,

        "input_role": input_role,

        "embedding_identity": identity,

        "embedding_fingerprint": fingerprint,

        "formatted_texts": formatted_texts,

        "formatted_text_fingerprints": [
            calculate_text_fingerprint(text)
            for text in formatted_texts
        ]
    }


def validate_retrieval_representation(
    representation: dict
) -> None:
    """Validate the searchable collection before inference."""

    if representation.get("processing_status") != "completed":

        raise ValueError(
            "Retrieval representation is incomplete"
        )

    if representation.get("validation", {}).get("passed") is not True:

        raise ValueError(
            "Retrieval representation validation failed"
        )

    identity = representation["representation_identity"]

    expected_fingerprint = (
        calculate_embedding_fingerprint(identity)
    )

    if (
        representation["representation_fingerprint"]
        != expected_fingerprint
    ):

        raise ValueError(
            "Representation fingerprint mismatch"
        )

    units = representation["units"]

    if len(units) != representation["statistics"]["unit_count"]:

        raise ValueError(
            "Retrieval unit count mismatch"
        )

    seen_ids = set()

    for index, unit in enumerate(units):

        if unit["unit_index"] != index:

            raise ValueError(
                "Retrieval unit ordering mismatch"
            )

        unit_id = unit["unit_id"]

        if unit_id in seen_ids:

            raise ValueError(
                f"Duplicate retrieval unit: {unit_id}"
            )

        seen_ids.add(unit_id)

        if (
            unit["document_id"]
            != representation["document_id"]
        ):

            raise ValueError(
                f"Document identity mismatch: {unit_id}"
            )

        text = unit["embedding_text"]

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                f"Invalid retrieval text: {unit_id}"
            )

        if not unit["parent_chunk_id"]:

            raise ValueError(
                f"Missing parent identity: {unit_id}"
            )


def encode_retrieval_units(
    representation: dict,
    bundle: EmbeddingModelBundle,
    profile_name: str = "e5"
) -> dict:
    """Generate searchable document vectors."""

    validate_retrieval_representation(
        representation
    )

    profile = get_model_profile(
        profile_name
    )

    units = representation["units"]

    texts = [
        unit["embedding_text"]
        for unit in units
    ]

    result = encode_retrieval_inputs(
        texts,
        input_role="passage",
        bundle=bundle,
        profile=profile
    )

    vector_records = []

    for index, unit in enumerate(units):

        vector_records.append({

            "vector_index": index,

            "unit_index": unit["unit_index"],

            "unit_id": unit["unit_id"],

            "unit_type": unit["unit_type"],

            "document_id": unit["document_id"],

            "parent_chunk_id": (
                unit["parent_chunk_id"]
            ),

            "parent_chunk_index": (
                unit["parent_chunk_index"]
            ),

            "row_id": unit["row_id"],

            "entity": unit["entity"],

            "section_heading": unit["section_heading"],

            "category": unit["category"],

            "table_id": unit["table_id"],

            "pages": list(unit["pages"]),

            "source_cell_ids": list(
                unit["source_cell_ids"]
            ),

            "embedding_token_count": (
                result["token_counts"][index]
            ),

            "formatted_text_sha256": (
                result["formatted_text_fingerprints"][index]
            ),

            "needs_review": unit["needs_review"]
        })


    generation_statistics = {

        key: value

        for key, value in result.items()

        if key not in {
            "embeddings",
            "validation",
            "embedding_identity",
            "embedding_fingerprint",
            "formatted_texts",
            "formatted_text_fingerprints",
            "input_role"
        }
    }


    return {

        "schema_version": (
            RETRIEVAL_EMBEDDING_SCHEMA_VERSION
        ),

        "processing_status": "completed",

        "document_id": representation["document_id"],

        "embedding_count": len(vector_records),

        "embedding_identity": (
            result["embedding_identity"]
        ),

        "embedding_fingerprint": (
            result["embedding_fingerprint"]
        ),

        "representation_identity": deepcopy(
            representation["representation_identity"]
        ),

        "representation_fingerprint": (
            representation["representation_fingerprint"]
        ),

        "embeddings": result["embeddings"],

        "vector_records": vector_records,

        "generation_statistics": generation_statistics,

        "model_metadata": deepcopy(
            bundle.metadata
        ),

        "validation": result["validation"],

        "source_quality_report": deepcopy(
            representation["source_quality_report"]
        )
    }


def encode_retrieval_queries(
    queries: list[str],
    bundle: EmbeddingModelBundle,
    profile_name: str = "e5",
    expected_fingerprint: str | None = None
) -> dict:
    """Generate query vectors compatible with document vectors."""

    profile = get_model_profile(
        profile_name
    )

    identity = build_profile_embedding_identity(
        bundle,
        profile
    )

    fingerprint = calculate_embedding_fingerprint(
        identity
    )

    if (
        expected_fingerprint is not None
        and fingerprint != expected_fingerprint
    ):

        raise ValueError(
            "Query encoder is incompatible with "
            "document embedding identity"
        )

    return encode_retrieval_inputs(
        queries,
        input_role="query",
        bundle=bundle,
        profile=profile
    )

