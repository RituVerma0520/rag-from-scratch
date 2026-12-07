
"""Generate validated document embeddings with stable source mappings."""

from copy import deepcopy
from importlib.metadata import version

from src.embeddings.model_loader import (
    EmbeddingModelBundle
)

from src.embeddings.embedding_generator import (
    generate_text_embeddings
)

from src.embeddings.embedding_identity import (
    build_embedding_identity,
    calculate_embedding_fingerprint,
    calculate_text_fingerprint
)


DOCUMENT_EMBEDDING_SCHEMA_VERSION = "1.0.0"


def validate_document_embedding_inputs(
    dataset: dict,
    bundle: EmbeddingModelBundle
) -> None:
    """Validate document chunk inputs before embedding."""

    if not isinstance(dataset, dict):
        raise TypeError(
            "Dataset must be a dictionary"
        )

    if dataset.get("validation", {}).get("passed") is not True:

        raise ValueError(
            "Document chunk validation has not passed"
        )

    if dataset.get(
        "source_conservation", {}
    ).get("passed") is not True:

        raise ValueError(
            "Document source conservation has not passed"
        )

    document_id = dataset.get("document_id")

    if (
        not isinstance(document_id, str)
        or not document_id.strip()
    ):

        raise ValueError(
            "Document ID is required"
        )

    tokenizer_name = dataset.get(
        "tokenizer_metadata", {}
    ).get("tokenizer_name")

    if tokenizer_name != bundle.config.model_name:

        raise ValueError(
            "Chunk tokenizer and embedding model names differ"
        )

    chunks = dataset.get("chunks")

    if not isinstance(chunks, list):

        raise ValueError(
            "Dataset must contain a chunk list"
        )

    seen_chunk_ids = set()

    for index, chunk in enumerate(chunks):

        if not isinstance(chunk, dict):

            raise ValueError(
                f"Invalid chunk at index {index}"
            )

        chunk_id = chunk.get("chunk_id")

        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
        ):

            raise ValueError(
                f"Invalid chunk ID at index {index}"
            )

        if chunk_id in seen_chunk_ids:

            raise ValueError(
                f"Duplicate chunk ID: {chunk_id}"
            )

        seen_chunk_ids.add(chunk_id)

        if (
            type(chunk.get("chunk_index")) is not int
            or chunk["chunk_index"] != index
        ):

            raise ValueError(
                f"Invalid chunk ordering at index {index}"
            )

        if chunk.get("document_id") != document_id:

            raise ValueError(
                f"Document ID mismatch: {chunk_id}"
            )

        text = chunk.get("embedding_text")

        if (
            not isinstance(text, str)
            or not text.strip()
        ):

            raise ValueError(
                f"Missing embedding text: {chunk_id}"
            )

        expected_tokens = chunk.get(
            "embedding_token_count"
        )

        if (
            type(expected_tokens) is not int
            or expected_tokens <= 0
        ):

            raise ValueError(
                f"Invalid token count: {chunk_id}"
            )

        if expected_tokens > bundle.config.max_input_tokens:

            raise ValueError(
                f"Chunk exceeds embedding token limit: {chunk_id}"
            )


def generate_document_embeddings(
    dataset: dict,
    bundle: EmbeddingModelBundle
) -> dict:
    """Embed document chunks and preserve their exact identities."""

    validate_document_embedding_inputs(
        dataset,
        bundle
    )

    identity = build_embedding_identity(
        bundle
    )

    model_fingerprint = (
        calculate_embedding_fingerprint(
            identity
        )
    )

    chunks = dataset["chunks"]

    texts = [
        chunk["embedding_text"]
        for chunk in chunks
    ]

    expected_token_counts = [
        chunk["embedding_token_count"]
        for chunk in chunks
    ]

    result = generate_text_embeddings(
        texts,
        bundle
    )

    actual_token_counts = result[
        "token_counts"
    ]

    if actual_token_counts != expected_token_counts:

        mismatches = []

        for index, (actual, expected) in enumerate(
            zip(
                actual_token_counts,
                expected_token_counts
            )
        ):

            if actual != expected:

                mismatches.append({
                    "chunk_id": chunks[index]["chunk_id"],
                    "actual": actual,
                    "expected": expected
                })

        raise ValueError(
            "Document token counts do not match: "
            f"{mismatches}"
        )

    vector_records = []

    for vector_index, chunk in enumerate(chunks):

        vector_records.append({

            "vector_index": vector_index,

            "chunk_index": chunk["chunk_index"],

            "chunk_id": chunk["chunk_id"],

            "document_id": chunk["document_id"],

            "chunk_type": chunk["chunk_type"],

            "page_numbers": list(
                chunk["page_numbers"]
            ),

            "section_heading": chunk.get(
                "section_heading"
            ),

            "category": chunk.get(
                "category"
            ),

            "table_id": chunk.get(
                "table_id"
            ),

            "embedding_token_count": (
                actual_token_counts[vector_index]
            ),

            "embedding_text_sha256": (
                calculate_text_fingerprint(
                    chunk["embedding_text"]
                )
            )
        })

    execution_metadata = {
        "device": str(bundle.device),

        "torch_version": version("torch"),

        "transformers_version": version(
            "transformers"
        ),

        "numpy_version": version("numpy"),

        "tokenizers_version": version(
            "tokenizers"
        ),

        "safetensors_version": version(
            "safetensors"
        ),

        "model_dtype": bundle.metadata.get(
            "dtype"
        ),

        "batch_size": bundle.config.batch_size
    }

    generation_statistics = {
        key: value
        for key, value in result.items()
        if key not in {
            "embeddings",
            "validation"
        }
    }

    return {
        "schema_version": (
            DOCUMENT_EMBEDDING_SCHEMA_VERSION
        ),

        "processing_status": "completed",

        "document_id": dataset["document_id"],

        "chunk_schema_version": dataset.get(
            "schema_version"
        ),

        "chunk_count": len(chunks),

        "embedding_count": result[
            "embedding_count"
        ],

        "embedding_identity": identity,

        "embedding_fingerprint": (
            model_fingerprint
        ),

        "execution_metadata": (
            execution_metadata
        ),

        "model_metadata": deepcopy(
            bundle.metadata
        ),

        "embeddings": result["embeddings"],

        "vector_records": vector_records,

        "generation_statistics": (
            generation_statistics
        ),

        "validation": result["validation"],

        "token_conservation": {
            "passed": True,

            "expected_total_tokens": sum(
                expected_token_counts
            ),

            "actual_total_tokens": sum(
                actual_token_counts
            )
        },

        "source_quality_report": deepcopy(
            dataset.get("quality_report", {})
        )
    }
