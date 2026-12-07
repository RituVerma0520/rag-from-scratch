
"""Tests for document embedding orchestration."""

from types import SimpleNamespace

from unittest.mock import patch

import pytest
import torch

from src.embeddings.config import EmbeddingConfig

from src.embeddings.document_embedder import (
    validate_document_embedding_inputs,
    generate_document_embeddings
)


MODEL_NAME = (
    "sentence-transformers/all-mpnet-base-v2"
)

REVISION = "a" * 40


@pytest.fixture
def bundle():

    return SimpleNamespace(
        config=EmbeddingConfig(
            model_revision=REVISION,
            embedding_dimension=3,
            device="cpu"
        ),

        model=object(),

        tokenizer=object(),

        device=torch.device("cpu"),

        metadata={
            "resolved_revision": REVISION,
            "dtype": "torch.float32"
        }
    )


@pytest.fixture
def dataset():

    return {
        "schema_version": "1.0.0",

        "document_id": "test_document",

        "validation": {"passed": True},

        "source_conservation": {
            "passed": True
        },

        "tokenizer_metadata": {
            "tokenizer_name": MODEL_NAME
        },

        "chunks": [
            {
                "chunk_id": "chunk_0",
                "chunk_index": 0,
                "document_id": "test_document",
                "chunk_type": "prose",
                "embedding_text": "Iron",
                "embedding_token_count": 3,
                "page_numbers": [1]
            },
            {
                "chunk_id": "chunk_1",
                "chunk_index": 1,
                "document_id": "test_document",
                "chunk_type": "table",
                "embedding_text": "Calcium supports bones",
                "embedding_token_count": 5,
                "page_numbers": [2]
            }
        ]
    }


def fake_embedding_result():

    return {
        "embeddings": torch.tensor([
            [1., 0., 0.],
            [0., 1., 0.]
        ]),
        "embedding_count": 2,
        "token_counts": [3, 5],
        "validation": {"passed": True}
    }


def test_valid_document_input(dataset, bundle):

    validate_document_embedding_inputs(
        dataset,
        bundle
    )


def test_invalid_chunk_validation(dataset, bundle):

    dataset["validation"]["passed"] = False

    with pytest.raises(ValueError):

        validate_document_embedding_inputs(
            dataset,
            bundle
        )


def test_failed_source_conservation(dataset, bundle):

    dataset["source_conservation"]["passed"] = False

    with pytest.raises(ValueError):

        validate_document_embedding_inputs(
            dataset,
            bundle
        )


def test_duplicate_chunk_id(dataset, bundle):

    dataset["chunks"][1]["chunk_id"] = "chunk_0"

    with pytest.raises(ValueError):

        validate_document_embedding_inputs(
            dataset,
            bundle
        )


def test_invalid_chunk_order(dataset, bundle):

    dataset["chunks"].reverse()

    with pytest.raises(ValueError):

        validate_document_embedding_inputs(
            dataset,
            bundle
        )


def test_document_id_mismatch(dataset, bundle):

    dataset["chunks"][0]["document_id"] = "other"

    with pytest.raises(ValueError):

        validate_document_embedding_inputs(
            dataset,
            bundle
        )


def test_tokenizer_mismatch(dataset, bundle):

    dataset["tokenizer_metadata"][
        "tokenizer_name"
    ] = "another-model"

    with pytest.raises(ValueError):

        validate_document_embedding_inputs(
            dataset,
            bundle
        )


def test_missing_embedding_text(dataset, bundle):

    dataset["chunks"][0]["embedding_text"] = ""

    with pytest.raises(ValueError):

        validate_document_embedding_inputs(
            dataset,
            bundle
        )


def test_oversized_chunk(dataset, bundle):

    dataset["chunks"][0][
        "embedding_token_count"
    ] = 500

    with pytest.raises(ValueError):

        validate_document_embedding_inputs(
            dataset,
            bundle
        )


def test_document_embedding_mapping(dataset, bundle):

    with patch(
        "src.embeddings.document_embedder."
        "generate_text_embeddings",
        return_value=fake_embedding_result()
    ) as generator:

        result = generate_document_embeddings(
            dataset,
            bundle
        )

    assert result["embedding_count"] == 2

    assert result["validation"]["passed"]

    assert result["token_conservation"]["passed"]

    assert len(
        result["embedding_fingerprint"]
    ) == 64

    records = result["vector_records"]

    assert records[0]["chunk_id"] == "chunk_0"

    assert records[1]["chunk_id"] == "chunk_1"

    assert records[1]["vector_index"] == 1

    assert records[1]["page_numbers"] == [2]

    assert len(
        records[0]["embedding_text_sha256"]
    ) == 64

    assert generator.call_args.args[0] == [
        "Iron",
        "Calcium supports bones"
    ]


def test_token_count_mismatch_rejected(dataset, bundle):

    fake_result = fake_embedding_result()

    fake_result["token_counts"] = [4, 5]

    with patch(
        "src.embeddings.document_embedder."
        "generate_text_embeddings",
        return_value=fake_result
    ):

        with pytest.raises(ValueError):

            generate_document_embeddings(
                dataset,
                bundle
            )
