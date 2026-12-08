
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from src.embeddings.model_profiles import (
    create_embedding_config,
    get_model_profile
)

from src.embeddings.embedding_identity import (
    calculate_embedding_fingerprint,
    calculate_text_fingerprint
)

from src.embeddings.retrieval_encoder import (
    encode_retrieval_inputs,
    encode_retrieval_queries,
    encode_retrieval_units,
    validate_retrieval_representation
)


@pytest.fixture
def bundle():

    config = create_embedding_config(
        "e5",
        device="cpu"
    )

    return SimpleNamespace(

        config=config,

        model=object(),

        tokenizer=object(),

        device=torch.device("cpu"),

        metadata={
            "resolved_revision": (
                config.model_revision
            ),
            "dtype": "torch.float32"
        }
    )


def fake_generator(texts, bundle):

    embeddings = torch.zeros(
        (
            len(texts),
            bundle.config.embedding_dimension
        ),
        dtype=torch.float32
    )

    if texts:

        embeddings[:, 0] = 1.0

    return {

        "embeddings": embeddings,

        "embedding_count": len(texts),

        "token_counts": [
            len(text.split()) + 2
            for text in texts
        ],

        "validation": {
            "passed": True
        }
    }


@pytest.fixture
def representation():

    identity = {
        "schema_version": "1.0.0",
        "strategy": "prose_and_table_rows"
    }

    return {

        "processing_status": "completed",

        "document_id": "test_document",

        "representation_identity": identity,

        "representation_fingerprint": (
            calculate_embedding_fingerprint(identity)
        ),

        "statistics": {
            "unit_count": 1
        },

        "validation": {
            "passed": True
        },

        "source_quality_report": {},

        "units": [
            {
                "unit_index": 0,
                "unit_id": "unit_1",
                "unit_type": "table_row",
                "document_id": "test_document",
                "parent_chunk_id": "parent_1",
                "parent_chunk_index": 0,
                "row_id": "row_1",
                "entity": "Calcium",
                "section_heading": None,
                "category": "Macro",
                "table_id": "table_1",
                "pages": [1],
                "source_cell_ids": ["cell_1"],
                "embedding_text": "Calcium supports bones.",
                "needs_review": False
            }
        ]
    }


@pytest.mark.parametrize(
    "role,prefix",
    [
        ("query", "query: "),
        ("passage", "passage: ")
    ]
)
def test_encoder_formats_inputs(
    bundle,
    role,
    prefix
):

    with patch(

        "src.embeddings.retrieval_encoder."
        "generate_text_embeddings",

        side_effect=fake_generator

    ) as generator:

        result = encode_retrieval_inputs(

            ["Calcium"],

            input_role=role,

            bundle=bundle,

            profile=get_model_profile("e5")
        )

    assert result["formatted_texts"] == [
        prefix + "Calcium"
    ]

    assert generator.call_args.args[0] == [
        prefix + "Calcium"
    ]

    assert result["formatted_text_fingerprints"] == [
        calculate_text_fingerprint(
            prefix + "Calcium"
        )
    ]


def test_query_fingerprint_mismatch(bundle):

    with patch(

        "src.embeddings.retrieval_encoder."
        "generate_text_embeddings"

    ) as generator:

        with pytest.raises(
            ValueError,
            match="incompatible"
        ):

            encode_retrieval_queries(

                ["What is calcium?"],

                bundle,

                expected_fingerprint="incorrect"
            )

        generator.assert_not_called()


def test_incompatible_profile_rejected(bundle):

    with pytest.raises(ValueError):

        encode_retrieval_inputs(

            ["Calcium"],

            input_role="passage",

            bundle=bundle,

            profile=get_model_profile("mpnet")
        )


def test_retrieval_unit_vector_mapping(
    representation,
    bundle
):

    with patch(

        "src.embeddings.retrieval_encoder."
        "generate_text_embeddings",

        side_effect=fake_generator

    ):

        result = encode_retrieval_units(
            representation,
            bundle
        )

    assert result["embeddings"].shape == (
        1, 768
    )

    record = result["vector_records"][0]

    assert record["vector_index"] == 0

    assert record["unit_id"] == "unit_1"

    assert record["parent_chunk_id"] == "parent_1"

    assert record["row_id"] == "row_1"

    assert record["source_cell_ids"] == [
        "cell_1"
    ]

    assert record["formatted_text_sha256"] == (
        calculate_text_fingerprint(
            "passage: Calcium supports bones."
        )
    )


def test_query_and_document_identity_match(
    representation,
    bundle
):

    with patch(

        "src.embeddings.retrieval_encoder."
        "generate_text_embeddings",

        side_effect=fake_generator

    ):

        documents = encode_retrieval_units(
            representation,
            bundle
        )

        queries = encode_retrieval_queries(

            ["What is calcium?"],

            bundle,

            expected_fingerprint=(
                documents["embedding_fingerprint"]
            )
        )

    assert (
        queries["embedding_fingerprint"]
        == documents["embedding_fingerprint"]
    )


def test_invalid_representation_fingerprint(
    representation
):

    representation[
        "representation_fingerprint"
    ] = "incorrect"

    with pytest.raises(ValueError):

        validate_retrieval_representation(
            representation
        )


def test_invalid_unit_order(representation):

    representation["units"][0]["unit_index"] = 5

    with pytest.raises(ValueError):

        validate_retrieval_representation(
            representation
        )
