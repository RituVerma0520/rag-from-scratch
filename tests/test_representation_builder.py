
from copy import deepcopy

import pytest

from src.retrieval.representation_builder import (
    build_row_parent_mapping,
    build_prose_retrieval_unit,
    build_representation_identity,
    build_retrieval_representation
)

from src.embeddings.embedding_identity import (
    calculate_embedding_fingerprint
)
from tests.test_embedding_identity import make_bundle
from dataclasses import replace


@pytest.fixture
def prose_chunk():

    return {
        "chunk_id": "prose_1",
        "chunk_index": 0,
        "chunk_type": "prose",
        "document_id": "test_document",
        "text": "Water supports life.",
        "embedding_text": (
            "Section: Water\n\nWater supports life."
        ),
        "page_numbers": [1],
        "source_segments": [],
        "page_bboxes": []
    }


@pytest.fixture
def table_chunk():

    return {
        "chunk_id": "table_1",
        "chunk_index": 1,
        "chunk_type": "table",
        "document_id": "test_document",
        "row_ids": ["row_1"],
        "contains_split_rows": False,
        "page_numbers": [2],
        "page_bboxes": []
    }


@pytest.fixture
def sample_dataset(prose_chunk, table_chunk):

    table = {
        "table_id": "table_source_1",
        "caption": "Mineral Functions",

        "header_interpretation": {
            "column_names": [
                "Mineral",
                "Function"
            ]
        },

        "rows": [
            {
                "row_id": "row_1",
                "document_id": "test_document",
                "row_type": "data",
                "category": "Macro",
                "page_number": 2,
                "withheld_cell_ids": [],

                "cells": [
                    {"selected_text": "Calcium"}
                ],

                "text": (
                    "Mineral: Calcium\n"
                    "Function: Bone health"
                ),

                "source_cell_ids": [
                    "cell_1",
                    "cell_2"
                ],

                "source_segments": [
                    {
                        "cell_id": "cell_1",
                        "text": "Calcium"
                    }
                ]
            }
        ]
    }

    return {
        "document_id": "test_document",

        "validation": {
            "passed": True
        },

        "source_conservation": {
            "passed": True
        },

        "chunks": [
            prose_chunk,
            table_chunk
        ],

        "table_audit": {
            "preparation": {
                "tables": [table]
            }
        }
    }


def test_prose_unit_preserves_text(prose_chunk):

    unit = build_prose_retrieval_unit(
        prose_chunk
    )

    assert unit["embedding_text"] == (
        prose_chunk["embedding_text"]
    )

    assert unit["parent_chunk_id"] == (
        prose_chunk["chunk_id"]
    )

    assert unit["unit_type"] == "prose"


def test_row_parent_mapping(table_chunk):

    mapping = build_row_parent_mapping(
        [table_chunk]
    )

    assert mapping["row_1"]["chunk_id"] == (
        "table_1"
    )


def test_duplicate_row_parent_rejected(table_chunk):

    second = deepcopy(table_chunk)

    second["chunk_id"] = "table_2"

    with pytest.raises(ValueError):

        build_row_parent_mapping(
            [table_chunk, second]
        )


def test_split_row_rejected(table_chunk):

    table_chunk["contains_split_rows"] = True

    with pytest.raises(ValueError):

        build_row_parent_mapping(
            [table_chunk]
        )


def test_representation_build(sample_dataset):

    result = build_retrieval_representation(
        sample_dataset
    )

    assert result["validation"]["passed"]

    assert result["statistics"]["unit_count"] == 2

    assert result["statistics"]["prose_unit_count"] == 1

    assert result["statistics"]["table_row_unit_count"] == 1

    assert result["statistics"]["represented_parent_count"] == 2

    row = result["units"][1]

    assert row["entity"] == "Calcium"

    assert row["parent_chunk_id"] == "table_1"

    assert row["row_id"] == "row_1"

    assert "Category: Macro" in row["embedding_text"]

    assert "Bone health" in row["embedding_text"]


def test_missing_table_row_rejected(sample_dataset):

    sample_dataset["table_audit"][
        "preparation"
    ]["tables"][0]["rows"] = []

    with pytest.raises(ValueError):

        build_retrieval_representation(
            sample_dataset
        )


def test_failed_source_validation(sample_dataset):

    sample_dataset["validation"]["passed"] = False

    with pytest.raises(ValueError):

        build_retrieval_representation(
            sample_dataset
        )


def test_representation_is_deterministic(sample_dataset):

    first = build_retrieval_representation(
        sample_dataset
    )

    second = build_retrieval_representation(
        sample_dataset
    )

    assert first == second


def test_representation_fingerprint():

    identity = build_representation_identity()

    fingerprint = calculate_embedding_fingerprint(
        identity
    )

    assert len(fingerprint) == 64

    changed_identity = {
        **identity,
        "include_table_context": False
    }

    assert fingerprint != (
        calculate_embedding_fingerprint(
            changed_identity
        )
    )


from src.embeddings.embedding_identity import (
    build_profile_embedding_identity,
    calculate_embedding_fingerprint
)

from src.embeddings.model_profiles import (
    get_model_profile,
    create_embedding_config
)


def test_input_formatting_changes_profile_fingerprint():

    profile = get_model_profile("e5")

    bundle = make_bundle()

    bundle.config = create_embedding_config("e5")

    bundle.metadata["resolved_revision"] = (
        profile.model_revision
    )

    first_identity = build_profile_embedding_identity(
        bundle,
        profile
    )

    modified_profile = replace(
        profile,
        query_prefix="question: "
    )

    second_identity = build_profile_embedding_identity(
        bundle,
        modified_profile
    )

    assert (
        calculate_embedding_fingerprint(first_identity)
        !=
        calculate_embedding_fingerprint(second_identity)
    )


def test_incompatible_model_profile_rejected():

    bundle = make_bundle()

    with pytest.raises(ValueError):

        build_profile_embedding_identity(
            bundle,
            get_model_profile("e5")
        )
