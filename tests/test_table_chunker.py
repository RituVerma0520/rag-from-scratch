
"""Tests for provenance-aware table preparation."""

from copy import deepcopy

import pytest

from src.chunking.config import ChunkingConfig

from src.chunking.table_chunker import (
    interpret_table_headers,
    select_cell_content,
    cell_recovery_fingerprint,
    detect_category_row,
    serialize_table_row,
    prepare_table_rows,
    validate_prepared_table,
    prepare_document_tables
)


def make_cell(
    row,
    column,
    text,
    status="spatial_candidate"
):

    return {
        "cell_id": f"table0_r{row}_c{column}",

        "row_index": row,

        "column_index": column,

        "bbox": [
            column * 100,
            row * 20,
            (column + 1) * 100,
            (row + 1) * 20
        ],

        "raw_text": text,

        "recovered_text": text,

        "text": text,

        "recovery_status": status,

        "source_word_ids": [

            f"word_{row}_{column}"

        ] if text else []
    }


def make_table(values):

    rows = []

    for row_index, row_values in enumerate(values):

        rows.append({
            "row_id": f"table0_row{row_index}",

            "row_index": row_index,

            "cells": [

                make_cell(
                    row_index,
                    column_index,
                    value
                )

                for column_index, value
                in enumerate(row_values)

            ]
        })

    return {
        "table_id": "table0",

        "document_id": "doc",

        "source": "test.pdf",

        "page_number": 1,

        "page_numbers": [1],

        "bbox": [0, 0, 200, len(rows) * 20],

        "caption": "Minerals and Their Major Functions",

        "column_count": 2,

        "row_count": len(rows),

        "rows": rows,

        "header_metadata": {
            "external": False,

            "names": values[0]
        },

        "header_resolution": {
            "column_count": 2,

            "column_names": values[0],

            "header_row_index": 0,

            "header_status": "internal_header_candidate"
        }
    }


@pytest.fixture
def mineral_table():

    return make_table([
        ["Minerals", "Major Functions"],
        ["Macro", ""],
        ["Sodium", "Fluid balance"],
        ["Calcium", "Bone health"],
        ["Trace", ""],
        ["Iron", "Oxygen transport"]
    ])


@pytest.fixture
def confirmed_header():

    return {
        "mode": "confirmed_internal",

        "header_row_index": 0,

        "column_names": [
            "Minerals",
            "Major Functions"
        ]
    }


@pytest.fixture
def review_cell():

    cell = make_cell(
        0,
        1,
        "health supports Iron",
        status="needs_review"
    )

    cell["recovered_text"] = (
        "Iron supports health"
    )

    cell["recovery_analysis"] = {
        "same_character_inventory": True,

        "matches_source_reconstruction": True,

        "geometry": {
            "passed": True
        }
    }

    return cell


def test_uncertain_header_is_not_removed(
    mineral_table
):

    result = interpret_table_headers(
        mineral_table
    )

    assert result["column_names"] == [
        "column_1",
        "column_2"
    ]

    assert result["excluded_header_row_indices"] == []


def test_confirmed_internal_header(
    mineral_table,
    confirmed_header
):

    result = interpret_table_headers(
        mineral_table,
        confirmed_header
    )

    assert result["column_names"] == [
        "Minerals",
        "Major Functions"
    ]

    assert result["excluded_header_row_indices"] == [0]

    assert len(result["header_source_cell_ids"]) == 2


def test_headerless_table_preserves_protein():

    table = make_table([
        ["Protein", "Supports tissue formation"],
        ["Fat", "Provides stored energy"]
    ])

    result = prepare_table_rows(
        table,

        header_override={
            "mode": "headerless",

            "column_names": [
                "Nutrient",
                "Function"
            ]
        }
    )

    assert len(result["rows"]) == 2

    assert result["header_rows"] == []

    assert "Protein" in result["rows"][0]["text"]

    assert result["header_interpretation"][
        "labels_are_inferred"
    ]


def test_wrong_header_labels_rejected(
    mineral_table
):

    with pytest.raises(ValueError):

        interpret_table_headers(
            mineral_table,

            {
                "mode": "confirmed_internal",

                "header_row_index": 0,

                "column_names": [
                    "Incorrect",
                    "Functions"
                ]
            }
        )


def test_duplicate_column_labels_rejected(
    mineral_table
):

    with pytest.raises(ValueError):

        interpret_table_headers(
            mineral_table,

            {
                "mode": "headerless",

                "column_names": [
                    "Column",
                    "column"
                ]
            }
        )


def test_header_count_mismatch(
    mineral_table
):

    with pytest.raises(ValueError):

        interpret_table_headers(
            mineral_table,

            {
                "mode": "headerless",

                "column_names": ["Nutrient"]
            }
        )


def test_accepted_spatial_cell():

    cell = make_cell(
        1, 0, "Iron"
    )

    result = select_cell_content(cell)

    assert result["selected_text"] == "Iron"

    assert not result["needs_review"]


def test_punctuation_recovery_accepted():

    cell = make_cell(
        1,
        1,
        "Fluid balance, nerve transmission",
        status="spatial_punctuation_recovery"
    )

    result = select_cell_content(cell)

    assert result["selected_text"] == cell["text"]


def test_strict_recovery_withholds(
    review_cell
):

    result = select_cell_content(
        review_cell,
        "strict"
    )

    assert result["selected_text"] is None

    assert result["selection_status"] == "withheld"


def test_reviewed_requires_approval(
    review_cell
):

    result = select_cell_content(
        review_cell,
        "reviewed"
    )

    assert result["selected_text"] is None


def test_approved_recovery(
    review_cell
):

    approvals = {
        review_cell["cell_id"]:
            cell_recovery_fingerprint(review_cell)
    }

    result = select_cell_content(
        review_cell,
        "reviewed",
        approvals
    )

    assert result["selected_text"] == (
        "Iron supports health"
    )

    assert result["selection_status"] == (
        "approved_recovery"
    )

    assert not result["needs_review"]


def test_stale_approval_rejected(
    review_cell
):

    approvals = {
        review_cell["cell_id"]:
            cell_recovery_fingerprint(review_cell)
    }

    review_cell["recovered_text"] = "Changed recovery"

    result = select_cell_content(
        review_cell,
        "reviewed",
        approvals
    )

    assert result["selected_text"] is None


def test_permissive_recovery(
    review_cell
):

    result = select_cell_content(
        review_cell,
        "permissive"
    )

    assert result["selected_text"] == (
        "Iron supports health"
    )

    assert result["needs_review"]


def test_permissive_requires_geometry(
    review_cell
):

    review_cell["recovery_analysis"][
        "geometry"
    ]["passed"] = False

    result = select_cell_content(
        review_cell,
        "permissive"
    )

    assert result["selected_text"] is None


def test_raw_fallback_flagged():

    cell = make_cell(
        1,
        0,
        "Trace",
        status="raw_fallback"
    )

    result = select_cell_content(cell)

    assert result["selected_text"] == "Trace"

    assert result["needs_review"]


def test_invalid_recovery_policy():

    with pytest.raises(ValueError):

        select_cell_content(
            make_cell(0, 0, "Iron"),
            "invalid"
        )


def test_recognized_category():

    cells = [
        select_cell_content(
            make_cell(1, 0, "Macro")
        ),

        select_cell_content(
            make_cell(1, 1, "")
        )
    ]

    result = detect_category_row(cells)

    assert result["is_category"]

    assert result["category"] == "Macro"


def test_incomplete_data_not_category():

    cells = [
        select_cell_content(
            make_cell(1, 0, "Iron")
        ),

        select_cell_content(
            make_cell(1, 1, "")
        )
    ]

    assert not detect_category_row(cells)[
        "is_category"
    ]


def test_withheld_cell_not_empty_category(
    review_cell
):

    cells = [
        select_cell_content(
            make_cell(0, 0, "Macro")
        ),

        select_cell_content(review_cell)
    ]

    assert not detect_category_row(cells)[
        "is_category"
    ]


def test_category_inheritance(
    mineral_table,
    confirmed_header
):

    result = prepare_table_rows(
        mineral_table,

        header_override=confirmed_header
    )

    lookup = {
        row["row_index"]: row
        for row in result["rows"]
    }

    assert lookup[2]["category"] == "Macro"

    assert lookup[3]["category"] == "Macro"

    assert lookup[5]["category"] == "Trace"

    assert lookup[5]["category_row_id"] == (
        lookup[4]["row_id"]
    )


def test_categories_preserved(
    mineral_table,
    confirmed_header
):

    result = prepare_table_rows(
        mineral_table,

        header_override=confirmed_header
    )

    assert result["statistics"][
        "category_row_count"
    ] == 2

    assert result["statistics"][
        "data_row_count"
    ] == 3


def test_key_value_serialization():

    cells = [
        select_cell_content(
            make_cell(1, 0, "Iron")
        ),

        select_cell_content(
            make_cell(1, 1, "Oxygen transport")
        )
    ]

    result = serialize_table_row(
        cells,
        ["Minerals", "Major Functions"]
    )

    assert result["text"] == (
        "Minerals: Iron\n"
        "Major Functions: Oxygen transport"
    )


def test_pipe_serialization():

    cells = [
        select_cell_content(
            make_cell(1, 0, "Iron")
        ),

        select_cell_content(
            make_cell(1, 1, "Oxygen transport")
        )
    ]

    result = serialize_table_row(
        cells,

        ["Minerals", "Major Functions"],

        strategy="pipe"
    )

    assert result["text"] == (
        "Iron | Oxygen transport"
    )


def test_serialized_cell_offsets():

    cells = [
        select_cell_content(
            make_cell(1, 0, "Iron")
        ),

        select_cell_content(
            make_cell(1, 1, "Oxygen transport")
        )
    ]

    result = serialize_table_row(
        cells,
        ["Minerals", "Major Functions"]
    )

    for segment in result["source_segments"]:

        assert result["text"][
            segment["start_offset"]:
            segment["end_offset"]
        ] == segment["text"]


def test_unverified_placeholder(
    review_cell
):

    cells = [
        select_cell_content(
            make_cell(0, 0, "Iron")
        ),

        select_cell_content(review_cell)
    ]

    result = serialize_table_row(
        cells,
        ["Minerals", "Functions"]
    )

    assert "[unverified]" in result["text"]

    assert review_cell["raw_text"] not in result["text"]

    assert review_cell["recovered_text"] not in result["text"]


def test_table_conservation(
    mineral_table,
    confirmed_header
):

    prepared = prepare_table_rows(
        mineral_table,

        header_override=confirmed_header
    )

    validation = validate_prepared_table(
        mineral_table,
        prepared
    )

    assert validation["passed"]

    assert validation["original_cell_count"] == 12

    assert validation["represented_cell_count"] == 12


def test_missing_row_detected(
    mineral_table
):

    prepared = prepare_table_rows(
        mineral_table
    )

    prepared["rows"].pop()

    result = validate_prepared_table(
        mineral_table,
        prepared
    )

    assert not result["passed"]


def test_changed_text_detected(
    mineral_table
):

    prepared = prepare_table_rows(
        mineral_table
    )

    prepared["rows"][0]["text"] = "Corrupted"

    result = validate_prepared_table(
        mineral_table,
        prepared
    )

    assert not result["passed"]


def test_no_input_mutation(
    mineral_table
):

    original = deepcopy(mineral_table)

    prepare_table_rows(mineral_table)

    assert original == mineral_table


def test_empty_document():

    result = prepare_document_tables([])

    assert result["tables"] == []

    assert result["statistics"]["table_count"] == 0


def test_duplicate_table_rejected(
    mineral_table
):

    with pytest.raises(ValueError):

        prepare_document_tables([
            mineral_table,
            mineral_table
        ])


def test_document_table_preparation(
    mineral_table,
    confirmed_header
):

    result = prepare_document_tables(
        [mineral_table],

        header_overrides={
            "table0": confirmed_header
        }
    )

    assert result["statistics"]["table_count"] == 1

    assert result["statistics"]["header_row_count"] == 1

    assert result["validations"][0]["passed"]


import json
import re

from src.chunking.token_budget import TokenBudget

from src.chunking.table_chunker import (
    render_table_context,
    partition_prepared_rows,
    split_cell_value,
    prepare_table_chunk_units,
    group_table_chunk_units,
    render_table_chunk_units,
    build_table_chunk_record,
    validate_table_chunks,
    build_table_chunks
)


class FakeTableTokenizer:

    model_max_length = 384

    def encode(
        self,
        text,
        add_special_tokens=True,
        truncation=False
    ):

        assert truncation is False

        tokens = re.findall(
            r"\w+|[^\w\s]",
            text
        )

        ids = list(range(len(tokens)))

        if add_special_tokens:

            ids = [1000] + ids + [1001]

        return ids


def make_table_budget(**overrides):

    settings = {
        "max_tokens": 80,

        "target_tokens": 55,

        "minimum_chunk_tokens": 8,

        "overlap_tokens": 0
    }

    settings.update(overrides)

    return TokenBudget(
        FakeTableTokenizer(),
        ChunkingConfig(**settings)
    )


def build_test_chunks(
    table,
    header,
    budget=None,
    **kwargs
):

    budget = budget or make_table_budget()

    return build_table_chunks(
        tables=[table],

        budget=budget,

        header_overrides={
            table["table_id"]: header
        },

        **kwargs
    )


def test_table_context_rendering(
    mineral_table,
    confirmed_header
):

    prepared = prepare_table_rows(
        mineral_table,

        header_override=confirmed_header
    )

    text = render_table_context(
        prepared,
        "Macro"
    )

    assert "Table:" in text

    assert (
        "Columns: Minerals | Major Functions"
        in text
    )

    assert "Category: Macro" in text


def test_table_row_partition(
    mineral_table,
    confirmed_header
):

    prepared = prepare_table_rows(
        mineral_table,

        header_override=confirmed_header
    )

    result = partition_prepared_rows(
        prepared
    )

    assert len(result["eligible_rows"]) == 3

    assert len(result["category_rows"]) == 2

    assert len(result["header_rows"]) == 1

    assert result["withheld_rows"] == []


def test_unverified_row_excluded(
    mineral_table,
    confirmed_header
):

    cell = mineral_table["rows"][2]["cells"][1]

    cell["recovery_status"] = "needs_review"

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    assert result["statistics"][
        "withheld_row_count"
    ] == 1

    assert result["statistics"][
        "eligible_row_count"
    ] == 2

    assert all(

        "[unverified]" not in chunk["text"]

        for chunk in result["chunks"]

    )

    assert all(

        "Sodium" not in chunk["text"]

        for chunk in result["chunks"]

    )


def test_withheld_row_preserved(
    mineral_table,
    confirmed_header
):

    cell = mineral_table["rows"][2]["cells"][1]

    cell["recovery_status"] = "needs_review"

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    withheld = result["withheld_rows"][0]

    assert cell["cell_id"] in (
        withheld["withheld_cell_ids"]
    )

    assert withheld["row"]["cells"][1][
        "raw_text"
    ] == cell["raw_text"]


def test_category_boundaries(
    mineral_table,
    confirmed_header
):

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    assert {
        chunk["category"]

        for chunk in result["chunks"]

    } == {"Macro", "Trace"}

    for chunk in result["chunks"]:

        assert not (

            "Sodium" in chunk["text"]

            and "Iron" in chunk["text"]

        )


def test_category_context_preserved(
    mineral_table,
    confirmed_header
):

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    for chunk in result["chunks"]:

        assert (
            f"Category: {chunk['category']}"
            in chunk["text"]
        )

        assert chunk["category_row_id"]

        assert chunk["category_source_cell_ids"]


def test_table_chunk_token_budget(
    mineral_table,
    confirmed_header
):

    budget = make_table_budget()

    result = build_test_chunks(
        mineral_table,
        confirmed_header,
        budget
    )

    assert all(

        chunk["embedding_token_count"]

        <= budget.config.max_tokens

        for chunk in result["chunks"]

    )


def test_cell_fragment_conservation():

    budget = make_table_budget()

    value = "Nutrient functions " * 200

    prefix = "Table: Minerals\nFunction: "

    fragments = split_cell_value(
        value,
        prefix,
        budget
    )

    assert len(fragments) > 1

    assert "".join(

        fragment["text"]

        for fragment in fragments

    ) == value

    assert all(

        budget.fits(
            prefix + fragment["text"]
        )

        for fragment in fragments

    )


def test_cell_fragment_offsets():

    budget = make_table_budget()

    value = "Biological functions " * 100

    fragments = split_cell_value(
        value,
        "Function: ",
        budget
    )

    cursor = 0

    for fragment in fragments:

        assert fragment["start_offset"] == cursor

        assert fragment["text"] == value[

            fragment["start_offset"]:

            fragment["end_offset"]

        ]

        cursor = fragment["end_offset"]

    assert cursor == len(value)


def test_oversized_row_chunking():

    table = make_table([
        [
            "Protein",

            "Supports tissue formation " * 200
        ]
    ])

    header = {
        "mode": "headerless",

        "column_names": [
            "Nutrient",
            "Function"
        ]
    }

    result = build_test_chunks(
        table,
        header
    )

    assert len(result["chunks"]) > 1

    assert result["source_conservation"]["passed"]

    assert all(

        "Entity: Protein" in chunk["text"]

        for chunk in result["chunks"]

    )


def test_oversized_cell_source_coverage():

    value = "Supports human health " * 200

    table = make_table([
        ["Protein", value]
    ])

    result = build_test_chunks(
        table,
        {
            "mode": "headerless",

            "column_names": [
                "Nutrient",
                "Function"
            ]
        }
    )

    cell_id = table["rows"][0]["cells"][1][
        "cell_id"
    ]

    segments = [

        segment

        for chunk in result["chunks"]

        for segment in chunk["source_segments"]

        if segment["cell_id"] == cell_id

    ]

    segments.sort(
        key=lambda segment:
            segment["cell_start_offset"]
    )

    assert "".join(

        segment["text"]

        for segment in segments

    ) == value


def test_oversized_context_rejected():

    budget = make_table_budget()

    with pytest.raises(ValueError):

        split_cell_value(
            "Some content",

            "context " * 200,

            budget
        )


def test_oversized_splitting_disabled():

    budget = make_table_budget(
        allow_sentence_splitting=False
    )

    with pytest.raises(ValueError):

        split_cell_value(
            "word " * 200,

            "Function: ",

            budget
        )


def test_table_no_overlap(
    mineral_table,
    confirmed_header
):

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    assert all(

        chunk["overlap_token_count"] == 0

        and chunk["overlap_unit_ids"] == []

        for chunk in result["chunks"]

    )


def test_table_chunk_source_offsets(
    mineral_table,
    confirmed_header
):

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    for chunk in result["chunks"]:

        for segment in chunk["source_segments"]:

            assert chunk["text"][

                segment["chunk_start_offset"]:

                segment["chunk_end_offset"]

            ] == segment["text"]


def test_header_provenance_in_chunks(
    mineral_table,
    confirmed_header
):

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    for chunk in result["chunks"]:

        assert chunk["header_interpretation"][
            "header_source_cell_ids"
        ] == [

            "table0_r0_c0",

            "table0_r0_c1"

        ]


def test_all_table_cells_accounted_for(
    mineral_table,
    confirmed_header
):

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    validation = result[
        "source_conservation"
    ]["table_validations"][0]

    assert validation["passed"]

    assert validation[
        "represented_cell_count"
    ] == 12

    assert validation[
        "covered_nonempty_cell_count"
    ] == 6


def test_table_chunk_deterministic_ids(
    mineral_table,
    confirmed_header
):

    first = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    second = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    assert [

        chunk["chunk_id"]

        for chunk in first["chunks"]

    ] == [

        chunk["chunk_id"]

        for chunk in second["chunks"]

    ]


def test_table_chunk_json_serializable(
    mineral_table,
    confirmed_header
):

    result = build_test_chunks(
        mineral_table,
        confirmed_header
    )

    serialized = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialized)[
        "source_conservation"
    ]["passed"]


def test_empty_table_chunk_document():

    result = build_table_chunks(
        [],
        make_table_budget()
    )

    assert result["chunks"] == []

    assert result["source_conservation"]["passed"]

    assert result["statistics"]["chunk_count"] == 0


def test_table_chunk_input_not_mutated(
    mineral_table,
    confirmed_header
):

    original = deepcopy(
        mineral_table
    )

    build_test_chunks(
        mineral_table,
        confirmed_header
    )

    assert mineral_table == original


def test_pipe_chunk_context(
    mineral_table,
    confirmed_header
):

    result = build_test_chunks(
        mineral_table,

        confirmed_header,

        make_table_budget(
            table_serialization_strategy="pipe"
        )
    )

    assert any(

        "Sodium | Fluid balance" in chunk["text"]

        for chunk in result["chunks"]

    )

    assert all(

        "Columns: Minerals | Major Functions"

        in chunk["text"]

        for chunk in result["chunks"]

    )


def test_missing_table_chunk_detected(
    mineral_table,
    confirmed_header
):

    budget = make_table_budget()

    prepared = prepare_table_rows(
        mineral_table,

        header_override=confirmed_header
    )

    partition = partition_prepared_rows(
        prepared
    )

    units = prepare_table_chunk_units(
        prepared,

        partition["eligible_rows"],

        budget
    )

    result = build_test_chunks(
        mineral_table,

        confirmed_header,

        budget
    )

    validation = validate_table_chunks(
        prepared,

        partition,

        units,

        result["chunks"][:-1],

        budget
    )

    assert not validation["passed"]


def test_corrupted_table_chunk_detected(
    mineral_table,
    confirmed_header
):

    budget = make_table_budget()

    prepared = prepare_table_rows(
        mineral_table,

        header_override=confirmed_header
    )

    partition = partition_prepared_rows(
        prepared
    )

    units = prepare_table_chunk_units(
        prepared,

        partition["eligible_rows"],

        budget
    )

    result = build_test_chunks(
        mineral_table,

        confirmed_header,

        budget
    )

    result["chunks"][0]["text"] = (
        "Corrupted table content"
    )

    validation = validate_table_chunks(
        prepared,

        partition,

        units,

        result["chunks"],

        budget
    )

    assert not validation["passed"]

