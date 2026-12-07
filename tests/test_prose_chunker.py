
"""Tests for structure-aware prose chunk generation."""

import json
import re

from copy import deepcopy

import pytest

from src.chunking.config import ChunkingConfig

from src.chunking.token_budget import TokenBudget

from src.chunking.prose_chunker import (
    build_prose_groups,
    prepare_sentence_units,
    render_chunk_units,
    select_overlap_units,
    group_sentence_units,
    build_prose_chunks,
    validate_prose_chunks
)


class FakeTokenizer:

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


def make_budget(**overrides):

    settings = {
        "max_tokens": 24,

        "target_tokens": 18,

        "overlap_tokens": 5,

        "minimum_chunk_tokens": 4,

        "include_section_heading": False
    }

    settings.update(overrides)

    return TokenBudget(
        FakeTokenizer(),
        ChunkingConfig(**settings)
    )


def make_paragraph(
    text,
    index=0,
    page=1,
    section="Minerals",
    bbox=None,
    document_id="doc"
):

    paragraph_id = (

        f"{document_id}_p{page}_para{index}"

    )

    logical_id = (
        f"{paragraph_id}__logical"
    )

    line_id = f"{paragraph_id}_line0"

    span_id = f"{line_id}_span0"

    bbox = bbox or [
        50,
        100 + index * 30,
        340,
        120 + index * 30
    ]

    source_segment = {
        "paragraph_id": paragraph_id,

        "page_number": page,

        "start_offset": 0,

        "end_offset": len(text),

        "bbox": bbox,

        "source_line_ids": [line_id],

        "source_span_ids": [span_id]
    }

    line_segment = {
        "visual_line_id": line_id,

        "page_number": page,

        "start_offset": 0,

        "end_offset": len(text),

        "bbox": bbox,

        "source_line_ids": [line_id],

        "source_span_ids": [span_id]
    }

    return {
        "logical_paragraph_id": logical_id,

        "document_id": document_id,

        "source": "test.pdf",

        "section_heading": section,

        "section_heading_source_page": page,

        "text": text,

        "page_numbers": [page],

        "page_bboxes": [
            {
                "page_number": page,
                "bbox": bbox
            }
        ],

        "source_segments": [source_segment],

        "line_source_segments": [line_segment],

        "separator_segments": []
    }


def make_page(
    page=1,
    document_id="doc"
):

    return {
        "document_id": document_id,

        "page_number": page,

        "headings": [],

        "tables": [],

        "table_captions": [],

        "other_lines": [],

        "span_separation": {
            "ambiguous_spans": [],
            "unavailable_spans": []
        }
    }


@pytest.fixture
def sample_paragraph():

    return make_paragraph(

        "Iron supports human health. "

        "Calcium supports bone health. "

        "Zinc supports immune function. "

        "Sodium supports fluid balance. "

        "Potassium supports nerve function. "

        "Magnesium supports muscle function."

    )

def test_same_section_grouping():

    first = make_paragraph(
        "Iron is essential.",
        index=0
    )

    second = make_paragraph(
        "Calcium supports bones.",
        index=1
    )

    groups = build_prose_groups(
        [first, second],
        [make_page()]
    )

    assert len(groups) == 1

    assert len(groups[0]) == 2


def test_different_sections_separated():

    first = make_paragraph(
        "Iron is essential.",
        section="Minerals"
    )

    second = make_paragraph(
        "Vitamins support health.",
        index=1,
        section="Vitamins"
    )

    groups = build_prose_groups(
        [first, second],
        [make_page()]
    )

    assert len(groups) == 2


def test_intervening_table_separates():

    first = make_paragraph(
        "Iron is essential.",
        bbox=[50, 50, 340, 80]
    )

    second = make_paragraph(
        "Calcium supports bones.",
        index=1,
        bbox=[50, 300, 340, 330]
    )

    page = make_page()

    page["tables"].append({
        "table_id": "table1",

        "bbox": [50, 100, 340, 250]
    })

    groups = build_prose_groups(
        [first, second],
        [page]
    )

    assert len(groups) == 2


def test_intervening_heading_separates():

    first = make_paragraph(
        "Iron is essential."
    )

    second = make_paragraph(
        "Calcium supports bones.",
        index=1
    )

    page = make_page()

    page["headings"].append({
        "line_id": "heading1",

        "bbox": [50, 122, 200, 128]
    })

    groups = build_prose_groups(
        [first, second],
        [page]
    )

    assert len(groups) == 2


def test_separate_cross_page_paragraphs():

    first = make_paragraph(
        "Iron is essential.",
        page=1
    )

    second = make_paragraph(
        "Calcium supports bones.",
        page=2
    )

    groups = build_prose_groups(
        [first, second],
        [make_page(1), make_page(2)]
    )

    assert len(groups) == 2


def test_missing_page_context():

    first = make_paragraph(
        "Iron is essential."
    )

    second = make_paragraph(
        "Calcium supports bones.",
        index=1
    )

    groups = build_prose_groups(
        [first, second],
        []
    )

    assert len(groups) == 2


def test_cross_document_grouping_rejected():

    first = make_paragraph(
        "Iron is essential.",
        document_id="a"
    )

    second = make_paragraph(
        "Calcium supports bones.",
        document_id="b"
    )

    groups = build_prose_groups(
        [first, second],
        [
            make_page(document_id="a"),
            make_page(document_id="b")
        ]
    )

    assert len(groups) == 2


def test_unknown_sections_preserved_separately():

    first = make_paragraph(
        "Iron is essential.",
        section=None
    )

    second = make_paragraph(
        "Calcium supports bones.",
        index=1,
        section=None
    )

    groups = build_prose_groups(
        [first, second],
        [make_page()]
    )

    assert len(groups) == 2


def test_sentence_unit_creation(
    sample_paragraph
):

    units = prepare_sentence_units(
        [sample_paragraph],
        make_budget(),
        "Minerals"
    )

    assert len(units) == 6

    assert all(
        not unit["is_sentence_fragment"]
        for unit in units
    )


def test_oversized_sentence_units():

    paragraph = make_paragraph(
        "Nutrients " * 80 + "support health."
    )

    budget = make_budget()

    units = prepare_sentence_units(
        [paragraph],
        budget,
        "Minerals"
    )

    assert len(units) > 1

    assert all(
        unit["is_sentence_fragment"]
        for unit in units
    )

    assert all(
        budget.fits(
            unit["text"],
            "Minerals"
        )
        for unit in units
    )

    assert "".join(
        unit["text"]
        for unit in units
    ) == paragraph["text"]


def test_original_sentence_whitespace():

    paragraph = make_paragraph(
        "Iron is essential.   Calcium supports bones."
    )

    units = prepare_sentence_units(
        [paragraph],
        make_budget(),
        "Minerals"
    )

    lookup = {
        paragraph["logical_paragraph_id"]: paragraph
    }

    rendered = render_chunk_units(
        units,
        lookup
    )

    assert rendered["text"] == paragraph["text"]


def test_paragraph_separator():

    first = make_paragraph(
        "Iron is essential."
    )

    second = make_paragraph(
        "Calcium supports bones.",
        index=1
    )

    units = prepare_sentence_units(
        [first, second],
        make_budget(),
        "Minerals"
    )

    lookup = {

        paragraph["logical_paragraph_id"]: paragraph

        for paragraph in [first, second]

    }

    rendered = render_chunk_units(
        units,
        lookup
    )

    assert rendered["text"] == (
        "Iron is essential.\n\n"
        "Calcium supports bones."
    )

    assert rendered["separator_segments"][0][
        "type"
    ] == "inserted_paragraph_separator"


def test_unit_source_offsets(
    sample_paragraph
):

    units = prepare_sentence_units(
        [sample_paragraph],
        make_budget(),
        "Minerals"
    )

    for unit in units:

        assert sample_paragraph["text"][
            unit["paragraph_start_offset"]:
            unit["paragraph_end_offset"]
        ] == unit["text"]


def test_greedy_grouping(
    sample_paragraph
):

    budget = make_budget()

    units = prepare_sentence_units(
        [sample_paragraph],
        budget,
        "Minerals"
    )

    lookup = {
        sample_paragraph["logical_paragraph_id"]:
            sample_paragraph
    }

    groups = group_sentence_units(
        units,
        lookup,
        "Minerals",
        budget
    )

    assert len(groups) == 2

    for group in groups:

        text = render_chunk_units(
            group["units"],
            lookup
        )["text"]

        assert budget.fits(
            text,
            "Minerals"
        )


def test_sentence_overlap(
    sample_paragraph
):

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget()
    )

    chunks = result["chunks"]

    assert len(chunks) == 2

    assert chunks[0]["overlap_unit_count"] == 0

    assert chunks[1]["overlap_unit_count"] == 1

    assert chunks[1]["overlap_unit_ids"] == (
        chunks[0]["unit_ids"][-1:]
    )

    assert chunks[1]["overlap_token_count"] == 5


def test_overlap_disabled(
    sample_paragraph
):

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget(overlap_tokens=0)
    )

    assert all(
        chunk["overlap_unit_count"] == 0
        for chunk in result["chunks"]
    )


def test_overlap_below_sentence_size(
    sample_paragraph
):

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget(overlap_tokens=3)
    )

    assert all(
        chunk["overlap_token_count"] == 0
        for chunk in result["chunks"]
    )


def test_overlap_does_not_exceed_maximum():

    paragraph = make_paragraph(
        "Iron is important. "
        "Calcium is essential. "
        + "nutrient " * 18
        + "matters."
    )

    budget = make_budget()

    result = build_prose_chunks(
        [paragraph],
        [make_page()],
        budget
    )

    assert all(
        chunk["embedding_token_count"]
        <= budget.config.max_tokens

        for chunk in result["chunks"]
    )


def test_no_overlap_only_chunk(
    sample_paragraph
):

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget()
    )

    assert all(
        chunk["new_unit_count"] > 0
        for chunk in result["chunks"]
    )


def test_chunk_source_conservation(
    sample_paragraph
):

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget()
    )

    conservation = result[
        "source_conservation"
    ]

    assert conservation["passed"]

    assert conservation["original_unit_count"] == 6

    assert conservation["new_unit_count"] == 6

    assert conservation["repeated_unit_count"] == 1


def test_chunk_local_source_offsets(
    sample_paragraph
):

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget()
    )

    for chunk in result["chunks"]:

        for segment in chunk["source_segments"]:

            assert chunk["text"][
                segment["chunk_start_offset"]:
                segment["chunk_end_offset"]
            ] == segment["text"]


def test_chunk_embedding_heading():

    paragraph = make_paragraph(
        "Iron supports health."
    )

    result = build_prose_chunks(
        [paragraph],
        [make_page()],
        make_budget(
            include_section_heading=True
        )
    )

    chunk = result["chunks"][0]

    assert chunk["text"] == (
        "Iron supports health."
    )

    assert chunk["embedding_text"] == (
        "Section: Minerals\n\n"
        "Iron supports health."
    )


def test_deterministic_chunk_ids(
    sample_paragraph
):

    first = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget()
    )

    second = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget()
    )

    assert [

        chunk["chunk_id"]

        for chunk in first["chunks"]

    ] == [

        chunk["chunk_id"]

        for chunk in second["chunks"]

    ]


def test_empty_document():

    result = build_prose_chunks(
        [],
        [],
        make_budget()
    )

    assert result["chunks"] == []

    assert result["source_conservation"]["passed"]

    assert result["statistics"]["chunk_count"] == 0


def test_no_input_mutation(
    sample_paragraph
):

    original = deepcopy(
        sample_paragraph
    )

    build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget()
    )

    assert sample_paragraph == original


def test_json_serialization(
    sample_paragraph
):

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        make_budget()
    )

    encoded = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(encoded)[
        "processing_status"
    ] == "completed"


def test_missing_chunk_detected(
    sample_paragraph
):

    budget = make_budget()

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        budget
    )

    units = prepare_sentence_units(
        [sample_paragraph],
        budget,
        "Minerals"
    )

    lookup = {
        sample_paragraph["logical_paragraph_id"]:
            sample_paragraph
    }

    validation = validate_prose_chunks(
        result["chunks"][:-1],
        units,
        lookup,
        budget
    )

    assert not validation["passed"]

    assert validation["missing_unit_ids"]


def test_corrupted_chunk_detected(
    sample_paragraph
):

    budget = make_budget()

    result = build_prose_chunks(
        [sample_paragraph],
        [make_page()],
        budget
    )

    units = prepare_sentence_units(
        [sample_paragraph],
        budget,
        "Minerals"
    )

    lookup = {
        sample_paragraph["logical_paragraph_id"]:
            sample_paragraph
    }

    result["chunks"][0]["text"] = "Corrupted"

    validation = validate_prose_chunks(
        result["chunks"],
        units,
        lookup,
        budget
    )

    assert not validation["passed"]


def test_undersized_chunk_flag():

    paragraph = make_paragraph(
        "Iron."
    )

    result = build_prose_chunks(
        [paragraph],
        [make_page()],
        make_budget(
            minimum_chunk_tokens=8
        )
    )

    assert result["chunks"][0][
        "is_below_minimum"
    ]


def test_duplicate_paragraph_rejected(
    sample_paragraph
):

    with pytest.raises(ValueError):

        build_prose_chunks(
            [
                sample_paragraph,
                sample_paragraph
            ],
            [make_page()],
            make_budget()
        )


def test_cross_page_chunk_provenance():

    paragraph = make_paragraph(
        "Iron supports human health."
    )

    text = paragraph["text"]

    split = text.index("human")

    paragraph["page_numbers"] = [1, 2]

    first = deepcopy(
        paragraph["source_segments"][0]
    )

    first["end_offset"] = split - 1

    second = {
        **deepcopy(first),

        "paragraph_id": "doc_p2_para0",

        "page_number": 2,

        "start_offset": split,

        "end_offset": len(text),

        "source_line_ids": ["page2_line0"],

        "source_span_ids": ["page2_span0"]
    }

    paragraph["source_segments"] = [
        first,
        second
    ]

    paragraph["separator_segments"] = [{
        "start_offset": split - 1,

        "end_offset": split,

        "text": " ",

        "type": "cross_page_separator"
    }]

    paragraph["line_source_segments"] = [

        {
            **segment,

            "visual_line_id": (
                segment["source_line_ids"][0]
            )
        }

        for segment in [first, second]

    ]

    paragraph["page_bboxes"] = [
        {
            "page_number": 1,
            "bbox": first["bbox"]
        },
        {
            "page_number": 2,
            "bbox": second["bbox"]
        }
    ]

    result = build_prose_chunks(
        [paragraph],
        [make_page(1), make_page(2)],
        make_budget()
    )

    chunk = result["chunks"][0]

    assert chunk["page_numbers"] == [1, 2]

    assert chunk["is_cross_page"]

    assert len(chunk["page_bboxes"]) == 2

    assert result["source_conservation"]["passed"]
