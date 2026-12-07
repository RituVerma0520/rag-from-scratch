
"""Tests for logical document reconstruction."""

from copy import deepcopy

import pytest

from src.ingestion.document_reconstructor import (
    collect_document_paragraphs,
    build_reconstruction_decision_map,
    initialize_logical_paragraph,
    merge_paragraph_records,
    reconstruct_document_paragraphs,
    inherit_document_sections,
    validate_source_conservation
)


def make_paragraph(
    page_number,
    text="Example text",
    paragraph_index=0,
    document_id="doc",
    section_heading=None
):

    paragraph_id = (
        f"{document_id}_p{page_number}"
        f"_para{paragraph_index}"
    )

    line_id = f"{paragraph_id}_line0"

    span_id = f"{line_id}_span0"

    bbox = [50, 100, 340, 150]

    return {
        "paragraph_id": paragraph_id,
        "paragraph_index": paragraph_index,

        "document_id": document_id,
        "source": "test.pdf",

        "page_number": page_number,
        "page_index": page_number - 1,
        "page_numbers": [page_number],

        "section_heading": section_heading,

        "text": text,
        "character_count": len(text),
        "word_count": len(text.split()),

        "bbox": bbox,
        "font_size": 9.0,

        "visual_line_ids": [line_id],
        "visual_line_count": 1,

        "source_line_ids": [line_id],
        "source_line_count": 1,

        "source_span_ids": [span_id],
        "source_span_count": 1,

        "line_source_segments": [
            {
                "visual_line_id": line_id,
                "source_line_ids": [line_id],
                "source_span_ids": [span_id],
                "page_number": page_number,
                "bbox": bbox,
                "start_offset": 0,
                "end_offset": len(text)
            }
        ]
    }


def make_decision(
    previous,
    following,
    decision="merge"
):

    return {
        "boundary_id": (
            previous["paragraph_id"]
            + "__to__"
            + following["paragraph_id"]
        ),

        "document_id": previous["document_id"],

        "previous_paragraph_id": (
            previous["paragraph_id"]
        ),

        "next_paragraph_id": (
            following["paragraph_id"]
        ),

        "previous_page_number": previous["page_number"],

        "next_page_number": following["page_number"],

        "context_status": "resolved",

        "decision": decision,

        "continuation_score": 100.0,

        "evidence_coverage_pct": 100.0,

        "decision_reasons": [
            "Test decision"
        ]
    }


def make_page(
    page_number,
    paragraphs,
    headings=None,
    document_id="doc"
):

    return {
        "document_id": document_id,

        "page_number": page_number,

        "paragraphs": paragraphs,

        "headings": headings or [],

        "span_separation": {
            "ambiguous_spans": [],
            "unavailable_spans": []
        }
    }


@pytest.fixture
def mineral_paragraphs():

    return [
        make_paragraph(
            51,
            "Many minerals are critical for enzyme",
            section_heading="Minerals"
        ),

        make_paragraph(
            52,
            "function, others support health."
        )
    ]


def reconstruct(
    paragraphs,
    decisions
):

    decision_map = build_reconstruction_decision_map(
        decisions
    )

    return reconstruct_document_paragraphs(
        paragraphs,
        decision_map
    )


def test_collect_paragraph_order():

    pages = [
        make_page(2, [make_paragraph(2)]),
        make_page(1, [make_paragraph(1)])
    ]

    paragraphs = collect_document_paragraphs(
        pages
    )

    assert [
        paragraph["page_number"]
        for paragraph in paragraphs
    ] == [1, 2]


def test_duplicate_pages_rejected():

    page = make_page(
        1,
        [make_paragraph(1)]
    )

    with pytest.raises(ValueError):

        collect_document_paragraphs([
            page,
            page
        ])


def test_initialize_logical_record(
    mineral_paragraphs
):

    original = mineral_paragraphs[0]

    logical = initialize_logical_paragraph(
        original
    )

    assert logical["text"] == original["text"]

    assert logical["source_paragraph_count"] == 1

    assert not logical["is_cross_page"]

    assert logical["merge_count"] == 0


def test_decision_map(mineral_paragraphs):

    first, second = mineral_paragraphs

    result = build_reconstruction_decision_map([
        make_decision(first, second)
    ])

    assert (
        first["paragraph_id"],
        second["paragraph_id"]
    ) in result


def test_duplicate_decisions_rejected(
    mineral_paragraphs
):

    decision = make_decision(
        *mineral_paragraphs
    )

    with pytest.raises(ValueError):

        build_reconstruction_decision_map([
            decision,
            decision
        ])


def test_merge_two_paragraphs(
    mineral_paragraphs
):

    result = reconstruct(
        mineral_paragraphs,
        [
            make_decision(*mineral_paragraphs)
        ]
    )

    assert result["logical_paragraph_count"] == 1

    paragraph = result["logical_paragraphs"][0]

    assert paragraph["text"] == (
        mineral_paragraphs[0]["text"]
        + " "
        + mineral_paragraphs[1]["text"]
    )

    assert paragraph["page_numbers"] == [51, 52]

    assert paragraph["section_heading"] == "Minerals"

    assert paragraph["merge_count"] == 1

    assert paragraph["is_cross_page"]


def test_page_specific_bboxes(
    mineral_paragraphs
):

    result = reconstruct(
        mineral_paragraphs,
        [make_decision(*mineral_paragraphs)]
    )

    paragraph = result["logical_paragraphs"][0]

    assert paragraph["bbox"] is None

    assert len(paragraph["page_bboxes"]) == 2


def test_source_offset_shift(
    mineral_paragraphs
):

    result = reconstruct(
        mineral_paragraphs,
        [make_decision(*mineral_paragraphs)]
    )

    paragraph = result["logical_paragraphs"][0]

    first_length = len(
        mineral_paragraphs[0]["text"]
    )

    segments = paragraph["source_segments"]

    assert segments[0]["start_offset"] == 0

    assert segments[0]["end_offset"] == first_length

    assert segments[1]["start_offset"] == (
        first_length + 1
    )

    assert segments[1]["end_offset"] == len(
        paragraph["text"]
    )


def test_line_source_offsets(
    mineral_paragraphs
):

    result = reconstruct(
        mineral_paragraphs,
        [make_decision(*mineral_paragraphs)]
    )

    paragraph = result["logical_paragraphs"][0]

    segments = paragraph[
        "line_source_segments"
    ]

    for segment, original in zip(
        segments,
        mineral_paragraphs
    ):

        assert paragraph["text"][
            segment["start_offset"]:
            segment["end_offset"]
        ] == original["text"]


def test_chained_merge():

    paragraphs = [
        make_paragraph(1, "Minerals are"),
        make_paragraph(2, "important for"),
        make_paragraph(3, "human health.")
    ]

    decisions = [
        make_decision(
            paragraphs[0],
            paragraphs[1]
        ),

        make_decision(
            paragraphs[1],
            paragraphs[2]
        )
    ]

    result = reconstruct(
        paragraphs,
        decisions
    )

    paragraph = result["logical_paragraphs"][0]

    assert result["logical_paragraph_count"] == 1

    assert paragraph["page_numbers"] == [1, 2, 3]

    assert paragraph["text"] == (
        "Minerals are important for human health."
    )

    assert paragraph["source_paragraph_count"] == 3

    assert paragraph["merge_count"] == 2

    assert validate_source_conservation(
        paragraphs,
        result["logical_paragraphs"]
    )["passed"]


@pytest.mark.parametrize(
    "decision",
    [
        "keep_separate",
        "needs_review"
    ]
)
def test_nonmerge_decisions_preserved(
    mineral_paragraphs,
    decision
):

    result = reconstruct(
        mineral_paragraphs,
        [
            make_decision(
                *mineral_paragraphs,
                decision=decision
            )
        ]
    )

    assert result["logical_paragraph_count"] == 2

    assert result["merge_count"] == 0


def test_missing_decision_preserved(
    mineral_paragraphs
):

    result = reconstruct(
        mineral_paragraphs,
        []
    )

    assert result["logical_paragraph_count"] == 2


def test_nonconsecutive_merge_rejected():

    first = make_paragraph(1)

    second = make_paragraph(3)

    with pytest.raises(ValueError):

        build_reconstruction_decision_map([
            make_decision(first, second)
        ])


def test_cross_document_merge_rejected():

    first = make_paragraph(
        1,
        document_id="a"
    )

    second = make_paragraph(
        2,
        document_id="b"
    )

    with pytest.raises(ValueError):

        merge_paragraph_records(
            initialize_logical_paragraph(first),
            initialize_logical_paragraph(second),
            make_decision(first, second)
        )


def test_section_conflict_rejected():

    first = make_paragraph(
        1,
        section_heading="Minerals"
    )

    second = make_paragraph(
        2,
        section_heading="Vitamins"
    )

    with pytest.raises(ValueError):

        merge_paragraph_records(
            initialize_logical_paragraph(first),
            initialize_logical_paragraph(second),
            make_decision(first, second)
        )


def test_section_inheritance():

    pages = [

        make_page(
            1,
            [
                make_paragraph(
                    1,
                    section_heading="Minerals"
                )
            ],
            headings=[
                {
                    "heading_text": "Minerals",
                    "bbox": [50, 50, 120, 65]
                }
            ]
        ),

        make_page(
            2,
            [make_paragraph(2)]
        )
    ]

    result = inherit_document_sections(
        pages
    )

    paragraph = result[1]["paragraphs"][0]

    assert paragraph["section_heading"] == "Minerals"

    assert paragraph["observed_section_heading"] is None

    assert paragraph["section_heading_source"] == (
        "inherited"
    )

    assert paragraph["section_heading_source_page"] == 1


def test_inheritance_stops_at_page_gap():

    pages = [

        make_page(
            1,
            [make_paragraph(1)],
            headings=[
                {
                    "heading_text": "Minerals",
                    "bbox": [50, 50, 120, 65]
                }
            ]
        ),

        make_page(
            3,
            [make_paragraph(3)]
        )
    ]

    result = inherit_document_sections(
        pages
    )

    assert result[1]["paragraphs"][0][
        "section_heading"
    ] is None


def test_source_conservation(
    mineral_paragraphs
):

    result = reconstruct(
        mineral_paragraphs,
        [make_decision(*mineral_paragraphs)]
    )

    validation = validate_source_conservation(
        mineral_paragraphs,
        result["logical_paragraphs"]
    )

    assert validation["passed"]

    assert validation["separator_character_count"] == 1


def test_changed_text_detected(
    mineral_paragraphs
):

    result = reconstruct(
        mineral_paragraphs,
        [make_decision(*mineral_paragraphs)]
    )

    logical = result["logical_paragraphs"]

    logical[0]["text"] = (
        "X" + logical[0]["text"][1:]
    )

    validation = validate_source_conservation(
        mineral_paragraphs,
        logical
    )

    assert not validation["passed"]

    assert not validation["original_text_preserved"]


def test_invalid_offsets_detected(
    mineral_paragraphs
):

    result = reconstruct(
        mineral_paragraphs,
        [make_decision(*mineral_paragraphs)]
    )

    logical = result["logical_paragraphs"]

    logical[0]["source_segments"][1][
        "start_offset"
    ] += 1

    validation = validate_source_conservation(
        mineral_paragraphs,
        logical
    )

    assert not validation["passed"]

    assert not validation["offsets_valid"]


def test_missing_paragraph_detected(
    mineral_paragraphs
):

    validation = validate_source_conservation(
        mineral_paragraphs,
        []
    )

    assert not validation["passed"]

    assert not validation["paragraphs_conserved"]


def test_no_mutation(mineral_paragraphs):

    original = deepcopy(
        mineral_paragraphs
    )

    reconstruct(
        mineral_paragraphs,
        [make_decision(*mineral_paragraphs)]
    )

    assert mineral_paragraphs == original


def test_empty_reconstruction():

    result = reconstruct_document_paragraphs(
        [],
        {}
    )

    assert result["logical_paragraphs"] == []

    assert result["merge_count"] == 0


def test_unused_boundary_rejected():

    paragraphs = [
        make_paragraph(1),
        make_paragraph(2),
        make_paragraph(3)
    ]

    with pytest.raises(ValueError):

        reconstruct(
            paragraphs,
            [
                make_decision(
                    paragraphs[0],
                    paragraphs[2],
                    decision="keep_separate"
                )
            ]
        )
