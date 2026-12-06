
"""Tests for physical paragraph reconstruction."""

from copy import deepcopy

import pytest

from src.ingestion.config import StructureProcessingConfig

from src.ingestion.paragraph_reconstructor import (
    analyze_paragraph_boundary,
    build_paragraph_record,
    reconstruct_page_paragraphs,
    validate_page_structure_conservation,
)


def make_line(
    index,
    text="Example text",
    bbox=None,
    font_size=9.0,
    role="paragraph_candidate"
):

    line_id = f"doc_p1_b{index}_l0"

    y0 = 100 + index * 14

    return {
        "line_id": line_id,
        "document_id": "doc",
        "source": "test.pdf",
        "page_index": 0,
        "page_number": 1,
        "block_index": index,
        "line_index": 0,
        "text": text,
        "bbox": bbox or [50, y0, 330, y0 + 11],
        "font_size": font_size,
        "bold_ratio": 0.0,
        "line_role": role,
        "source_line_ids": [line_id],
        "source_line_count": 1,
        "span_ids": [f"{line_id}_s0"],
        "span_count": 1
    }


def test_same_paragraph_boundary():

    result = analyze_paragraph_boundary(
        make_line(0),
        make_line(1)
    )

    assert result["same_paragraph"]
    assert result["vertical_gap"] == 3
    assert result["indentation_change"] == 0


def test_excessive_vertical_gap():

    first = make_line(0)

    second = make_line(
        1,
        bbox=[50, 140, 330, 151]
    )

    result = analyze_paragraph_boundary(
        first,
        second
    )

    assert not result["same_paragraph"]

    assert "Excessive vertical gap" in (
        result["boundary_reasons"]
    )


def test_indentation_change():

    first = make_line(0)

    second = make_line(
        1,
        bbox=[65, 114, 330, 125]
    )

    result = analyze_paragraph_boundary(
        first,
        second
    )

    assert not result["same_paragraph"]

    assert "Indentation changed" in (
        result["boundary_reasons"]
    )


def test_font_size_change():

    result = analyze_paragraph_boundary(
        make_line(0),
        make_line(1, font_size=14.0)
    )

    assert not result["same_paragraph"]

    assert "Font size changed" in (
        result["boundary_reasons"]
    )


def test_vertical_overlap():

    first = make_line(0)

    second = make_line(
        1,
        bbox=[50, 105, 330, 116]
    )

    result = analyze_paragraph_boundary(
        first,
        second
    )

    assert not result["same_paragraph"]

    assert "Vertical overlap" in (
        result["boundary_reasons"]
    )


def test_different_pages_rejected():

    first = make_line(0)

    second = make_line(1)

    second["page_number"] = 2

    assert not analyze_paragraph_boundary(
        first,
        second
    )["same_paragraph"]


def test_configuration_changes_boundary():

    config = StructureProcessingConfig(
        max_gap_font_ratio=0.2
    )

    result = analyze_paragraph_boundary(
        make_line(0),
        make_line(1),
        config=config
    )

    assert not result["same_paragraph"]


def test_build_paragraph_text():

    lines = [
        make_line(0, "Minerals are"),
        make_line(1, "essential nutrients.")
    ]

    paragraph = build_paragraph_record(
        lines,
        paragraph_index=0,
        section_heading="Minerals"
    )

    assert paragraph["text"] == (
        "Minerals are essential nutrients."
    )

    assert paragraph["word_count"] == 4

    assert paragraph["character_count"] == 33

    assert paragraph["section_heading"] == "Minerals"

    assert paragraph["page_numbers"] == [1]


def test_paragraph_bbox():

    paragraph = build_paragraph_record(
        [
            make_line(0),
            make_line(1)
        ],
        paragraph_index=0
    )

    assert paragraph["bbox"] == [
        50, 100, 330, 125
    ]


def test_paragraph_source_offsets():

    paragraph = build_paragraph_record(
        [
            make_line(0, "Minerals are"),
            make_line(1, "essential nutrients.")
        ],
        paragraph_index=0
    )

    segments = paragraph["line_source_segments"]

    assert segments[0]["start_offset"] == 0
    assert segments[0]["end_offset"] == 12

    assert segments[1]["start_offset"] == 13
    assert segments[1]["end_offset"] == 33

    assert paragraph["text"][0:12] == (
        "Minerals are"
    )

    assert paragraph["text"][13:33] == (
        "essential nutrients."
    )


def test_consolidated_line_provenance():

    line = make_line(0)

    line["line_id"] = "doc_visual_line"

    line["source_line_ids"] = [
        "original_line_1",
        "original_line_2"
    ]

    line["span_ids"] = [
        "original_span_1",
        "original_span_2"
    ]

    paragraph = build_paragraph_record(
        [line],
        paragraph_index=0
    )

    assert paragraph["visual_line_count"] == 1

    assert paragraph["source_line_count"] == 2

    assert paragraph["source_span_count"] == 2

    assert paragraph["source_line_ids"] == [
        "original_line_1",
        "original_line_2"
    ]


def test_empty_paragraph_rejected():

    with pytest.raises(ValueError):

        build_paragraph_record(
            [],
            paragraph_index=0
        )


def test_reconstruct_single_paragraph():

    structure = reconstruct_page_paragraphs([
        make_line(0, "Minerals are"),
        make_line(1, "essential nutrients.")
    ])

    assert len(structure["paragraphs"]) == 1


def test_reconstruct_separate_paragraphs():

    structure = reconstruct_page_paragraphs([
        make_line(0, "First paragraph."),
        make_line(
            1,
            "Second paragraph.",
            bbox=[50, 150, 330, 161]
        )
    ])

    assert len(structure["paragraphs"]) == 2


def test_heading_association():

    lines = [
        make_line(
            0,
            "Water",
            role="heading_candidate"
        ),
        make_line(1, "Water is essential."),
        make_line(
            2,
            "Minerals",
            role="heading_candidate"
        ),
        make_line(3, "Minerals are essential.")
    ]

    structure = reconstruct_page_paragraphs(
        lines
    )

    assert len(structure["headings"]) == 2

    assert len(structure["paragraphs"]) == 2

    assert structure["paragraphs"][0][
        "section_heading"
    ] == "Water"

    assert structure["paragraphs"][1][
        "section_heading"
    ] == "Minerals"

    assert structure["last_active_heading"] == (
        "Minerals"
    )


def test_initial_heading():

    structure = reconstruct_page_paragraphs(
        [make_line(0, "Continued content.")],
        initial_heading="Vitamins"
    )

    assert structure["paragraphs"][0][
        "section_heading"
    ] == "Vitamins"


def test_margin_separation():

    structure = reconstruct_page_paragraphs([
        make_line(
            0,
            "Chapter header",
            role="header_candidate"
        ),
        make_line(1, "Body text."),
        make_line(
            2,
            "Introduction | 9",
            role="footer_candidate"
        )
    ])

    assert len(structure["margin_lines"]) == 2

    assert len(structure["paragraphs"]) == 1

    assert structure["paragraphs"][0][
        "text"
    ] == "Body text."


def test_table_caption_separation():

    structure = reconstruct_page_paragraphs([
        make_line(0, "Body paragraph."),
        make_line(
            1,
            "Table 1.1 Nutrient Functions",
            role="table_caption_candidate"
        ),
        make_line(2, "Additional prose.")
    ])

    assert len(structure["paragraphs"]) == 2

    assert len(structure["table_captions"]) == 1

    caption = structure["table_captions"][0]

    assert caption["association_status"] == (
        "unresolved"
    )

    assert caption["associated_table_id"] is None


def test_other_line_preservation():

    structure = reconstruct_page_paragraphs([
        make_line(
            0,
            "Unclassified content",
            role="other"
        )
    ])

    assert len(structure["other_lines"]) == 1

    assert structure["paragraphs"] == []


def test_empty_page_structure():

    structure = reconstruct_page_paragraphs([])

    assert structure["paragraphs"] == []
    assert structure["headings"] == []
    assert structure["table_captions"] == []


def test_page_structure_no_mutation():

    lines = [
        make_line(0),
        make_line(1)
    ]

    original = deepcopy(lines)

    reconstruct_page_paragraphs(lines)

    assert lines == original


def test_complete_source_conservation():

    lines = [
        make_line(
            0,
            "Minerals",
            role="heading_candidate"
        ),
        make_line(1, "Body text."),
        make_line(
            2,
            "Table 1.1 Minerals",
            role="table_caption_candidate"
        ),
        make_line(
            3,
            "Introduction | 9",
            role="footer_candidate"
        ),
        make_line(
            4,
            "Other content",
            role="other"
        )
    ]

    structure = reconstruct_page_paragraphs(
        lines
    )

    conservation = validate_page_structure_conservation(
        lines,
        structure
    )

    assert conservation["passed"]

    assert conservation["expected_visual_lines"] == 5

    assert conservation["actual_visual_lines"] == 5


def test_missing_line_detected():

    lines = [
        make_line(0),
        make_line(1)
    ]

    structure = reconstruct_page_paragraphs(lines)

    structure["paragraphs"].clear()

    conservation = validate_page_structure_conservation(
        lines,
        structure
    )

    assert not conservation["passed"]

    assert len(
        conservation["missing_visual_line_ids"]
    ) == 2


def test_duplicate_line_detected():

    lines = [make_line(0)]

    structure = reconstruct_page_paragraphs(lines)

    structure["paragraphs"].append(
        deepcopy(structure["paragraphs"][0])
    )

    conservation = validate_page_structure_conservation(
        lines,
        structure
    )

    assert not conservation["passed"]

    assert not conservation["unique_identities"]


def test_mixed_pages_rejected():

    lines = [
        make_line(0),
        make_line(1)
    ]

    lines[1]["page_number"] = 2

    with pytest.raises(ValueError):

        reconstruct_page_paragraphs(lines)
