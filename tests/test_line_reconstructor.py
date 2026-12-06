
"""Tests for extraction and visual line reconstruction."""

from collections import Counter
from copy import deepcopy

import pytest

from src.ingestion.config import StructureProcessingConfig

from src.ingestion.line_reconstructor import (
    union_bounding_boxes,
    reconstruct_prose_lines,
    analyze_visual_line_compatibility,
    merge_visual_line_fragments,
    consolidate_page_visual_lines,
)


def make_span(
    span_index=0,
    text="Minerals ",
    bbox=None,
    is_bold=False
):

    return {
        "span_id": f"doc_p1_b0_l0_s{span_index}",
        "document_id": "doc",
        "source": "test.pdf",
        "page_number": 1,
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "span_index": span_index,
        "text": text,
        "bbox": bbox or [50, 100, 100, 111],
        "font_size": 9.0,
        "is_bold": is_bold
    }


def make_line(
    line_index,
    text,
    bbox,
    block_index=24
):

    line_id = (
        f"human_nutrition_p50"
        f"_b{block_index}_l{line_index}"
    )

    return {
        "line_id": line_id,
        "document_id": "human_nutrition",
        "source": "test.pdf",
        "page_number": 50,
        "page_index": 49,
        "block_index": block_index,
        "line_index": line_index,
        "text": text,
        "bbox": bbox,
        "font_size": 9.0,
        "bold_ratio": 0.0,
        "span_count": 1,
        "span_ids": [
            f"{line_id}_s0"
        ]
    }


@pytest.fixture
def fragmented_visual_line():

    fragments = [
        ("producing", 56.69, 102.02),
        ("energy,", 112.70, 145.82),
        ("to", 156.48, 167.58),
        ("digesting", 178.24, 218.95),
        ("nutrients,", 229.65, 272.93),
        ("to", 283.60, 294.71),
        ("building", 305.37, 341.64)
    ]

    return [
        make_line(
            index,
            text,
            [x0, 481.53, x1, 492.45]
        )
        for index, (text, x0, x1)
        in enumerate(fragments)
    ]


def test_bounding_box_union():

    result = union_bounding_boxes([
        [10, 20, 30, 40],
        [25, 15, 50, 45]
    ])

    assert result == [10, 15, 50, 45]


def test_empty_bounding_boxes():

    with pytest.raises(ValueError):
        union_bounding_boxes([])


def test_reconstruct_spans_into_line():

    spans = [
        make_span(
            span_index=0,
            text="Minerals ",
            bbox=[50, 100, 100, 111]
        ),
        make_span(
            span_index=1,
            text="are essential.",
            bbox=[100, 100, 160, 111]
        )
    ]

    lines = reconstruct_prose_lines(spans)

    assert len(lines) == 1

    assert lines[0]["text"] == "Minerals are essential."

    assert lines[0]["span_count"] == 2

    assert lines[0]["bbox"] == [50, 100, 160, 111]


def test_weighted_bold_ratio():

    spans = [
        make_span(
            span_index=0,
            text="AAAA",
            is_bold=True
        ),
        make_span(
            span_index=1,
            text="BBBBBB",
            is_bold=False
        )
    ]

    line = reconstruct_prose_lines(spans)[0]

    assert line["bold_ratio"] == pytest.approx(0.4)


def test_original_spans_not_modified():

    spans = [make_span()]

    original = deepcopy(spans)

    reconstruct_prose_lines(spans)

    assert spans == original


def test_different_extraction_lines():

    first = make_span()

    second = make_span()

    second["line_index"] = 1
    second["span_id"] = "doc_p1_b0_l1_s0"

    lines = reconstruct_prose_lines([
        first,
        second
    ])

    assert len(lines) == 2


def test_empty_line_reconstruction():

    assert reconstruct_prose_lines([]) == []


def test_real_fragment_compatibility(
    fragmented_visual_line
):

    for previous, current in zip(
        fragmented_visual_line,
        fragmented_visual_line[1:]
    ):

        result = analyze_visual_line_compatibility(
            previous,
            current
        )

        assert result["same_visual_line"]
        assert result["vertical_overlap_ratio"] == pytest.approx(1)


def test_different_block_rejected(
    fragmented_visual_line
):

    first, second = deepcopy(
        fragmented_visual_line[:2]
    )

    second["block_index"] = 99

    result = analyze_visual_line_compatibility(
        first,
        second
    )

    assert not result["same_visual_line"]


def test_different_page_rejected(
    fragmented_visual_line
):

    first, second = deepcopy(
        fragmented_visual_line[:2]
    )

    second["page_number"] = 51

    result = analyze_visual_line_compatibility(
        first,
        second
    )

    assert not result["same_visual_line"]


def test_different_document_rejected(
    fragmented_visual_line
):

    first, second = deepcopy(
        fragmented_visual_line[:2]
    )

    second["document_id"] = "another_document"

    result = analyze_visual_line_compatibility(
        first,
        second
    )

    assert not result["same_visual_line"]


def test_different_vertical_position_rejected(
    fragmented_visual_line
):

    first, second = deepcopy(
        fragmented_visual_line[:2]
    )

    second["bbox"][1] += 14
    second["bbox"][3] += 14

    result = analyze_visual_line_compatibility(
        first,
        second
    )

    assert not result["same_visual_line"]


def test_excessive_horizontal_gap_rejected(
    fragmented_visual_line
):

    first, second = deepcopy(
        fragmented_visual_line[:2]
    )

    second["bbox"][0] += 100
    second["bbox"][2] += 100

    result = analyze_visual_line_compatibility(
        first,
        second
    )

    assert not result["same_visual_line"]


def test_font_size_difference_rejected(
    fragmented_visual_line
):

    first, second = deepcopy(
        fragmented_visual_line[:2]
    )

    second["font_size"] = 14.0

    result = analyze_visual_line_compatibility(
        first,
        second
    )

    assert not result["same_visual_line"]


def test_configuration_changes_decision(
    fragmented_visual_line
):

    first, second = fragmented_visual_line[:2]

    strict_config = StructureProcessingConfig(
        max_horizontal_gap_ratio=0.5
    )

    result = analyze_visual_line_compatibility(
        first,
        second,
        config=strict_config
    )

    assert not result["same_visual_line"]


def test_merge_real_fragments(
    fragmented_visual_line
):

    merged = merge_visual_line_fragments(
        fragmented_visual_line
    )

    assert merged["text"] == (
        "producing energy, to digesting "
        "nutrients, to building"
    )

    assert merged["source_line_count"] == 7

    assert merged["visual_line_consolidated"]

    assert merged["bbox"] == [
        56.69, 481.53, 341.64, 492.45
    ]


def test_automatic_visual_line_consolidation(
    fragmented_visual_line
):

    lines = consolidate_page_visual_lines(
        fragmented_visual_line
    )

    assert len(lines) == 1

    assert lines[0]["source_line_count"] == 7


def test_original_line_conservation(
    fragmented_visual_line
):

    consolidated = consolidate_page_visual_lines(
        fragmented_visual_line
    )

    original_ids = Counter(
        line["line_id"]
        for line in fragmented_visual_line
    )

    preserved_ids = Counter(
        line_id
        for line in consolidated
        for line_id in line["source_line_ids"]
    )

    assert original_ids == preserved_ids


def test_original_span_conservation(
    fragmented_visual_line
):

    consolidated = consolidate_page_visual_lines(
        fragmented_visual_line
    )

    original_ids = Counter(
        span_id
        for line in fragmented_visual_line
        for span_id in line["span_ids"]
    )

    preserved_ids = Counter(
        span_id
        for line in consolidated
        for span_id in line["span_ids"]
    )

    assert original_ids == preserved_ids


def test_single_line_text_preserved():

    line = make_line(
        0,
        "  Original text ",
        [50, 100, 150, 111]
    )

    result = consolidate_page_visual_lines(
        [line]
    )[0]

    assert result["text"] == line["text"]

    assert result["source_line_ids"] == [
        line["line_id"]
    ]

    assert not result["visual_line_consolidated"]


def test_empty_visual_line_consolidation():

    assert consolidate_page_visual_lines([]) == []


def test_visual_line_input_not_modified(
    fragmented_visual_line
):

    original = deepcopy(
        fragmented_visual_line
    )

    consolidate_page_visual_lines(
        fragmented_visual_line
    )

    assert fragmented_visual_line == original
