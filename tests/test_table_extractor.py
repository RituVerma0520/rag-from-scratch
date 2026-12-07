
"""Tests for structured PDF table extraction."""

from copy import deepcopy

import pymupdf
import pytest
from types import SimpleNamespace
from unittest.mock import Mock

from src.ingestion.table_extractor import (
    bbox_area,
    intersection_area,
    calculate_bbox_iou,
    calculate_bbox_ios,
    expand_bbox,
    classify_text_span,
    separate_page_spans,
    validate_span_separation,
    extract_page_words,
    assign_words_to_cells,
    reconstruct_cell_text,
    build_cell_record,
    analyze_table_candidate,
    select_table_candidates,
    detect_page_table_candidates,
    extract_page_tables,
    resolve_table_headers,
    is_terminal_caption,
    analyze_caption_table_relationship,
    associate_table_captions,
)


def make_span(
    span_id="s1",
    bbox=None
):

    return {
        "span_id": span_id,
        "document_id": "doc",
        "page_number": 1,
        "text": "Example text",
        "bbox": bbox or [10, 10, 40, 20]
    }


def make_word(
    word_id,
    text,
    bbox
):

    return {
        "word_id": word_id,
        "document_id": "doc",
        "page_number": 1,
        "text": text,
        "bbox": bbox
    }


def make_candidate(
    candidate_id="candidate1",
    strategy="lines",
    bbox=None
):

    return {
        "candidate_id": candidate_id,
        "document_id": "doc",
        "page_number": 1,
        "strategy": strategy,

        "bbox": bbox or [0, 0, 100, 100],

        "row_count": 2,
        "column_count": 2,

        "raw_rows": [
            ["Mineral", "Function"],
            ["Iron", "Transport"]
        ],

        "cell_boxes": [
            [
                [0, 0, 50, 50],
                [50, 0, 100, 50]
            ],
            [
                [0, 50, 50, 100],
                [50, 50, 100, 100]
            ]
        ],

        "header_names": [
            "Mineral",
            "Function"
        ],

        "header_external": False,
        "header_bbox": [0, 0, 100, 50],
        "header_cells": []
    }


def make_caption(
    page_number=1,
    y=295
):

    return {
        "line_id": (
            f"doc_p{page_number}_caption0"
        ),
        "document_id": "doc",
        "page_number": page_number,
        "caption_text": "Table 1.1 Minerals",
        "bbox": [50, y, 250, y + 11]
    }


def make_table(
    page_number=2,
    bbox=None
):

    return {
        "table_id": (
            f"doc_p{page_number}_table0"
        ),
        "document_id": "doc",
        "page_number": page_number,
        "bbox": bbox or [50, 60, 350, 250]
    }


def make_page(
    page_number,
    captions=None,
    tables=None
):

    return {
        "document_id": "doc",
        "page_number": page_number,
        "page_height": 612,
        "page_width": 396,

        "paragraphs": [],
        "headings": [],
        "other_lines": [],
        "margin_lines": [],

        "table_captions": captions or [],
        "tables": tables or []
    }


@pytest.fixture
def table_document():

    with pymupdf.open() as document:

        page = document.new_page(
            width=400,
            height=400
        )

        for y in [100, 130, 160, 190]:

            page.draw_line(
                (50, y),
                (350, y),
                color=(0, 0, 0)
            )

        for x in [50, 150, 350]:

            page.draw_line(
                (x, 100),
                (x, 190),
                color=(0, 0, 0)
            )

        values = [
            ("Mineral", "Major Functions"),
            ("Calcium", "Bone structure"),
            ("Iron", "Oxygen transport")
        ]

        for row_index, (left, right) in enumerate(
            values
        ):

            y = 120 + row_index * 30

            page.insert_text(
                (60, y),
                left,
                fontsize=9
            )

            page.insert_text(
                (160, y),
                right,
                fontsize=9
            )

        yield document


# Geometry tests


def test_bbox_area():

    assert bbox_area(
        [0, 0, 10, 20]
    ) == 200


def test_invalid_bbox_area():

    assert bbox_area(
        [10, 0, 0, 20]
    ) == 0


def test_intersection():

    assert intersection_area(
        [0, 0, 10, 10],
        [5, 5, 15, 15]
    ) == 25


def test_no_intersection():

    assert intersection_area(
        [0, 0, 10, 10],
        [20, 20, 30, 30]
    ) == 0


def test_iou():

    assert calculate_bbox_iou(
        [0, 0, 10, 10],
        [0, 0, 10, 10]
    ) == 1


def test_ios():

    assert calculate_bbox_ios(
        [0, 0, 10, 10],
        [0, 0, 5, 5]
    ) == 1


def test_bbox_padding():

    assert expand_bbox(
        [10, 20, 30, 40],
        2
    ) == [8, 18, 32, 42]


def test_invalid_padding():

    with pytest.raises(ValueError):

        expand_bbox(
            [10, 20, 30, 40],
            -1
        )


# Span classification tests


@pytest.mark.parametrize(
    "bbox,expected",
    [
        ([20, 20, 40, 40], "table"),
        ([200, 200, 220, 220], "prose"),
        ([80, 20, 120, 40], "ambiguous")
    ]
)
def test_span_classification(
    bbox,
    expected
):

    span = make_span(bbox=bbox)

    table = make_table(
        page_number=1,
        bbox=[0, 0, 100, 100]
    )

    result = classify_text_span(
        span,
        [table]
    )

    assert result["content_region"] == expected


def test_unavailable_detection():

    result = classify_text_span(
        make_span(),
        None
    )

    assert result["content_region"] == (
        "unavailable"
    )


def test_empty_table_regions():

    result = classify_text_span(
        make_span(),
        []
    )

    assert result["content_region"] == "prose"


def test_different_page_region_ignored():

    span = make_span()

    table = make_table(
        page_number=2,
        bbox=[0, 0, 100, 100]
    )

    result = classify_text_span(
        span,
        [table]
    )

    assert result["content_region"] == "prose"


def test_zero_area_span():

    result = classify_text_span(
        make_span(bbox=[0, 0, 0, 0]),
        []
    )

    assert result["content_region"] == (
        "ambiguous"
    )


def test_span_conservation():

    spans = [
        make_span("s1", [20, 20, 40, 40]),
        make_span("s2", [200, 200, 220, 220]),
        make_span("s3", [80, 20, 120, 40])
    ]

    tables = [
        make_table(
            page_number=1,
            bbox=[0, 0, 100, 100]
        )
    ]

    separated = separate_page_spans(
        spans,
        tables
    )

    assert len(separated["prose_spans"]) == 1

    assert len(separated["table_spans"]) == 1

    assert len(separated["ambiguous_spans"]) == 1

    validation = validate_span_separation(
        spans,
        separated
    )

    assert validation["passed"]


def test_duplicate_span_detected():

    spans = [
        make_span(),
        make_span()
    ]

    separated = separate_page_spans(
        spans,
        []
    )

    assert not validate_span_separation(
        spans,
        separated
    )["passed"]


# Word and cell tests


def test_extract_words(table_document):

    words = extract_page_words(
        table_document[0],
        "doc"
    )

    assert len(words) == 9

    assert len({
        word["word_id"]
        for word in words
    }) == 9


def test_word_assignment():

    words = [
        make_word(
            "w1",
            "Iron",
            [10, 10, 30, 20]
        )
    ]

    assignments = assign_words_to_cells(
        words,
        [
            [0, 0, 50, 50],
            [50, 0, 100, 50]
        ]
    )

    assert len(assignments[0]) == 1

    assert assignments[1] == []


def test_ambiguous_word_not_assigned():

    words = [
        make_word(
            "w1",
            "Nutrient",
            [40, 10, 60, 20]
        )
    ]

    assignments = assign_words_to_cells(
        words,
        [
            [0, 0, 50, 50],
            [50, 0, 100, 50]
        ]
    )

    assert assignments == [[], []]


def test_missing_cell_geometry():

    words = [
        make_word(
            "w1",
            "Iron",
            [10, 10, 30, 20]
        )
    ]

    assignments = assign_words_to_cells(
        words,
        [None]
    )

    assert assignments == [[]]


def test_cell_reconstruction():

    words = [
        make_word(
            "w2", "balance",
            [50, 10, 90, 20]
        ),
        make_word(
            "w1", "Fluid",
            [10, 10, 45, 20]
        ),
        make_word(
            "w4", "transmission",
            [50, 24, 110, 34]
        ),
        make_word(
            "w3", "nerve",
            [10, 24, 45, 34]
        )
    ]

    assert reconstruct_cell_text(words) == (
        "Fluid balance nerve transmission"
    )


def test_empty_cell_reconstruction():

    assert reconstruct_cell_text([]) == ""


def test_whitespace_recovery():

    words = [
        make_word(
            "w1",
            "Major",
            [0, 0, 30, 10]
        ),
        make_word(
            "w2",
            "Functions",
            [35, 0, 80, 10]
        )
    ]

    cell = build_cell_record(
        row_index=0,
        column_index=1,
        bbox=[0, 0, 100, 30],
        raw_text="MajorFunctions",
        words=words
    )

    assert cell["text"] == "Major Functions"

    assert cell["same_character_sequence"]

    assert cell["recovery_status"] == (
        "spatial_candidate"
    )


def test_reordered_characters_not_accepted():

    words = [
        make_word(
            "w1",
            "321",
            [0, 0, 30, 10]
        )
    ]

    cell = build_cell_record(
        row_index=0,
        column_index=0,
        bbox=[0, 0, 50, 30],
        raw_text="123",
        words=words
    )

    assert cell["text"] == "123"

    assert cell["same_character_inventory"]

    assert not cell["same_character_sequence"]

    assert cell["recovery_status"] == (
        "needs_review"
    )


def test_raw_cell_fallback():

    cell = build_cell_record(
        row_index=0,
        column_index=0,
        bbox=[0, 0, 50, 30],
        raw_text="Calcium",
        words=[]
    )

    assert cell["text"] == "Calcium"

    assert cell["recovery_status"] == (
        "raw_fallback"
    )


# Table candidate tests


def test_valid_table_candidate():

    analysis = analyze_table_candidate(
        make_candidate()
    )

    assert analysis["valid"]

    assert analysis["quality_score"] == 100


def test_invalid_table_candidate():

    candidate = make_candidate()

    candidate["row_count"] = 3

    analysis = analyze_table_candidate(
        candidate
    )

    assert not analysis["valid"]


def test_competing_table_selection():

    candidates = [
        make_candidate("candidate1", "lines"),
        make_candidate("candidate2", "text")
    ]

    result = select_table_candidates(
        candidates
    )

    assert len(
        result["selected_candidates"]
    ) == 1

    assert len(
        result["rejected_candidates"]
    ) == 1

    assert result[
        "selected_candidates"
    ][0]["strategy"] == "lines"


def test_nonoverlapping_tables():

    candidates = [
        make_candidate(
            "candidate1",
            bbox=[0, 0, 100, 100]
        ),
        make_candidate(
            "candidate2",
            bbox=[200, 200, 300, 300]
        )
    ]

    result = select_table_candidates(
        candidates
    )

    assert len(
        result["selected_candidates"]
    ) == 2


def test_candidate_detection(
    table_document
):

    detection = detect_page_table_candidates(
        table_document[0],
        "doc"
    )

    assert detection[
        "table_detection_available"
    ]

    assert len(detection["candidates"]) == 1


# Complete table extraction tests


def test_extract_structured_table(
    table_document
):

    result = extract_page_tables(
        table_document[0],
        "doc",
        "test.pdf"
    )

    assert result["table_detection_available"]

    assert result["table_processing_available"]

    assert result["table_count"] == 1

    table = result["tables"][0]

    assert table["row_count"] == 3
    assert table["column_count"] == 2
    assert table["cell_count"] == 6


def test_structured_cell_values(
    table_document
):

    table = extract_page_tables(
        table_document[0],
        "doc",
        "test.pdf"
    )["tables"][0]

    assert table["rows"][1]["text_values"] == [
        "Calcium",
        "Bone structure"
    ]


def test_table_word_conservation(
    table_document
):

    table = extract_page_tables(
        table_document[0],
        "doc",
        "test.pdf"
    )["tables"][0]

    assert table["word_source_conservation"]

    assert (
        table["assigned_word_count"]
        + len(table["unassigned_words"])
        == table["table_word_count"]
    )


def test_empty_page_tables():

    with pymupdf.open() as document:

        page = document.new_page()

        result = extract_page_tables(
            page,
            "doc",
            "test.pdf"
        )

        assert result["table_detection_available"]

        assert result["table_processing_available"]

        assert result["tables"] == []


def test_header_resolution(
    table_document
):

    table = extract_page_tables(
        table_document[0],
        "doc",
        "test.pdf"
    )["tables"][0]

    table["header_metadata"] = {
        "names": ["Mineral", "Major Functions"],
        "external": False
    }

    result = resolve_table_headers(table)

    assert result["column_names"] == [
        "Mineral",
        "Major Functions"
    ]

    assert result["header_row_index"] == 0


def test_duplicate_header_names():

    table = {
        "column_count": 2,
        "header_metadata": {
            "names": ["Value", "Value"],
            "external": True
        },
        "rows": []
    }

    result = resolve_table_headers(table)

    assert result["column_names"] == [
        "Value",
        "Value_2"
    ]


def test_unknown_headers():

    table = {
        "column_count": 2,
        "header_metadata": {
            "names": [],
            "external": None
        },
        "rows": []
    }

    result = resolve_table_headers(table)

    assert result["column_names"] == [
        "column_1",
        "column_2"
    ]

    assert result["header_row_index"] is None


# Caption association tests


def test_terminal_caption():

    caption = make_caption()

    page = make_page(
        1,
        captions=[caption]
    )

    assert is_terminal_caption(
        caption,
        page
    )


def test_nonterminal_caption():

    caption = make_caption()

    page = make_page(
        1,
        captions=[caption]
    )

    page["paragraphs"].append({
        "bbox": [50, 400, 340, 450]
    })

    assert not is_terminal_caption(
        caption,
        page
    )


def test_cross_page_caption_association():

    caption = make_caption()

    table = make_table()

    first_page = make_page(
        1,
        captions=[caption]
    )

    second_page = make_page(
        2,
        tables=[table]
    )

    result = analyze_caption_table_relationship(
        caption,
        table,
        first_page,
        second_page
    )

    assert result["compatible"]

    assert result["association_type"] == (
        "cross_page"
    )


def test_same_page_caption_association():

    caption = make_caption(
        page_number=1,
        y=100
    )

    table = make_table(
        page_number=1,
        bbox=[50, 125, 350, 300]
    )

    page = make_page(
        1,
        captions=[caption],
        tables=[table]
    )

    result = analyze_caption_table_relationship(
        caption,
        table,
        page,
        page
    )

    assert result["compatible"]

    assert result["association_type"] == (
        "same_page"
    )


def test_intervening_heading_rejects_association():

    caption = make_caption()

    table = make_table()

    first_page = make_page(
        1,
        captions=[caption]
    )

    second_page = make_page(
        2,
        tables=[table]
    )

    second_page["headings"].append({
        "bbox": [50, 30, 150, 45]
    })

    result = analyze_caption_table_relationship(
        caption,
        table,
        first_page,
        second_page
    )

    assert not result["compatible"]


def test_complete_caption_association():

    pages = [
        make_page(
            1,
            captions=[make_caption()]
        ),
        make_page(
            2,
            tables=[make_table()]
        )
    ]

    result = associate_table_captions(
        pages
    )

    assert result["statistics"] == {
        "associated": 1
    }

    table = result["page_records"][1][
        "tables"
    ][0]

    assert table["caption"] == (
        "Table 1.1 Minerals"
    )


def test_association_does_not_mutate_input():

    pages = [
        make_page(
            1,
            captions=[make_caption()]
        ),
        make_page(
            2,
            tables=[make_table()]
        )
    ]

    original = deepcopy(pages)

    associate_table_captions(pages)

    assert pages == original


def test_nonconsecutive_pages():

    pages = [
        make_page(
            1,
            captions=[make_caption()]
        ),
        make_page(
            3,
            tables=[
                make_table(page_number=3)
            ]
        )
    ]

    result = associate_table_captions(
        pages
    )

    assert result["statistics"] == {
        "unresolved": 1
    }


from src.ingestion.table_extractor import (
    find_tables_adaptively
)


def make_mock_table_finder(
    candidate_count
):

    return SimpleNamespace(
        tables=[
            object()
            for _ in range(candidate_count)
        ]
    )


def test_adaptive_geometry_success():

    page = Mock()

    page.find_tables.return_value = (
        make_mock_table_finder(1)
    )

    result = find_tables_adaptively(
        page,
        strategy="lines"
    )

    assert result["detection_available"]

    assert result["selected_use_layout"] is False

    assert result["fallback_used"] is False

    assert len(result["attempts"]) == 1

    assert len(result["finder"].tables) == 1

    page.find_tables.assert_called_once_with(
        strategy="lines",
        use_layout=False
    )


def test_adaptive_layout_fallback():

    page = Mock()

    page.find_tables.side_effect = [
        make_mock_table_finder(0),
        make_mock_table_finder(1)
    ]

    result = find_tables_adaptively(
        page,
        strategy="lines"
    )

    assert result["detection_available"]

    assert result["selected_use_layout"] is True

    assert result["fallback_used"] is True

    assert len(result["attempts"]) == 2

    assert result["attempts"][0][
        "candidate_count"
    ] == 0

    assert result["attempts"][1][
        "candidate_count"
    ] == 1


def test_adaptive_no_tables():

    page = Mock()

    page.find_tables.side_effect = [
        make_mock_table_finder(0),
        make_mock_table_finder(0)
    ]

    result = find_tables_adaptively(
        page
    )

    assert result["detection_available"]

    assert result["selected_use_layout"] is None

    assert result["fallback_used"]

    assert len(result["finder"].tables) == 0

    assert len(result["attempts"]) == 2


def test_adaptive_geometry_exception_recovered():

    page = Mock()

    page.find_tables.side_effect = [
        RuntimeError("Geometry detection failed"),
        make_mock_table_finder(1)
    ]

    result = find_tables_adaptively(
        page
    )

    assert result["detection_available"]

    assert result["selected_use_layout"] is True

    assert result["attempts"][0][
        "status"
    ] == "failed"

    assert result["attempts"][1][
        "status"
    ] == "completed"


def test_adaptive_all_attempts_failed():

    page = Mock()

    page.find_tables.side_effect = [
        RuntimeError("Geometry failed"),
        RuntimeError("Layout failed")
    ]

    result = find_tables_adaptively(
        page
    )

    assert not result["detection_available"]

    assert result["finder"] is None

    assert len(result["attempts"]) == 2

    assert all(

        attempt["status"] == "failed"

        for attempt in result["attempts"]

    )


def test_adaptive_incomplete_detection():

    page = Mock()

    page.find_tables.side_effect = [
        make_mock_table_finder(0),
        RuntimeError("Layout failed")
    ]

    result = find_tables_adaptively(
        page
    )

    assert not result["detection_available"]

    assert result["finder"] is None


def test_adaptive_failed_geometry_empty_layout():

    page = Mock()

    page.find_tables.side_effect = [
        RuntimeError("Geometry failed"),
        make_mock_table_finder(0)
    ]

    result = find_tables_adaptively(
        page
    )

    assert not result["detection_available"]

    assert result["finder"] is None


def test_adaptive_preserves_strategy():

    page = Mock()

    page.find_tables.side_effect = [
        make_mock_table_finder(0),
        make_mock_table_finder(1)
    ]

    result = find_tables_adaptively(
        page,
        strategy="lines_strict"
    )

    assert result["detection_available"]

    assert all(

        attempt["strategy"] == "lines_strict"

        for attempt in result["attempts"]

    )

    assert page.find_tables.call_count == 2


from src.ingestion.table_extractor import (
    validate_cell_word_geometry,
    analyze_spatial_cell_recovery,
    build_cell_record
)


def make_recovery_words(texts):

    words = []

    cursor = 10.0

    for index, text in enumerate(texts):

        width = len(text) * 5.0

        words.append({
            "word_id": f"recovery_word{index}",

            "document_id": "doc",

            "page_number": 1,

            "text": text,

            "bbox": [
                cursor,
                10.0,
                cursor + width,
                20.0
            ],

            "block_index": 0,

            "line_index": 0,

            "word_index": index
        })

        cursor += width + 3.0

    return words


def test_recovery_geometry_valid():

    words = make_recovery_words([
        "Fluid",
        "balance,",
        "nerve",
        "transmission"
    ])

    result = validate_cell_word_geometry(
        words,
        [0, 0, 400, 30]
    )

    assert result["passed"]

    assert result["visual_line_count"] == 1


def test_recovery_duplicate_words_rejected():

    words = make_recovery_words([
        "Fluid",
        "balance"
    ])

    words[1]["word_id"] = words[0]["word_id"]

    result = validate_cell_word_geometry(
        words,
        [0, 0, 400, 30]
    )

    assert not result["passed"]


def test_recovery_outside_cell_rejected():

    words = make_recovery_words([
        "Fluid",
        "balance"
    ])

    words[1]["bbox"] = [
        500, 10, 540, 20
    ]

    result = validate_cell_word_geometry(
        words,
        [0, 0, 400, 30]
    )

    assert not result["passed"]


def test_recovery_overlapping_words_rejected():

    words = make_recovery_words([
        "Fluid",
        "balance"
    ])

    words[1]["bbox"] = words[0]["bbox"]

    result = validate_cell_word_geometry(
        words,
        [0, 0, 400, 30]
    )

    assert not result["passed"]


def test_comma_relocation_recovery():

    words = make_recovery_words([
        "Fluid",
        "balance,",
        "nerve",
        "transmission"
    ])

    result = analyze_spatial_cell_recovery(
        raw_text="Fluidbalance nervetransmission ,",

        recovered_text=(
            "Fluid balance, nerve transmission"
        ),

        words=words,

        cell_bbox=[0, 0, 400, 30]
    )

    assert result["decision"] == (
        "spatial_punctuation_recovery"
    )

    assert result["same_character_inventory"]

    assert not result["same_character_sequence"]


def test_complex_reordering_requires_review():

    words = make_recovery_words([
        "Iron",
        "supports",
        "health"
    ])

    result = analyze_spatial_cell_recovery(
        raw_text="Iron health supports",

        recovered_text="Iron supports health",

        words=words,

        cell_bbox=[0, 0, 400, 30]
    )

    assert result["same_character_inventory"]

    assert result["decision"] == "needs_review"


def test_decimal_relocation_requires_review():

    words = make_recovery_words([
        "3.5",
        "mg"
    ])

    result = analyze_spatial_cell_recovery(
        raw_text="35. mg",

        recovered_text="3.5 mg",

        words=words,

        cell_bbox=[0, 0, 400, 30]
    )

    assert result["decision"] == "needs_review"


def test_character_loss_requires_review():

    words = make_recovery_words([
        "Fluid",
        "balance"
    ])

    result = analyze_spatial_cell_recovery(
        raw_text="Fluid balances",

        recovered_text="Fluid balance",

        words=words,

        cell_bbox=[0, 0, 400, 30]
    )

    assert not result["same_character_inventory"]

    assert result["decision"] == "needs_review"


def test_cell_record_punctuation_recovery():

    words = make_recovery_words([
        "Fluid",
        "balance,",
        "nerve",
        "transmission"
    ])

    cell = build_cell_record(
        row_index=2,

        column_index=1,

        bbox=[0, 0, 400, 30],

        raw_text="Fluidbalance nervetransmission ,",

        words=words
    )

    assert cell["text"] == (
        "Fluid balance, nerve transmission"
    )

    assert cell["recovery_status"] == (
        "spatial_punctuation_recovery"
    )

    assert cell["raw_text"] == (
        "Fluidbalance nervetransmission ,"
    )

