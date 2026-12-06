
"""Tests for document structure detection."""

from copy import deepcopy

import pytest

from src.ingestion.config import StructureProcessingConfig

from src.ingestion.structure_detector import (
    classify_margin_position,
    classify_line_role,
    estimate_body_horizontal_bounds,
    is_table_caption_candidate,
    analyze_table_caption,
    classify_page_lines,
)


def make_line(
    text="Example paragraph",
    font_size=9.0,
    bold_ratio=0.0,
    bbox=None,
    position_role="body"
):

    return {
        "text": text,
        "font_size": font_size,
        "bold_ratio": bold_ratio,
        "bbox": bbox or [56.69, 100, 341.67, 111],
        "position_role": position_role
    }


@pytest.mark.parametrize(
    "bbox, expected_role",
    [
        ([50, 10, 150, 30], "header_candidate"),
        ([50, 100, 150, 111], "body"),
        ([50, 564.4, 150, 574.11], "footer_candidate")
    ]
)
def test_margin_position(bbox, expected_role):

    assert classify_margin_position(
        bbox,
        page_height=612
    ) == expected_role


def test_invalid_page_height():

    with pytest.raises(ValueError):

        classify_margin_position(
            [50, 100, 150, 111],
            page_height=0
        )


def test_large_heading():

    line = make_line(
        text="Minerals",
        font_size=14.418,
        bold_ratio=1.0
    )

    result = classify_line_role(
        line,
        body_font_size=9.0
    )

    assert result["line_role"] == "heading_candidate"

    assert result["relative_font_size"] == (
        pytest.approx(1.602)
    )


def test_bold_moderately_large_heading():

    line = make_line(
        text="Subheading",
        font_size=10.5,
        bold_ratio=1.0
    )

    result = classify_line_role(line, 9.0)

    assert result["line_role"] == "heading_candidate"


def test_regular_body_line():

    result = classify_line_role(
        make_line(),
        body_font_size=9.0
    )

    assert result["line_role"] == "paragraph_candidate"


def test_same_size_bold_text_not_heading():

    line = make_line(
        text="Technology Note:",
        font_size=9.0,
        bold_ratio=1.0
    )

    result = classify_line_role(line, 9.0)

    assert result["line_role"] == "paragraph_candidate"


def test_long_large_text_not_heading():

    line = make_line(
        text="A" * 150,
        font_size=14.0
    )

    result = classify_line_role(line, 9.0)

    assert result["line_role"] == "paragraph_candidate"


def test_footer_role_has_priority():

    line = make_line(
        font_size=14.0,
        bold_ratio=1.0,
        position_role="footer_candidate"
    )

    result = classify_line_role(line, 9.0)

    assert result["line_role"] == "footer_candidate"


def test_body_font_unavailable():

    result = classify_line_role(
        make_line(),
        body_font_size=None
    )

    assert result["line_role"] == "paragraph_candidate"
    assert result["relative_font_size"] is None


def test_configuration_changes_heading_decision():

    line = make_line(
        font_size=12.0,
        bold_ratio=0.0
    )

    config = StructureProcessingConfig(
        large_font_ratio=1.5
    )

    result = classify_line_role(
        line,
        9.0,
        config=config
    )

    assert result["line_role"] == "paragraph_candidate"


@pytest.mark.parametrize(
    "text",
    [
        "Table 1.1 Minerals and Their Major Functions",
        "Table 2-3 Nutrient Requirements",
        "table 4 Daily Intake"
    ]
)
def test_table_caption_pattern(text):

    assert is_table_caption_candidate(text)


def test_non_caption_pattern():

    assert not is_table_caption_candidate(
        "The information is listed in Table 1.1"
    )


def test_estimate_body_bounds():

    lines = [
        classify_line_role(
            make_line(text="A" * 50),
            9.0
        )
        for _ in range(5)
    ]

    bounds = estimate_body_horizontal_bounds(
        lines
    )

    assert bounds == (56.7, 341.7)


def test_missing_body_bounds():

    assert estimate_body_horizontal_bounds([]) is None


def test_real_standalone_caption():

    line = make_line(
        text="Table 1.1 Minerals and Their Major Functions",
        bbox=[65.69, 523.53, 253.72, 534.45]
    )

    previous_line = make_line(
        text="body."
    )

    result = analyze_table_caption(
        line=line,
        body_bounds=(56.69, 341.67),
        previous_line=previous_line
    )

    assert result["caption_candidate"]
    assert result["left_indent"] == pytest.approx(9)
    assert result["width_ratio"] == pytest.approx(
        0.66,
        abs=0.01
    )


def test_real_inline_table_reference():

    line = make_line(
        text=(
            "Table 1.1 Minerals and Their Major "
            "Functions and Table 1.2"
        ),
        bbox=[56.69, 383.53, 341.67, 394.45]
    )

    previous_line = make_line(
        text="There are sixteen essential minerals (See"
    )

    result = analyze_table_caption(
        line=line,
        body_bounds=(56.69, 341.67),
        previous_line=previous_line
    )

    assert result["pattern_match"]
    assert not result["caption_candidate"]


def test_caption_without_geometry():

    result = analyze_table_caption(
        line=make_line(
            text="Table 1.1 Nutrients"
        ),
        body_bounds=None
    )

    assert not result["caption_candidate"]


def test_page_classification():

    lines = [
        make_line(
            text="Micronutrients",
            font_size=16.22,
            bold_ratio=1.0,
            bbox=[56.69, 50, 158.06, 66.22]
        ),
        make_line(
            text="Micronutrients are essential nutrients.",
            bbox=[56.69, 100, 341.67, 111]
        ),
        make_line(
            text="They perform important functions.",
            bbox=[56.69, 114, 341.67, 125]
        ),
        make_line(
            text="Table 1.1 Functions of Nutrients",
            bbox=[65.69, 140, 220, 151]
        ),
        make_line(
            text="Introduction | 8",
            font_size=8.0,
            bbox=[56.69, 564, 150, 574]
        )
    ]

    result = classify_page_lines(
        lines,
        page_height=612,
        body_font_size=9.0
    )

    assert [
        line["line_role"]
        for line in result
    ] == [
        "heading_candidate",
        "paragraph_candidate",
        "paragraph_candidate",
        "table_caption_candidate",
        "footer_candidate"
    ]


def test_structure_classification_no_mutation():

    lines = [make_line()]

    original = deepcopy(lines)

    classify_page_lines(
        lines,
        page_height=612,
        body_font_size=9.0
    )

    assert lines == original


def test_empty_page_classification():

    assert classify_page_lines(
        [],
        page_height=612,
        body_font_size=None
    ) == []
