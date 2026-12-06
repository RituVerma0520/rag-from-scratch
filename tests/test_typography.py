
"""Tests for typography enrichment and font estimation."""

import pytest

from src.ingestion.typography import (
    enrich_span_typography,
    enrich_spans_typography,
    estimate_dominant_body_font,
)


def make_span(flags=0, font="Lora-Regular"):

    return {
        "text": "Example text",
        "font": font,
        "font_flags": flags,
        "font_size": 9.0
    }


@pytest.mark.parametrize(
    "flag, property_name",
    [
        (1, "is_superscript"),
        (2, "is_italic"),
        (4, "is_serif"),
        (8, "is_monospaced"),
        (16, "is_bold")
    ]
)
def test_individual_font_flags(
    flag,
    property_name
):

    span = enrich_span_typography(
        make_span(flags=flag)
    )

    assert span[property_name] is True


def test_combined_font_flags():

    span = enrich_span_typography(
        make_span(flags=20)
    )

    assert span["is_bold"] is True
    assert span["is_serif"] is True
    assert span["is_italic"] is False
    assert span["is_monospaced"] is False


def test_regular_font():

    span = enrich_span_typography(
        make_span()
    )

    assert span["is_bold"] is False
    assert span["is_italic"] is False


def test_bold_font_name_fallback():

    span = enrich_span_typography(
        make_span(font="Example-Bold")
    )

    assert span["is_bold"] is True


@pytest.mark.parametrize(
    "font_name",
    [
        "Example-Italic",
        "Example-Oblique"
    ]
)
def test_italic_font_name_fallback(font_name):

    span = enrich_span_typography(
        make_span(font=font_name)
    )

    assert span["is_italic"] is True


def test_original_span_not_modified():

    original = make_span(flags=20)

    enriched = enrich_span_typography(
        original
    )

    assert "is_bold" not in original
    assert enriched["is_bold"] is True


def test_batch_enrichment():

    spans = [
        make_span(flags=16),
        make_span(flags=4)
    ]

    enriched = enrich_spans_typography(
        spans
    )

    assert len(enriched) == 2
    assert enriched[0]["is_bold"]
    assert enriched[1]["is_serif"]


def test_dominant_body_font():

    lines = [
        {"text": "Minerals", "font_size": 14.42},
        {"text": "A" * 100, "font_size": 9.0},
        {"text": "B" * 120, "font_size": 9.0},
        {"text": "Footer", "font_size": 8.0}
    ]

    assert estimate_dominant_body_font(lines) == 9.0


def test_character_weighting():

    lines = [
        {"text": "A", "font_size": 14.0},
        {"text": "B", "font_size": 14.0},
        {"text": "C", "font_size": 14.0},
        {"text": "D" * 100, "font_size": 9.0}
    ]

    assert estimate_dominant_body_font(lines) == 9.0


def test_font_size_rounding():

    lines = [
        {"text": "A" * 20, "font_size": 9.00001},
        {"text": "B" * 20, "font_size": 8.99999},
        {"text": "C" * 30, "font_size": 14.0}
    ]

    assert estimate_dominant_body_font(lines) == 9.0


def test_empty_font_estimation():

    assert estimate_dominant_body_font([]) is None


def test_blank_text_ignored():

    lines = [
        {"text": "   ", "font_size": 14.0}
    ]

    assert estimate_dominant_body_font(lines) is None


def test_invalid_font_sizes_ignored():

    lines = [
        {"text": "A", "font_size": -1},
        {"text": "B", "font_size": 0},
        {"text": "C", "font_size": float("nan")},
        {"text": "D", "font_size": float("inf")}
    ]

    assert estimate_dominant_body_font(lines) is None


def test_deterministic_font_tie():

    lines = [
        {"text": "AAAA", "font_size": 14.0},
        {"text": "BBBB", "font_size": 9.0}
    ]

    assert estimate_dominant_body_font(lines) == 9.0
