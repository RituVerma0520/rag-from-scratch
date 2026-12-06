
"""Tests for spatial PDF layout extraction."""

import json

import pymupdf
import pytest

from src.ingestion.layout_extractor import (
    extract_page_spans,
    extract_page_layout,
)


@pytest.fixture
def layout_document():

    with pymupdf.open() as document:

        page = document.new_page(
            width=396,
            height=612
        )

        page.insert_text(
            (50, 60),
            "Minerals",
            fontsize=14,
            fontname="hebo"
        )

        page.insert_text(
            (50, 100),
            "Minerals are essential nutrients.",
            fontsize=9,
            fontname="helv"
        )

        yield document


def test_extract_page_spans(layout_document):

    spans = extract_page_spans(
        page=layout_document[0],
        document_id="test_document",
        source="test.pdf"
    )

    assert len(spans) == 2

    assert spans[0]["text"] == "Minerals"

    assert (
        spans[1]["text"]
        == "Minerals are essential nutrients."
    )


def test_span_required_metadata(layout_document):

    spans = extract_page_spans(
        layout_document[0],
        "test_document",
        "test.pdf"
    )

    required_fields = {
        "span_id",
        "document_id",
        "source",
        "page_index",
        "page_number",
        "block_index",
        "line_index",
        "span_index",
        "text",
        "bbox",
        "font",
        "font_size",
        "font_flags"
    }

    for span in spans:

        assert required_fields.issubset(
            span.keys()
        )


def test_span_geometry(layout_document):

    spans = extract_page_spans(
        layout_document[0],
        "test_document",
        "test.pdf"
    )

    for span in spans:

        x0, y0, x1, y1 = span["bbox"]

        assert x0 < x1
        assert y0 < y1

        assert 0 <= x0 < 396
        assert 0 <= y0 < 612


def test_font_size_preservation(layout_document):

    spans = extract_page_spans(
        layout_document[0],
        "test_document",
        "test.pdf"
    )

    assert spans[0]["font_size"] == pytest.approx(14)

    assert spans[1]["font_size"] == pytest.approx(9)


def test_unique_span_identities(layout_document):

    spans = extract_page_spans(
        layout_document[0],
        "test_document",
        "test.pdf"
    )

    span_ids = [
        span["span_id"]
        for span in spans
    ]

    assert len(span_ids) == len(set(span_ids))


def test_deterministic_span_identities(layout_document):

    first = extract_page_spans(
        layout_document[0],
        "test_document",
        "test.pdf"
    )

    second = extract_page_spans(
        layout_document[0],
        "test_document",
        "test.pdf"
    )

    assert first == second


def test_page_layout_record(layout_document):

    layout = extract_page_layout(
        layout_document[0],
        "test_document",
        "test.pdf"
    )

    assert layout["page_index"] == 0
    assert layout["page_number"] == 1
    assert layout["page_width"] == 396
    assert layout["page_height"] == 612

    assert len(layout["spans"]) == 2


def test_second_page_number():

    with pymupdf.open() as document:

        document.new_page()
        page = document.new_page()

        page.insert_text(
            (50, 50),
            "Second page"
        )

        spans = extract_page_spans(
            page,
            "test_document",
            "test.pdf"
        )

        assert spans[0]["page_index"] == 1
        assert spans[0]["page_number"] == 2

        assert "_p2_" in spans[0]["span_id"]


def test_blank_page():

    with pymupdf.open() as document:

        page = document.new_page()

        layout = extract_page_layout(
            page,
            "test_document",
            "test.pdf"
        )

        assert layout["spans"] == []


def test_invalid_document_id(layout_document):

    with pytest.raises(ValueError):

        extract_page_spans(
            layout_document[0],
            "",
            "test.pdf"
        )


def test_invalid_source(layout_document):

    with pytest.raises(ValueError):

        extract_page_spans(
            layout_document[0],
            "test_document",
            ""
        )


def test_layout_is_json_serializable(layout_document):

    layout = extract_page_layout(
        layout_document[0],
        "test_document",
        "test.pdf"
    )

    serialized = json.dumps(layout)

    assert json.loads(serialized) == layout
