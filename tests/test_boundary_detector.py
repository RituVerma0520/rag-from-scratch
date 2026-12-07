
"""Tests for cross-page boundary discovery and resolution."""

from copy import deepcopy

import pytest

from src.ingestion.boundary_detector import (
    build_document_metadata_registry,
    discover_cross_page_boundaries,
    resolve_boundary_context,
    extract_structural_boundary_features
)


def make_paragraph(
    page_number,
    paragraph_index=0,
    document_id="doc",
    bbox=None
):

    return {
        "paragraph_id": (
            f"{document_id}"
            f"_p{page_number}"
            f"_para{paragraph_index}"
        ),

        "document_id": document_id,

        "page_number": page_number,

        "page_numbers": [page_number],

        "paragraph_index": paragraph_index,

        "text": "Example paragraph text",

        "section_heading": None,

        "font_size": 9.0,

        "bbox": bbox or [50, 100, 340, 150]
    }


def make_page(
    page_number,
    paragraphs=None,
    document_id="doc"
):

    return {
        "document_id": document_id,

        "page_number": page_number,

        "page_width": 396,

        "page_height": 612,

        "paragraphs": (
            paragraphs if paragraphs is not None else []
        ),

        "headings": [],

        "tables": [],

        "table_captions": [],

        "other_lines": [],

        "margin_lines": [],

        "span_separation": {
            "ambiguous_spans": [],
            "unavailable_spans": []
        }
    }


@pytest.fixture
def boundary_pages():

    previous = make_paragraph(
        51,
        bbox=[56.69, 471.97, 341.67, 552.89]
    )

    following = make_paragraph(
        52,
        bbox=[56.69, 58.24, 341.67, 111.15]
    )

    return [
        make_page(51, [previous]),
        make_page(52, [following])
    ]


def get_context(pages):

    paragraphs = [

        paragraph

        for page in pages

        for paragraph in page["paragraphs"]

    ]

    boundary = discover_cross_page_boundaries(
        paragraphs
    )[0]

    registry = build_document_metadata_registry(
        pages
    )

    return resolve_boundary_context(
        boundary,
        registry
    )


def test_metadata_registry(boundary_pages):

    registry = build_document_metadata_registry(
        boundary_pages
    )

    assert len(registry) == 2

    assert ("doc", 51) in registry

    assert ("doc", 52) in registry


def test_duplicate_page_rejected(boundary_pages):

    with pytest.raises(ValueError):

        build_document_metadata_registry([
            boundary_pages[0],
            boundary_pages[0]
        ])


def test_registry_document_isolation():

    registry = build_document_metadata_registry([
        make_page(1, document_id="a"),
        make_page(1, document_id="b")
    ])

    assert len(registry) == 2


def test_registry_no_mutation(boundary_pages):

    original = deepcopy(boundary_pages)

    registry = build_document_metadata_registry(
        boundary_pages
    )

    registry[("doc", 51)]["headings"].append({
        "text": "New heading"
    })

    assert boundary_pages == original


def test_discover_cross_page_boundary(boundary_pages):

    paragraphs = [
        page["paragraphs"][0]
        for page in boundary_pages
    ]

    boundaries = discover_cross_page_boundaries(
        paragraphs
    )

    assert len(boundaries) == 1

    assert boundaries[0]["consecutive_pages"]

    assert boundaries[0]["page_gap"] == 1


def test_last_and_first_paragraph_selection():

    paragraphs = [
        make_paragraph(2, 1),
        make_paragraph(1, 1),
        make_paragraph(2, 0),
        make_paragraph(1, 0)
    ]

    boundary = discover_cross_page_boundaries(
        paragraphs
    )[0]

    assert boundary["previous_paragraph_id"] == (
        "doc_p1_para1"
    )

    assert boundary["next_paragraph_id"] == (
        "doc_p2_para0"
    )


def test_no_cross_document_boundary():

    paragraphs = [
        make_paragraph(1, document_id="a"),
        make_paragraph(2, document_id="b")
    ]

    assert discover_cross_page_boundaries(
        paragraphs
    ) == []


def test_nonconsecutive_boundary():

    paragraphs = [
        make_paragraph(1),
        make_paragraph(3)
    ]

    result = discover_cross_page_boundaries(
        paragraphs
    )[0]

    assert not result["consecutive_pages"]

    assert result["page_gap"] == 2


def test_duplicate_paragraph_rejected():

    paragraph = make_paragraph(1)

    with pytest.raises(ValueError):

        discover_cross_page_boundaries([
            paragraph,
            paragraph
        ])


def test_logical_paragraph_rejected():

    paragraph = make_paragraph(1)

    paragraph["page_numbers"] = [1, 2]

    with pytest.raises(ValueError):

        discover_cross_page_boundaries([
            paragraph
        ])


def test_empty_boundary_discovery():

    assert discover_cross_page_boundaries([]) == []


def test_resolved_context(boundary_pages):

    context = get_context(boundary_pages)

    assert context["context_status"] == "resolved"

    assert context["missing_components"] == []


def test_missing_page_context(boundary_pages):

    context = get_context(boundary_pages)

    registry = build_document_metadata_registry([
        boundary_pages[0]
    ])

    result = resolve_boundary_context(
        context["boundary"],
        registry
    )

    assert result["context_status"] == "unresolved"

    assert "next_page" in result["missing_components"]

    assert "next_paragraph" in result["missing_components"]


def test_no_structural_barriers(boundary_pages):

    result = extract_structural_boundary_features(
        get_context(boundary_pages)
    )

    assert result["intervening_heading"] is False

    assert result["intervening_table"] is False

    assert result["intervening_caption"] is False

    assert result["intervening_other_content"] is False


def test_intervening_heading(boundary_pages):

    boundary_pages[1]["headings"].append({
        "line_id": "heading1",

        "bbox": [50, 30, 200, 45]
    })

    result = extract_structural_boundary_features(
        get_context(boundary_pages)
    )

    assert result["intervening_heading"] is True

    assert result["heading_ids"] == ["heading1"]


def test_earlier_table_not_intervening(boundary_pages):

    boundary_pages[0]["tables"].append({
        "table_id": "earlier_table",

        "bbox": [60, 62, 330, 397]
    })

    result = extract_structural_boundary_features(
        get_context(boundary_pages)
    )

    assert result["intervening_table"] is False


def test_intervening_table(boundary_pages):

    boundary_pages[1]["tables"].append({
        "table_id": "intervening_table",

        "bbox": [50, 15, 340, 45]
    })

    result = extract_structural_boundary_features(
        get_context(boundary_pages)
    )

    assert result["intervening_table"] is True


def test_intervening_caption(boundary_pages):

    boundary_pages[0]["table_captions"].append({
        "line_id": "caption1",

        "bbox": [60, 555, 250, 565]
    })

    result = extract_structural_boundary_features(
        get_context(boundary_pages)
    )

    assert result["intervening_caption"] is True


def test_later_heading_not_intervening(boundary_pages):

    boundary_pages[1]["headings"].append({
        "line_id": "later_heading",

        "bbox": [50, 130, 180, 145]
    })

    result = extract_structural_boundary_features(
        get_context(boundary_pages)
    )

    assert result["intervening_heading"] is False


def test_missing_table_evidence(boundary_pages):

    boundary_pages[1]["tables"] = None

    result = extract_structural_boundary_features(
        get_context(boundary_pages)
    )

    assert result["intervening_table"] is None


def test_unresolved_span_barrier(boundary_pages):

    boundary_pages[0]["span_separation"][
        "ambiguous_spans"
    ].append({
        "span_id": "ambiguous1",

        "bbox": [50, 555, 250, 565]
    })

    result = extract_structural_boundary_features(
        get_context(boundary_pages)
    )

    assert result["intervening_other_content"] is True

    assert "ambiguous1" in result["other_content_ids"]
