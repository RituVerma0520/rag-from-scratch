
"""Tests for evidence-based paragraph continuation."""

from copy import deepcopy

import pytest

from src.ingestion.config import (
    StructureProcessingConfig
)

from src.ingestion.boundary_detector import (
    build_document_metadata_registry,
    discover_cross_page_boundaries
)

from src.ingestion.continuation_engine import (
    CONTINUATION_WEIGHTS,
    extract_linguistic_evidence,
    extract_geometric_evidence,
    calculate_continuation_score,
    decide_paragraph_continuation,
    evaluate_discovered_boundary,
    evaluate_discovered_boundaries,
    summarize_boundary_evaluations
)


@pytest.fixture
def positive_evidence():

    return {
        **{
            feature: True
            for feature in CONTINUATION_WEIGHTS
        },

        "context_resolved": True,

        "consecutive_pages": True,

        "empty_text": False,

        "section_conflict": False,

        "intervening_heading": False,

        "intervening_table": False,

        "intervening_caption": False,

        "intervening_other_content": False
    }


@pytest.fixture
def mineral_pages():

    previous = {
        "paragraph_id": "doc_p51_para0",

        "document_id": "doc",

        "page_number": 51,

        "page_numbers": [51],

        "paragraph_index": 0,

        "section_heading": "Minerals",

        "text": (
            "Many minerals are critical for enzyme"
        ),

        "bbox": [
            56.69, 471.97, 341.67, 552.89
        ],

        "font_size": 9.0
    }

    following = {
        "paragraph_id": "doc_p52_para0",

        "document_id": "doc",

        "page_number": 52,

        "page_numbers": [52],

        "paragraph_index": 0,

        "section_heading": None,

        "text": (
            "function, others are used to support health."
        ),

        "bbox": [
            56.69, 58.24, 341.67, 111.15
        ],

        "font_size": 9.0
    }

    pages = []

    for paragraph in (previous, following):

        pages.append({
            "document_id": "doc",

            "page_number": paragraph["page_number"],

            "page_width": 396,

            "page_height": 612,

            "paragraphs": [paragraph],

            "headings": [],

            "tables": [],

            "table_captions": [],

            "other_lines": [],

            "margin_lines": [],

            "span_separation": {
                "ambiguous_spans": [],
                "unavailable_spans": []
            }
        })

    # This table occurs before the previous paragraph.
    pages[0]["tables"].append({
        "table_id": "doc_p51_table0",

        "bbox": [60.34, 62.16, 330.94, 397.71]
    })

    # This heading occurs after the next paragraph.
    pages[1]["headings"].append({
        "line_id": "vitamins_heading",

        "bbox": [56.69, 130, 150, 145]
    })

    return pages


def make_boundary_and_registry(pages):

    paragraphs = [

        paragraph

        for page in pages

        for paragraph in page["paragraphs"]

    ]

    boundaries = discover_cross_page_boundaries(
        paragraphs
    )

    registry = build_document_metadata_registry(
        pages
    )

    return boundaries[0], registry


def test_total_evidence_weight():

    assert sum(
        CONTINUATION_WEIGHTS.values()
    ) == 100


@pytest.mark.parametrize(
    "text,expected",
    [
        ("critical for enzyme", True),

        ("important nutrients.", False),

        ("important functions?", False),

        ('important functions."', False),

        ("such as:", True)
    ]
)
def test_previous_text_completeness(
    text,
    expected
):

    evidence = extract_linguistic_evidence(
        {"text": text},

        {"text": "function continues"}
    )

    assert evidence["previous_incomplete"] is expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("function continues", True),

        ("Minerals are essential", False),

        ('"function continues', True)
    ]
)
def test_lowercase_continuation(
    text,
    expected
):

    evidence = extract_linguistic_evidence(
        {"text": "previous text"},

        {"text": text}
    )

    assert evidence["next_starts_lowercase"] is expected


def test_section_conflict():

    evidence = extract_linguistic_evidence(
        {
            "text": "Previous text",
            "section_heading": "Minerals"
        },

        {
            "text": "Following text",
            "section_heading": "Vitamins"
        }
    )

    assert evidence["section_conflict"]


def test_unknown_section_not_conflict():

    evidence = extract_linguistic_evidence(
        {
            "text": "Previous text",
            "section_heading": "Minerals"
        },

        {
            "text": "following text",
            "section_heading": None
        }
    )

    assert not evidence["section_conflict"]


def test_perfect_score(positive_evidence):

    result = calculate_continuation_score(
        positive_evidence
    )

    assert result["continuation_score"] == 100

    assert result["evidence_coverage_pct"] == 100


def test_negative_linguistic_evidence(
    positive_evidence
):

    positive_evidence["previous_incomplete"] = False

    positive_evidence["next_starts_lowercase"] = False

    result = calculate_continuation_score(
        positive_evidence
    )

    assert result["continuation_score"] == 55

    assert result["evidence_coverage_pct"] == 100


def test_missing_evidence_normalization():

    evidence = {
        "previous_incomplete": True
    }

    result = calculate_continuation_score(
        evidence
    )

    assert result["continuation_score"] == 100

    assert result["evidence_coverage_pct"] == 25


def test_no_evidence():

    result = calculate_continuation_score({})

    assert result["continuation_score"] is None

    assert result["evidence_coverage_pct"] == 0


def test_invalid_evidence_type():

    with pytest.raises(ValueError):

        calculate_continuation_score({
            "previous_incomplete": "true"
        })


def test_merge_decision(positive_evidence):

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["decision"] == "merge"


def test_section_conflict_overrides_score(
    positive_evidence
):

    positive_evidence["section_conflict"] = True

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["continuation_score"] == 100

    assert result["decision"] == "keep_separate"


def test_heading_overrides_score(
    positive_evidence
):

    positive_evidence["intervening_heading"] = True

    positive_evidence["no_intervening_heading"] = False

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["continuation_score"] == 95

    assert result["decision"] == "keep_separate"


def test_table_requires_review(
    positive_evidence
):

    positive_evidence["intervening_table"] = True

    positive_evidence["no_intervening_table"] = False

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["continuation_score"] == 95

    assert result["decision"] == "needs_review"


def test_caption_requires_review(
    positive_evidence
):

    positive_evidence["intervening_caption"] = True

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["decision"] == "needs_review"


def test_nonconsecutive_pages_rejected(
    positive_evidence
):

    positive_evidence["consecutive_pages"] = False

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["decision"] == "keep_separate"


def test_empty_text_rejected(
    positive_evidence
):

    positive_evidence["empty_text"] = True

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["decision"] == "keep_separate"


def test_unresolved_context_requires_review():

    result = decide_paragraph_continuation({
        "context_resolved": False
    })

    assert result["decision"] == "needs_review"


def test_low_coverage_requires_review(
    positive_evidence
):

    for feature in CONTINUATION_WEIGHTS:

        positive_evidence[feature] = None

    positive_evidence["previous_incomplete"] = True

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["continuation_score"] == 100

    assert result["evidence_coverage_pct"] == 25

    assert result["decision"] == "needs_review"


def test_missing_required_merge_evidence(
    positive_evidence
):

    positive_evidence["font_compatible"] = None

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["continuation_score"] == 100

    assert result["evidence_coverage_pct"] == 90

    assert result["decision"] == "needs_review"


def test_middle_score_requires_review(
    positive_evidence
):

    positive_evidence["previous_incomplete"] = False

    positive_evidence["next_starts_lowercase"] = False

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["continuation_score"] == 55

    assert result["decision"] == "needs_review"


def test_low_score_keeps_separate(
    positive_evidence
):

    for feature in CONTINUATION_WEIGHTS:

        positive_evidence[feature] = False

    result = decide_paragraph_continuation(
        positive_evidence
    )

    assert result["continuation_score"] == 0

    assert result["decision"] == "keep_separate"


def test_custom_merge_threshold(
    positive_evidence
):

    positive_evidence["font_compatible"] = False

    config = StructureProcessingConfig(
        merge_threshold=95
    )

    result = decide_paragraph_continuation(
        positive_evidence,
        config=config
    )

    assert result["continuation_score"] == 90

    assert result["decision"] == "needs_review"


def test_integrated_mineral_evaluation(
    mineral_pages
):

    boundary, registry = make_boundary_and_registry(
        mineral_pages
    )

    result = evaluate_discovered_boundary(
        boundary,
        registry
    )

    assert result["context_status"] == "resolved"

    assert result["continuation_score"] == 100

    assert result["evidence_coverage_pct"] == 100

    assert result["decision"] == "merge"


def test_missing_page_evaluation(
    mineral_pages
):

    boundary, registry = make_boundary_and_registry(
        mineral_pages
    )

    registry.pop(("doc", 52))

    result = evaluate_discovered_boundary(
        boundary,
        registry
    )

    assert result["context_status"] == "unresolved"

    assert result["decision"] == "needs_review"


def test_missing_geometry_evaluation(
    mineral_pages
):

    mineral_pages[1]["page_width"] = None

    boundary, registry = make_boundary_and_registry(
        mineral_pages
    )

    result = evaluate_discovered_boundary(
        boundary,
        registry
    )

    assert result["evidence"]["left_aligned"] is None

    assert result["decision"] == "needs_review"


def test_missing_structural_evidence(
    mineral_pages
):

    mineral_pages[1]["tables"] = None

    boundary, registry = make_boundary_and_registry(
        mineral_pages
    )

    result = evaluate_discovered_boundary(
        boundary,
        registry
    )

    assert result["evidence"]["intervening_table"] is None

    assert result["evidence"]["no_intervening_table"] is None

    assert result["decision"] == "needs_review"


def test_batch_evaluation(mineral_pages):

    boundary, registry = make_boundary_and_registry(
        mineral_pages
    )

    results = evaluate_discovered_boundaries(
        [boundary],
        registry
    )

    assert len(results) == 1

    assert results[0]["decision"] == "merge"


def test_summary_statistics(mineral_pages):

    boundary, registry = make_boundary_and_registry(
        mineral_pages
    )

    results = evaluate_discovered_boundaries(
        [boundary],
        registry
    )

    summary = summarize_boundary_evaluations(
        results
    )

    assert summary["total_boundaries"] == 1

    assert summary["merge_count"] == 1

    assert summary["keep_separate_count"] == 0

    assert summary["needs_review_count"] == 0

    assert summary["average_score"] == 100


def test_empty_summary():

    result = summarize_boundary_evaluations([])

    assert result["total_boundaries"] == 0

    assert result["average_score"] is None


def test_evaluation_no_mutation(mineral_pages):

    boundary, registry = make_boundary_and_registry(
        mineral_pages
    )

    original = deepcopy(registry)

    evaluate_discovered_boundary(
        boundary,
        registry
    )

    assert registry == original
