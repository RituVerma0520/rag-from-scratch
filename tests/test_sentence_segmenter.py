
"""Tests for sentence segmentation and source attribution."""

from copy import deepcopy

import pytest

from src.chunking.sentence_segmenter import (
    find_sentence_spans,
    intersect_offsets,
    segment_logical_paragraph,
    segment_document_paragraphs,
    validate_sentence_conservation
)


def make_logical_paragraph(parts):
    """Create a synthetic paragraph spanning multiple pages."""

    text = " ".join(parts)

    source_segments = []

    line_segments = []

    separators = []

    cursor = 0

    for index, part in enumerate(parts):

        page = index + 1

        if index > 0:

            separators.append({
                "start_offset": cursor,

                "end_offset": cursor + 1,

                "text": " ",

                "type": "cross_page_separator"
            })

            cursor += 1

        start = cursor

        end = start + len(part)

        paragraph_id = f"doc_p{page}_para0"

        line_id = f"doc_p{page}_line0"

        span_id = f"doc_p{page}_span0"

        bbox = [50, 100, 340, 120]

        source_segments.append({
            "paragraph_id": paragraph_id,

            "page_number": page,

            "start_offset": start,

            "end_offset": end,

            "bbox": bbox,

            "source_line_ids": [line_id],

            "source_span_ids": [span_id]
        })

        line_segments.append({
            "visual_line_id": line_id,

            "page_number": page,

            "start_offset": start,

            "end_offset": end,

            "bbox": bbox,

            "source_line_ids": [line_id],

            "source_span_ids": [span_id]
        })

        cursor = end

    return {
        "logical_paragraph_id": (
            "doc_p1_para0__logical"
        ),

        "document_id": "doc",

        "source": "test.pdf",

        "section_heading": "Minerals",

        "text": text,

        "source_segments": source_segments,

        "line_source_segments": line_segments,

        "separator_segments": separators
    }


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Iron is essential. Calcium is important.",
            ["Iron is essential.", "Calcium is important."]
        ),
        (
            "Dr. Smith measured 3.5 mg. Results were recorded.",
            [
                "Dr. Smith measured 3.5 mg.",
                "Results were recorded."
            ]
        ),
        (
            "See Fig. 2. Results are shown below.",
            [
                "See Fig. 2.",
                "Results are shown below."
            ]
        ),
        (
            "For example, e.g. iron. Calcium is another.",
            [
                "For example, e.g. iron.",
                "Calcium is another."
            ]
        ),
        (
            "J. Smith conducted the study.",
            ["J. Smith conducted the study."]
        ),
        (
            'She said "Iron is essential." Results followed.',
            [
                'She said "Iron is essential."',
                "Results followed."
            ]
        ),
        (
            "Is iron important? Yes!",
            ["Is iron important?", "Yes!"]
        ),
        (
            "A sentence without punctuation",
            ["A sentence without punctuation"]
        ),
        (
            "  Iron is essential.  ",
            ["Iron is essential."]
        ),
        (
            "   ",
            []
        ),
        (
            "",
            []
        )
    ]
)
def test_sentence_boundaries(text, expected):

    spans = find_sentence_spans(text)

    assert [
        span["text"]
        for span in spans
    ] == expected

    for span in spans:

        assert text[
            span["start_offset"]:
            span["end_offset"]
        ] == span["text"]


def test_repeated_sentence_offsets():

    text = "Iron is essential. Iron is essential."

    spans = find_sentence_spans(text)

    assert spans[0]["start_offset"] == 0

    assert spans[1]["start_offset"] == 19

    assert spans[1]["end_offset"] == 37


def test_offset_intersection():

    assert intersect_offsets(
        10, 20, 15, 25
    ) == (15, 20)


def test_nonintersecting_offsets():

    assert intersect_offsets(
        0, 10, 10, 20
    ) is None


def test_cross_page_sentence():

    paragraph = make_logical_paragraph([
        "Minerals support important",
        "functions in the body."
    ])

    sentences = segment_logical_paragraph(
        paragraph
    )

    assert len(sentences) == 1

    sentence = sentences[0]

    assert sentence["page_numbers"] == [1, 2]

    assert sentence["is_cross_page"]

    assert len(sentence["source_segments"]) == 2

    assert len(sentence["separator_segments"]) == 1

    assert len(sentence["page_bboxes"]) == 2


def test_sentence_local_offsets():

    paragraph = make_logical_paragraph([
        "Minerals support important",
        "functions in the body."
    ])

    sentence = segment_logical_paragraph(
        paragraph
    )[0]

    for segment in sentence["source_segments"]:

        assert sentence["text"][
            segment["sentence_start_offset"]:
            segment["sentence_end_offset"]
        ] == segment["text"]


def test_page_attribution_is_sentence_specific():

    paragraph = make_logical_paragraph([
        "Iron is essential.",
        "Calcium supports bones."
    ])

    sentences = segment_logical_paragraph(
        paragraph
    )

    assert sentences[0]["page_numbers"] == [1]

    assert sentences[1]["page_numbers"] == [2]

    assert not sentences[0]["is_cross_page"]


def test_sentence_conservation():

    paragraph = make_logical_paragraph([
        "Iron is essential. Minerals support",
        "important bodily functions."
    ])

    sentences = segment_logical_paragraph(
        paragraph
    )

    result = validate_sentence_conservation(
        paragraph,
        sentences
    )

    assert result["passed"]

    assert result["sentence_count"] == 2


def test_corrupted_sentence_detected():

    paragraph = make_logical_paragraph([
        "Iron is essential."
    ])

    sentences = segment_logical_paragraph(
        paragraph
    )

    sentences[0]["text"] = "Changed text"

    assert not validate_sentence_conservation(
        paragraph,
        sentences
    )["passed"]


def test_missing_sentence_detected():

    paragraph = make_logical_paragraph([
        "Iron is essential. Calcium is important."
    ])

    sentences = segment_logical_paragraph(
        paragraph
    )

    assert not validate_sentence_conservation(
        paragraph,
        sentences[:1]
    )["passed"]


def test_missing_source_detected():

    paragraph = make_logical_paragraph([
        "Iron supports",
        "oxygen transport."
    ])

    sentences = segment_logical_paragraph(
        paragraph
    )

    sentences[0]["source_segments"].pop()

    assert not validate_sentence_conservation(
        paragraph,
        sentences
    )["passed"]


def test_duplicate_logical_paragraph():

    paragraph = make_logical_paragraph([
        "Iron is essential."
    ])

    with pytest.raises(ValueError):

        segment_document_paragraphs([
            paragraph,
            paragraph
        ])


def test_empty_document():

    assert segment_document_paragraphs([]) == []


def test_no_input_mutation():

    paragraph = make_logical_paragraph([
        "Iron supports",
        "oxygen transport."
    ])

    original = deepcopy(paragraph)

    segment_logical_paragraph(paragraph)

    assert paragraph == original
