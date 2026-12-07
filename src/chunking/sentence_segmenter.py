
"""Offset-preserving sentence segmentation and source mapping."""

import re

from collections import Counter
from copy import deepcopy


SENTENCE_END_PATTERN = re.compile(
    r"""[.!?…]+["'”’)\]]*(?=\s|$)"""
)


COMMON_ABBREVIATIONS = {
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "prof.",
    "sr.",
    "jr.",
    "fig.",
    "figs.",
    "ref.",
    "refs.",
    "eq.",
    "eqs.",
    "no.",
    "vol.",
    "pp.",
    "e.g.",
    "i.e.",
    "vs.",
    "al."
}


def is_protected_period(
    text: str,
    punctuation_start: int,
    punctuation_end: int
) -> bool:
    """Identify periods that are unlikely to end a sentence."""

    punctuation = text[
        punctuation_start:punctuation_end
    ]

    if punctuation != ".":
        return False

    prefix = text[:punctuation_end]

    suffix = text[punctuation_end:].lstrip()

    if not suffix:
        return False

    token_match = re.search(
        r"[A-Za-z.]+$",
        prefix
    )

    if token_match is None:
        return False

    token = token_match.group()

    if token.casefold() in COMMON_ABBREVIATIONS:
        return True

    # Protect single-letter initials.
    # Example: J. Smith
    if re.fullmatch(r"[A-Z]\.", token):
        return True

    # Protect dotted initialisms.
    # Example: U.S. Department
    if re.fullmatch(
        r"(?:[A-Za-z]\.){2,}",
        token
    ):

        return True

    return False


def find_sentence_spans(
    text: str
) -> list[dict]:
    """Find sentence boundaries without modifying the source text."""

    if not isinstance(text, str):

        raise TypeError(
            "Sentence segmentation requires a string"
        )

    spans = []

    cursor = 0

    def append_span(start, end):

        # Exclude surrounding whitespace from the sentence
        # while preserving offsets into the original text.
        while (
            start < end
            and text[start].isspace()
        ):

            start += 1

        while (
            end > start
            and text[end - 1].isspace()
        ):

            end -= 1

        if start >= end:
            return

        spans.append({
            "sentence_index": len(spans),

            "start_offset": start,

            "end_offset": end,

            "text": text[start:end]
        })

    for match in SENTENCE_END_PATTERN.finditer(text):

        punctuation_start = match.start()

        punctuation_end = match.start() + 1

        if (
            text[match.start():match.end()] == "."
            and is_protected_period(
                text,
                punctuation_start,
                punctuation_end
            )
        ):

            continue

        append_span(
            cursor,
            match.end()
        )

        cursor = match.end()

    # Preserve text without terminal punctuation.
    append_span(
        cursor,
        len(text)
    )

    return spans


def intersect_offsets(
    first_start: int,
    first_end: int,
    second_start: int,
    second_end: int
) -> tuple[int, int] | None:
    """Return the intersection of two half-open text intervals."""

    start = max(
        first_start,
        second_start
    )

    end = min(
        first_end,
        second_end
    )

    if start >= end:
        return None

    return start, end


def map_sentence_source_segments(
    paragraph: dict,
    sentence_start: int,
    sentence_end: int
) -> list[dict]:
    """Map a sentence to its original physical paragraph segments."""

    mapped_segments = []

    for segment in paragraph["source_segments"]:

        overlap = intersect_offsets(
            sentence_start,
            sentence_end,
            segment["start_offset"],
            segment["end_offset"]
        )

        if overlap is None:
            continue

        overlap_start, overlap_end = overlap

        mapped = deepcopy(segment)

        mapped.update({
            "paragraph_start_offset": overlap_start,

            "paragraph_end_offset": overlap_end,

            "physical_start_offset": (
                overlap_start
                - segment["start_offset"]
            ),

            "physical_end_offset": (
                overlap_end
                - segment["start_offset"]
            ),

            "sentence_start_offset": (
                overlap_start - sentence_start
            ),

            "sentence_end_offset": (
                overlap_end - sentence_start
            ),

            "text": paragraph["text"][
                overlap_start:overlap_end
            ]
        })

        mapped_segments.append(mapped)

    return mapped_segments


def map_sentence_line_segments(
    paragraph: dict,
    sentence_start: int,
    sentence_end: int
) -> list[dict]:
    """Find source lines intersecting the sentence."""

    mapped_lines = []

    for segment in paragraph["line_source_segments"]:

        overlap = intersect_offsets(
            sentence_start,
            sentence_end,
            segment["start_offset"],
            segment["end_offset"]
        )

        if overlap is None:
            continue

        overlap_start, overlap_end = overlap

        mapped = deepcopy(segment)

        mapped.update({
            "paragraph_start_offset": overlap_start,

            "paragraph_end_offset": overlap_end,

            "sentence_start_offset": (
                overlap_start - sentence_start
            ),

            "sentence_end_offset": (
                overlap_end - sentence_start
            ),

            "text": paragraph["text"][
                overlap_start:overlap_end
            ]
        })

        mapped_lines.append(mapped)

    return mapped_lines


def build_sentence_page_bboxes(
    line_segments: list[dict],
    source_segments: list[dict]
) -> list[dict]:
    """Build sentence geometry using page-local line bounding boxes."""

    boxes_by_page = {}

    geometry_sources = {}

    for segment in line_segments:

        bbox = segment.get("bbox")

        if bbox is None:
            continue

        page_number = segment["page_number"]

        boxes_by_page.setdefault(
            page_number,
            []
        ).append(bbox)

        geometry_sources[page_number] = "line"

    # Fall back to paragraph geometry only when
    # line geometry is unavailable on a source page.
    for segment in source_segments:

        page_number = segment["page_number"]

        if geometry_sources.get(page_number) == "line":
            continue

        bbox = segment.get("bbox")

        if bbox is not None:

            boxes_by_page.setdefault(
                page_number,
                []
            ).append(bbox)

            geometry_sources[page_number] = (
                "paragraph_fallback"
            )

    result = []

    for page_number, boxes in sorted(
        boxes_by_page.items()
    ):

        union_bbox = [
            min(box[0] for box in boxes),

            min(box[1] for box in boxes),

            max(box[2] for box in boxes),

            max(box[3] for box in boxes)
        ]

        result.append({
            "page_number": page_number,

            "bbox": union_bbox,

            "geometry_source": geometry_sources[
                page_number
            ]
        })

    return result


def map_sentence_separators(
    paragraph: dict,
    sentence_start: int,
    sentence_end: int
) -> list[dict]:
    """Preserve inserted characters inside a sentence."""

    mapped = []

    for separator in paragraph["separator_segments"]:

        overlap = intersect_offsets(
            sentence_start,
            sentence_end,
            separator["start_offset"],
            separator["end_offset"]
        )

        if overlap is None:
            continue

        start, end = overlap

        mapped.append({
            "paragraph_start_offset": start,

            "paragraph_end_offset": end,

            "sentence_start_offset": (
                start - sentence_start
            ),

            "sentence_end_offset": (
                end - sentence_start
            ),

            "text": paragraph["text"][start:end],

            "type": separator["type"]
        })

    return mapped


def build_sentence_record(
    paragraph: dict,
    sentence_span: dict
) -> dict:
    """Create a provenance-aware sentence record."""

    logical_paragraph_id = paragraph[
        "logical_paragraph_id"
    ]

    sentence_index = sentence_span[
        "sentence_index"
    ]

    start = sentence_span["start_offset"]

    end = sentence_span["end_offset"]

    sentence_text = sentence_span["text"]

    if paragraph["text"][start:end] != sentence_text:

        raise ValueError(
            "Sentence text does not match source offsets"
        )

    source_segments = map_sentence_source_segments(
        paragraph,
        start,
        end
    )

    line_segments = map_sentence_line_segments(
        paragraph,
        start,
        end
    )

    separator_segments = map_sentence_separators(
        paragraph,
        start,
        end
    )

    if not source_segments:

        raise ValueError(
            "Sentence has no physical source attribution"
        )

    page_numbers = sorted({
        segment["page_number"]
        for segment in source_segments
    })

    source_paragraph_ids = list(dict.fromkeys(

        segment["paragraph_id"]

        for segment in source_segments
    ))

    source_line_ids = list(dict.fromkeys(

        line_id

        for segment in line_segments

        for line_id in segment["source_line_ids"]
    ))

    source_span_ids = list(dict.fromkeys(

        span_id

        for segment in line_segments

        for span_id in segment["source_span_ids"]
    ))

    return {
        "sentence_id": (
            f"{logical_paragraph_id}"
            f"_sentence{sentence_index}"
        ),

        "sentence_index": sentence_index,

        "record_type": "sentence",

        "document_id": paragraph["document_id"],

        "source": paragraph["source"],

        "logical_paragraph_id": logical_paragraph_id,

        "section_heading": paragraph.get(
            "section_heading"
        ),

        "section_heading_source": paragraph.get(
            "section_heading_source"
        ),

        "text": sentence_text,

        "character_count": len(sentence_text),

        "word_count": len(sentence_text.split()),

        "paragraph_start_offset": start,

        "paragraph_end_offset": end,

        "page_numbers": page_numbers,

        "start_page_number": page_numbers[0],

        "end_page_number": page_numbers[-1],

        "is_cross_page": len(page_numbers) > 1,

        "source_paragraph_ids": source_paragraph_ids,

        "source_line_ids": source_line_ids,

        "source_span_ids": source_span_ids,

        "source_segments": source_segments,

        "line_source_segments": line_segments,

        "separator_segments": separator_segments,

        "page_bboxes": build_sentence_page_bboxes(
            line_segments,
            source_segments
        )
    }


def segment_logical_paragraph(
    paragraph: dict
) -> list[dict]:
    """Segment one logical paragraph into sentence records."""

    spans = find_sentence_spans(
        paragraph["text"]
    )

    return [
        build_sentence_record(
            paragraph,
            span
        )

        for span in spans
    ]


def segment_document_paragraphs(
    logical_paragraphs: list[dict]
) -> list[dict]:
    """Segment logical paragraphs in their existing document order."""

    sentences = []

    seen_paragraph_ids = set()

    for paragraph in logical_paragraphs:

        paragraph_id = paragraph[
            "logical_paragraph_id"
        ]

        if paragraph_id in seen_paragraph_ids:

            raise ValueError(
                f"Duplicate logical paragraph: {paragraph_id}"
            )

        seen_paragraph_ids.add(paragraph_id)

        sentences.extend(
            segment_logical_paragraph(paragraph)
        )

    return sentences


def validate_sentence_conservation(
    paragraph: dict,
    sentences: list[dict]
) -> dict:
    """Validate sentence text, offsets and physical source coverage."""

    original_text = paragraph["text"]

    errors = []

    whitespace_gaps = []

    cursor = 0

    sentence_ids = Counter()

    covered_characters = 0

    for sentence in sentences:

        sentence_id = sentence["sentence_id"]

        sentence_ids[sentence_id] += 1

        start = sentence["paragraph_start_offset"]

        end = sentence["paragraph_end_offset"]

        if sentence["logical_paragraph_id"] != (
            paragraph["logical_paragraph_id"]
        ):

            errors.append(
                "Sentence belongs to another paragraph"
            )

        if not (
            0 <= start < end <= len(original_text)
        ):

            errors.append(
                f"Invalid sentence offsets: {sentence_id}"
            )

            continue

        if start < cursor:

            errors.append(
                f"Overlapping sentences: {sentence_id}"
            )

        elif start > cursor:

            gap = original_text[cursor:start]

            if not gap.isspace():

                errors.append(
                    f"Non-whitespace text missing: {gap!r}"
                )

            whitespace_gaps.append({
                "start_offset": cursor,

                "end_offset": start,

                "text": gap
            })

        if sentence["text"] != original_text[start:end]:

            errors.append(
                f"Sentence text mismatch: {sentence_id}"
            )

        intervals = []

        source_parts = (

            sentence["source_segments"]

            + sentence["separator_segments"]

        )

        for part in source_parts:

            local_start = part[
                "sentence_start_offset"
            ]

            local_end = part[
                "sentence_end_offset"
            ]

            if not (
                0 <= local_start < local_end
                <= len(sentence["text"])
            ):

                errors.append(
                    f"Invalid source interval: {sentence_id}"
                )

                continue

            if part["text"] != sentence["text"][
                local_start:local_end
            ]:

                errors.append(
                    f"Source text mismatch: {sentence_id}"
                )

            intervals.append(
                (local_start, local_end)
            )

        source_cursor = 0

        for local_start, local_end in sorted(intervals):

            if local_start != source_cursor:

                errors.append(
                    f"Source coverage gap or overlap: "
                    f"{sentence_id}"
                )

            source_cursor = max(
                source_cursor,
                local_end
            )

        if source_cursor != len(sentence["text"]):

            errors.append(
                f"Incomplete source coverage: {sentence_id}"
            )

        covered_characters += end - start

        cursor = max(cursor, end)

    if cursor < len(original_text):

        gap = original_text[cursor:]

        if not gap.isspace():

            errors.append(
                "Trailing non-whitespace text missing"
            )

        whitespace_gaps.append({
            "start_offset": cursor,

            "end_offset": len(original_text),

            "text": gap
        })

    if any(
        count != 1
        for count in sentence_ids.values()
    ):

        errors.append("Duplicate sentence identities")

    gap_character_count = sum(

        gap["end_offset"] - gap["start_offset"]

        for gap in whitespace_gaps
    )

    character_count_valid = (

        covered_characters + gap_character_count

        == len(original_text)
    )

    return {
        "passed": (
            not errors
            and character_count_valid
        ),

        "sentence_count": len(sentences),

        "original_character_count": len(original_text),

        "sentence_character_count": covered_characters,

        "whitespace_gap_character_count": (
            gap_character_count
        ),

        "character_count_valid": (
            character_count_valid
        ),

        "whitespace_gaps": whitespace_gaps,

        "errors": errors
    }
