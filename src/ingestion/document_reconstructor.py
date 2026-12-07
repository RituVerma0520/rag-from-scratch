
"""Reconstruct logical paragraphs across physical PDF pages."""

from collections import Counter
from copy import deepcopy

from src.ingestion.line_reconstructor import (
    union_bounding_boxes
)


def collect_document_paragraphs(
    page_records: list[dict]
) -> list[dict]:
    """Collect physical paragraphs in deterministic document order."""

    ordered_pages = sorted(
        page_records,
        key=lambda page: (
            page["document_id"],
            page["page_number"]
        )
    )

    paragraphs = []

    seen_pages = set()

    seen_paragraph_ids = set()

    for page in ordered_pages:

        page_key = (
            page["document_id"],
            page["page_number"]
        )

        if page_key in seen_pages:

            raise ValueError(
                f"Duplicate page record: {page_key}"
            )

        seen_pages.add(page_key)

        page_paragraphs = page.get("paragraphs")

        if page_paragraphs is None:

            raise ValueError(
                f"Paragraphs unavailable: {page_key}"
            )

        ordered_paragraphs = sorted(
            page_paragraphs,
            key=lambda paragraph: paragraph["paragraph_index"]
        )

        seen_indices = set()

        for paragraph in ordered_paragraphs:

            paragraph_id = paragraph["paragraph_id"]

            paragraph_index = paragraph["paragraph_index"]

            if paragraph_id in seen_paragraph_ids:

                raise ValueError(
                    f"Duplicate paragraph ID: {paragraph_id}"
                )

            if paragraph_index in seen_indices:

                raise ValueError(
                    f"Duplicate paragraph index: {page_key}"
                )

            if paragraph["document_id"] != page["document_id"]:

                raise ValueError(
                    "Paragraph document identity mismatch"
                )

            if paragraph["page_numbers"] != [
                page["page_number"]
            ]:

                raise ValueError(
                    "Invalid physical paragraph page metadata"
                )

            if paragraph["page_number"] != page["page_number"]:

                raise ValueError(
                    "Paragraph page number mismatch"
                )

            seen_paragraph_ids.add(paragraph_id)

            seen_indices.add(paragraph_index)

            paragraphs.append(
                deepcopy(paragraph)
            )

    return paragraphs


def build_reconstruction_decision_map(
    evaluations: list[dict]
) -> dict:
    """Index evaluated boundaries by original paragraph identities."""

    decision_map = {}

    valid_decisions = {
        "merge",
        "keep_separate",
        "needs_review"
    }

    for evaluation in evaluations:

        decision = evaluation["decision"]

        if decision not in valid_decisions:

            raise ValueError(
                f"Unsupported decision: {decision}"
            )

        key = (
            evaluation["previous_paragraph_id"],
            evaluation["next_paragraph_id"]
        )

        if key[0] == key[1]:

            raise ValueError(
                "A paragraph cannot merge with itself"
            )

        if key in decision_map:

            raise ValueError(
                f"Duplicate boundary decision: {key}"
            )

        if decision == "merge":

            if evaluation["context_status"] != "resolved":

                raise ValueError(
                    "Cannot merge unresolved boundary context"
                )

            if (
                evaluation["next_page_number"]
                - evaluation["previous_page_number"]
                != 1
            ):

                raise ValueError(
                    "Cannot merge nonconsecutive pages"
                )

        decision_map[key] = deepcopy(
            evaluation
        )

    return decision_map


def initialize_logical_paragraph(
    paragraph: dict
) -> dict:
    """Create a logical record from one physical paragraph."""

    logical = deepcopy(paragraph)

    paragraph_id = paragraph["paragraph_id"]

    page_number = paragraph["page_number"]

    text = paragraph["text"]

    if not text.strip():

        raise ValueError(
            "Cannot initialize an empty logical paragraph"
        )

    if paragraph["page_numbers"] != [page_number]:

        raise ValueError(
            "Expected a single-page physical paragraph"
        )

    logical.update({

        "logical_paragraph_id": (
            f"{paragraph_id}__logical"
        ),

        "record_type": "logical_paragraph",

        "source_paragraph_ids": [
            paragraph_id
        ],

        "source_paragraph_count": 1,

        "page_numbers": [page_number],

        "start_page_number": page_number,

        "end_page_number": page_number,

        "page_bboxes": [
            {
                "page_number": page_number,
                "bbox": deepcopy(
                    paragraph["bbox"]
                )
            }
        ],

        "source_segments": [
            {
                "paragraph_id": paragraph_id,

                "page_number": page_number,

                "start_offset": 0,

                "end_offset": len(text),

                "bbox": deepcopy(
                    paragraph["bbox"]
                ),

                "source_line_ids": deepcopy(
                    paragraph["source_line_ids"]
                ),

                "source_span_ids": deepcopy(
                    paragraph["source_span_ids"]
                )
            }
        ],

        "separator_segments": [],

        "merge_history": [],

        "merge_count": 0,

        "is_cross_page": False,

        "character_count": len(text),

        "word_count": len(text.split())
    })

    return logical


def merge_paragraph_records(
    previous: dict,
    following: dict,
    decision_result: dict
) -> dict:
    """Merge adjacent logical paragraphs with source conservation."""

    if decision_result["decision"] != "merge":

        raise ValueError(
            "A merge decision is required"
        )

    if decision_result["context_status"] != "resolved":

        raise ValueError(
            "Merge context is unresolved"
        )

    if previous["document_id"] != following["document_id"]:

        raise ValueError(
            "Cannot merge different documents"
        )

    if decision_result["document_id"] != previous["document_id"]:

        raise ValueError(
            "Decision document identity mismatch"
        )

    if (
        previous["end_page_number"] + 1
        != following["start_page_number"]
    ):

        raise ValueError(
            "Cannot merge nonconsecutive pages"
        )

    previous_source_id = previous[
        "source_paragraph_ids"
    ][-1]

    following_source_id = following[
        "source_paragraph_ids"
    ][0]

    if (
        decision_result["previous_paragraph_id"]
        != previous_source_id
        or
        decision_result["next_paragraph_id"]
        != following_source_id
    ):

        raise ValueError(
            "Boundary decision identity mismatch"
        )

    if (
        decision_result["previous_page_number"]
        != previous["end_page_number"]
        or
        decision_result["next_page_number"]
        != following["start_page_number"]
    ):

        raise ValueError(
            "Boundary decision page mismatch"
        )

    previous_heading = previous.get(
        "section_heading"
    )

    following_heading = following.get(
        "section_heading"
    )

    if (
        previous_heading
        and following_heading
        and previous_heading.strip().casefold()
        != following_heading.strip().casefold()
    ):

        raise ValueError(
            "Cannot merge conflicting section headings"
        )

    merged = deepcopy(previous)

    separator = " "

    previous_text = previous["text"]

    following_text = following["text"]

    offset_shift = (
        len(previous_text)
        + len(separator)
    )

    merged_text = (
        previous_text
        + separator
        + following_text
    )

    def shift_segments(
        segments,
        offset
    ):

        shifted = deepcopy(segments)

        for segment in shifted:

            segment["start_offset"] += offset

            segment["end_offset"] += offset

        return shifted

    merged_source_segments = (

        deepcopy(previous["source_segments"])

        + shift_segments(
            following["source_segments"],
            offset_shift
        )

    )

    merged_line_segments = (

        deepcopy(
            previous.get("line_source_segments", [])
        )

        + shift_segments(
            following.get("line_source_segments", []),
            offset_shift
        )

    )

    merged_separators = (

        deepcopy(previous["separator_segments"])

        + [
            {
                "start_offset": len(previous_text),

                "end_offset": offset_shift,

                "text": separator,

                "type": "cross_page_separator"
            }
        ]

        + shift_segments(
            following["separator_segments"],
            offset_shift
        )

    )

    source_paragraph_ids = (

        previous["source_paragraph_ids"]

        + following["source_paragraph_ids"]

    )

    source_line_ids = (

        previous["source_line_ids"]

        + following["source_line_ids"]

    )

    source_span_ids = (

        previous["source_span_ids"]

        + following["source_span_ids"]

    )

    visual_line_ids = (

        previous["visual_line_ids"]

        + following["visual_line_ids"]

    )

    for identities in (
        source_paragraph_ids,
        source_line_ids,
        source_span_ids,
        visual_line_ids
    ):

        if len(identities) != len(set(identities)):

            raise ValueError(
                "Duplicate source identity during merge"
            )

    page_numbers = (

        previous["page_numbers"]

        + following["page_numbers"]

    )

    page_bboxes = (

        deepcopy(previous["page_bboxes"])

        + deepcopy(following["page_bboxes"])

    )

    page_bbox_groups = {}

    for entry in page_bboxes:

        page_bbox_groups.setdefault(
            entry["page_number"],
            []
        ).append(entry["bbox"])

    merged_page_bboxes = [

        {
            "page_number": page_number,

            "bbox": union_bounding_boxes(
                boxes
            )
        }

        for page_number, boxes in sorted(
            page_bbox_groups.items()
        )

    ]

    previous_weight = len(
        previous_text.replace(" ", "")
    )

    following_weight = len(
        following_text.replace(" ", "")
    )

    combined_font_size = (

        previous["font_size"] * previous_weight

        + following["font_size"] * following_weight

    ) / (
        previous_weight + following_weight
    )

    merge_event = {
        "boundary_id": decision_result["boundary_id"],

        "previous_paragraph_id": previous_source_id,

        "next_paragraph_id": following_source_id,

        "continuation_score": (
            decision_result["continuation_score"]
        ),

        "evidence_coverage_pct": (
            decision_result["evidence_coverage_pct"]
        ),

        "decision_reasons": deepcopy(
            decision_result["decision_reasons"]
        )
    }

    merge_history = (

        deepcopy(previous["merge_history"])

        + [merge_event]

        + deepcopy(following["merge_history"])

    )

    merged.update({

        "text": merged_text,

        "character_count": len(merged_text),

        "word_count": len(merged_text.split()),

        "section_heading": (
            previous_heading or following_heading
        ),

        "page_numbers": page_numbers,

        "start_page_number": page_numbers[0],

        "end_page_number": page_numbers[-1],

        "page_bboxes": merged_page_bboxes,

        # No single bounding box represents multiple pages.
        "bbox": None,

        "font_size": combined_font_size,

        "source_paragraph_ids": source_paragraph_ids,

        "source_paragraph_count": len(
            source_paragraph_ids
        ),

        "source_line_ids": source_line_ids,

        "source_line_count": len(
            source_line_ids
        ),

        "source_span_ids": source_span_ids,

        "source_span_count": len(
            source_span_ids
        ),

        "visual_line_ids": visual_line_ids,

        "visual_line_count": len(
            visual_line_ids
        ),

        "source_segments": merged_source_segments,

        "line_source_segments": merged_line_segments,

        "separator_segments": merged_separators,

        "merge_history": merge_history,

        "merge_count": len(merge_history),

        "is_cross_page": True
    })

    return merged


def reconstruct_document_paragraphs(
    ordered_paragraphs: list[dict],
    boundary_decisions: dict
) -> dict:
    """Apply evaluated boundaries to physical paragraphs."""

    if not ordered_paragraphs:

        if boundary_decisions:

            raise ValueError(
                "Decisions supplied without paragraphs"
            )

        return {
            "logical_paragraphs": [],
            "reconstruction_log": [],
            "original_paragraph_count": 0,
            "logical_paragraph_count": 0,
            "merge_count": 0
        }

    paragraphs = sorted(
        ordered_paragraphs,
        key=lambda paragraph: (
            paragraph["document_id"],
            paragraph["page_number"],
            paragraph["paragraph_index"]
        )
    )

    original_ids = [
        paragraph["paragraph_id"]
        for paragraph in paragraphs
    ]

    if len(original_ids) != len(set(original_ids)):

        raise ValueError(
            "Duplicate physical paragraph IDs"
        )

    logical_paragraphs = []

    reconstruction_log = []

    consumed_decisions = set()

    current = initialize_logical_paragraph(
        paragraphs[0]
    )

    merge_count = 0

    for physical in paragraphs[1:]:

        following = initialize_logical_paragraph(
            physical
        )

        previous_id = current[
            "source_paragraph_ids"
        ][-1]

        following_id = following[
            "source_paragraph_ids"
        ][0]

        key = (
            previous_id,
            following_id
        )

        evaluation = boundary_decisions.get(
            key
        )

        if evaluation is None:

            logical_paragraphs.append(
                current
            )

            current = following

            reconstruction_log.append({
                "previous_paragraph_id": previous_id,
                "next_paragraph_id": following_id,
                "decision": "not_evaluated",
                "action": "preserved_separately"
            })

            continue

        consumed_decisions.add(key)

        if evaluation["decision"] == "merge":

            current = merge_paragraph_records(
                previous=current,
                following=following,
                decision_result=evaluation
            )

            merge_count += 1

            action = "merged"

        else:

            logical_paragraphs.append(
                current
            )

            current = following

            action = "preserved_separately"

        reconstruction_log.append({

            "boundary_id": evaluation["boundary_id"],

            "previous_paragraph_id": previous_id,

            "next_paragraph_id": following_id,

            "decision": evaluation["decision"],

            "action": action,

            "continuation_score": (
                evaluation["continuation_score"]
            ),

            "evidence_coverage_pct": (
                evaluation["evidence_coverage_pct"]
            ),

            "decision_reasons": deepcopy(
                evaluation["decision_reasons"]
            )
        })

    logical_paragraphs.append(current)

    unused_decisions = (

        set(boundary_decisions)

        - consumed_decisions

    )

    if unused_decisions:

        raise ValueError(
            f"Unused boundary decisions: {unused_decisions}"
        )

    expected_count = (
        len(paragraphs) - merge_count
    )

    if len(logical_paragraphs) != expected_count:

        raise RuntimeError(
            "Unexpected logical paragraph count"
        )

    return {
        "logical_paragraphs": logical_paragraphs,

        "reconstruction_log": reconstruction_log,

        "original_paragraph_count": len(
            paragraphs
        ),

        "logical_paragraph_count": len(
            logical_paragraphs
        ),

        "merge_count": merge_count
    }


def inherit_document_sections(
    page_records: list[dict]
) -> list[dict]:
    """Propagate section context across consecutive physical pages."""

    pages = deepcopy(page_records)

    pages.sort(
        key=lambda page: (
            page["document_id"],
            page["page_number"]
        )
    )

    active_heading = None

    heading_source_page = None

    previous_document_id = None

    previous_page_number = None

    seen_pages = set()

    for page in pages:

        document_id = page["document_id"]

        page_number = page["page_number"]

        key = (
            document_id,
            page_number
        )

        if key in seen_pages:

            raise ValueError(
                f"Duplicate page record: {key}"
            )

        seen_pages.add(key)

        if (

            document_id != previous_document_id

            or previous_page_number is None

            or page_number != previous_page_number + 1

        ):

            active_heading = None

            heading_source_page = None

        paragraphs = page.get("paragraphs")

        headings = page.get("headings")

        if paragraphs is None or headings is None:

            active_heading = None

            heading_source_page = None

            previous_document_id = document_id

            previous_page_number = page_number

            continue

        inherited_heading = active_heading

        inherited_source_page = heading_source_page

        ordered_headings = sorted(
            headings,
            key=lambda heading: heading["bbox"][1]
        )

        for paragraph in paragraphs:

            observed_heading = paragraph.get(
                "observed_section_heading",
                paragraph.get("section_heading")
            )

            paragraph["observed_section_heading"] = (
                observed_heading
            )

            if observed_heading:

                paragraph["section_heading"] = (
                    observed_heading
                )

                paragraph["section_heading_source"] = (
                    "observed"
                )

                paragraph["section_heading_source_page"] = (
                    page_number
                )

                continue

            preceding_headings = [

                heading

                for heading in ordered_headings

                if heading["bbox"][3]
                <= paragraph["bbox"][1]

            ]

            if preceding_headings:

                nearest_heading = preceding_headings[-1]

                paragraph["section_heading"] = (
                    nearest_heading["heading_text"]
                )

                paragraph["section_heading_source"] = (
                    "same_page_geometry"
                )

                paragraph["section_heading_source_page"] = (
                    page_number
                )

            elif inherited_heading:

                paragraph["section_heading"] = (
                    inherited_heading
                )

                paragraph["section_heading_source"] = (
                    "inherited"
                )

                paragraph["section_heading_source_page"] = (
                    inherited_source_page
                )

            else:

                paragraph["section_heading"] = None

                paragraph["section_heading_source"] = (
                    "unavailable"
                )

                paragraph["section_heading_source_page"] = None

        if ordered_headings:

            active_heading = ordered_headings[-1][
                "heading_text"
            ]

            heading_source_page = page_number

        separation = page.get("span_separation")

        # Do not propagate section context through
        # an incompletely understood page.
        if (

            separation is None

            or separation.get("ambiguous_spans") is None

            or separation.get("unavailable_spans") is None

            or separation.get("ambiguous_spans")

            or separation.get("unavailable_spans")

        ):

            active_heading = None

            heading_source_page = None

        previous_document_id = document_id

        previous_page_number = page_number

    return pages


def validate_source_conservation(
    original_paragraphs: list[dict],
    logical_paragraphs: list[dict]
) -> dict:
    """Validate identities, source text and character mappings."""

    original_lookup = {
        paragraph["paragraph_id"]: paragraph
        for paragraph in original_paragraphs
    }

    expected_paragraph_ids = Counter(
        paragraph["paragraph_id"]
        for paragraph in original_paragraphs
    )

    actual_paragraph_ids = Counter(
        paragraph_id
        for paragraph in logical_paragraphs
        for paragraph_id in paragraph["source_paragraph_ids"]
    )

    expected_line_ids = Counter(
        line_id
        for paragraph in original_paragraphs
        for line_id in paragraph["source_line_ids"]
    )

    actual_line_ids = Counter(
        line_id
        for paragraph in logical_paragraphs
        for line_id in paragraph["source_line_ids"]
    )

    expected_span_ids = Counter(
        span_id
        for paragraph in original_paragraphs
        for span_id in paragraph["source_span_ids"]
    )

    actual_span_ids = Counter(
        span_id
        for paragraph in logical_paragraphs
        for span_id in paragraph["source_span_ids"]
    )

    expected_visual_ids = Counter(
        line_id
        for paragraph in original_paragraphs
        for line_id in paragraph["visual_line_ids"]
    )

    actual_visual_ids = Counter(
        line_id
        for paragraph in logical_paragraphs
        for line_id in paragraph["visual_line_ids"]
    )

    text_errors = []

    offset_errors = []

    original_character_count = sum(
        len(paragraph["text"])
        for paragraph in original_paragraphs
    )

    logical_character_count = sum(
        len(paragraph["text"])
        for paragraph in logical_paragraphs
    )

    separator_character_count = 0

    for logical in logical_paragraphs:

        text = logical["text"]

        logical_id = logical[
            "logical_paragraph_id"
        ]

        expected_ids = logical[
            "source_paragraph_ids"
        ]

        segment_ids = [
            segment["paragraph_id"]
            for segment in logical["source_segments"]
        ]

        if segment_ids != expected_ids:

            offset_errors.append({
                "logical_id": logical_id,
                "reason": "Source segment order mismatch"
            })

        intervals = []

        for segment in logical["source_segments"]:

            paragraph_id = segment["paragraph_id"]

            original = original_lookup.get(
                paragraph_id
            )

            start = segment["start_offset"]

            end = segment["end_offset"]

            if not (
                0 <= start < end <= len(text)
            ):

                offset_errors.append({
                    "logical_id": logical_id,
                    "reason": "Invalid source segment offsets"
                })

                continue

            intervals.append((start, end))

            if original is None:

                text_errors.append({
                    "paragraph_id": paragraph_id,
                    "reason": "Original paragraph unavailable"
                })

                continue

            if text[start:end] != original["text"]:

                text_errors.append({
                    "paragraph_id": paragraph_id,
                    "reason": "Original text changed"
                })

        for separator in logical["separator_segments"]:

            start = separator["start_offset"]

            end = separator["end_offset"]

            if not (
                0 <= start < end <= len(text)
            ):

                offset_errors.append({
                    "logical_id": logical_id,
                    "reason": "Invalid separator offsets"
                })

                continue

            if text[start:end] != separator["text"]:

                offset_errors.append({
                    "logical_id": logical_id,
                    "reason": "Separator text mismatch"
                })

            if separator["text"] != " ":

                offset_errors.append({
                    "logical_id": logical_id,
                    "reason": "Unexpected separator text"
                })

            separator_character_count += end - start

            intervals.append((start, end))

        cursor = 0

        for start, end in sorted(intervals):

            if start != cursor:

                offset_errors.append({
                    "logical_id": logical_id,
                    "reason": "Overlapping or missing text offsets"
                })

            cursor = end

        if cursor != len(text):

            offset_errors.append({
                "logical_id": logical_id,
                "reason": "Incomplete character coverage"
            })

    paragraphs_conserved = (
        expected_paragraph_ids == actual_paragraph_ids
    )

    lines_conserved = (
        expected_line_ids == actual_line_ids
    )

    spans_conserved = (
        expected_span_ids == actual_span_ids
    )

    visual_lines_conserved = (
        expected_visual_ids == actual_visual_ids
    )

    unique_identities = all(
        count == 1

        for counter in (
            expected_paragraph_ids,
            actual_paragraph_ids,
            expected_line_ids,
            actual_line_ids,
            expected_span_ids,
            actual_span_ids,
            expected_visual_ids,
            actual_visual_ids
        )

        for count in counter.values()
    )

    character_count_valid = (

        logical_character_count

        == original_character_count

        + separator_character_count

    )

    return {
        "passed": (

            paragraphs_conserved

            and lines_conserved

            and spans_conserved

            and visual_lines_conserved

            and unique_identities

            and character_count_valid

            and not text_errors

            and not offset_errors

        ),

        "paragraphs_conserved": paragraphs_conserved,

        "source_lines_conserved": lines_conserved,

        "source_spans_conserved": spans_conserved,

        "visual_lines_conserved": visual_lines_conserved,

        "unique_identities": unique_identities,

        "original_text_preserved": not text_errors,

        "offsets_valid": not offset_errors,

        "character_count_valid": character_count_valid,

        "original_character_count": (
            original_character_count
        ),

        "logical_character_count": (
            logical_character_count
        ),

        "separator_character_count": (
            separator_character_count
        ),

        "missing_paragraph_ids": dict(
            expected_paragraph_ids - actual_paragraph_ids
        ),

        "extra_paragraph_ids": dict(
            actual_paragraph_ids - expected_paragraph_ids
        ),

        "missing_line_ids": dict(
            expected_line_ids - actual_line_ids
        ),

        "extra_line_ids": dict(
            actual_line_ids - expected_line_ids
        ),

        "missing_span_ids": dict(
            expected_span_ids - actual_span_ids
        ),

        "extra_span_ids": dict(
            actual_span_ids - expected_span_ids
        ),

        "text_errors": text_errors,

        "offset_errors": offset_errors
    }
