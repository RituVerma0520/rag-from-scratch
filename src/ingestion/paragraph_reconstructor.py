
"""Reconstruct physical paragraphs from classified visual lines."""

from collections import Counter
from copy import deepcopy
from math import isfinite

from src.ingestion.config import StructureProcessingConfig

from src.ingestion.line_reconstructor import (
    union_bounding_boxes
)


def analyze_paragraph_boundary(
    previous_line: dict,
    current_line: dict,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Determine whether neighbouring lines form one paragraph."""

    config = config or StructureProcessingConfig()

    reasons = []

    for field in (
        "document_id",
        "page_number"
    ):

        if previous_line[field] != current_line[field]:

            return {
                "same_paragraph": False,
                "boundary_reasons": [
                    f"Different {field}"
                ]
            }

    previous_bbox = previous_line["bbox"]
    current_bbox = current_line["bbox"]

    previous_font = float(
        previous_line["font_size"]
    )

    current_font = float(
        current_line["font_size"]
    )

    if (
        not isfinite(previous_font)
        or not isfinite(current_font)
        or min(previous_font, current_font) <= 0
    ):

        return {
            "same_paragraph": False,
            "boundary_reasons": [
                "Invalid font size"
            ]
        }

    reference_font = max(
        previous_font,
        current_font
    )

    vertical_gap = (
        current_bbox[1] - previous_bbox[3]
    )

    indentation_change = abs(
        current_bbox[0] - previous_bbox[0]
    )

    font_difference_ratio = (
        abs(previous_font - current_font)
        / reference_font
    )

    maximum_gap = (
        config.max_gap_font_ratio
        * reference_font
    )

    maximum_indent = (
        config.max_indent_font_ratio
        * reference_font
    )

    if vertical_gap < 0:

        reasons.append("Vertical overlap")

    if vertical_gap > maximum_gap:

        reasons.append("Excessive vertical gap")

    if indentation_change > maximum_indent:

        reasons.append("Indentation changed")

    if (
        font_difference_ratio
        > config.max_font_difference_ratio
    ):

        reasons.append("Font size changed")

    return {
        "same_paragraph": not reasons,
        "vertical_gap": vertical_gap,
        "indentation_change": indentation_change,
        "font_difference_ratio": font_difference_ratio,
        "boundary_reasons": reasons
    }


def build_paragraph_record(
    lines: list[dict],
    paragraph_index: int,
    section_heading: str | None = None
) -> dict:
    """Build a paragraph with self-contained source provenance."""

    if not lines:

        raise ValueError(
            "Paragraph lines are required"
        )

    first_line = lines[0]

    for line in lines:

        for field in (
            "document_id",
            "page_number"
        ):

            if line[field] != first_line[field]:

                raise ValueError(
                    f"Incompatible paragraph line {field}"
                )

    document_id = first_line["document_id"]

    page_number = first_line["page_number"]

    paragraph_id = (
        f"{document_id}"
        f"_p{page_number}"
        f"_para{paragraph_index}"
    )

    # Build text and line-level character offsets.
    text_parts = []

    source_segments = []

    cursor = 0

    for line in lines:

        line_text = line["text"].strip()

        if not line_text:

            raise ValueError(
                "Empty line in paragraph reconstruction"
            )

        if text_parts:

            cursor += 1

        start_offset = cursor

        end_offset = (
            start_offset + len(line_text)
        )

        original_line_ids = list(
            line.get(
                "source_line_ids",
                [line["line_id"]]
            )
        )

        source_segments.append({
            "visual_line_id": line["line_id"],
            "source_line_ids": original_line_ids,
            "source_span_ids": list(
                line["span_ids"]
            ),
            "page_number": page_number,
            "bbox": list(line["bbox"]),
            "start_offset": start_offset,
            "end_offset": end_offset
        })

        text_parts.append(line_text)

        cursor = end_offset

    text = " ".join(text_parts)

    visual_line_ids = [
        line["line_id"]
        for line in lines
    ]

    source_line_ids = [
        source_line_id
        for segment in source_segments
        for source_line_id in segment[
            "source_line_ids"
        ]
    ]

    source_span_ids = [
        span_id
        for segment in source_segments
        for span_id in segment[
            "source_span_ids"
        ]
    ]

    weights = [
        len(line["text"].strip())
        for line in lines
    ]

    total_weight = sum(weights)

    average_font_size = sum(
        line["font_size"] * weight
        for line, weight in zip(
            lines,
            weights
        )
    ) / total_weight

    bbox = union_bounding_boxes([
        line["bbox"]
        for line in lines
    ])

    return {
        "paragraph_id": paragraph_id,
        "paragraph_index": paragraph_index,
        "document_id": document_id,
        "source": first_line["source"],
        "page_index": first_line["page_index"],
        "page_number": page_number,
        "page_numbers": [page_number],
        "section_heading": section_heading,

        "text": text,
        "character_count": len(text),
        "word_count": len(text.split()),

        "bbox": bbox,
        "font_size": average_font_size,

        "visual_line_count": len(visual_line_ids),
        "visual_line_ids": visual_line_ids,

        "source_line_count": len(source_line_ids),
        "source_line_ids": source_line_ids,

        "source_span_count": len(source_span_ids),
        "source_span_ids": source_span_ids,

        "line_source_segments": source_segments
    }


def reconstruct_page_paragraphs(
    classified_lines: list[dict],
    initial_heading: str | None = None,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Reconstruct paragraphs and preserve structural content."""

    config = config or StructureProcessingConfig()

    paragraphs = []
    headings = []
    margin_lines = []
    table_captions = []
    other_lines = []

    boundary_diagnostics = []

    current_lines = []

    active_heading = initial_heading

    if classified_lines:

        first_line = classified_lines[0]

        for line in classified_lines:

            if (
                line["document_id"]
                != first_line["document_id"]
                or line["page_number"]
                != first_line["page_number"]
            ):

                raise ValueError(
                    "Expected lines from one physical page"
                )

    def flush_paragraph():

        if current_lines:

            paragraph = build_paragraph_record(
                lines=current_lines,
                paragraph_index=len(paragraphs),
                section_heading=active_heading
            )

            paragraphs.append(paragraph)

            current_lines.clear()

    for line in classified_lines:

        role = line["line_role"]

        if role == "heading_candidate":

            flush_paragraph()

            heading = deepcopy(line)

            heading["heading_text"] = (
                line["text"].strip()
            )

            headings.append(heading)

            active_heading = heading["heading_text"]

        elif role in {
            "header_candidate",
            "footer_candidate"
        }:

            margin_lines.append(
                deepcopy(line)
            )

        elif role == "table_caption_candidate":

            flush_paragraph()

            caption = deepcopy(line)

            caption.update({
                "caption_text": (
                    line["text"].strip()
                ),
                "section_heading": active_heading,
                "association_status": "unresolved",
                "associated_table_id": None
            })

            table_captions.append(caption)

        elif role == "paragraph_candidate":

            if not line["text"].strip():

                flush_paragraph()

                other_lines.append(
                    deepcopy(line)
                )

                continue

            if current_lines:

                boundary = analyze_paragraph_boundary(
                    previous_line=current_lines[-1],
                    current_line=line,
                    config=config
                )

                boundary_diagnostics.append({
                    "previous_line_id": (
                        current_lines[-1]["line_id"]
                    ),
                    "current_line_id": line["line_id"],
                    **boundary
                })

                if not boundary["same_paragraph"]:

                    flush_paragraph()

            current_lines.append(line)

        else:

            flush_paragraph()

            other_lines.append(
                deepcopy(line)
            )

    flush_paragraph()

    return {
        "paragraphs": paragraphs,
        "headings": headings,
        "margin_lines": margin_lines,
        "table_captions": table_captions,
        "other_lines": other_lines,
        "last_active_heading": active_heading,
        "boundary_diagnostics": boundary_diagnostics
    }


def validate_page_structure_conservation(
    classified_lines: list[dict],
    page_structure: dict
) -> dict:
    """Verify conservation across all structural output categories."""

    expected_visual_ids = Counter(
        line["line_id"]
        for line in classified_lines
    )

    expected_source_line_ids = Counter(
        source_line_id
        for line in classified_lines
        for source_line_id in line.get(
            "source_line_ids",
            [line["line_id"]]
        )
    )

    expected_span_ids = Counter(
        span_id
        for line in classified_lines
        for span_id in line["span_ids"]
    )

    actual_visual_ids = Counter()

    actual_source_line_ids = Counter()

    actual_span_ids = Counter()

    for paragraph in page_structure["paragraphs"]:

        actual_visual_ids.update(
            paragraph["visual_line_ids"]
        )

        actual_source_line_ids.update(
            paragraph["source_line_ids"]
        )

        actual_span_ids.update(
            paragraph["source_span_ids"]
        )

    for category in (
        "headings",
        "margin_lines",
        "table_captions",
        "other_lines"
    ):

        for line in page_structure[category]:

            actual_visual_ids.update([
                line["line_id"]
            ])

            actual_source_line_ids.update(
                line.get(
                    "source_line_ids",
                    [line["line_id"]]
                )
            )

            actual_span_ids.update(
                line["span_ids"]
            )

    visual_conserved = (
        expected_visual_ids == actual_visual_ids
    )

    source_lines_conserved = (
        expected_source_line_ids
        == actual_source_line_ids
    )

    spans_conserved = (
        expected_span_ids == actual_span_ids
    )

    unique_identities = all(
        count == 1
        for counter in (
            expected_visual_ids,
            expected_source_line_ids,
            expected_span_ids,
            actual_visual_ids,
            actual_source_line_ids,
            actual_span_ids
        )
        for count in counter.values()
    )

    return {
        "passed": (
            visual_conserved
            and source_lines_conserved
            and spans_conserved
            and unique_identities
        ),

        "visual_lines_conserved": visual_conserved,
        "source_lines_conserved": source_lines_conserved,
        "spans_conserved": spans_conserved,
        "unique_identities": unique_identities,

        "expected_visual_lines": sum(
            expected_visual_ids.values()
        ),

        "actual_visual_lines": sum(
            actual_visual_ids.values()
        ),

        "expected_source_lines": sum(
            expected_source_line_ids.values()
        ),

        "actual_source_lines": sum(
            actual_source_line_ids.values()
        ),

        "expected_spans": sum(
            expected_span_ids.values()
        ),

        "actual_spans": sum(
            actual_span_ids.values()
        ),

        "missing_visual_line_ids": dict(
            expected_visual_ids - actual_visual_ids
        ),

        "extra_visual_line_ids": dict(
            actual_visual_ids - expected_visual_ids
        ),

        "missing_source_line_ids": dict(
            expected_source_line_ids
            - actual_source_line_ids
        ),

        "extra_source_line_ids": dict(
            actual_source_line_ids
            - expected_source_line_ids
        ),

        "missing_span_ids": dict(
            expected_span_ids - actual_span_ids
        ),

        "extra_span_ids": dict(
            actual_span_ids - expected_span_ids
        )
    }
