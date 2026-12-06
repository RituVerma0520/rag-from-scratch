
"""Reconstruct extraction lines and spatial visual lines."""

from collections import defaultdict
from copy import deepcopy

from src.ingestion.config import StructureProcessingConfig


def union_bounding_boxes(
    bounding_boxes: list[list[float]]
) -> list[float]:
    """Return the smallest rectangle enclosing all boxes."""

    if not bounding_boxes:
        raise ValueError("Bounding boxes are required")

    return [
        min(box[0] for box in bounding_boxes),
        min(box[1] for box in bounding_boxes),
        max(box[2] for box in bounding_boxes),
        max(box[3] for box in bounding_boxes)
    ]


def build_line_record(
    spans: list[dict]
) -> dict:
    """Combine spans belonging to one extraction line."""

    if not spans:
        raise ValueError("Line spans are required")

    ordered_spans = sorted(
        spans,
        key=lambda span: span["span_index"]
    )

    first_span = ordered_spans[0]

    weights = [
        max(len(span["text"].strip()), 1)
        for span in ordered_spans
    ]

    total_weight = sum(weights)

    line_id = (
        f'{first_span["document_id"]}'
        f'_p{first_span["page_number"]}'
        f'_b{first_span["block_index"]}'
        f'_l{first_span["line_index"]}'
    )

    return {
        "line_id": line_id,
        "document_id": first_span["document_id"],
        "page_number": first_span["page_number"],
        "page_index": first_span["page_index"],
        "source": first_span["source"],
        "block_index": first_span["block_index"],
        "line_index": first_span["line_index"],

        "text": "".join(
            span["text"]
            for span in ordered_spans
        ),

        "bbox": union_bounding_boxes([
            span["bbox"]
            for span in ordered_spans
        ]),

        "font_size": sum(
            span["font_size"] * weight
            for span, weight in zip(
                ordered_spans,
                weights
            )
        ) / total_weight,

        "bold_ratio": sum(
            weight
            for span, weight in zip(
                ordered_spans,
                weights
            )
            if span["is_bold"]
        ) / total_weight,

        "span_count": len(ordered_spans),

        "span_ids": [
            span["span_id"]
            for span in ordered_spans
        ]
    }


def reconstruct_prose_lines(
    spans: list[dict]
) -> list[dict]:
    """Group enriched spans by extraction line identity."""

    grouped_spans = defaultdict(list)

    for span in spans:

        key = (
            span["document_id"],
            span["page_number"],
            span["block_index"],
            span["line_index"]
        )

        grouped_spans[key].append(span)

    return [
        build_line_record(line_spans)
        for line_spans in grouped_spans.values()
    ]


def analyze_visual_line_compatibility(
    previous_line: dict,
    current_line: dict,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Evaluate whether neighbouring lines share one visual row."""

    config = config or StructureProcessingConfig()

    reasons = []

    for field in (
        "document_id",
        "page_number",
        "block_index"
    ):

        if previous_line[field] != current_line[field]:

            return {
                "same_visual_line": False,
                "reasons": [
                    f"Different {field}"
                ]
            }

    previous_bbox = previous_line["bbox"]
    current_bbox = current_line["bbox"]

    previous_font = previous_line["font_size"]
    current_font = current_line["font_size"]

    reference_font = max(
        previous_font,
        current_font
    )

    if min(previous_font, current_font) <= 0:

        return {
            "same_visual_line": False,
            "reasons": ["Invalid font size"]
        }

    previous_center = (
        previous_bbox[1] + previous_bbox[3]
    ) / 2

    current_center = (
        current_bbox[1] + current_bbox[3]
    ) / 2

    vertical_center_difference = abs(
        current_center - previous_center
    )

    vertical_center_ratio = (
        vertical_center_difference
        / reference_font
    )

    overlap_height = max(
        0.0,
        min(previous_bbox[3], current_bbox[3])
        - max(previous_bbox[1], current_bbox[1])
    )

    minimum_height = min(
        previous_bbox[3] - previous_bbox[1],
        current_bbox[3] - current_bbox[1]
    )

    vertical_overlap_ratio = (
        overlap_height / minimum_height
        if minimum_height > 0
        else 0.0
    )

    horizontal_gap = (
        current_bbox[0] - previous_bbox[2]
    )

    horizontal_gap_ratio = (
        horizontal_gap / reference_font
    )

    font_difference_ratio = (
        abs(previous_font - current_font)
        / reference_font
    )

    if (
        vertical_center_ratio
        > config.max_vertical_center_ratio
    ):
        reasons.append("Different vertical centers")

    if (
        vertical_overlap_ratio
        < config.minimum_vertical_overlap
    ):
        reasons.append("Insufficient vertical overlap")

    if horizontal_gap < 0:
        reasons.append("Horizontal overlap or reversed order")

    if (
        horizontal_gap_ratio
        > config.max_horizontal_gap_ratio
    ):
        reasons.append("Excessive horizontal separation")

    if (
        font_difference_ratio
        > config.visual_line_font_difference_ratio
    ):
        reasons.append("Incompatible font sizes")

    return {
        "same_visual_line": not reasons,
        "vertical_center_difference": vertical_center_difference,
        "vertical_center_ratio": vertical_center_ratio,
        "vertical_overlap_ratio": vertical_overlap_ratio,
        "horizontal_gap": horizontal_gap,
        "horizontal_gap_ratio": horizontal_gap_ratio,
        "font_difference_ratio": font_difference_ratio,
        "reasons": reasons
    }


def merge_visual_line_fragments(
    fragments: list[dict]
) -> dict:
    """Merge compatible fragments and retain source provenance."""

    if not fragments:
        raise ValueError("Line fragments are required")

    ordered_fragments = sorted(
        fragments,
        key=lambda line: line["bbox"][0]
    )

    first_line = ordered_fragments[0]

    for fragment in ordered_fragments:

        for field in (
            "document_id",
            "page_number",
            "block_index"
        ):

            if fragment[field] != first_line[field]:

                raise ValueError(
                    f"Incompatible fragment {field}"
                )

    merged_line = deepcopy(first_line)

    source_line_ids = [
        source_line_id
        for fragment in ordered_fragments
        for source_line_id in fragment.get(
            "source_line_ids",
            [fragment["line_id"]]
        )
    ]

    source_span_ids = [
        span_id
        for fragment in ordered_fragments
        for span_id in fragment["span_ids"]
    ]

    # Preserve an unmodified line's original text.
    if len(ordered_fragments) == 1:

        merged_line.update({
            "source_line_ids": source_line_ids,
            "source_line_count": len(source_line_ids),
            "visual_line_consolidated": (
                len(source_line_ids) > 1
            )
        })

        return merged_line

    weights = [
        max(len(fragment["text"].strip()), 1)
        for fragment in ordered_fragments
    ]

    total_weight = sum(weights)

    merged_line.update({

        "line_id": (
            f'{source_line_ids[0]}'
            f'__visual_{len(source_line_ids)}'
        ),

        "text": " ".join(
            fragment["text"].strip()
            for fragment in ordered_fragments
        ),

        "bbox": union_bounding_boxes([
            fragment["bbox"]
            for fragment in ordered_fragments
        ]),

        "font_size": sum(
            fragment["font_size"] * weight
            for fragment, weight in zip(
                ordered_fragments,
                weights
            )
        ) / total_weight,

        "bold_ratio": sum(
            fragment["bold_ratio"] * weight
            for fragment, weight in zip(
                ordered_fragments,
                weights
            )
        ) / total_weight,

        "span_ids": source_span_ids,
        "span_count": len(source_span_ids),
        "source_line_ids": source_line_ids,
        "source_line_count": len(source_line_ids),
        "visual_line_consolidated": True
    })

    return merged_line


def consolidate_page_visual_lines(
    lines: list[dict],
    config: StructureProcessingConfig | None = None
) -> list[dict]:
    """Discover and consolidate compatible neighbouring fragments."""

    if not lines:
        return []

    config = config or StructureProcessingConfig()

    consolidated_lines = []

    current_group = [lines[0]]

    for current_line in lines[1:]:

        compatibility = analyze_visual_line_compatibility(
            previous_line=current_group[-1],
            current_line=current_line,
            config=config
        )

        if compatibility["same_visual_line"]:

            current_group.append(current_line)

        else:

            consolidated_lines.append(
                merge_visual_line_fragments(
                    current_group
                )
            )

            current_group = [current_line]

    consolidated_lines.append(
        merge_visual_line_fragments(
            current_group
        )
    )

    return consolidated_lines
