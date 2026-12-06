
"""Detect structural roles in reconstructed PDF lines."""

import re

from collections import Counter
from copy import deepcopy
from math import isfinite

from src.ingestion.config import StructureProcessingConfig


TABLE_CAPTION_PATTERN = re.compile(
    r"^\s*Table\s+\d+(?:[.\-]\d+)*\b",
    flags=re.IGNORECASE
)


def classify_margin_position(
    bbox: list[float],
    page_height: float,
    margin_ratio: float = 0.08
) -> str:
    """Classify a line's position relative to page margins."""

    if not isfinite(page_height) or page_height <= 0:
        raise ValueError("Page height must be positive")

    if not 0 <= margin_ratio < 0.5:
        raise ValueError("Invalid margin ratio")

    relative_top = bbox[1] / page_height
    relative_bottom = bbox[3] / page_height

    if relative_bottom <= margin_ratio:
        return "header_candidate"

    if relative_top >= 1 - margin_ratio:
        return "footer_candidate"

    return "body"


def classify_line_role(
    line: dict,
    body_font_size: float | None,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Classify a line using position and typography."""

    config = config or StructureProcessingConfig()

    classified = deepcopy(line)

    text = line["text"].strip()
    position_role = line["position_role"]

    relative_font_size = None
    reasons = []

    if (
        body_font_size is not None
        and isfinite(body_font_size)
        and body_font_size > 0
    ):
        relative_font_size = (
            line["font_size"] / body_font_size
        )

    if position_role in {
        "header_candidate",
        "footer_candidate"
    }:
        line_role = position_role

        reasons.append(
            "Located within page margin"
        )

    elif not text:

        line_role = "other"

        reasons.append("Empty text")

    elif relative_font_size is None:

        line_role = "paragraph_candidate"

        reasons.append(
            "Body font unavailable; preserve as prose"
        )

    else:

        sufficiently_large = (
            relative_font_size
            >= config.large_font_ratio
        )

        bold_and_larger = (
            relative_font_size
            >= config.bold_font_ratio
            and line["bold_ratio"]
            >= config.bold_threshold
        )

        short_enough = (
            len(text)
            <= config.max_heading_characters
        )

        if (
            short_enough
            and (
                sufficiently_large
                or bold_and_larger
            )
        ):

            line_role = "heading_candidate"

            if sufficiently_large:
                reasons.append(
                    "Larger than body font"
                )

            if bold_and_larger:
                reasons.append(
                    "Predominantly bold and larger"
                )

        else:

            line_role = "paragraph_candidate"

    classified.update({
        "line_role": line_role,
        "relative_font_size": relative_font_size,
        "classification_reasons": reasons
    })

    return classified


def estimate_body_horizontal_bounds(
    lines: list[dict],
    precision: int = 1
) -> tuple[float, float] | None:
    """Estimate common left and right prose boundaries."""

    body_lines = [
        line
        for line in lines
        if line.get("line_role") == "paragraph_candidate"
        and len(line["text"].strip()) >= 25
        and line["bbox"][2] > line["bbox"][0]
    ]

    if not body_lines:
        return None

    left_counts = Counter(
        round(line["bbox"][0], precision)
        for line in body_lines
    )

    right_counts = Counter(
        round(line["bbox"][2], precision)
        for line in body_lines
    )

    left = max(
        left_counts,
        key=lambda value: (
            left_counts[value],
            -value
        )
    )

    right = max(
        right_counts,
        key=lambda value: (
            right_counts[value],
            value
        )
    )

    if right <= left:
        return None

    return left, right


def is_table_caption_candidate(
    text: str
) -> bool:
    """Identify possible numbered table captions."""

    return bool(
        TABLE_CAPTION_PATTERN.match(text)
    )


def analyze_table_caption(
    line: dict,
    body_bounds: tuple[float, float] | None,
    previous_line: dict | None = None,
    minimum_indent_ratio: float = 0.5,
    maximum_width_ratio: float = 0.90
) -> dict:
    """Evaluate whether a numbered reference resembles a caption."""

    text = line["text"].strip()

    pattern_match = is_table_caption_candidate(
        text
    )

    result = {
        "pattern_match": pattern_match,
        "caption_candidate": False,
        "left_indent": None,
        "width_ratio": None,
        "previous_line_complete": None,
        "reasons": []
    }

    if not pattern_match:

        result["reasons"].append(
            "No numbered table pattern"
        )

        return result

    if line.get("position_role") != "body":

        result["reasons"].append(
            "Outside main content region"
        )

        return result

    if body_bounds is None:

        result["reasons"].append(
            "Body geometry unavailable"
        )

        return result

    body_left, body_right = body_bounds

    body_width = body_right - body_left

    if body_width <= 0:

        result["reasons"].append(
            "Invalid body width"
        )

        return result

    line_width = (
        line["bbox"][2] - line["bbox"][0]
    )

    left_indent = line["bbox"][0] - body_left

    width_ratio = line_width / body_width

    indented = (
        left_indent
        >= line["font_size"] * minimum_indent_ratio
    )

    narrower_than_body = (
        width_ratio <= maximum_width_ratio
    )

    previous_line_complete = None

    if previous_line is not None:

        previous_text = (
            previous_line["text"].strip()
        )

        previous_line_complete = (
            previous_text.endswith(
                (".", "!", "?")
            )
            or previous_line.get("line_role")
            in {
                "heading_candidate",
                "table_caption_candidate"
            }
        )

    result.update({
        "left_indent": left_indent,
        "width_ratio": width_ratio,
        "previous_line_complete": (
            previous_line_complete
        )
    })

    if indented:

        result["reasons"].append(
            "Indented relative to body text"
        )

    if narrower_than_body:

        result["reasons"].append(
            "Narrower than normal body lines"
        )

    if previous_line_complete:

        result["reasons"].append(
            "Previous content appears complete"
        )

    if (
        indented
        and narrower_than_body
        and previous_line_complete is not False
    ):

        result["caption_candidate"] = True

    else:

        result["reasons"].append(
            "Insufficient standalone caption evidence"
        )

    return result


def classify_page_lines(
    lines: list[dict],
    page_height: float,
    body_font_size: float | None,
    config: StructureProcessingConfig | None = None
) -> list[dict]:
    """Classify all visual lines on one physical page."""

    config = config or StructureProcessingConfig()

    classified_lines = []

    # First pass: position and typography.
    for line in lines:

        enriched = deepcopy(line)

        position_role = classify_margin_position(
            bbox=line["bbox"],
            page_height=page_height,
            margin_ratio=config.margin_ratio
        )

        enriched["position_role"] = position_role

        # Retained for notebook compatibility.
        enriched["margin_position"] = position_role

        classified = classify_line_role(
            line=enriched,
            body_font_size=body_font_size,
            config=config
        )

        classified_lines.append(classified)

    body_bounds = estimate_body_horizontal_bounds(
        classified_lines
    )

    # Second pass: context-aware caption detection.
    previous_content_line = None

    for line in classified_lines:

        if line["position_role"] != "body":
            continue

        if is_table_caption_candidate(line["text"]):

            caption_analysis = analyze_table_caption(
                line=line,
                body_bounds=body_bounds,
                previous_line=previous_content_line
            )

            line["table_caption_analysis"] = (
                caption_analysis
            )

            if caption_analysis["caption_candidate"]:

                line["line_role"] = (
                    "table_caption_candidate"
                )

                line["classification_reasons"].extend(
                    caption_analysis["reasons"]
                )

        previous_content_line = line

    return classified_lines
