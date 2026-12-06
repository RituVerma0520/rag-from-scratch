
"""Typography enrichment and body font estimation."""

from collections import Counter
from copy import deepcopy
from math import isfinite


FONT_SUPERSCRIPT = 1
FONT_ITALIC = 2
FONT_SERIF = 4
FONT_MONOSPACED = 8
FONT_BOLD = 16


def enrich_span_typography(span: dict) -> dict:
    """Decode PDF font flags without modifying the input span."""

    enriched_span = deepcopy(span)

    font_flags = int(span["font_flags"])

    font_name = span["font"].lower()

    enriched_span.update({

        "is_superscript": bool(
            font_flags & FONT_SUPERSCRIPT
        ),

        "is_italic": (
            bool(font_flags & FONT_ITALIC)
            or "italic" in font_name
            or "oblique" in font_name
        ),

        "is_serif": bool(
            font_flags & FONT_SERIF
        ),

        "is_monospaced": bool(
            font_flags & FONT_MONOSPACED
        ),

        "is_bold": (
            bool(font_flags & FONT_BOLD)
            or "bold" in font_name
        )
    })

    return enriched_span


def enrich_spans_typography(
    spans: list[dict]
) -> list[dict]:
    """Enrich a collection of extracted spans."""

    return [
        enrich_span_typography(span)
        for span in spans
    ]


def estimate_dominant_body_font(
    lines: list[dict],
    precision: int = 2
) -> float | None:
    """Estimate body font using character-weighted frequency."""

    font_distribution = Counter()

    for line in lines:

        character_count = len(
            line["text"].strip()
        )

        font_size = float(
            line["font_size"]
        )

        if character_count == 0:
            continue

        if (
            not isfinite(font_size)
            or font_size <= 0
        ):
            continue

        rounded_font_size = round(
            font_size,
            precision
        )

        font_distribution[
            rounded_font_size
        ] += character_count

    if not font_distribution:
        return None

    dominant_font_size, _ = max(
        font_distribution.items(),
        key=lambda item: (
            item[1],
            -item[0]
        )
    )

    return dominant_font_size
