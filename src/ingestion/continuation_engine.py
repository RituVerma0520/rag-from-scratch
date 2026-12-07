
"""Evaluate cross-page paragraph continuation evidence."""

import re

from math import isfinite

from src.ingestion.config import (
    StructureProcessingConfig
)

from src.ingestion.boundary_detector import (
    resolve_boundary_context,
    extract_structural_boundary_features
)


CONTINUATION_WEIGHTS = {
    "previous_incomplete": 25,
    "next_starts_lowercase": 20,
    "previous_near_bottom": 12,
    "next_near_top": 12,
    "left_aligned": 6,
    "right_aligned": 5,
    "font_compatible": 10,
    "no_intervening_heading": 5,
    "no_intervening_table": 5
}


SENTENCE_END_PATTERN = re.compile(
    r"""[.!?…]["'”’)\]]*$"""
)


def extract_linguistic_evidence(
    previous_paragraph: dict,
    next_paragraph: dict
) -> dict:
    """Evaluate linguistic continuity between paragraph texts."""

    previous_text = (
        previous_paragraph.get("text") or ""
    ).strip()

    next_text = (
        next_paragraph.get("text") or ""
    ).strip()

    previous_incomplete = None

    next_starts_lowercase = None

    if previous_text:

        previous_incomplete = not bool(
            SENTENCE_END_PATTERN.search(
                previous_text
            )
        )

    if next_text:

        opening_character = next_text.lstrip(
            "\"'“‘([{ "
        )[:1]

        if opening_character:

            next_starts_lowercase = (
                opening_character.islower()
            )

    previous_heading = previous_paragraph.get(
        "section_heading"
    )

    next_heading = next_paragraph.get(
        "section_heading"
    )

    section_conflict = (

        bool(previous_heading)

        and bool(next_heading)

        and (
            " ".join(previous_heading.split()).casefold()
            !=
            " ".join(next_heading.split()).casefold()
        )
    )

    return {
        "previous_incomplete": previous_incomplete,

        "next_starts_lowercase": next_starts_lowercase,

        "section_conflict": section_conflict,

        "empty_text": (
            not previous_text or not next_text
        ),

        "previous_text_tail": previous_text[-120:],

        "next_text_prefix": next_text[:120]
    }


def is_positive_number(value) -> bool:
    """Check whether a usable positive numeric value is present."""

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
        and value > 0
    )


def is_valid_bbox(bbox) -> bool:
    """Check whether bounding-box geometry is usable."""

    return (
        isinstance(bbox, (list, tuple))

        and len(bbox) == 4

        and all(
            isinstance(value, (int, float))
            and isfinite(value)
            for value in bbox
        )

        and bbox[2] > bbox[0]

        and bbox[3] > bbox[1]
    )


def extract_geometric_evidence(
    context: dict,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Evaluate normalized position and typography compatibility."""

    config = config or StructureProcessingConfig()

    result = {
        "previous_near_bottom": None,
        "next_near_top": None,

        "left_aligned": None,
        "right_aligned": None,

        "font_compatible": None,

        "previous_relative_bottom": None,
        "next_relative_top": None,

        "left_alignment_difference": None,
        "right_alignment_difference": None,

        "font_difference_ratio": None
    }

    if context["context_status"] != "resolved":
        return result

    previous = context["previous_paragraph"]

    following = context["next_paragraph"]

    previous_page = context["previous_page"]

    next_page = context["next_page"]

    previous_bbox = previous.get("bbox")

    next_bbox = following.get("bbox")

    previous_height = previous_page.get(
        "page_height"
    )

    next_height = next_page.get(
        "page_height"
    )

    previous_width = previous_page.get(
        "page_width"
    )

    next_width = next_page.get(
        "page_width"
    )

    if (
        is_valid_bbox(previous_bbox)
        and is_positive_number(previous_height)
    ):

        relative_bottom = (
            previous_bbox[3] / previous_height
        )

        result["previous_relative_bottom"] = (
            relative_bottom
        )

        result["previous_near_bottom"] = (
            relative_bottom >= config.bottom_threshold
        )

    if (
        is_valid_bbox(next_bbox)
        and is_positive_number(next_height)
    ):

        relative_top = (
            next_bbox[1] / next_height
        )

        result["next_relative_top"] = relative_top

        result["next_near_top"] = (
            relative_top <= config.top_threshold
        )

    if (
        is_valid_bbox(previous_bbox)

        and is_valid_bbox(next_bbox)

        and is_positive_number(previous_width)

        and is_positive_number(next_width)
    ):

        previous_left = (
            previous_bbox[0] / previous_width
        )

        next_left = (
            next_bbox[0] / next_width
        )

        previous_right = (
            previous_bbox[2] / previous_width
        )

        next_right = (
            next_bbox[2] / next_width
        )

        left_difference = abs(
            previous_left - next_left
        )

        right_difference = abs(
            previous_right - next_right
        )

        result["left_alignment_difference"] = (
            left_difference
        )

        result["right_alignment_difference"] = (
            right_difference
        )

        result["left_aligned"] = (
            left_difference <= config.alignment_tolerance
        )

        result["right_aligned"] = (
            right_difference <= config.alignment_tolerance
        )

    previous_font = previous.get("font_size")

    next_font = following.get("font_size")

    if (
        is_positive_number(previous_font)
        and is_positive_number(next_font)
    ):

        font_difference = (

            abs(previous_font - next_font)

            / max(previous_font, next_font)

        )

        result["font_difference_ratio"] = (
            font_difference
        )

        result["font_compatible"] = (
            font_difference <= config.max_font_difference_ratio
        )

    return result


def extract_complete_boundary_evidence(
    context: dict,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Combine linguistic, geometric and structural evidence."""

    config = config or StructureProcessingConfig()

    if context["context_status"] != "resolved":

        return {
            **{
                feature: None
                for feature in CONTINUATION_WEIGHTS
            },

            "context_resolved": False
        }

    linguistic = extract_linguistic_evidence(
        context["previous_paragraph"],
        context["next_paragraph"]
    )

    geometric = extract_geometric_evidence(
        context,
        config=config
    )

    structural = extract_structural_boundary_features(
        context
    )

    def invert_known_evidence(value):

        if value is None:
            return None

        return not value

    return {
        **linguistic,
        **geometric,
        **structural,

        "no_intervening_heading": (
            invert_known_evidence(
                structural["intervening_heading"]
            )
        ),

        "no_intervening_table": (
            invert_known_evidence(
                structural["intervening_table"]
            )
        ),

        "context_resolved": True,

        "consecutive_pages": (
            context["boundary"]["consecutive_pages"]
        )
    }


def calculate_continuation_score(
    evidence: dict
) -> dict:
    """Calculate a normalized evidence-weighted continuation score."""

    earned_weight = 0

    available_weight = 0

    total_weight = sum(
        CONTINUATION_WEIGHTS.values()
    )

    breakdown = []

    for feature, weight in CONTINUATION_WEIGHTS.items():

        value = evidence.get(feature)

        if value is not None and type(value) is not bool:

            raise ValueError(
                f"Invalid evidence value: {feature}"
            )

        available = value is not None

        points = 0

        if available:

            available_weight += weight

            if value is True:

                earned_weight += weight

                points = weight

        breakdown.append({
            "feature": feature,
            "value": value,
            "weight": weight,
            "available": available,
            "earned_points": points
        })

    continuation_score = (

        100 * earned_weight / available_weight

        if available_weight > 0

        else None

    )

    evidence_coverage_pct = (

        100 * available_weight / total_weight

    )

    return {
        "continuation_score": continuation_score,

        "evidence_coverage_pct": evidence_coverage_pct,

        "earned_weight": earned_weight,

        "available_weight": available_weight,

        "total_weight": total_weight,

        "score_breakdown": breakdown
    }


def decide_paragraph_continuation(
    evidence: dict,
    scoring: dict | None = None,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Make a conservative paragraph continuation decision."""

    config = config or StructureProcessingConfig()

    if scoring is None:

        scoring = calculate_continuation_score(
            evidence
        )

    score = scoring["continuation_score"]

    coverage = scoring["evidence_coverage_pct"]

    def build_decision(decision, reasons):

        return {
            "decision": decision,

            "continuation_score": score,

            "evidence_coverage_pct": coverage,

            "decision_reasons": reasons
        }

    # Rule 1: Missing context.
    if not evidence.get("context_resolved"):

        return build_decision(
            "needs_review",
            ["Boundary context is unresolved"]
        )

    # Rule 2: Hard rejection conditions.
    if not evidence.get("consecutive_pages"):

        return build_decision(
            "keep_separate",
            ["Physical pages are not consecutive"]
        )

    if evidence.get("empty_text"):

        return build_decision(
            "keep_separate",
            ["Paragraph text is empty"]
        )

    if evidence.get("section_conflict"):

        return build_decision(
            "keep_separate",
            ["Explicit section heading conflict"]
        )

    if evidence.get("intervening_heading") is True:

        return build_decision(
            "keep_separate",
            ["An intervening heading was detected"]
        )

    # Rule 3: Structural review conditions.
    if evidence.get("intervening_table") is True:

        return build_decision(
            "needs_review",
            ["An intervening table was detected"]
        )

    if evidence.get("intervening_caption") is True:

        return build_decision(
            "needs_review",
            ["An intervening table caption was detected"]
        )

    if evidence.get("intervening_other_content") is True:

        return build_decision(
            "needs_review",
            ["Unresolved content interrupts the boundary"]
        )

    # Rule 4: Minimum evidence coverage.
    if coverage < config.minimum_evidence_coverage:

        return build_decision(
            "needs_review",
            ["Insufficient evidence coverage"]
        )

    if score is None:

        return build_decision(
            "needs_review",
            ["Continuation score unavailable"]
        )

    # Rule 5: Strong negative evidence.
    if score <= config.rejection_threshold:

        return build_decision(
            "keep_separate",
            ["Score below or equal to rejection threshold"]
        )

    # Rule 6: Required evidence for automatic merging.
    required_evidence = [

        *CONTINUATION_WEIGHTS.keys(),

        "intervening_caption",

        "intervening_other_content"
    ]

    missing_evidence = [

        feature

        for feature in required_evidence

        if evidence.get(feature) is None

    ]

    if missing_evidence:

        return build_decision(
            "needs_review",
            [
                "Required merge evidence unavailable: "
                + ", ".join(missing_evidence)
            ]
        )

    # Rule 7: Strong positive evidence.
    if score >= config.merge_threshold:

        return build_decision(
            "merge",
            ["Continuation score meets merge threshold"]
        )

    # Rule 8: Uncertain score.
    return build_decision(
        "needs_review",
        ["Score lies between rejection and merge thresholds"]
    )


def evaluate_discovered_boundary(
    boundary: dict,
    registry: dict,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Execute the complete boundary evaluation pipeline."""

    config = config or StructureProcessingConfig()

    context = resolve_boundary_context(
        boundary,
        registry
    )

    evidence = extract_complete_boundary_evidence(
        context,
        config=config
    )

    scoring = calculate_continuation_score(
        evidence
    )

    decision = decide_paragraph_continuation(
        evidence,
        scoring=scoring,
        config=config
    )

    return {
        "boundary_id": boundary["boundary_id"],

        "document_id": boundary["document_id"],

        "previous_page_number": (
            boundary["previous_page_number"]
        ),

        "next_page_number": (
            boundary["next_page_number"]
        ),

        "previous_paragraph_id": (
            boundary["previous_paragraph_id"]
        ),

        "next_paragraph_id": (
            boundary["next_paragraph_id"]
        ),

        "context_status": context["context_status"],

        "missing_components": (
            context["missing_components"]
        ),

        "evidence": evidence,

        "scoring": scoring,

        **decision
    }


def evaluate_discovered_boundaries(
    boundaries: list[dict],
    registry: dict,
    config: StructureProcessingConfig | None = None
) -> list[dict]:
    """Evaluate all discovered physical paragraph boundaries."""

    config = config or StructureProcessingConfig()

    return [
        evaluate_discovered_boundary(
            boundary=boundary,
            registry=registry,
            config=config
        )

        for boundary in boundaries
    ]


def summarize_boundary_evaluations(
    evaluations: list[dict]
) -> dict:
    """Calculate document-level continuation statistics."""

    summary = {
        "total_boundaries": len(evaluations),

        "merge_count": 0,

        "keep_separate_count": 0,

        "needs_review_count": 0,

        "unresolved_context_count": 0
    }

    scores = []

    coverage_values = []

    for evaluation in evaluations:

        decision = evaluation["decision"]

        summary[f"{decision}_count"] += 1

        if evaluation["context_status"] == "unresolved":

            summary["unresolved_context_count"] += 1

        score = evaluation["continuation_score"]

        if score is not None:

            scores.append(score)

        coverage_values.append(
            evaluation["evidence_coverage_pct"]
        )

    summary["average_score"] = (

        sum(scores) / len(scores)

        if scores

        else None

    )

    summary["average_evidence_coverage"] = (

        sum(coverage_values) / len(coverage_values)

        if coverage_values

        else None

    )

    return summary
