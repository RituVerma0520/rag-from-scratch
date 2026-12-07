
"""Extract structured tables and preserve source geometry."""

from copy import deepcopy
from collections import Counter
from math import isfinite

import pymupdf

from src.ingestion.config import StructureProcessingConfig


def bbox_area(bbox: list[float]) -> float:
    """Calculate the area of an axis-aligned rectangle."""

    width = max(0.0, bbox[2] - bbox[0])
    height = max(0.0, bbox[3] - bbox[1])

    return width * height


def intersection_area(
    first_bbox: list[float],
    second_bbox: list[float]
) -> float:
    """Calculate intersection area between two rectangles."""

    x0 = max(first_bbox[0], second_bbox[0])
    y0 = max(first_bbox[1], second_bbox[1])

    x1 = min(first_bbox[2], second_bbox[2])
    y1 = min(first_bbox[3], second_bbox[3])

    return bbox_area([x0, y0, x1, y1])


def calculate_bbox_iou(
    first_bbox: list[float],
    second_bbox: list[float]
) -> float:
    """Calculate intersection over union."""

    intersection = intersection_area(
        first_bbox,
        second_bbox
    )

    union = (
        bbox_area(first_bbox)
        + bbox_area(second_bbox)
        - intersection
    )

    return intersection / union if union > 0 else 0.0


def calculate_bbox_ios(
    first_bbox: list[float],
    second_bbox: list[float]
) -> float:
    """Calculate intersection over the smaller rectangle."""

    intersection = intersection_area(
        first_bbox,
        second_bbox
    )

    smaller_area = min(
        bbox_area(first_bbox),
        bbox_area(second_bbox)
    )

    return (
        intersection / smaller_area
        if smaller_area > 0
        else 0.0
    )


def expand_bbox(
    bbox: list[float],
    padding: float
) -> list[float]:
    """Expand a bounding box equally in all directions."""

    if not isfinite(padding) or padding < 0:
        raise ValueError("Invalid bounding box padding")

    return [
        bbox[0] - padding,
        bbox[1] - padding,
        bbox[2] + padding,
        bbox[3] + padding
    ]


def classify_text_span(
    span: dict,
    table_regions: list[dict] | None,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Classify a text span according to table-region coverage."""

    config = config or StructureProcessingConfig()

    result = deepcopy(span)

    result.update({
        "content_region": None,
        "table_coverage": None,
        "matched_table_id": None
    })

    # None means detection was unavailable or failed.
    if table_regions is None:

        result["content_region"] = "unavailable"

        return result

    span_bbox = span["bbox"]
    span_area = bbox_area(span_bbox)

    if span_area <= 0:

        result["content_region"] = "ambiguous"

        return result

    maximum_coverage = 0.0
    matched_table_id = None

    for table in table_regions:

        if (
            table["document_id"] != span["document_id"]
            or table["page_number"] != span["page_number"]
        ):
            continue

        padded_table_bbox = expand_bbox(
            table["bbox"],
            config.table_region_padding
        )

        coverage = (
            intersection_area(
                span_bbox,
                padded_table_bbox
            )
            / span_area
        )

        if coverage > maximum_coverage:

            maximum_coverage = coverage

            matched_table_id = table["table_id"]

    if maximum_coverage >= config.table_coverage_threshold:

        content_region = "table"

    elif maximum_coverage <= config.prose_coverage_threshold:

        content_region = "prose"

    else:

        content_region = "ambiguous"

    result.update({
        "content_region": content_region,
        "table_coverage": maximum_coverage,
        "matched_table_id": matched_table_id
    })

    return result


def separate_page_spans(
    spans: list[dict],
    table_regions: list[dict] | None,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Separate prose, table and unresolved text spans."""

    config = config or StructureProcessingConfig()

    result = {
        "prose_spans": [],
        "table_spans": [],
        "ambiguous_spans": [],
        "unavailable_spans": []
    }

    region_mapping = {
        "prose": "prose_spans",
        "table": "table_spans",
        "ambiguous": "ambiguous_spans",
        "unavailable": "unavailable_spans"
    }

    for span in spans:

        classified = classify_text_span(
            span=span,
            table_regions=table_regions,
            config=config
        )

        output_category = region_mapping[
            classified["content_region"]
        ]

        result[output_category].append(
            classified
        )

    return result


def validate_span_separation(
    original_spans: list[dict],
    separated_spans: dict
) -> dict:
    """Verify that all original spans remain represented."""

    expected = Counter(
        span["span_id"]
        for span in original_spans
    )

    actual = Counter(
        span["span_id"]
        for category in (
            "prose_spans",
            "table_spans",
            "ambiguous_spans",
            "unavailable_spans"
        )
        for span in separated_spans[category]
    )

    unique = all(
        count == 1
        for counter in (expected, actual)
        for count in counter.values()
    )

    return {
        "passed": expected == actual and unique,
        "original_span_count": sum(expected.values()),
        "separated_span_count": sum(actual.values()),
        "unique_identities": unique,
        "missing_span_ids": dict(expected - actual),
        "extra_span_ids": dict(actual - expected)
    }


def extract_page_words(
    page: pymupdf.Page,
    document_id: str
) -> list[dict]:
    """Extract words with spatial metadata and source identity."""

    words = []

    page_number = page.number + 1

    for index, word in enumerate(
        page.get_text("words", sort=False)
    ):

        text = word[4]

        if not text.strip():
            continue

        words.append({
            "word_id": (
                f"{document_id}"
                f"_p{page_number}"
                f"_word{index}"
            ),
            "document_id": document_id,
            "page_number": page_number,
            "text": text,
            "bbox": list(word[:4]),
            "block_index": word[5],
            "line_index": word[6],
            "word_index": word[7]
        })

    return words



def assign_words_to_cells(
    words: list[dict],
    cell_boxes: list[list[float] | None],
    minimum_word_coverage: float = 0.5
) -> list[list[dict]]:
    """Assign each word to at most one unambiguous table cell."""

    assignments = [
        []
        for _ in cell_boxes
    ]

    for word in words:

        word_bbox = word["bbox"]

        word_area = bbox_area(word_bbox)

        if word_area <= 0:
            continue

        best_cell_index = None

        best_coverage = 0.0

        second_best_coverage = 0.0

        for cell_index, cell_bbox in enumerate(cell_boxes):

            if cell_bbox is None:
                continue

            coverage = (
                intersection_area(
                    word_bbox,
                    cell_bbox
                )
                / word_area
            )

            if coverage > best_coverage:

                second_best_coverage = best_coverage

                best_coverage = coverage

                best_cell_index = cell_index

            elif coverage > second_best_coverage:

                second_best_coverage = coverage

        if (
            best_cell_index is not None

            and best_coverage >= minimum_word_coverage

            and best_coverage - second_best_coverage > 0.05
        ):

            assignments[best_cell_index].append(
                deepcopy(word)
            )

    return assignments



def reconstruct_cell_text(
    words: list[dict],
    vertical_tolerance: float = 2.0
) -> str:
    """Reconstruct horizontal text rows inside a table cell."""

    if not words:
        return ""

    ordered_words = sorted(
        words,
        key=lambda word: (
            (word["bbox"][1] + word["bbox"][3]) / 2,
            word["bbox"][0]
        )
    )

    visual_rows = []

    for word in ordered_words:

        center_y = (
            word["bbox"][1] + word["bbox"][3]
        ) / 2

        if not visual_rows:

            visual_rows.append({
                "center_y": center_y,
                "words": [word]
            })

            continue

        current_row = visual_rows[-1]

        if (
            abs(center_y - current_row["center_y"])
            <= vertical_tolerance
        ):

            current_row["words"].append(word)

        else:

            visual_rows.append({
                "center_y": center_y,
                "words": [word]
            })

    row_texts = []

    for row in visual_rows:

        horizontal_words = sorted(
            row["words"],
            key=lambda word: word["bbox"][0]
        )

        row_text = " ".join(
            word["text"].strip()
            for word in horizontal_words
        )

        row_texts.append(row_text)

    return " ".join(row_texts)


def validate_cell_word_geometry(
    words: list[dict],
    cell_bbox,
    minimum_coverage: float = 0.80,
    vertical_tolerance: float = 2.0
) -> dict:
    """Validate source geometry for spatial cell recovery."""

    reasons = []

    def valid_bbox(bbox):

        return (
            isinstance(bbox, (list, tuple))
            and len(bbox) == 4
            and all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and isfinite(value)
                for value in bbox
            )
            and bbox[2] > bbox[0]
            and bbox[3] > bbox[1]
        )

    if not words:

        return {
            "passed": False,
            "reasons": ["No source words"]
        }

    if not valid_bbox(cell_bbox):

        return {
            "passed": False,
            "reasons": ["Invalid cell geometry"]
        }

    word_ids = [
        word.get("word_id")
        for word in words
    ]

    if (
        None in word_ids
        or len(word_ids) != len(set(word_ids))
    ):

        reasons.append(
            "Missing or duplicate word identities"
        )

    valid_words = []

    coverage_values = []

    for word in words:

        bbox = word.get("bbox")

        if not valid_bbox(bbox):

            reasons.append("Invalid source word geometry")

            continue

        if not word.get("text", "").strip():

            reasons.append("Empty source word")

            continue

        coverage = (
            intersection_area(bbox, cell_bbox)
            / bbox_area(bbox)
        )

        coverage_values.append(coverage)

        if coverage < minimum_coverage:

            reasons.append(
                "Insufficient word containment"
            )

        valid_words.append(word)

    # Group words by vertical center.
    def center_y(word):

        return (
            word["bbox"][1]
            + word["bbox"][3]
        ) / 2

    lines = []

    for word in sorted(
        valid_words,
        key=lambda word: (
            center_y(word),
            word["bbox"][0]
        )
    ):

        y = center_y(word)

        if (
            not lines
            or abs(y - lines[-1]["center_y"])
            > vertical_tolerance
        ):

            lines.append({
                "center_y": y,
                "words": [word]
            })

        else:

            lines[-1]["words"].append(word)

    # Reject significant horizontal overlap
    # between words on the same visual line.
    for line in lines:

        ordered = sorted(
            line["words"],
            key=lambda word: word["bbox"][0]
        )

        for previous, following in zip(
            ordered,
            ordered[1:]
        ):

            if (
                following["bbox"][0]
                < previous["bbox"][2] - 1.0
            ):

                reasons.append(
                    "Overlapping words on a visual line"
                )

    return {
        "passed": not reasons,

        "source_word_count": len(words),

        "visual_line_count": len(lines),

        "minimum_word_coverage": (
            min(coverage_values)
            if coverage_values else None
        ),

        "reasons": list(dict.fromkeys(reasons))
    }


def analyze_spatial_cell_recovery(
    raw_text: str | None,
    recovered_text: str | None,
    words: list[dict],
    cell_bbox
) -> dict:
    """Analyze whether spatial recovery is sufficiently supported."""

    raw = raw_text or ""

    recovered = recovered_text or ""

    raw_signature = "".join(raw.split())

    recovered_signature = "".join(
        recovered.split()
    )

    same_inventory = (
        Counter(raw_signature)
        == Counter(recovered_signature)
    )

    same_sequence = (
        raw_signature == recovered_signature
    )

    # Only allow comma relocation automatically.
    # Other punctuation can carry important meaning.
    raw_without_commas = raw_signature.replace(
        ",", ""
    )

    recovered_without_commas = (
        recovered_signature.replace(",", "")
    )

    comma_only_reordering = (

        same_inventory

        and raw_without_commas
        == recovered_without_commas

        and not same_sequence

    )

    geometry = validate_cell_word_geometry(
        words,
        cell_bbox
    )

    reconstructed_from_words = (
        reconstruct_cell_text(words)
        if geometry["passed"]
        else None
    )

    matches_source_reconstruction = (

        reconstructed_from_words == recovered

        and bool(recovered)

    )

    decision = "needs_review"

    reasons = []

    if not recovered.strip():

        reasons.append("Recovered text is empty")

    elif not same_inventory:

        reasons.append(
            "Character inventory mismatch"
        )

    elif not geometry["passed"]:

        reasons.append(
            "Source geometry validation failed"
        )

    elif not matches_source_reconstruction:

        reasons.append(
            "Recovered text does not match source words"
        )

    elif same_sequence:

        decision = "spatial_candidate"

        reasons.append(
            "Non-whitespace character sequence preserved"
        )

    elif comma_only_reordering:

        decision = "spatial_punctuation_recovery"

        reasons.append(
            "Comma relocation supported by source geometry"
        )

    else:

        reasons.append(
            "Complex character reordering requires review"
        )

    return {
        "decision": decision,

        "same_character_inventory": same_inventory,

        "same_character_sequence": same_sequence,

        "comma_only_reordering": comma_only_reordering,

        "matches_source_reconstruction": (
            matches_source_reconstruction
        ),

        "geometry": geometry,

        "reasons": reasons
    }


def _build_initial_cell_record(
    row_index: int,
    column_index: int,
    bbox: list[float] | None,
    raw_text: str | None,
    words: list[dict]
) -> dict:
    """Preserve raw cell text and a spatially recovered alternative."""

    recovered_text = reconstruct_cell_text(words)

    raw_normalized = (
        " ".join(raw_text.split())
        if raw_text is not None
        else ""
    )

    raw_characters = Counter(
        character
        for character in raw_normalized
        if not character.isspace()
    )

    recovered_characters = Counter(
        character
        for character in recovered_text
        if not character.isspace()
    )

    same_character_inventory = (
        raw_characters == recovered_characters
    )

    same_character_sequence = (
        "".join(raw_normalized.split())
        == "".join(recovered_text.split())
    )

    if recovered_text and same_character_sequence:

        selected_text = recovered_text

        recovery_status = "spatial_candidate"

    elif raw_text is not None:

        selected_text = raw_normalized

        recovery_status = (
            "needs_review"
            if recovered_text
            else "raw_fallback"
        )

    else:

        selected_text = None

        recovery_status = (
            "needs_review"
            if recovered_text
            else "missing_cell"
        )

    return {
        "row_index": row_index,
        "column_index": column_index,
        "bbox": deepcopy(bbox),
        "raw_text": raw_text,
        "recovered_text": recovered_text,
        "text": selected_text,
        "recovery_status": recovery_status,

        "same_character_inventory": (
            same_character_inventory
        ),

        "same_character_sequence": (
            same_character_sequence
        ),

        "source_word_ids": [
            word["word_id"]
            for word in words
        ],

        "source_words": deepcopy(words)
    }


def build_cell_record(
    row_index: int,
    column_index: int,
    bbox,
    raw_text: str | None,
    words: list[dict]
) -> dict:
    """Build a cell and evaluate additional recovery evidence."""

    cell = _build_initial_cell_record(
        row_index=row_index,
        column_index=column_index,
        bbox=bbox,
        raw_text=raw_text,
        words=words
    )

    # Preserve all previously accepted recovery paths.
    if cell["recovery_status"] != "needs_review":

        return cell

    recovery_analysis = analyze_spatial_cell_recovery(
        raw_text=cell["raw_text"],
        recovered_text=cell["recovered_text"],
        words=words,
        cell_bbox=bbox
    )

    cell["recovery_analysis"] = recovery_analysis

    if recovery_analysis["decision"] == (
        "spatial_punctuation_recovery"
    ):

        cell["text"] = cell["recovered_text"]

        cell["recovery_status"] = (
            "spatial_punctuation_recovery"
        )

    return cell


def build_table_candidate(
    table,
    document_id: str,
    page_number: int,
    strategy: str,
    candidate_index: int
) -> dict:
    """Convert a PyMuPDF table into an independent record."""

    header = table.header

    return {
        "candidate_id": (
            f"{document_id}"
            f"_p{page_number}"
            f"_{strategy}"
            f"_candidate{candidate_index}"
        ),
        "document_id": document_id,
        "page_number": page_number,
        "strategy": strategy,
        "bbox": list(table.bbox),
        "row_count": table.row_count,
        "column_count": table.col_count,
        "raw_rows": deepcopy(table.extract()),
        "cell_boxes": [
            [
                list(cell) if cell is not None else None
                for cell in row.cells
            ]
            for row in table.rows
        ],
        "header_names": (
            list(header.names)
            if header is not None and header.names
            else []
        ),
        "header_external": (
            bool(header.external)
            if header is not None
            else None
        ),
        "header_bbox": (
            list(header.bbox)
            if header is not None
            and header.bbox is not None
            else None
        ),
        "header_cells": (
            [
                list(cell) if cell is not None else None
                for cell in header.cells
            ]
            if header is not None
            and header.cells
            else []
        )
    }


def analyze_table_candidate(
    candidate: dict
) -> dict:
    """Calculate basic candidate quality indicators."""

    rows = candidate["raw_rows"]

    expected_cells = (
        candidate["row_count"]
        * candidate["column_count"]
    )

    populated_cells = sum(
        cell is not None and bool(str(cell).strip())
        for row in rows
        for cell in row
    )

    populated_ratio = (
        populated_cells / expected_cells
        if expected_cells > 0
        else 0.0
    )

    geometry_count = sum(
        cell is not None
        for row in candidate["cell_boxes"]
        for cell in row
    )

    geometry_ratio = (
        geometry_count / expected_cells
        if expected_cells > 0
        else 0.0
    )

    rectangular_grid = (
        len(rows) == candidate["row_count"]
        and len(candidate["cell_boxes"])
        == candidate["row_count"]
        and all(
            len(row) == candidate["column_count"]
            for row in rows
        )
        and all(
            len(row) == candidate["column_count"]
            for row in candidate["cell_boxes"]
        )
    )

    valid = (
        candidate["row_count"] >= 2
        and candidate["column_count"] >= 2
        and rectangular_grid
        and bbox_area(candidate["bbox"]) > 0
        and populated_cells > 0
    )

    quality_score = (
        60 * populated_ratio
        + 40 * geometry_ratio
    )

    return {
        "valid": valid,
        "rectangular_grid": rectangular_grid,
        "populated_cells": populated_cells,
        "expected_cells": expected_cells,
        "populated_ratio": populated_ratio,
        "geometry_ratio": geometry_ratio,
        "quality_score": quality_score
    }


def select_table_candidates(
    candidates: list[dict],
    iou_threshold: float = 0.5,
    ios_threshold: float = 0.85
) -> dict:
    """Select non-competing table candidates."""

    valid_candidates = []
    rejected_candidates = []

    for candidate in candidates:

        record = deepcopy(candidate)

        analysis = analyze_table_candidate(record)

        record["candidate_analysis"] = analysis

        if analysis["valid"]:

            valid_candidates.append(record)

        else:

            rejected_candidates.append({
                **record,
                "rejection_reason": "Invalid table candidate"
            })

    ranked_candidates = sorted(
        valid_candidates,
        key=lambda candidate: (
            -candidate["candidate_analysis"]["quality_score"],
            candidate["strategy"] != "lines",
            -bbox_area(candidate["bbox"]),
            candidate["candidate_id"]
        )
    )

    selected = []

    for candidate in ranked_candidates:

        competing_candidate = None

        for existing in selected:

            if (
                existing["document_id"]
                != candidate["document_id"]
                or existing["page_number"]
                != candidate["page_number"]
            ):
                continue

            iou = calculate_bbox_iou(
                candidate["bbox"],
                existing["bbox"]
            )

            ios = calculate_bbox_ios(
                candidate["bbox"],
                existing["bbox"]
            )

            if (
                iou >= iou_threshold
                or ios >= ios_threshold
            ):

                competing_candidate = existing

                break

        if competing_candidate is not None:

            rejected_candidates.append({
                **candidate,
                "rejection_reason": "Competing table region",
                "competing_candidate_id": (
                    competing_candidate["candidate_id"]
                )
            })

        else:

            selected.append(candidate)

    selected.sort(
        key=lambda candidate: (
            candidate["document_id"],
            candidate["page_number"],
            candidate["bbox"][1],
            candidate["bbox"][0]
        )
    )

    return {
        "selected_candidates": selected,
        "rejected_candidates": rejected_candidates
    }


def detect_page_table_candidates(
    page: pymupdf.Page,
    document_id: str,
    strategies: tuple[str, ...] = ("lines",)
) -> dict:
    """Detect tables and retain strategy-level diagnostics."""

    candidates = []

    strategy_results = []

    for strategy in strategies:

        try:

            adaptive_result = find_tables_adaptively(
                page=page,
                strategy=strategy
            )

            if not adaptive_result["detection_available"]:

                raise RuntimeError(
                    "Adaptive table detection incomplete: "
                    f"{adaptive_result['attempts']}"
                )

            finder = adaptive_result["finder"]


            strategy_candidates = [

                build_table_candidate(
                    table=table,
                    document_id=document_id,
                    page_number=page.number + 1,
                    strategy=strategy,
                    candidate_index=index
                )

                for index, table in enumerate(
                    finder.tables
                )

            ]

            candidates.extend(strategy_candidates)

            strategy_results.append({
                "strategy": strategy,
                "status": "completed",
                "candidate_count": len(
                    strategy_candidates
                ),
                "error": None
            })

        except Exception as error:

            strategy_results.append({
                "strategy": strategy,
                "status": "failed",
                "candidate_count": None,
                "error": (
                    f"{type(error).__name__}: {error}"
                )
            })

    available = any(
        result["status"] == "completed"
        for result in strategy_results
    )

    return {
        "document_id": document_id,
        "page_number": page.number + 1,
        "table_detection_available": available,
        "candidates": candidates,
        "strategy_results": strategy_results
    }


def build_structured_table(
    candidate: dict,
    table_index: int,
    page_words: list[dict],
    source: str,
    page_width: float,
    page_height: float
) -> dict:
    """Convert a selected candidate into a structured table."""

    document_id = candidate["document_id"]
    page_number = candidate["page_number"]

    table_id = (
        f"{document_id}"
        f"_p{page_number}"
        f"_table{table_index}"
    )

    row_count = candidate["row_count"]
    column_count = candidate["column_count"]

    table_bbox = candidate["bbox"]

    analysis = analyze_table_candidate(candidate)

    if not analysis["valid"]:
        raise ValueError("Invalid table candidate")

    # Select words belonging to this table.
    table_words = []

    for word in page_words:

        if (
            word["document_id"] != document_id
            or word["page_number"] != page_number
        ):
            continue

        word_area = bbox_area(word["bbox"])

        if word_area <= 0:
            continue

        coverage = (
            intersection_area(
                word["bbox"],
                table_bbox
            )
            / word_area
        )

        if coverage >= 0.5:
            table_words.append(word)

    # Convert the two-dimensional cell geometry
    # into a flat list.
    flat_cell_boxes = [

        cell_bbox

        for row in candidate["cell_boxes"]

        for cell_bbox in row

    ]

    word_assignments = assign_words_to_cells(
        words=table_words,
        cell_boxes=flat_cell_boxes
    )

    structured_rows = []

    assigned_word_ids = []

    recovery_statistics = Counter()

    for row_index in range(row_count):

        row_cells = []

        for column_index in range(column_count):

            flat_index = (
                row_index * column_count
                + column_index
            )

            cell = build_cell_record(
                row_index=row_index,
                column_index=column_index,
                bbox=flat_cell_boxes[flat_index],
                raw_text=candidate["raw_rows"][
                    row_index
                ][column_index],
                words=word_assignments[flat_index]
            )

            cell.update({
                "cell_id": (
                    f"{table_id}"
                    f"_r{row_index}"
                    f"_c{column_index}"
                ),
                "page_number": page_number,
                "source_word_count": len(
                    cell["source_word_ids"]
                ),
                "needs_review": (
                    cell["recovery_status"]
                    == "needs_review"
                )
            })

            assigned_word_ids.extend(
                cell["source_word_ids"]
            )

            recovery_statistics[
                cell["recovery_status"]
            ] += 1

            row_cells.append(cell)

        structured_rows.append({
            "row_id": (
                f"{table_id}_row{row_index}"
            ),
            "row_index": row_index,
            "page_number": page_number,
            "cells": row_cells,
            "text_values": [
                cell["text"]
                for cell in row_cells
            ]
        })

    assigned_word_id_set = set(
        assigned_word_ids
    )

    unassigned_words = [

        deepcopy(word)

        for word in table_words

        if word["word_id"]
        not in assigned_word_id_set

    ]

    expected_word_counts = Counter(
        word["word_id"]
        for word in table_words
    )

    actual_word_counts = Counter(
        assigned_word_ids
    )

    actual_word_counts.update(
        word["word_id"]
        for word in unassigned_words
    )

    word_conservation = (
        expected_word_counts == actual_word_counts
        and all(
            count == 1
            for count in expected_word_counts.values()
        )
    )

    return {
        "table_id": table_id,
        "table_index": table_index,

        "candidate_id": candidate["candidate_id"],
        "strategy": candidate["strategy"],

        "document_id": document_id,
        "source": source,

        "page_index": page_number - 1,
        "page_number": page_number,
        "page_numbers": [page_number],

        "page_width": page_width,
        "page_height": page_height,

        "bbox": deepcopy(table_bbox),

        "row_count": row_count,
        "column_count": column_count,
        "cell_count": row_count * column_count,

        "raw_rows": deepcopy(
            candidate["raw_rows"]
        ),

        "rows": structured_rows,

        "header_metadata": {
            "names": deepcopy(
                candidate["header_names"]
            ),
            "external": candidate[
                "header_external"
            ],
            "bbox": deepcopy(
                candidate["header_bbox"]
            ),
            "cells": deepcopy(
                candidate["header_cells"]
            )
        },

        "candidate_analysis": analysis,

        "recovery_statistics": dict(
            recovery_statistics
        ),

        "review_cell_count": sum(
            cell["needs_review"]
            for row in structured_rows
            for cell in row["cells"]
        ),

        "table_word_count": len(table_words),

        "assigned_word_count": len(
            assigned_word_ids
        ),

        "unassigned_words": unassigned_words,

        "word_source_conservation": (
            word_conservation
        ),

        "caption": None,
        "caption_id": None,

        "caption_association_status": (
            "unresolved"
        )
    }


def normalize_cell_text(
    text: str | None
) -> str:
    """Normalize whitespace in cell text."""

    if text is None:
        return ""

    return " ".join(text.split())


def cell_text_signature(
    text: str | None
) -> str:
    """Compare text while ignoring whitespace and case."""

    return "".join(
        character
        for character in (text or "").casefold()
        if not character.isspace()
    )


def resolve_table_headers(
    table: dict
) -> dict:
    """Resolve column names while retaining all data rows."""

    column_count = table["column_count"]

    metadata = table["header_metadata"]

    detected_names = metadata.get(
        "names",
        []
    )

    first_row_values = (

        table["rows"][0]["text_values"]

        if table["rows"]

        else []

    )

    column_names = []

    used_names = set()

    for column_index in range(column_count):

        detected_name = ""

        if column_index < len(detected_names):

            detected_name = normalize_cell_text(
                detected_names[column_index]
            )

        first_row_name = ""

        if column_index < len(first_row_values):

            first_row_name = normalize_cell_text(
                first_row_values[column_index]
            )

        # Prefer the spatially recovered header
        # when the character sequence agrees.
        if (
            metadata.get("external") is False
            and detected_name
            and first_row_name
            and cell_text_signature(detected_name)
            == cell_text_signature(first_row_name)
        ):

            detected_name = first_row_name

        base_name = (
            detected_name
            or f"column_{column_index + 1}"
        )

        unique_name = base_name

        suffix = 2

        while unique_name.casefold() in used_names:

            unique_name = (
                f"{base_name}_{suffix}"
            )

            suffix += 1

        used_names.add(
            unique_name.casefold()
        )

        column_names.append(unique_name)

    first_row_matches_header = (

        len(first_row_values) == column_count

        and len(detected_names) == column_count

        and all(
            normalize_cell_text(name)
            for name in detected_names
        )

        and all(

            cell_text_signature(value)
            == cell_text_signature(name)

            for value, name in zip(
                first_row_values,
                detected_names
            )

        )

    )

    if metadata.get("external") is True:

        header_status = (
            "external_header_candidate"
        )

        header_row_index = None

    elif first_row_matches_header:

        header_status = (
            "internal_header_candidate"
        )

        header_row_index = 0

    else:

        header_status = "unresolved"

        header_row_index = None

    return {
        "column_names": column_names,
        "column_count": column_count,
        "header_status": header_status,
        "header_row_index": header_row_index
    }


def enrich_table_structure(
    table: dict
) -> dict:
    """Add column metadata and semantic row mappings."""

    enriched = deepcopy(table)

    resolution = resolve_table_headers(
        enriched
    )

    enriched["header_resolution"] = resolution

    column_names = resolution[
        "column_names"
    ]

    header_row_index = resolution[
        "header_row_index"
    ]

    for row in enriched["rows"]:

        row["is_header_candidate"] = (
            row["row_index"] == header_row_index
        )

        row["column_values"] = {

            column_names[cell["column_index"]]:
            cell["text"]

            for cell in row["cells"]

        }

    return enriched


def extract_page_tables(
    page: pymupdf.Page,
    document_id: str,
    source: str,
    strategies: tuple[str, ...] = ("lines",),
    iou_threshold: float = 0.5,
    ios_threshold: float = 0.85
) -> dict:
    """Execute the complete page-level table extraction pipeline."""

    detection = detect_page_table_candidates(
        page=page,
        document_id=document_id,
        strategies=strategies
    )

    base_result = {
        "document_id": document_id,
        "source": source,
        "page_index": page.number,
        "page_number": page.number + 1,
        "page_width": float(page.cropbox.width),
        "page_height": float(page.cropbox.height),
        "strategy_results": detection[
            "strategy_results"
        ]
    }

    if not detection[
        "table_detection_available"
    ]:

        return {
            **base_result,
            "table_detection_available": False,
            "table_count": None,
            "tables": None,
            "selected_candidates": [],
            "rejected_candidates": [],
            "error": (
                "All table detection strategies failed"
            )
        }

    selection = select_table_candidates(
        candidates=detection["candidates"],
        iou_threshold=iou_threshold,
        ios_threshold=ios_threshold
    )

    selected = selection[
        "selected_candidates"
    ]

    rejected = selection[
        "rejected_candidates"
    ]

    tables = []

    try:

        page_words = (
            extract_page_words(
                page,
                document_id
            )
            if selected
            else []
        )

        for table_index, candidate in enumerate(
            selected
        ):

            structured = build_structured_table(
                candidate=candidate,
                table_index=table_index,
                page_words=page_words,
                source=source,
                page_width=base_result[
                    "page_width"
                ],
                page_height=base_result[
                    "page_height"
                ]
            )

            structured = enrich_table_structure(
                structured
            )

            tables.append(structured)

    except Exception as error:

        return {
            **base_result,
            "table_detection_available": True,
            "table_processing_available": False,
            "table_count": None,
            "tables": None,
            "selected_candidates": selected,
            "rejected_candidates": rejected,
            "partial_tables": tables,
            "error": (
                f"{type(error).__name__}: {error}"
            )
        }

    return {
        **base_result,
        "table_detection_available": True,
        "table_processing_available": True,

        "table_count": len(tables),
        "tables": tables,

        "selected_candidate_count": len(
            selected
        ),

        "rejected_candidate_count": len(
            rejected
        ),

        "selected_candidates": selected,
        "rejected_candidates": rejected,

        "error": None
    }


def is_terminal_caption(
    caption: dict,
    page_record: dict,
    tolerance: float = 1.0
) -> bool:
    """Check whether meaningful content follows a caption."""

    caption_bottom = caption["bbox"][3]

    for category in (
        "paragraphs",
        "headings",
        "tables",
        "table_captions",
        "other_lines"
    ):

        for item in page_record.get(category, []) or []:

            if item.get("line_id") == caption["line_id"]:
                continue

            bbox = item.get("bbox")

            if bbox is None:
                return False

            if bbox[1] >= caption_bottom - tolerance:
                return False

    separation = page_record.get(
        "span_separation",
        {}
    )

    for category in (
        "ambiguous_spans",
        "unavailable_spans"
    ):

        for span in separation.get(category, []):

            if span["bbox"][3] > caption_bottom:
                return False

    return True


def is_first_meaningful_table(
    table: dict,
    page_record: dict,
    tolerance: float = 1.0
) -> bool:
    """Check whether meaningful content precedes a table."""

    table_top = table["bbox"][1]

    for category in (
        "paragraphs",
        "headings",
        "table_captions",
        "other_lines"
    ):

        for item in page_record.get(category, []) or []:

            bbox = item.get("bbox")

            if bbox is None:
                return False

            if bbox[1] < table_top - tolerance:
                return False

    for other_table in page_record.get("tables", []) or []:

        if other_table["table_id"] == table["table_id"]:
            continue

        if other_table["bbox"][1] < table_top - tolerance:
            return False

    separation = page_record.get(
        "span_separation",
        {}
    )

    for category in (
        "ambiguous_spans",
        "unavailable_spans"
    ):

        for span in separation.get(category, []):

            if span["bbox"][1] < table_top:
                return False

    return True


def analyze_caption_table_relationship(
    caption: dict,
    table: dict,
    caption_page: dict,
    table_page: dict,
    maximum_same_page_gap_ratio: float = 0.20,
    minimum_cross_page_caption_position: float = 0.70,
    maximum_cross_page_table_position: float = 0.25
) -> dict:
    """Evaluate evidence for a caption-table association."""

    result = {
        "caption_id": caption["line_id"],
        "table_id": table["table_id"],
        "compatible": False,
        "association_type": None,
        "score": 0.0,
        "reasons": []
    }

    if caption["document_id"] != table["document_id"]:

        result["reasons"].append(
            "Different documents"
        )

        return result

    page_difference = (
        table["page_number"]
        - caption["page_number"]
    )

    if page_difference not in (0, 1):

        result["reasons"].append(
            "Table is not on the same or next page"
        )

        return result

    caption_height = caption_page["page_height"]

    table_height = table_page["page_height"]

    if min(caption_height, table_height) <= 0:

        result["reasons"].append(
            "Invalid page dimensions"
        )

        return result

    caption_bbox = caption["bbox"]

    table_bbox = table["bbox"]

    # Same-page association.
    if page_difference == 0:

        vertical_gap = (
            table_bbox[1] - caption_bbox[3]
        )

        maximum_gap = (
            maximum_same_page_gap_ratio
            * caption_height
        )

        horizontal_overlap = max(
            0.0,
            min(caption_bbox[2], table_bbox[2])
            - max(caption_bbox[0], table_bbox[0])
        )

        if not (
            0 <= vertical_gap <= maximum_gap
            and horizontal_overlap > 0
        ):

            result["reasons"].append(
                "Insufficient same-page geometry"
            )

            return result

        for category in (
            "headings",
            "paragraphs",
            "table_captions",
            "tables",
            "other_lines"
        ):

            for item in caption_page.get(category, []) or []:

                if (
                    item.get("line_id") == caption["line_id"]
                    or item.get("table_id") == table["table_id"]
                ):
                    continue

                bbox = item.get("bbox")

                if bbox is None:
                    continue

                if (
                    bbox[1] >= caption_bbox[3]
                    and bbox[3] <= table_bbox[1]
                ):

                    result["reasons"].append(
                        "Intervening meaningful content"
                    )

                    return result

        result.update({
            "compatible": True,
            "association_type": "same_page",
            "score": 100 - (
                20 * vertical_gap / maximum_gap
                if maximum_gap > 0
                else 0
            )
        })

        result["reasons"].append(
            "Nearby table below caption"
        )

        return result

    # Cross-page association.
    relative_caption_bottom = (
        caption_bbox[3] / caption_height
    )

    relative_table_top = (
        table_bbox[1] / table_height
    )

    terminal_caption = is_terminal_caption(
        caption,
        caption_page
    )

    first_table = is_first_meaningful_table(
        table,
        table_page
    )

    result.update({
        "relative_caption_bottom": relative_caption_bottom,
        "relative_table_top": relative_table_top,
        "terminal_caption": terminal_caption,
        "first_meaningful_table": first_table
    })

    if not terminal_caption:

        result["reasons"].append(
            "Meaningful content follows caption"
        )

        return result

    if not first_table:

        result["reasons"].append(
            "Meaningful content precedes table"
        )

        return result

    if (
        relative_table_top
        > maximum_cross_page_table_position
    ):

        result["reasons"].append(
            "Table is too far down the next page"
        )

        return result

    score = 80.0

    result["reasons"].append(
        "Caption is terminal meaningful content"
    )

    result["reasons"].append(
        "Table is first meaningful content on the next page"
    )

    if (
        relative_caption_bottom
        >= minimum_cross_page_caption_position
    ):

        score += 10

        result["reasons"].append(
            "Caption near physical page bottom"
        )

    score += 10 * (
        1 - relative_table_top
    )

    result.update({
        "compatible": True,
        "association_type": "cross_page",
        "score": min(score, 100.0)
    })

    return result


def associate_table_captions(
    page_records: list[dict],
    minimum_score_difference: float = 10.0
) -> dict:
    """Associate captions with unique compatible table records."""

    pages = deepcopy(page_records)

    page_lookup = {}

    captions = []
    tables = []

    for page in pages:

        page_key = (
            page["document_id"],
            page["page_number"]
        )

        if page_key in page_lookup:
            raise ValueError(
                "Duplicate document page"
            )

        page_lookup[page_key] = page

        captions.extend(
            page.get("table_captions", [])
        )

        tables.extend(
            page.get("tables") or []
        )

    table_lookup = {
        table["table_id"]: table
        for table in tables
    }

    if len(table_lookup) != len(tables):
        raise ValueError("Duplicate table IDs")

    # Reset previous associations before recalculating.
    for table in tables:

        table["caption"] = None
        table["caption_id"] = None

        table["caption_association_status"] = (
            "unresolved"
        )

        for field in (
            "caption_page_number",
            "caption_association_type",
            "caption_association_score"
        ):

            table.pop(field, None)

    associations = []

    proposed_matches = []

    for caption in captions:

        caption["association_status"] = (
            "unresolved"
        )

        caption["associated_table_id"] = None

        caption_page = page_lookup[(
            caption["document_id"],
            caption["page_number"]
        )]

        candidates = []

        for table in tables:

            if (
                table["document_id"]
                != caption["document_id"]
                or table["page_number"]
                not in (
                    caption["page_number"],
                    caption["page_number"] + 1
                )
            ):

                continue

            table_page = page_lookup[(
                table["document_id"],
                table["page_number"]
            )]

            analysis = (
                analyze_caption_table_relationship(
                    caption=caption,
                    table=table,
                    caption_page=caption_page,
                    table_page=table_page
                )
            )

            if analysis["compatible"]:
                candidates.append(analysis)

        candidates.sort(
            key=lambda candidate: (
                -candidate["score"],
                candidate["table_id"]
            )
        )

        association = {
            "caption_id": caption["line_id"],
            "caption_text": caption["caption_text"],
            "caption_page_number": (
                caption["page_number"]
            ),
            "status": "unresolved",
            "table_id": None,
            "candidates": candidates
        }

        if candidates:

            unique_match = (

                len(candidates) == 1

                or (

                    candidates[0]["score"]

                    - candidates[1]["score"]

                    >= minimum_score_difference

                )

            )

            if unique_match:

                proposed_matches.append({
                    "caption": caption,
                    "candidate": candidates[0],
                    "association": association
                })

            else:

                association["status"] = (
                    "needs_review"
                )

                caption["association_status"] = (
                    "needs_review"
                )

        associations.append(association)

    proposed_table_counts = Counter(
        match["candidate"]["table_id"]
        for match in proposed_matches
    )

    for match in proposed_matches:

        caption = match["caption"]

        candidate = match["candidate"]

        association = match["association"]

        table_id = candidate["table_id"]

        if proposed_table_counts[table_id] > 1:

            association["status"] = (
                "needs_review"
            )

            caption["association_status"] = (
                "needs_review"
            )

            continue

        table = table_lookup[table_id]

        table.update({
            "caption": caption["caption_text"],
            "caption_id": caption["line_id"],

            "caption_page_number": (
                caption["page_number"]
            ),

            "caption_association_status": (
                "associated"
            ),

            "caption_association_type": (
                candidate["association_type"]
            ),

            "caption_association_score": (
                candidate["score"]
            )
        })

        caption.update({
            "association_status": "associated",
            "associated_table_id": table_id
        })

        association.update({
            "status": "associated",
            "table_id": table_id
        })

    return {
        "page_records": pages,
        "associations": associations,
        "statistics": dict(
            Counter(
                association["status"]
                for association in associations
            )
        )
    }


def find_tables_adaptively(
    page,
    strategy: str = "lines"
) -> dict:
    """Detect tables using geometry-first layout fallback."""

    attempts = []

    finder = None

    for use_layout in (False, True):

        try:

            finder = page.find_tables(
                strategy=strategy,
                use_layout=use_layout
            )

            candidate_count = len(
                finder.tables
            )

            attempts.append({
                "strategy": strategy,

                "use_layout": use_layout,

                "status": "completed",

                "candidate_count": candidate_count,

                "error": None
            })

            if candidate_count > 0:

                return {
                    "finder": finder,

                    "detection_available": True,

                    "selected_use_layout": use_layout,

                    "fallback_used": use_layout,

                    "attempts": attempts
                }

        except Exception as error:

            attempts.append({
                "strategy": strategy,

                "use_layout": use_layout,

                "status": "failed",

                "candidate_count": None,

                "error": (
                    f"{type(error).__name__}: "
                    f"{error}"
                )
            })

    # Neither detector found a table.
    # Distinguish successful empty detection
    # from an incomplete detection attempt.
    all_attempts_completed = all(

        attempt["status"] == "completed"

        for attempt in attempts

    )

    return {
        "finder": (
            finder
            if all_attempts_completed
            else None
        ),

        "detection_available": (
            all_attempts_completed
        ),

        "selected_use_layout": None,

        "fallback_used": True,

        "attempts": attempts
    }
