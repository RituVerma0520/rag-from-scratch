
"""Discover and resolve cross-page paragraph boundaries."""

from collections import defaultdict
from copy import deepcopy


def build_document_metadata_registry(
    page_records: list[dict]
) -> dict:
    """Index physical page records by document and page."""

    registry = {}

    for page in page_records:

        document_id = page["document_id"]

        page_number = page["page_number"]

        if not document_id:
            raise ValueError("Document ID is required")

        if type(page_number) is not int or page_number < 1:
            raise ValueError("Invalid physical page number")

        key = (
            document_id,
            page_number
        )

        if key in registry:
            raise ValueError(
                f"Duplicate page record: {key}"
            )

        registry[key] = deepcopy(page)

    return registry


def discover_cross_page_boundaries(
    paragraphs: list[dict]
) -> list[dict]:
    """Discover potential boundaries between physical pages."""

    grouped_paragraphs = defaultdict(list)

    seen_paragraph_ids = set()

    for paragraph in paragraphs:

        paragraph_id = paragraph["paragraph_id"]

        if paragraph_id in seen_paragraph_ids:
            raise ValueError(
                f"Duplicate paragraph ID: {paragraph_id}"
            )

        seen_paragraph_ids.add(paragraph_id)

        page_numbers = paragraph["page_numbers"]

        if len(page_numbers) != 1:
            raise ValueError(
                "Boundary discovery requires physical paragraphs"
            )

        page_number = page_numbers[0]

        if type(page_number) is not int or page_number < 1:
            raise ValueError("Invalid paragraph page number")

        if paragraph.get("page_number", page_number) != page_number:
            raise ValueError("Inconsistent paragraph page metadata")

        grouped_paragraphs[
            paragraph["document_id"]
        ].append(paragraph)

    boundaries = []

    for document_id in sorted(grouped_paragraphs):

        document_paragraphs = grouped_paragraphs[document_id]

        paragraphs_by_page = defaultdict(list)

        for paragraph in document_paragraphs:

            page_number = paragraph["page_numbers"][0]

            paragraphs_by_page[page_number].append(
                paragraph
            )

        page_numbers = sorted(paragraphs_by_page)

        for previous_page, next_page in zip(
            page_numbers,
            page_numbers[1:]
        ):

            previous_paragraphs = sorted(
                paragraphs_by_page[previous_page],
                key=lambda paragraph: paragraph["paragraph_index"]
            )

            next_paragraphs = sorted(
                paragraphs_by_page[next_page],
                key=lambda paragraph: paragraph["paragraph_index"]
            )

            previous_paragraph = previous_paragraphs[-1]

            next_paragraph = next_paragraphs[0]

            previous_id = previous_paragraph["paragraph_id"]

            next_id = next_paragraph["paragraph_id"]

            boundaries.append({
                "boundary_id": (
                    f"{previous_id}__to__{next_id}"
                ),

                "document_id": document_id,

                "previous_page_number": previous_page,
                "next_page_number": next_page,

                "previous_paragraph_id": previous_id,
                "next_paragraph_id": next_id,

                "page_gap": next_page - previous_page,

                "consecutive_pages": (
                    next_page - previous_page == 1
                )
            })

    return boundaries


def resolve_boundary_context(
    boundary: dict,
    registry: dict
) -> dict:
    """Retrieve the physical records required for evaluation."""

    document_id = boundary["document_id"]

    previous_page_key = (
        document_id,
        boundary["previous_page_number"]
    )

    next_page_key = (
        document_id,
        boundary["next_page_number"]
    )

    previous_page = registry.get(
        previous_page_key
    )

    next_page = registry.get(
        next_page_key
    )

    missing_components = []

    if previous_page is None:
        missing_components.append("previous_page")

    if next_page is None:
        missing_components.append("next_page")

    def find_paragraph(
        page_record,
        paragraph_id
    ):

        if page_record is None:
            return None

        paragraphs = page_record.get("paragraphs")

        if paragraphs is None:
            return None

        return next(
            (
                paragraph
                for paragraph in paragraphs

                if paragraph["paragraph_id"]
                == paragraph_id
            ),
            None
        )

    previous_paragraph = find_paragraph(
        previous_page,
        boundary["previous_paragraph_id"]
    )

    next_paragraph = find_paragraph(
        next_page,
        boundary["next_paragraph_id"]
    )

    if previous_paragraph is None:
        missing_components.append(
            "previous_paragraph"
        )

    if next_paragraph is None:
        missing_components.append(
            "next_paragraph"
        )

    return {
        "boundary": deepcopy(boundary),

        "context_status": (
            "resolved"
            if not missing_components
            else "unresolved"
        ),

        "missing_components": missing_components,

        "previous_page": deepcopy(previous_page),
        "next_page": deepcopy(next_page),

        "previous_paragraph": deepcopy(
            previous_paragraph
        ),

        "next_paragraph": deepcopy(
            next_paragraph
        )
    }


def extract_structural_boundary_features(
    context: dict,
    tolerance: float = 1.0
) -> dict:
    """Detect structural content between candidate paragraphs."""

    result = {
        "intervening_heading": None,
        "intervening_table": None,
        "intervening_caption": None,
        "intervening_other_content": None,

        "heading_ids": [],
        "table_ids": [],
        "caption_ids": [],
        "other_content_ids": []
    }

    if context["context_status"] != "resolved":
        return result

    previous_paragraph = context["previous_paragraph"]
    next_paragraph = context["next_paragraph"]

    previous_page = context["previous_page"]
    next_page = context["next_page"]

    previous_bbox = previous_paragraph.get("bbox")

    next_bbox = next_paragraph.get("bbox")

    if previous_bbox is None or next_bbox is None:
        return result

    previous_bottom = previous_bbox[3]

    next_top = next_bbox[1]

    def inspect_category(
        category,
        identity_field
    ):

        previous_items = previous_page.get(category)

        next_items = next_page.get(category)

        unavailable = (
            previous_items is None
            or next_items is None
        )

        detected_ids = []

        for item in previous_items or []:

            bbox = item.get("bbox")

            if bbox is None:

                unavailable = True
                continue

            if bbox[1] >= previous_bottom - tolerance:

                detected_ids.append(
                    item.get(identity_field)
                )

        for item in next_items or []:

            bbox = item.get("bbox")

            if bbox is None:

                unavailable = True
                continue

            if bbox[3] <= next_top + tolerance:

                detected_ids.append(
                    item.get(identity_field)
                )

        if detected_ids:
            return True, detected_ids

        if unavailable:
            return None, []

        return False, []

    categories = [
        (
            "headings",
            "line_id",
            "intervening_heading",
            "heading_ids"
        ),
        (
            "tables",
            "table_id",
            "intervening_table",
            "table_ids"
        ),
        (
            "table_captions",
            "line_id",
            "intervening_caption",
            "caption_ids"
        ),
        (
            "other_lines",
            "line_id",
            "intervening_other_content",
            "other_content_ids"
        )
    ]

    for (
        category,
        identity_field,
        feature,
        output_ids
    ) in categories:

        detected, identities = inspect_category(
            category,
            identity_field
        )

        result[feature] = detected

        result[output_ids] = identities

    # Unresolved spans may conceal intervening content.
    for page, reference, side in (
        (previous_page, previous_bottom, "previous"),
        (next_page, next_top, "next")
    ):

        separation = page.get("span_separation")

        if separation is None:

            if result["intervening_other_content"] is not True:
                result["intervening_other_content"] = None

            continue

        for category in (
            "ambiguous_spans",
            "unavailable_spans"
        ):

            spans = separation.get(category)

            if spans is None:

                if result["intervening_other_content"] is not True:
                    result["intervening_other_content"] = None

                continue

            for span in spans:

                bbox = span.get("bbox")

                if bbox is None:

                    if result["intervening_other_content"] is not True:
                        result["intervening_other_content"] = None

                    continue

                if side == "previous":

                    intervenes = (
                        bbox[3] > reference + tolerance
                    )

                else:

                    intervenes = (
                        bbox[1] < reference - tolerance
                    )

                if intervenes:

                    result["intervening_other_content"] = True

                    result["other_content_ids"].append(
                        span["span_id"]
                    )

    return result
