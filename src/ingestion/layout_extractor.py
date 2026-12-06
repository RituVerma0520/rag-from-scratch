
"""Extract spatial text metadata from PDF pages."""

import pymupdf


def extract_page_spans(
    page: pymupdf.Page,
    document_id: str,
    source: str
) -> list[dict]:
    """Extract text spans while preserving layout and provenance."""

    if not document_id.strip():
        raise ValueError("Document ID is required")

    if not source.strip():
        raise ValueError("Document source is required")

    page_index = page.number
    page_number = page_index + 1

    page_data = page.get_text(
        "dict",
        sort=False
    )

    extracted_spans = []

    for block_index, block in enumerate(
        page_data["blocks"]
    ):

        # Ignore non-text blocks.
        if block["type"] != 0:
            continue

        for line_index, line in enumerate(
            block["lines"]
        ):

            for span_index, span in enumerate(
                line["spans"]
            ):

                text = span["text"]

                if not text.strip():
                    continue

                span_id = (
                    f"{document_id}"
                    f"_p{page_number}"
                    f"_b{block_index}"
                    f"_l{line_index}"
                    f"_s{span_index}"
                )

                extracted_spans.append({
                    "span_id": span_id,
                    "document_id": document_id,
                    "source": source,
                    "page_index": page_index,
                    "page_number": page_number,
                    "block_index": block_index,
                    "line_index": line_index,
                    "span_index": span_index,
                    "text": text,
                    "bbox": list(span["bbox"]),
                    "font": span["font"],
                    "font_size": float(span["size"]),
                    "font_flags": int(span["flags"])
                })

    return extracted_spans


def extract_page_layout(
    page: pymupdf.Page,
    document_id: str,
    source: str
) -> dict:
    """Create a standardized raw page layout record."""

    return {
        "document_id": document_id,
        "source": source,
        "page_index": page.number,
        "page_number": page.number + 1,
        "page_width": float(page.cropbox.width),
        "page_height": float(page.cropbox.height),
        "spans": extract_page_spans(
            page=page,
            document_id=document_id,
            source=source
        )
    }
