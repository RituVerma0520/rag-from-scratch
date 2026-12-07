
"""Orchestrate structure-aware PDF document ingestion."""

from collections import Counter
from pathlib import Path
from time import perf_counter

import pymupdf

from src.ingestion.config import (
    StructureProcessingConfig
)

from src.ingestion.layout_extractor import (
    extract_page_layout
)

from src.ingestion.typography import (
    enrich_spans_typography,
    estimate_dominant_body_font
)

from src.ingestion.line_reconstructor import (
    reconstruct_prose_lines,
    consolidate_page_visual_lines
)

from src.ingestion.structure_detector import (
    classify_page_lines
)

from src.ingestion.paragraph_reconstructor import (
    reconstruct_page_paragraphs,
    validate_page_structure_conservation
)

from src.ingestion.table_extractor import (
    extract_page_tables,
    separate_page_spans,
    validate_span_separation,
    associate_table_captions
)

from src.ingestion.boundary_detector import (
    build_document_metadata_registry,
    discover_cross_page_boundaries
)

from src.ingestion.continuation_engine import (
    evaluate_discovered_boundaries,
    summarize_boundary_evaluations
)

from src.ingestion.document_reconstructor import (
    collect_document_paragraphs,
    build_reconstruction_decision_map,
    inherit_document_sections,
    reconstruct_document_paragraphs,
    validate_source_conservation
)


def extract_raw_page_structure(
    page: pymupdf.Page,
    document_id: str,
    source: str,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Extract table-aware page layout and visual prose lines."""

    config = config or StructureProcessingConfig()

    layout = extract_page_layout(
        page=page,
        document_id=document_id,
        source=source
    )

    table_result = extract_page_tables(
        page=page,
        document_id=document_id,
        source=source
    )

    if (

        not table_result["table_detection_available"]

        or not table_result.get(
            "table_processing_available",
            False
        )

    ):

        raise RuntimeError(
            f"Table extraction failed on page "
            f"{page.number + 1}: "
            f"{table_result.get('error')}"
        )

    tables = table_result["tables"]

    for table in tables:

        if not table["word_source_conservation"]:

            raise RuntimeError(
                f"Table word conservation failed: "
                f"{table['table_id']}"
            )

    separated = separate_page_spans(
        layout["spans"],
        tables,
        config=config
    )

    span_validation = validate_span_separation(
        layout["spans"],
        separated
    )

    if not span_validation["passed"]:

        raise RuntimeError(
            f"Span conservation failed on page "
            f"{page.number + 1}"
        )

    enriched_spans = enrich_spans_typography(
        separated["prose_spans"]
    )

    extraction_lines = reconstruct_prose_lines(
        enriched_spans
    )

    visual_lines = consolidate_page_visual_lines(
        extraction_lines,
        config=config
    )

    expected_span_ids = Counter(
        span["span_id"]
        for span in enriched_spans
    )

    actual_span_ids = Counter(
        span_id
        for line in visual_lines
        for span_id in line["span_ids"]
    )

    if expected_span_ids != actual_span_ids:

        raise RuntimeError(
            f"Visual line span conservation failed on "
            f"page {page.number + 1}"
        )

    expected_line_ids = Counter(
        line["line_id"]
        for line in extraction_lines
    )

    actual_line_ids = Counter(
        source_line_id
        for line in visual_lines
        for source_line_id in line["source_line_ids"]
    )

    if expected_line_ids != actual_line_ids:

        raise RuntimeError(
            "Visual line identity conservation failed"
        )

    return {
        "document_id": document_id,

        "source": source,

        "page_number": layout["page_number"],

        "page_index": layout["page_index"],

        "page_width": layout["page_width"],

        "page_height": layout["page_height"],

        "raw_span_count": len(layout["spans"]),

        "tables": tables,

        "table_extraction_diagnostics": {
            "strategy_results": table_result.get(
                "strategy_results", []
            ),

            "selected_candidate_count": table_result.get(
                "selected_candidate_count", 0
            ),

            "rejected_candidate_count": table_result.get(
                "rejected_candidate_count", 0
            )
        },

        "span_separation": separated,

        "span_conservation": span_validation,

        "extraction_line_count": len(
            extraction_lines
        ),

        "visual_line_count": len(
            visual_lines
        ),

        "visual_lines": visual_lines,

        "extraction_availability": {
            "spans": True,
            "tables": True,
            "visual_lines": True
        }
    }


def process_page_structure(
    page_record: dict,
    body_font_size: float | None,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Classify visual lines and reconstruct physical paragraphs."""

    config = config or StructureProcessingConfig()

    classified_lines = classify_page_lines(
        lines=page_record["visual_lines"],

        page_height=page_record["page_height"],

        body_font_size=body_font_size,

        config=config
    )

    page_structure = reconstruct_page_paragraphs(
        classified_lines=classified_lines,

        initial_heading=None,

        config=config
    )

    conservation = validate_page_structure_conservation(
        classified_lines,
        page_structure
    )

    if not conservation["passed"]:

        raise RuntimeError(
            f"Page structure conservation failed: "
            f"{page_record['page_number']}"
        )

    return {
        **page_record,

        **page_structure,

        "body_font_size": body_font_size,

        "classified_lines": classified_lines,

        "structure_conservation": conservation,

        "extraction_availability": {
            **page_record["extraction_availability"],

            "paragraphs": True,

            "headings": True,

            "captions": True
        }
    }


def calculate_document_statistics(
    page_records: list[dict],
    reconstruction: dict,
    boundary_summary: dict,
    caption_statistics: dict
) -> dict:
    """Summarize document ingestion and reconstruction."""

    region_counts = Counter({
        "prose_spans": 0,
        "table_spans": 0,
        "ambiguous_spans": 0,
        "unavailable_spans": 0
    })

    for page in page_records:

        separation = page["span_separation"]

        for region in (
            "prose_spans",
            "table_spans",
            "ambiguous_spans",
            "unavailable_spans"
        ):

            region_counts[region] += len(
                separation[region]
            )

    tables = [
        table

        for page in page_records

        for table in page["tables"]
    ]

    logical_paragraphs = reconstruction[
        "logical_paragraphs"
    ]

    return {
        "processed_page_count": len(
            page_records
        ),

        "raw_span_count": sum(
            page["raw_span_count"]
            for page in page_records
        ),

        "span_distribution": dict(
            region_counts
        ),

        "extraction_line_count": sum(
            page["extraction_line_count"]
            for page in page_records
        ),

        "visual_line_count": sum(
            page["visual_line_count"]
            for page in page_records
        ),

        "physical_paragraph_count": (
            reconstruction["original_paragraph_count"]
        ),

        "logical_paragraph_count": (
            reconstruction["logical_paragraph_count"]
        ),

        "cross_page_paragraph_count": sum(
            paragraph["is_cross_page"]
            for paragraph in logical_paragraphs
        ),

        "merge_count": reconstruction["merge_count"],

        "heading_count": sum(
            len(page["headings"])
            for page in page_records
        ),

        "table_count": len(tables),

        "table_cell_count": sum(
            table["cell_count"]
            for table in tables
        ),

        "table_review_cell_count": sum(
            table["review_cell_count"]
            for table in tables
        ),

        "caption_count": sum(
            len(page["table_captions"])
            for page in page_records
        ),

        "caption_associations": caption_statistics,

        "boundary_statistics": boundary_summary
    }


def process_document_structure(
    raw_page_records: list[dict],
    config: StructureProcessingConfig | None = None
) -> dict:
    """Transform extracted page layouts into a structured document."""

    config = config or StructureProcessingConfig()

    ordered_pages = sorted(
        raw_page_records,
        key=lambda page: (
            page["document_id"],
            page["page_number"]
        )
    )

    page_keys = [
        (
            page["document_id"],
            page["page_number"]
        )
        for page in ordered_pages
    ]

    if len(page_keys) != len(set(page_keys)):

        raise ValueError(
            "Duplicate document page records"
        )

    document_ids = {
        page["document_id"]
        for page in ordered_pages
    }

    if len(document_ids) > 1:

        raise ValueError(
            "Expected pages from a single document"
        )

    all_visual_lines = [

        line

        for page in ordered_pages

        for line in page["visual_lines"]

    ]

    body_font_size = estimate_dominant_body_font(
        all_visual_lines
    )

    # Stage 1: Reconstruct physical page structures.
    page_records = [

        process_page_structure(
            page_record=page,
            body_font_size=body_font_size,
            config=config
        )

        for page in ordered_pages

    ]

    # Stage 2: Associate captions and tables.
    caption_result = associate_table_captions(
        page_records
    )

    page_records = caption_result[
        "page_records"
    ]

    # Stage 3: Collect observed physical paragraphs.
    physical_paragraphs = collect_document_paragraphs(
        page_records
    )

    # Stage 4: Build metadata registry.
    registry = build_document_metadata_registry(
        page_records
    )

    # Stage 5: Discover cross-page boundaries.
    boundaries = discover_cross_page_boundaries(
        physical_paragraphs
    )

    # Stage 6: Evaluate boundary evidence.
    evaluations = evaluate_discovered_boundaries(
        boundaries=boundaries,
        registry=registry,
        config=config
    )

    decision_map = build_reconstruction_decision_map(
        evaluations
    )

    # Stage 7: Attach inherited section context
    # only after continuation evaluation.
    page_records = inherit_document_sections(
        page_records
    )

    enriched_physical_paragraphs = (
        collect_document_paragraphs(
            page_records
        )
    )

    # Stage 8: Reconstruct logical paragraphs.
    reconstruction = reconstruct_document_paragraphs(
        ordered_paragraphs=(
            enriched_physical_paragraphs
        ),

        boundary_decisions=decision_map
    )

    logical_paragraphs = reconstruction[
        "logical_paragraphs"
    ]

    # Stage 9: Validate source conservation.
    conservation = validate_source_conservation(
        original_paragraphs=physical_paragraphs,

        logical_paragraphs=logical_paragraphs
    )

    if not conservation["passed"]:

        raise RuntimeError(
            "Document source conservation failed"
        )

    boundary_summary = summarize_boundary_evaluations(
        evaluations
    )

    statistics = calculate_document_statistics(
        page_records=page_records,

        reconstruction=reconstruction,

        boundary_summary=boundary_summary,

        caption_statistics=caption_result[
            "statistics"
        ]
    )

    review_required = (

        boundary_summary["needs_review_count"] > 0

        or statistics["table_review_cell_count"] > 0

        or statistics["span_distribution"][
            "ambiguous_spans"
        ] > 0

        or statistics["span_distribution"][
            "unavailable_spans"
        ] > 0

        or any(
            association["status"] != "associated"

            for association in caption_result[
                "associations"
            ]
        )

        or any(
            table["unassigned_words"]

            for page in page_records

            for table in page["tables"]
        )

    )

    return {
        "processing_status": (
            "completed_with_review"
            if review_required
            else "completed"
        ),

        "body_font_size": body_font_size,

        "page_records": page_records,

        "physical_paragraphs": (
            enriched_physical_paragraphs
        ),

        "logical_paragraphs": logical_paragraphs,

        "tables": [
            table
            for page in page_records
            for table in page["tables"]
        ],

        "discovered_boundaries": boundaries,

        "boundary_evaluations": evaluations,

        "caption_associations": (
            caption_result["associations"]
        ),

        "reconstruction_log": (
            reconstruction["reconstruction_log"]
        ),

        "source_conservation": conservation,

        "statistics": statistics
    }


def process_pdf_document(
    pdf_path: str | Path,
    document_id: str,
    start_page: int = 1,
    end_page: int | None = None,
    config: StructureProcessingConfig | None = None
) -> dict:
    """Process a PDF using inclusive, one-based physical page numbers."""

    config = config or StructureProcessingConfig()

    started_at = perf_counter()

    path = Path(pdf_path).expanduser().resolve()

    if not path.is_file():

        raise FileNotFoundError(path)

    if not document_id.strip():

        raise ValueError(
            "Document ID is required"
        )

    if type(start_page) is not int or start_page < 1:

        raise ValueError(
            "Invalid start page"
        )

    if end_page is not None:

        if type(end_page) is not int:

            raise ValueError(
                "Invalid end page"
            )

        if end_page < start_page:

            raise ValueError(
                "End page precedes start page"
            )

    raw_page_records = []

    with pymupdf.open(path) as document:

        if not document.is_pdf:

            raise ValueError(
                "Expected a PDF document"
            )

        if document.needs_pass:

            raise ValueError(
                "Password-protected PDFs are not supported"
            )

        total_pages = len(document)

        resolved_end_page = (

            end_page

            if end_page is not None

            else total_pages

        )

        if (
            start_page > total_pages

            or resolved_end_page > total_pages
        ):

            raise ValueError(
                f"Requested page range exceeds "
                f"document length: {total_pages}"
            )

        for page_index in range(
            start_page - 1,
            resolved_end_page
        ):

            page = document[page_index]

            page_record = extract_raw_page_structure(
                page=page,

                document_id=document_id,

                source=str(path),

                config=config
            )

            raw_page_records.append(
                page_record
            )

    result = process_document_structure(
        raw_page_records=raw_page_records,
        config=config
    )

    result.update({

        "document_id": document_id,

        "source": str(path),

        "document_page_count": total_pages,

        "processed_page_range": [
            start_page,
            resolved_end_page
        ],

        "is_partial_document": (

            start_page != 1

            or resolved_end_page != total_pages

        ),

        "processing_seconds": (
            perf_counter() - started_at
        )
    })

    return result
