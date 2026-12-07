
"""Unified document-to-chunks orchestration and validation."""

import json

from collections import Counter
from copy import deepcopy
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from dataclasses import asdict

from src.chunking.config import ChunkingConfig

from src.chunking.token_budget import TokenBudget

from src.chunking.prose_chunker import (
    build_prose_chunks
)

from src.chunking.table_chunker import (
    build_table_chunks
)


CHUNK_SCHEMA_VERSION = "1.0.0"


SUPPORTED_CHUNK_TYPES = {
    "prose",
    "table"
}


REQUIRED_CHUNK_FIELDS = (
    "chunk_id",
    "chunk_index",
    "chunk_type",
    "document_id",
    "source",
    "text",
    "embedding_text",
    "embedding_token_count",
    "content_token_count",
    "page_numbers",
    "page_bboxes",
    "source_segments"
)


def normalize_chunk_record(
    chunk: dict
) -> dict:
    """Normalize shared chunk fields without losing metadata."""

    missing_fields = [

        field

        for field in REQUIRED_CHUNK_FIELDS

        if field not in chunk

    ]

    if missing_fields:

        raise ValueError(
            f"Missing chunk fields: {missing_fields}"
        )

    if chunk["chunk_type"] not in SUPPORTED_CHUNK_TYPES:

        raise ValueError(
            "Unsupported chunk type"
        )

    normalized = deepcopy(chunk)

    normalized["schema_version"] = (
        CHUNK_SCHEMA_VERSION
    )

    normalized["type_chunk_index"] = (
        chunk["chunk_index"]
    )

    common_defaults = {

        "section_heading": None,

        "caption": None,

        "caption_id": None,

        "caption_page_number": None,

        "category": None,

        "table_id": None,

        "needs_review": False,

        "sentence_ids": [],

        "logical_paragraph_ids": [],

        "source_paragraph_ids": [],

        "source_line_ids": [],

        "source_span_ids": [],

        "row_ids": [],

        "source_cell_ids": [],

        "source_word_ids": [],

        "line_source_segments": [],

        "formatting_segments": [],

        "separator_segments": [],

        "overlap_unit_ids": [],

        "overlap_token_count": 0,

        "contains_split_sentences": False,

        "contains_split_rows": False

    }

    for field, default in common_defaults.items():

        if field not in normalized:

            normalized[field] = deepcopy(default)

    return normalized


def is_valid_chunk_bbox(
    bbox
) -> bool:
    """Check finite, nondegenerate bounding-box coordinates."""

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


def get_chunk_reading_order_key(
    chunk: dict
) -> tuple:
    """Estimate physical reading order from first-page geometry."""

    pages = chunk["page_numbers"]

    if not pages:

        raise ValueError(
            "Chunk has no source pages"
        )

    first_page = min(pages)

    candidates = [

        entry["bbox"]

        for entry in chunk["page_bboxes"]

        if entry["page_number"] == first_page

        and is_valid_chunk_bbox(
            entry.get("bbox")
        )

    ]

    if candidates:

        bbox = min(
            candidates,

            key=lambda box: (
                box[1],
                box[0]
            )
        )

        geometry_missing = 0

        top = bbox[1]

        left = bbox[0]

    else:

        # Unknown geometry sorts after positioned
        # content on the same physical page.

        geometry_missing = 1

        top = 0.0

        left = 0.0

    return (

        first_page,

        geometry_missing,

        top,

        left,

        chunk["type_chunk_index"],

        chunk["chunk_id"]

    )


def order_document_chunks(
    chunks: list[dict]
) -> list[dict]:
    """Assign deterministic document-level chunk ordering."""

    ordered = [

        normalize_chunk_record(chunk)

        for chunk in chunks

    ]

    ordered.sort(
        key=get_chunk_reading_order_key
    )

    for index, chunk in enumerate(ordered):

        chunk["chunk_index"] = index

        chunk["reading_order_key"] = list(
            get_chunk_reading_order_key(chunk)
        )

        chunk["reading_order_geometry_available"] = (

            chunk["reading_order_key"][1] == 0

        )

    return ordered


def validate_document_chunks(
    chunks: list[dict],
    budget: TokenBudget
) -> dict:
    """Validate the common schema and complete chunk dataset."""

    errors = []

    warnings = []

    chunk_ids = Counter()

    expected_indices = list(
        range(len(chunks))
    )

    actual_indices = []

    oversized_chunk_ids = []

    missing_geometry_chunk_ids = []

    document_ids = set()

    previous_key = None

    for chunk in chunks:

        chunk_id = chunk.get(
            "chunk_id",
            "unknown_chunk"
        )

        chunk_ids[chunk_id] += 1

        missing_fields = [

            field

            for field in REQUIRED_CHUNK_FIELDS

            if field not in chunk

        ]

        if missing_fields:

            errors.append(
                f"{chunk_id}: missing fields "
                f"{missing_fields}"
            )

            continue

        actual_indices.append(
            chunk["chunk_index"]
        )

        document_ids.add(
            chunk["document_id"]
        )

        if chunk.get("schema_version") != (
            CHUNK_SCHEMA_VERSION
        ):

            errors.append(
                f"{chunk_id}: invalid schema version"
            )

        if chunk["chunk_type"] not in (
            SUPPORTED_CHUNK_TYPES
        ):

            errors.append(
                f"{chunk_id}: invalid chunk type"
            )

        text = chunk["text"]

        embedding_text = chunk["embedding_text"]

        if (
            not isinstance(text, str)
            or not text.strip()
        ):

            errors.append(
                f"{chunk_id}: empty source text"
            )

        if (
            not isinstance(embedding_text, str)
            or not embedding_text.strip()
        ):

            errors.append(
                f"{chunk_id}: empty embedding text"
            )

        else:

            actual_tokens = budget.count_tokens(
                embedding_text
            )

            if actual_tokens != (
                chunk["embedding_token_count"]
            ):

                errors.append(
                    f"{chunk_id}: token count mismatch"
                )

            if actual_tokens > budget.config.max_tokens:

                oversized_chunk_ids.append(
                    chunk_id
                )

                errors.append(
                    f"{chunk_id}: token limit exceeded"
                )

            expected_embedding = (

                budget.render_embedding_text(
                    text,
                    chunk.get("section_heading")
                )

                if chunk["chunk_type"] == "prose"

                else text

            )

            if embedding_text != expected_embedding:

                errors.append(
                    f"{chunk_id}: embedding rendering mismatch"
                )

        pages = chunk["page_numbers"]

        valid_pages = (

            isinstance(pages, list)

            and bool(pages)

            and all(

                type(page) is int and page > 0

                for page in pages

            )

        )

        if not valid_pages:

            errors.append(
                f"{chunk_id}: invalid source pages"
            )

            continue

        if pages != sorted(set(pages)):

            errors.append(
                f"{chunk_id}: unordered or duplicate pages"
            )

        if chunk.get("start_page_number") != pages[0]:

            errors.append(
                f"{chunk_id}: incorrect start page"
            )

        if chunk.get("end_page_number") != pages[-1]:

            errors.append(
                f"{chunk_id}: incorrect end page"
            )

        if chunk.get("is_cross_page") != (
            len(pages) > 1
        ):

            errors.append(
                f"{chunk_id}: incorrect cross-page status"
            )

        geometry_pages = set()

        for entry in chunk["page_bboxes"]:

            page_number = entry.get(
                "page_number"
            )

            if page_number not in pages:

                errors.append(
                    f"{chunk_id}: geometry page mismatch"
                )

            if not is_valid_chunk_bbox(
                entry.get("bbox")
            ):

                errors.append(
                    f"{chunk_id}: invalid bounding box"
                )

            else:

                geometry_pages.add(page_number)

        if set(pages) - geometry_pages:

            missing_geometry_chunk_ids.append(
                chunk_id
            )

            warnings.append(
                f"{chunk_id}: incomplete citation geometry"
            )

        # Source and synthetic formatting must
        # collectively account for chunk text.

        if chunk["chunk_type"] == "prose":

            formatting = chunk.get(
                "separator_segments",
                []
            )

        else:

            formatting = chunk.get(
                "formatting_segments",
                []
            )

        source_parts = (

            chunk["source_segments"]

            + formatting

        )

        intervals = []

        for part in source_parts:

            start = part.get(
                "chunk_start_offset"
            )

            end = part.get(
                "chunk_end_offset"
            )

            if not (

                type(start) is int

                and type(end) is int

                and 0 <= start < end <= len(text)

            ):

                errors.append(
                    f"{chunk_id}: invalid source offsets"
                )

                continue

            if text[start:end] != part.get("text"):

                errors.append(
                    f"{chunk_id}: source text mismatch"
                )

            intervals.append(
                (start, end)
            )

        cursor = 0

        for start, end in sorted(intervals):

            if start != cursor:

                errors.append(
                    f"{chunk_id}: source gap or overlap"
                )

            cursor = max(cursor, end)

        if cursor != len(text):

            errors.append(
                f"{chunk_id}: incomplete source coverage"
            )

        for segment in chunk["source_segments"]:

            if segment.get("page_number") not in pages:

                errors.append(
                    f"{chunk_id}: source segment page mismatch"
                )

        if not chunk["source_segments"]:

            errors.append(
                f"{chunk_id}: no original source content"
            )

        if chunk["chunk_type"] == "table":

            if not chunk.get("table_id"):

                errors.append(
                    f"{chunk_id}: missing table identity"
                )

            if not chunk.get("source_cell_ids"):

                errors.append(
                    f"{chunk_id}: missing cell identities"
                )

        elif chunk["chunk_type"] == "prose":

            if not chunk.get("logical_paragraph_ids"):

                errors.append(
                    f"{chunk_id}: missing paragraph identities"
                )

        order_key = get_chunk_reading_order_key(
            chunk
        )

        if previous_key is not None:

            if order_key < previous_key:

                errors.append(
                    f"{chunk_id}: incorrect reading order"
                )

        if chunk.get("reading_order_key") != list(
            order_key
        ):

            errors.append(
                f"{chunk_id}: incorrect stored order key"
            )

        previous_key = order_key

    duplicate_chunk_ids = [

        chunk_id

        for chunk_id, count in chunk_ids.items()

        if count > 1

    ]

    if duplicate_chunk_ids:

        errors.append(
            "Duplicate chunk identities"
        )

    if actual_indices != expected_indices:

        errors.append(
            "Global chunk indices are not sequential"
        )

    if len(document_ids) > 1:

        errors.append(
            "Multiple documents in single-document result"
        )

    return {

        "passed": not errors,

        "chunk_count": len(chunks),

        "unique_chunk_count": len(chunk_ids),

        "duplicate_chunk_ids": duplicate_chunk_ids,

        "oversized_chunk_ids": oversized_chunk_ids,

        "missing_geometry_chunk_ids": (
            missing_geometry_chunk_ids
        ),

        "errors": errors,

        "warnings": warnings

    }


def calculate_document_chunk_statistics(
    chunks: list[dict],
    budget: TokenBudget
) -> dict:
    """Calculate unified chunk and token statistics."""

    counts = [

        chunk["embedding_token_count"]

        for chunk in chunks

    ]

    type_counts = Counter({
        "prose": 0,
        "table": 0
    })

    type_token_counts = Counter({
        "prose": 0,
        "table": 0
    })

    token_distribution = Counter({

        "1-31": 0,

        "32-63": 0,

        "64-127": 0,

        "128-191": 0,

        "192-256": 0,

        "257+": 0

    })

    for chunk in chunks:

        chunk_type = chunk["chunk_type"]

        count = chunk["embedding_token_count"]

        type_counts[chunk_type] += 1

        type_token_counts[chunk_type] += count

        if count < 32:

            token_distribution["1-31"] += 1

        elif count < 64:

            token_distribution["32-63"] += 1

        elif count < 128:

            token_distribution["64-127"] += 1

        elif count < 192:

            token_distribution["128-191"] += 1

        elif count <= 256:

            token_distribution["192-256"] += 1

        else:

            token_distribution["257+"] += 1

    total_tokens = sum(counts)

    total_capacity = (

        len(chunks)

        * budget.config.max_tokens

    )

    return {

        "chunk_count": len(chunks),

        "chunk_type_counts": dict(type_counts),

        "chunk_type_token_counts": dict(
            type_token_counts
        ),

        "minimum_tokens": (
            min(counts) if counts else None
        ),

        "maximum_tokens": (
            max(counts) if counts else None
        ),

        "average_tokens": (

            total_tokens / len(counts)

            if counts else None

        ),

        "total_embedding_tokens": total_tokens,

        "total_content_tokens": sum(

            chunk["content_token_count"]

            for chunk in chunks

        ),

        "average_budget_utilization": (

            total_tokens / total_capacity

            if total_capacity else 0.0

        ),

        "token_distribution": dict(
            token_distribution
        ),

        "undersized_chunk_count": sum(

            count < budget.config.minimum_chunk_tokens

            for count in counts

        ),

        "oversized_chunk_count": sum(

            count > budget.config.max_tokens

            for count in counts

        ),

        "cross_page_chunk_count": sum(

            chunk["is_cross_page"]

            for chunk in chunks

        ),

        "review_chunk_count": sum(

            chunk["needs_review"]

            for chunk in chunks

        ),

        "split_sentence_chunk_count": sum(

            chunk["contains_split_sentences"]

            for chunk in chunks

        ),

        "split_row_chunk_count": sum(

            chunk["contains_split_rows"]

            for chunk in chunks

        ),

        "total_overlap_tokens": sum(

            chunk["overlap_token_count"]

            for chunk in chunks

        )

    }


def build_chunk_quality_report(
    document: dict,
    prose_result: dict,
    table_result: dict,
    chunks: list[dict],
    validation: dict
) -> dict:
    """Distinguish retrieval limitations from audit warnings."""

    empty_category_fallback_cells = []

    other_review_cells = []

    approved_cell_ids = []

    for table in table_result[
        "preparation"
    ]["tables"]:

        rows = (

            table["rows"]

            + table["header_rows"]

        )

        for row in rows:

            for cell in row["cells"]:

                if cell["selection_status"] == (
                    "approved_recovery"
                ):

                    approved_cell_ids.append(
                        cell["cell_id"]
                    )

                if not cell["needs_review"]:

                    continue

                informational = (

                    row.get("row_type") == "category"

                    and cell["selection_status"] == "empty"

                    and cell["recovery_status"] == "raw_fallback"

                )

                if informational:

                    empty_category_fallback_cells.append(
                        cell["cell_id"]
                    )

                else:

                    other_review_cells.append(
                        cell["cell_id"]
                    )

    withheld_row_ids = [

        entry["row_id"]

        for entry in table_result["withheld_rows"]

    ]

    review_chunk_ids = [

        chunk["chunk_id"]

        for chunk in chunks

        if chunk["needs_review"]

    ]

    ingestion_status = document.get(
        "processing_status"
    )

    ingestion_requires_review = (

        ingestion_status == "completed_with_review"

    )

    retrieval_content_requires_review = bool(

        withheld_row_ids

        or review_chunk_ids

        or other_review_cells

    )

    if not validation["passed"]:

        quality_status = "failed"

    elif retrieval_content_requires_review:

        quality_status = "content_review_required"

    elif ingestion_requires_review or validation["warnings"]:

        quality_status = "source_review_required"

    elif empty_category_fallback_cells:

        quality_status = "ready_with_information"

    else:

        quality_status = "ready"

    return {

        "quality_status": quality_status,

        "ingestion_status": ingestion_status,

        "prose_processing_status": prose_result[
            "processing_status"
        ],

        "table_processing_status": table_result[
            "processing_status"
        ],

        "ingestion_requires_review": (
            ingestion_requires_review
        ),

        "retrieval_content_requires_review": (
            retrieval_content_requires_review
        ),

        "withheld_row_ids": withheld_row_ids,

        "withheld_row_count": len(
            withheld_row_ids
        ),

        "review_chunk_ids": review_chunk_ids,

        "review_chunk_count": len(
            review_chunk_ids
        ),

        "other_review_cell_ids": (
            other_review_cells
        ),

        "approved_recovery_cell_ids": (
            approved_cell_ids
        ),

        "approved_recovery_cell_count": len(
            approved_cell_ids
        ),

        "informational_empty_category_cell_ids": (
            empty_category_fallback_cells
        ),

        "informational_empty_category_cell_count": len(
            empty_category_fallback_cells
        ),

        "validation_warnings": deepcopy(
            validation["warnings"]
        )

    }


def build_document_chunks(
    document: dict,
    budget: TokenBudget,
    header_overrides: dict | None = None,
    recovery_policy: str = "strict",
    approvals: dict | None = None,
    category_labels=None
) -> dict:
    """Generate a validated unified document chunk dataset."""

    required_fields = (

        "processing_status",

        "logical_paragraphs",

        "page_records",

        "tables",

        "source_conservation"

    )

    for field in required_fields:

        if field not in document:

            raise ValueError(
                f"Missing document field: {field}"
            )

    if document["processing_status"] not in (

        "completed",

        "completed_with_review"

    ):

        raise ValueError(
            "Document ingestion did not complete"
        )

    if not document["source_conservation"]["passed"]:

        raise ValueError(
            "Document source conservation failed"
        )

    document_ids = {

        record["document_id"]

        for records in (

            document["logical_paragraphs"],

            document["page_records"],

            document["tables"]

        )

        for record in records

    }

    if len(document_ids) > 1:

        raise ValueError(
            "Expected a single document"
        )

    document_id = next(

        iter(document_ids),

        document.get("document_id")

    )

    # 1. Generate prose chunks.

    prose_result = build_prose_chunks(

        logical_paragraphs=document[
            "logical_paragraphs"
        ],

        page_records=document[
            "page_records"
        ],

        budget=budget

    )

    # 2. Generate table chunks.

    table_result = build_table_chunks(

        tables=document["tables"],

        budget=budget,

        header_overrides=header_overrides,

        recovery_policy=recovery_policy,

        approvals=approvals,

        category_labels=category_labels

    )

    if not prose_result["source_conservation"]["passed"]:

        raise RuntimeError(
            "Prose source conservation failed"
        )

    if not table_result["source_conservation"]["passed"]:

        raise RuntimeError(
            "Table source conservation failed"
        )

    # 3. Normalize and order all chunks.

    chunks = order_document_chunks(

        prose_result["chunks"]

        + table_result["chunks"]

    )

    if any(

        chunk["document_id"] != document_id

        for chunk in chunks

    ):

        raise RuntimeError(
            "Chunk belongs to another document"
        )

    # 4. Validate the complete dataset.

    validation = validate_document_chunks(
        chunks,
        budget
    )

    if not validation["passed"]:

        raise RuntimeError(
            f"Unified chunk validation failed: "
            f"{validation['errors']}"
        )

    # 5. Calculate unified statistics.

    statistics = calculate_document_chunk_statistics(
        chunks,
        budget
    )

    # 6. Generate quality diagnostics.

    quality_report = build_chunk_quality_report(

        document,

        prose_result,

        table_result,

        chunks,

        validation

    )

    requires_review = (

        document["processing_status"]
        == "completed_with_review"

        or table_result["processing_status"]
        == "completed_with_review"

        or bool(validation["warnings"])

    )

    return {

        "schema_version": CHUNK_SCHEMA_VERSION,

        "document_id": document_id,

        "processing_status": (

            "completed_with_review"

            if requires_review

            else "completed"

        ),

        "chunking_config": asdict(
            budget.config
        ),

        "tokenizer_metadata": {

            "tokenizer_class": type(
                budget.tokenizer
            ).__name__,

            "tokenizer_name": getattr(

                budget.tokenizer,

                "name_or_path",

                None

            ),

            "effective_model_limit": (
                budget.effective_model_limit
            )

        },

        "recovery_policy": recovery_policy,

        "chunks": chunks,

        "statistics": statistics,

        "quality_report": quality_report,

        "validation": validation,

        "source_conservation": {

            "passed": True,

            "ingestion": deepcopy(
                document["source_conservation"]
            ),

            "prose": deepcopy(
                prose_result["source_conservation"]
            ),

            "table": deepcopy(
                table_result["source_conservation"]
            )

        },

        "ingestion_statistics": deepcopy(
            document.get("statistics", {})
        ),

        "prose_statistics": deepcopy(
            prose_result["statistics"]
        ),

        "table_statistics": deepcopy(
            table_result["statistics"]
        ),

        "table_audit": {

            "withheld_rows": deepcopy(
                table_result["withheld_rows"]
            ),

            "table_results": deepcopy(
                table_result["table_results"]
            ),

            "preparation": deepcopy(
                table_result["preparation"]
            )

        }

    }


def save_document_chunks(
    result: dict,
    output_path: str | Path
) -> Path:
    """Atomically persist a validated chunk dataset."""

    if not result.get("validation", {}).get("passed"):

        raise ValueError(
            "Cannot export an unvalidated chunk dataset"
        )

    if not result.get(
        "source_conservation", {}
    ).get("passed"):

        raise ValueError(
            "Cannot export failed source conservation"
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = None

    try:

        with NamedTemporaryFile(

            mode="w",

            encoding="utf-8",

            dir=output_path.parent,

            prefix=f".{output_path.name}.",

            suffix=".tmp",

            delete=False

        ) as file:

            temporary_path = Path(
                file.name
            )

            json.dump(

                result,

                file,

                ensure_ascii=False,

                indent=2,

                allow_nan=False

            )

            file.write("\n")

        temporary_path.replace(
            output_path
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):

            temporary_path.unlink()

    return output_path


def load_document_chunks(
    input_path: str | Path,
    budget: TokenBudget | None = None
) -> dict:
    """Load a persisted chunk dataset."""

    with Path(input_path).open(
        encoding="utf-8"
    ) as file:

        result = json.load(file)

    if result.get("schema_version") != (
        CHUNK_SCHEMA_VERSION
    ):

        raise ValueError(
            "Unsupported chunk dataset schema"
        )

    if not isinstance(
        result.get("chunks"),
        list
    ):

        raise ValueError(
            "Invalid chunk dataset"
        )

    if not result.get("validation", {}).get("passed"):

        raise ValueError(
            "Stored dataset failed validation"
        )

    if not result.get(
        "source_conservation", {}
    ).get("passed"):

        raise ValueError(
            "Stored source conservation failed"
        )

    if budget is not None:

        validation = validate_document_chunks(

            result["chunks"],

            budget

        )

        if not validation["passed"]:

            raise ValueError(
                f"Loaded chunk validation failed: "
                f"{validation['errors']}"
            )

    return result

