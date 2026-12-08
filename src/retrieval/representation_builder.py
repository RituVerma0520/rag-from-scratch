
"""Build searchable retrieval units from canonical document chunks."""

from copy import deepcopy
from hashlib import sha256

from src.chunking.table_chunker import (
    render_table_context
)

from src.embeddings.embedding_identity import (
    calculate_embedding_fingerprint
)


REPRESENTATION_SCHEMA_VERSION = "1.0.0"

REPRESENTATION_STRATEGY = "prose_and_table_rows"


def build_representation_identity() -> dict:
    """Describe the searchable representation strategy."""

    return {
        "schema_version": REPRESENTATION_SCHEMA_VERSION,

        "strategy": REPRESENTATION_STRATEGY,

        "prose_granularity": "canonical_chunk",

        "table_granularity": "individual_row",

        "include_table_context": True,

        "include_table_category": True,

        "oversized_row_policy": "reject"
    }


def build_row_parent_mapping(
    chunks: list[dict]
) -> dict:
    """Map each table row to its canonical parent chunk."""

    row_to_parent = {}

    for chunk in chunks:

        if chunk["chunk_type"] != "table":
            continue

        if chunk.get("contains_split_rows", False):

            raise ValueError(
                "Split table rows require a separate "
                "retrieval representation policy"
            )

        for row_id in chunk["row_ids"]:

            if row_id in row_to_parent:

                raise ValueError(
                    f"Row has multiple parents: {row_id}"
                )

            row_to_parent[row_id] = chunk

    return row_to_parent


def build_prose_retrieval_unit(
    chunk: dict
) -> dict:
    """Use an existing prose chunk as a searchable unit."""

    return {
        "unit_id": chunk["chunk_id"],

        "unit_type": "prose",

        "document_id": chunk["document_id"],

        "parent_chunk_id": chunk["chunk_id"],

        "parent_chunk_index": chunk["chunk_index"],

        "row_id": None,

        "entity": None,

        "section_heading": chunk.get(
            "section_heading"
        ),

        "category": None,

        "table_id": None,

        "embedding_text": chunk["embedding_text"],

        "text": chunk["text"],

        "pages": list(chunk["page_numbers"]),

        "source_cell_ids": [],

        "source_segments": deepcopy(
            chunk.get("source_segments", [])
        ),

        "page_bboxes": deepcopy(
            chunk.get("page_bboxes", [])
        ),

        "needs_review": chunk.get(
            "needs_review", False
        )
    }


def build_table_row_retrieval_unit(
    table: dict,
    row: dict,
    parent: dict
) -> dict:
    """Create a searchable representation of one table row."""

    if row["row_type"] != "data":

        raise ValueError(
            "Only data rows can become searchable units"
        )

    if row["withheld_cell_ids"]:

        raise ValueError(
            f"Unresolved table row: {row['row_id']}"
        )

    if not row["source_segments"]:

        raise ValueError(
            f"Row has no source content: {row['row_id']}"
        )

    if row["row_id"] not in parent["row_ids"]:

        raise ValueError(
            "Row does not belong to the specified parent"
        )

    context = render_table_context(
        table,
        category=row["category"]
    )

    embedding_text = (
        f"{context}\n\n{row['text']}"
    )

    unit_id = (
        "row_"
        + sha256(
            row["row_id"].encode("utf-8")
        ).hexdigest()[:24]
    )

    cells = row["cells"]

    entity = (
        cells[0]["selected_text"]
        if cells
        else None
    )

    return {
        "unit_id": unit_id,

        "unit_type": "table_row",

        "document_id": row["document_id"],

        "parent_chunk_id": parent["chunk_id"],

        "parent_chunk_index": parent["chunk_index"],

        "row_id": row["row_id"],

        "entity": entity,

        "section_heading": None,

        "category": row["category"],

        "table_id": table["table_id"],

        "embedding_text": embedding_text,

        "text": row["text"],

        "pages": [row["page_number"]],

        "source_cell_ids": list(
            row["source_cell_ids"]
        ),

        "source_segments": deepcopy(
            row["source_segments"]
        ),

        "page_bboxes": deepcopy(
            parent.get("page_bboxes", [])
        ),

        "needs_review": row.get(
            "needs_review", False
        )
    }


def build_retrieval_representation(
    dataset: dict
) -> dict:
    """Build fine-grained searchable units for dense retrieval."""

    if dataset.get("validation", {}).get("passed") is not True:

        raise ValueError(
            "Canonical chunk validation has not passed"
        )

    if dataset.get(
        "source_conservation", {}
    ).get("passed") is not True:

        raise ValueError(
            "Canonical source conservation has not passed"
        )

    chunks = dataset["chunks"]

    parent_ids = {
        chunk["chunk_id"]
        for chunk in chunks
    }

    if len(parent_ids) != len(chunks):

        raise ValueError(
            "Duplicate canonical chunk IDs"
        )

    row_to_parent = build_row_parent_mapping(
        chunks
    )

    units = []

    # Preserve the original prose ordering.

    for chunk in chunks:

        if chunk["chunk_type"] == "prose":

            units.append(
                build_prose_retrieval_unit(chunk)
            )

        elif chunk["chunk_type"] != "table":

            raise ValueError(
                f"Unsupported chunk type: "
                f"{chunk['chunk_type']}"
            )

    prepared_tables = (
        dataset["table_audit"]
        ["preparation"]
        ["tables"]
    )

    represented_rows = set()

    for table in prepared_tables:

        for row in table["rows"]:

            if row["row_type"] != "data":
                continue

            row_id = row["row_id"]

            if row_id not in row_to_parent:

                # Rows excluded during canonical chunking
                # must not silently enter retrieval.

                continue

            if row_id in represented_rows:

                raise ValueError(
                    f"Duplicate retrieval row: {row_id}"
                )

            parent = row_to_parent[row_id]

            units.append(
                build_table_row_retrieval_unit(
                    table,
                    row,
                    parent
                )
            )

            represented_rows.add(row_id)

    if represented_rows != set(row_to_parent):

        missing_rows = (
            set(row_to_parent)
            - represented_rows
        )

        raise ValueError(
            f"Missing retrieval rows: {missing_rows}"
        )

    unit_ids = [
        unit["unit_id"]
        for unit in units
    ]

    if len(unit_ids) != len(set(unit_ids)):

        raise ValueError(
            "Duplicate retrieval unit IDs"
        )

    represented_parents = {
        unit["parent_chunk_id"]
        for unit in units
    }

    if represented_parents != parent_ids:

        raise ValueError(
            "Retrieval representation does not cover "
            "all canonical parent chunks"
        )

    for index, unit in enumerate(units):

        unit["unit_index"] = index

    identity = build_representation_identity()

    prose_count = sum(
        unit["unit_type"] == "prose"
        for unit in units
    )

    table_row_count = sum(
        unit["unit_type"] == "table_row"
        for unit in units
    )

    return {
        "schema_version": REPRESENTATION_SCHEMA_VERSION,

        "processing_status": "completed",

        "document_id": dataset["document_id"],

        "representation_identity": identity,

        "representation_fingerprint": (
            calculate_embedding_fingerprint(identity)
        ),

        "units": units,

        "statistics": {
            "parent_count": len(chunks),
            "unit_count": len(units),
            "prose_unit_count": prose_count,
            "table_row_unit_count": table_row_count,
            "represented_parent_count": len(
                represented_parents
            )
        },

        "validation": {
            "passed": True,
            "unique_unit_count": len(set(unit_ids)),
            "represented_row_count": len(
                represented_rows
            ),
            "parent_coverage_passed": True
        },

        "source_quality_report": deepcopy(
            dataset.get("quality_report", {})
        )
    }
