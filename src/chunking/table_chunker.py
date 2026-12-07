
"""Structure-aware table serialization and chunk generation."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256

from src.chunking.config import ChunkingConfig

from src.chunking.token_budget import TokenBudget


SUPPORTED_RECOVERY_POLICIES = {
    "strict",
    "reviewed",
    "permissive"
}


ACCEPTED_RECOVERY_STATUSES = {
    "spatial_candidate",
    "spatial_punctuation_recovery",
    "raw_fallback"
}


def normalize_table_label(value):
    """Normalize whitespace without changing semantic content."""

    if value is None:
        return ""

    return " ".join(value.split())


def interpret_table_headers(
    table: dict,
    override: dict | None = None
) -> dict:
    """Resolve column labels without dropping uncertain header rows."""

    column_count = table["column_count"]

    if type(column_count) is not int or column_count <= 0:

        raise ValueError("Invalid table column count")

    resolution = table.get("header_resolution") or {}

    detected_names = resolution.get(
        "column_names", []
    )

    detected_header_index = resolution.get(
        "header_row_index"
    )

    generic_names = [
        f"column_{index + 1}"
        for index in range(column_count)
    ]

    result = {
        "column_names": generic_names,

        "column_count": column_count,

        "header_status": "generic",

        "header_row_index": None,

        "detected_column_names": deepcopy(
            detected_names
        ),

        "detected_header_row_index": (
            detected_header_index
        ),

        "detected_header_status": resolution.get(
            "header_status"
        ),

        "excluded_header_row_indices": [],

        "header_source_cell_ids": [],

        "labels_are_inferred": False
    }

    # Never remove an uncertain candidate automatically.
    if override is None:

        return result

    mode = override.get("mode")

    if mode not in (
        "confirmed_internal",
        "confirmed_external",
        "headerless"
    ):

        raise ValueError("Unsupported header override mode")

    supplied_names = override.get(
        "column_names"
    )

    if supplied_names is None:

        supplied_names = (

            generic_names

            if mode == "headerless"

            else detected_names

        )

    if len(supplied_names) != column_count:

        raise ValueError(
            "Header count does not match table columns"
        )

    names = [

        normalize_table_label(name)

        for name in supplied_names

    ]

    if not all(names):

        raise ValueError("Empty column label")

    if len({
        name.casefold() for name in names
    }) != column_count:

        raise ValueError("Duplicate column labels")

    if mode == "confirmed_internal":

        header_index = override.get(
            "header_row_index",
            detected_header_index
        )

        if type(header_index) is not int:

            raise ValueError(
                "Confirmed header requires a row index"
            )

        row_lookup = {
            row["row_index"]: row
            for row in table["rows"]
        }

        header_row = row_lookup.get(header_index)

        if header_row is None:

            raise ValueError("Header row does not exist")

        actual_names = [

            normalize_table_label(cell.get("text"))

            for cell in sorted(
                header_row["cells"],
                key=lambda cell: cell["column_index"]
            )

        ]

        if [
            name.casefold() for name in actual_names
        ] != [
            name.casefold() for name in names
        ]:

            raise ValueError(
                "Confirmed labels do not match source header cells"
            )

        result["header_row_index"] = header_index

        result["excluded_header_row_indices"] = [
            header_index
        ]

        result["header_source_cell_ids"] = [

            cell["cell_id"]

            for cell in header_row["cells"]

        ]

    elif mode == "confirmed_external":

        metadata = table.get("header_metadata") or {}

        if metadata.get("external") is not True:

            raise ValueError(
                "No external header evidence"
            )

        external_names = [
            normalize_table_label(name)
            for name in metadata.get("names", [])
        ]

        if external_names != names:

            raise ValueError(
                "External header labels do not match source"
            )

    result.update({
        "column_names": names,

        "header_status": mode,

        "labels_are_inferred": (

            mode == "headerless"

            and names != generic_names

        )
    })

    return result


def cell_recovery_fingerprint(cell: dict) -> str:
    """Identify the exact cell recovery being approved."""

    identity = "\0".join([
        cell["cell_id"],

        cell.get("raw_text") or "",

        cell.get("recovered_text") or ""
    ])

    return sha256(
        identity.encode("utf-8")
    ).hexdigest()


def has_supported_spatial_recovery(
    cell: dict
) -> bool:
    """Check available recovery evidence."""

    analysis = cell.get("recovery_analysis") or {}

    geometry = analysis.get("geometry") or {}

    return bool(

        cell.get("recovered_text")

        and analysis.get(
            "same_character_inventory"
        ) is True

        and geometry.get("passed") is True

        and analysis.get(
            "matches_source_reconstruction"
        ) is True

    )


def select_cell_content(
    cell: dict,
    recovery_policy: str = "strict",
    approvals: dict | None = None
) -> dict:
    """Select downstream cell text using explicit recovery policy."""

    if recovery_policy not in SUPPORTED_RECOVERY_POLICIES:

        raise ValueError(
            "Unsupported cell recovery policy"
        )

    approvals = approvals or {}

    status = cell["recovery_status"]

    selected = cell.get("text")

    result = {
        "cell_id": cell["cell_id"],

        "column_index": cell["column_index"],

        "bbox": deepcopy(cell.get("bbox")),

        "raw_text": cell.get("raw_text"),

        "recovered_text": cell.get("recovered_text"),

        "original_selected_text": selected,

        "recovery_status": status,

        "selected_text": None,

        "selection_status": "withheld",

        "needs_review": True,

        "source_word_ids": deepcopy(
            cell.get("source_word_ids", [])
        )
    }

    if status == "needs_review":

        supported = has_supported_spatial_recovery(
            cell
        )

        approved = (

            approvals.get(cell["cell_id"])

            == cell_recovery_fingerprint(cell)

        )

        if recovery_policy == "reviewed":

            if supported and approved:

                result.update({
                    "selected_text": cell["recovered_text"],

                    "selection_status": "approved_recovery",

                    "needs_review": False
                })

        elif recovery_policy == "permissive":

            if supported:

                result.update({
                    "selected_text": cell["recovered_text"],

                    "selection_status": "experimental_recovery",

                    "needs_review": True
                })

        return result

    if status == "missing_cell":

        result.update({
            "selection_status": "missing_cell",

            "needs_review": True
        })

        return result

    if status in ACCEPTED_RECOVERY_STATUSES:

        result.update({
            "selected_text": selected,

            "selection_status": (

                "selected"

                if selected and selected.strip()

                else "empty"

            ),

            "needs_review": status == "raw_fallback"
        })

        return result

    # An unknown status is never silently accepted.
    result["selection_status"] = "unsupported_status"

    return result


DEFAULT_CATEGORY_LABELS = frozenset({
    "macro",
    "trace",
    "water-soluble",
    "fat-soluble",
    "water soluble",
    "fat soluble"
})


def detect_category_row(
    cells: list[dict],
    category_labels=None
) -> dict:
    """Identify recognized category rows conservatively."""

    if category_labels is None:

        category_labels = DEFAULT_CATEGORY_LABELS

    normalized_labels = {

        normalize_table_label(label).casefold()

        for label in category_labels

    }

    populated = [

        cell

        for cell in cells

        if normalize_table_label(
            cell["selected_text"]
        )

    ]

    result = {
        "is_category": False,

        "category": None,

        "category_cell_id": None,

        "reason": None
    }

    if len(cells) < 2 or len(populated) != 1:

        return result

    first = populated[0]

    if first["column_index"] != 0:

        return result

    # A withheld cell must not be mistaken
    # for an intentionally empty cell.
    for cell in cells:

        if cell["cell_id"] == first["cell_id"]:

            continue

        if cell["selection_status"] != "empty":

            return result

    label = normalize_table_label(
        first["selected_text"]
    )

    if label.casefold() not in normalized_labels:

        return result

    result.update({
        "is_category": True,

        "category": label,

        "category_cell_id": first["cell_id"],

        "reason": (
            "Recognized label with empty remaining cells"
        )
    })

    return result


def serialize_table_row(
    cells: list[dict],
    column_names: list[str],
    strategy: str = "key_value"
) -> dict:
    """Serialize selected cell content with exact source offsets."""

    if strategy not in ("key_value", "pipe"):

        raise ValueError(
            "Unsupported table serialization strategy"
        )

    ordered_cells = sorted(
        cells,
        key=lambda cell: cell["column_index"]
    )

    expected_indices = list(
        range(len(column_names))
    )

    actual_indices = [
        cell["column_index"]
        for cell in ordered_cells
    ]

    if actual_indices != expected_indices:

        raise ValueError(
            "Cell columns do not match table schema"
        )

    parts = []

    source_segments = []

    formatting_segments = []

    cursor = 0

    def append_formatting(text, kind):

        nonlocal cursor

        if not text:

            return

        formatting_segments.append({
            "type": kind,

            "start_offset": cursor,

            "end_offset": cursor + len(text),

            "text": text
        })

        parts.append(text)

        cursor += len(text)

    for index, cell in enumerate(ordered_cells):

        if index > 0:

            separator = (
                "\n"
                if strategy == "key_value"
                else " | "
            )

            append_formatting(
                separator,
                "column_separator"
            )

        if strategy == "key_value":

            append_formatting(
                column_names[index] + ": ",
                "column_label"
            )

        selected = cell["selected_text"]

        if selected is None:

            placeholder = (

                "[missing]"

                if cell["selection_status"] == "missing_cell"

                else "[unverified]"

            )

            append_formatting(
                placeholder,
                "cell_status_placeholder"
            )

            continue

        if not selected:

            continue

        source_segments.append({
            "cell_id": cell["cell_id"],

            "column_index": index,

            "cell_start_offset": 0,

            "cell_end_offset": len(selected),

            "start_offset": cursor,

            "end_offset": cursor + len(selected),

            "text": selected,

            "bbox": deepcopy(cell["bbox"]),

            "selection_status": cell[
                "selection_status"
            ],

            "source_word_ids": deepcopy(
                cell["source_word_ids"]
            )
        })

        parts.append(selected)

        cursor += len(selected)

    return {
        "text": "".join(parts),

        "source_segments": source_segments,

        "formatting_segments": formatting_segments,

        "serialization_strategy": strategy
    }


def prepare_table_rows(
    table: dict,
    config: ChunkingConfig | None = None,
    header_override: dict | None = None,
    recovery_policy: str = "strict",
    approvals: dict | None = None,
    category_labels=None
) -> dict:
    """Prepare table rows for budget-aware chunk generation."""

    config = config or ChunkingConfig()

    if recovery_policy not in SUPPORTED_RECOVERY_POLICIES:

        raise ValueError("Invalid recovery policy")

    headers = interpret_table_headers(
        table,
        header_override
    )

    excluded_headers = set(
        headers["excluded_header_row_indices"]
    )

    rows = []

    header_rows = []

    original_cell_ids = []

    current_category = None

    current_category_row_id = None

    current_category_cell_id = None

    seen_row_indices = set()

    for row in sorted(
        table["rows"],
        key=lambda row: row["row_index"]
    ):

        row_index = row["row_index"]

        if row_index in seen_row_indices:

            raise ValueError("Duplicate row index")

        seen_row_indices.add(row_index)

        cells = [

            select_cell_content(
                cell,
                recovery_policy,
                approvals
            )

            for cell in row["cells"]

        ]

        original_cell_ids.extend(

            cell["cell_id"]

            for cell in cells

        )

        cells.sort(
            key=lambda cell: cell["column_index"]
        )

        if [
            cell["column_index"] for cell in cells
        ] != list(range(table["column_count"])):

            raise ValueError(
                "Invalid table row column structure"
            )

        if row_index in excluded_headers:

            header_rows.append({
                "row_id": row["row_id"],

                "row_index": row_index,

                "cells": cells
            })

            continue

        category_result = detect_category_row(
            cells,
            category_labels
        )

        if category_result["is_category"]:

            current_category = category_result["category"]

            current_category_row_id = row["row_id"]

            current_category_cell_id = (
                category_result["category_cell_id"]
            )

        serialized = serialize_table_row(
            cells,

            headers["column_names"],

            config.table_serialization_strategy
        )

        row_record = {
            "row_id": row["row_id"],

            "row_index": row_index,

            "table_id": table["table_id"],

            "document_id": table["document_id"],

            "source": table["source"],

            "page_number": table["page_number"],

            "row_type": (

                "category"

                if category_result["is_category"]

                else "data"

            ),

            "category": current_category,

            "category_row_id": (
                current_category_row_id
            ),

            "category_cell_id": (
                current_category_cell_id
            ),

            "column_names": deepcopy(
                headers["column_names"]
            ),

            "cells": cells,

            "source_cell_ids": [

                cell["cell_id"]

                for cell in cells

            ],

            "withheld_cell_ids": [

                cell["cell_id"]

                for cell in cells

                if cell["selection_status"] in (
                    "withheld",
                    "unsupported_status",
                    "missing_cell"
                )

            ],

            "needs_review": any(

                cell["needs_review"]

                for cell in cells

            ),

            **serialized
        }

        rows.append(row_record)

    if len(original_cell_ids) != len(
        set(original_cell_ids)
    ):

        raise ValueError(
            "Duplicate original cell identities"
        )

    selection_statistics = Counter(

        cell["selection_status"]

        for row in rows + header_rows

        for cell in row["cells"]

    )

    return {
        "table_id": table["table_id"],

        "document_id": table["document_id"],

        "source": table["source"],

        "page_number": table["page_number"],

        "page_numbers": table["page_numbers"],

        "caption": table.get("caption"),

        "caption_id": table.get("caption_id"),

        "caption_page_number": table.get(
            "caption_page_number"
        ),

        "bbox": deepcopy(table["bbox"]),

        "header_interpretation": headers,

        "header_rows": header_rows,

        "rows": rows,

        "original_cell_ids": original_cell_ids,

        "selection_statistics": dict(
            selection_statistics
        ),

        "statistics": {
            "original_row_count": len(
                table["rows"]
            ),

            "prepared_row_count": len(rows),

            "header_row_count": len(header_rows),

            "category_row_count": sum(

                row["row_type"] == "category"

                for row in rows

            ),

            "data_row_count": sum(

                row["row_type"] == "data"

                for row in rows

            ),

            "withheld_cell_count": sum(

                len(row["withheld_cell_ids"])

                for row in rows

            ),

            "review_cell_count": sum(

                cell["needs_review"]

                for row in rows + header_rows

                for cell in row["cells"]

            )
        }
    }


def validate_prepared_table(
    original_table: dict,
    prepared_table: dict
) -> dict:
    """Validate row and cell conservation before chunking."""

    errors = []

    expected_rows = Counter(

        row["row_id"]

        for row in original_table["rows"]

    )

    represented_rows = (

        prepared_table["rows"]

        + prepared_table["header_rows"]

    )

    actual_rows = Counter(

        row["row_id"]

        for row in represented_rows

    )

    expected_cells = Counter(

        cell["cell_id"]

        for row in original_table["rows"]

        for cell in row["cells"]

    )

    actual_cells = Counter(

        cell["cell_id"]

        for row in represented_rows

        for cell in row["cells"]

    )

    if expected_rows != actual_rows:

        errors.append("Row identities not conserved")

    if expected_cells != actual_cells:

        errors.append("Cell identities not conserved")

    for counter in (
        expected_rows,
        actual_rows,
        expected_cells,
        actual_cells
    ):

        if any(
            count != 1
            for count in counter.values()
        ):

            errors.append("Nonunique source identity")

    for row in prepared_table["rows"]:

        text = row["text"]

        intervals = []

        for part in (

            row["source_segments"]

            + row["formatting_segments"]

        ):

            start = part["start_offset"]

            end = part["end_offset"]

            if not (
                0 <= start < end <= len(text)
            ):

                errors.append(
                    f"Invalid offsets: {row['row_id']}"
                )

                continue

            if text[start:end] != part["text"]:

                errors.append(
                    f"Text mismatch: {row['row_id']}"
                )

            intervals.append((start, end))

        cursor = 0

        for start, end in sorted(intervals):

            if start != cursor:

                errors.append(
                    f"Offset gap or overlap: {row['row_id']}"
                )

            cursor = max(cursor, end)

        if cursor != len(text):

            errors.append(
                f"Incomplete row coverage: {row['row_id']}"
            )

        expected_content = {

            cell["cell_id"]: cell["selected_text"]

            for cell in row["cells"]

            if cell["selected_text"]

        }

        actual_content = {}

        for segment in row["source_segments"]:

            cell_id = segment["cell_id"]

            if cell_id in actual_content:

                errors.append(
                    f"Duplicated serialized cell: {cell_id}"
                )

            actual_content[cell_id] = segment["text"]

        if expected_content != actual_content:

            errors.append(
                f"Selected cell text not conserved: "
                f"{row['row_id']}"
            )

        expected_withheld = {

            cell["cell_id"]

            for cell in row["cells"]

            if cell["selection_status"] in (
                "withheld",
                "unsupported_status",
                "missing_cell"
            )

        }

        if expected_withheld != set(
            row["withheld_cell_ids"]
        ):

            errors.append(
                f"Withheld cell accounting mismatch: "
                f"{row['row_id']}"
            )

    return {
        "passed": not errors,

        "original_row_count": sum(
            expected_rows.values()
        ),

        "represented_row_count": sum(
            actual_rows.values()
        ),

        "original_cell_count": sum(
            expected_cells.values()
        ),

        "represented_cell_count": sum(
            actual_cells.values()
        ),

        "missing_cell_ids": list(
            (expected_cells - actual_cells).elements()
        ),

        "extra_cell_ids": list(
            (actual_cells - expected_cells).elements()
        ),

        "errors": errors
    }


def prepare_document_tables(
    tables: list[dict],
    config: ChunkingConfig | None = None,
    header_overrides: dict | None = None,
    recovery_policy: str = "strict",
    approvals: dict | None = None,
    category_labels=None
) -> dict:
    """Prepare all structured tables for downstream chunking."""

    config = config or ChunkingConfig()

    header_overrides = header_overrides or {}

    approvals = approvals or {}

    prepared_tables = []

    validations = []

    seen_table_ids = set()

    for table in tables:

        table_id = table["table_id"]

        if table_id in seen_table_ids:

            raise ValueError(
                f"Duplicate table identity: {table_id}"
            )

        seen_table_ids.add(table_id)

        prepared = prepare_table_rows(
            table=table,

            config=config,

            header_override=header_overrides.get(
                table_id
            ),

            recovery_policy=recovery_policy,

            approvals=approvals,

            category_labels=category_labels
        )

        validation = validate_prepared_table(
            table,
            prepared
        )

        if not validation["passed"]:

            raise RuntimeError(
                f"Table preparation failed: "
                f"{table_id}: {validation['errors']}"
            )

        prepared_tables.append(prepared)

        validations.append({
            "table_id": table_id,
            **validation
        })

    totals = Counter({
        "original_row_count": 0,
        "prepared_row_count": 0,
        "header_row_count": 0,
        "category_row_count": 0,
        "data_row_count": 0,
        "withheld_cell_count": 0,
        "review_cell_count": 0
    })

    for table in prepared_tables:

        totals.update(table["statistics"])

    return {
        "processing_status": (

            "completed_with_review"

            if totals["review_cell_count"]

            else "completed"

        ),

        "recovery_policy": recovery_policy,

        "tables": prepared_tables,

        "validations": validations,

        "statistics": {
            "table_count": len(prepared_tables),

            **dict(totals)
        }
    }


def render_table_context(
    table: dict,
    category: str | None = None
) -> str:
    """Render contextual information repeated in table chunks."""

    caption = table.get("caption")

    if caption:

        title = f"Table: {caption}"

    else:

        title = f"Table: {table['table_id']}"

    column_names = table[
        "header_interpretation"
    ]["column_names"]

    parts = [
        title,

        "Columns: " + " | ".join(column_names)
    ]

    if category:

        parts.append(
            f"Category: {category}"
        )

    return "\n".join(parts)


def partition_prepared_rows(
    table: dict
) -> dict:
    """Separate data rows, category context and withheld rows."""

    eligible_rows = []

    withheld_rows = []

    category_rows = []

    for row in table["rows"]:

        if row["row_type"] == "category":

            category_rows.append(
                deepcopy(row)
            )

            continue

        if row["withheld_cell_ids"]:

            withheld_rows.append({
                "row_id": row["row_id"],

                "reason": "unresolved_cell_content",

                "withheld_cell_ids": deepcopy(
                    row["withheld_cell_ids"]
                ),

                "row": deepcopy(row)
            })

            continue

        if not row["source_segments"]:

            withheld_rows.append({
                "row_id": row["row_id"],

                "reason": "no_source_content",

                "withheld_cell_ids": [],

                "row": deepcopy(row)
            })

            continue

        eligible_rows.append(row)

    return {
        "eligible_rows": eligible_rows,

        "withheld_rows": withheld_rows,

        "category_rows": category_rows,

        "header_rows": deepcopy(
            table["header_rows"]
        )
    }


def build_complete_row_unit(
    row: dict
) -> dict:
    """Convert a prepared row into an atomic chunking unit."""

    return {
        "unit_id": row["row_id"],

        "row_id": row["row_id"],

        "row_index": row["row_index"],

        "table_id": row["table_id"],

        "page_number": row["page_number"],

        "category": row["category"],

        "category_row_id": row["category_row_id"],

        "category_cell_id": row["category_cell_id"],

        "text": row["text"],

        "source_segments": deepcopy(
            row["source_segments"]
        ),

        "formatting_segments": deepcopy(
            row["formatting_segments"]
        ),

        "is_row_fragment": False,

        "fragment_index": 0,

        "needs_review": row["needs_review"]
    }


def split_cell_value(
    value: str,
    prefix: str,
    budget: TokenBudget
) -> list[dict]:
    """Split cell text while counting all repeated context."""

    if not value:
        return []

    if not budget.fits(prefix):

        raise ValueError(
            "Table context alone exceeds token budget"
        )

    fragments = []

    cursor = 0

    while cursor < len(value):

        if budget.fits(
            prefix + value[cursor:]
        ):

            end = len(value)

        else:

            if not budget.config.allow_sentence_splitting:

                raise ValueError(
                    "Oversized table value splitting disabled"
                )

            low = cursor + 1

            high = len(value)

            end = cursor

            while low <= high:

                middle = (low + high) // 2

                candidate = (
                    prefix + value[cursor:middle]
                )

                if budget.fits(candidate):

                    end = middle

                    low = middle + 1

                else:

                    high = middle - 1

            if end == cursor:

                raise ValueError(
                    "No feasible cell fragment found"
                )

            # Prefer a whitespace boundary.
            for position in range(
                end,
                cursor,
                -1
            ):

                if (
                    value[position - 1].isspace()

                    and value[cursor:position].strip()

                    and budget.fits(
                        prefix + value[cursor:position]
                    )
                ):

                    end = position

                    break

        fragment_text = value[cursor:end]

        if not budget.fits(
            prefix + fragment_text
        ):

            raise RuntimeError(
                "Cell fragment exceeds hard budget"
            )

        if end <= cursor:

            raise RuntimeError(
                "Cell splitting made no progress"
            )

        fragments.append({
            "text": fragment_text,

            "start_offset": cursor,

            "end_offset": end
        })

        cursor = end

    if "".join(
        fragment["text"]
        for fragment in fragments
    ) != value:

        raise RuntimeError(
            "Cell text conservation failed"
        )

    return fragments


def build_oversized_row_units(
    row: dict,
    table: dict,
    budget: TokenBudget
) -> list[dict]:
    """Split oversized rows at individual cell boundaries."""

    context = render_table_context(
        table,
        row["category"]
    )

    cells = sorted(
        row["cells"],
        key=lambda cell: cell["column_index"]
    )

    entity_cell = cells[0]

    entity = entity_cell["selected_text"]

    if not entity or not entity.strip():

        raise ValueError(
            "Oversized row has no usable entity context"
        )

    entity_prefix = f"Entity: {entity}\n"

    units = []

    for cell in cells:

        value = cell["selected_text"]

        if not value:
            continue

        column_index = cell["column_index"]

        column_name = row[
            "column_names"
        ][column_index]

        local_prefix = (
            entity_prefix
            + f"{column_name}: "
        )

        complete_prefix = (
            context + "\n\n" + local_prefix
        )

        fragments = split_cell_value(
            value=value,

            prefix=complete_prefix,

            budget=budget
        )

        for fragment in fragments:

            fragment_index = len(units)

            fragment_text = fragment["text"]

            start = len(local_prefix)

            units.append({

                "unit_id": (
                    f"{row['row_id']}"
                    f"_fragment{fragment_index}"
                ),

                "row_id": row["row_id"],

                "row_index": row["row_index"],

                "table_id": row["table_id"],

                "page_number": row["page_number"],

                "category": row["category"],

                "category_row_id": (
                    row["category_row_id"]
                ),

                "category_cell_id": (
                    row["category_cell_id"]
                ),

                "text": (
                    local_prefix + fragment_text
                ),

                "source_segments": [{
                    "cell_id": cell["cell_id"],

                    "column_index": column_index,

                    "cell_start_offset": (
                        fragment["start_offset"]
                    ),

                    "cell_end_offset": (
                        fragment["end_offset"]
                    ),

                    "start_offset": start,

                    "end_offset": (
                        start + len(fragment_text)
                    ),

                    "text": fragment_text,

                    "bbox": deepcopy(cell["bbox"]),

                    "selection_status": (
                        cell["selection_status"]
                    ),

                    "source_word_ids": deepcopy(
                        cell["source_word_ids"]
                    )
                }],

                "formatting_segments": [
                    {
                        "type": "repeated_entity_context",

                        "source_cell_id": (
                            entity_cell["cell_id"]
                        ),

                        "start_offset": 0,

                        "end_offset": len(entity_prefix),

                        "text": entity_prefix
                    },
                    {
                        "type": "column_label",

                        "start_offset": len(entity_prefix),

                        "end_offset": start,

                        "text": f"{column_name}: "
                    }
                ],

                "is_row_fragment": True,

                "fragment_index": fragment_index,

                "needs_review": row["needs_review"]
            })

    return units


def prepare_table_chunk_units(
    table: dict,
    eligible_rows: list[dict],
    budget: TokenBudget
) -> list[dict]:
    """Produce budget-safe units from eligible table rows."""

    units = []

    for row in eligible_rows:

        context = render_table_context(
            table,
            row["category"]
        )

        candidate = (
            context + "\n\n" + row["text"]
        )

        if budget.fits(candidate):

            units.append(
                build_complete_row_unit(row)
            )

        else:

            units.extend(
                build_oversized_row_units(
                    row,
                    table,
                    budget
                )
            )

    return units


def render_table_chunk_units(
    table: dict,
    units: list[dict]
) -> dict:
    """Render complete table text and chunk-local source mappings."""

    if not units:

        raise ValueError(
            "Cannot render an empty table chunk"
        )

    category = units[0]["category"]

    category_row_id = units[0]["category_row_id"]

    if any(

        unit["table_id"] != table["table_id"]

        or unit["category"] != category

        or unit["category_row_id"] != category_row_id

        for unit in units

    ):

        raise ValueError(
            "Mixed table or category context"
        )

    context = render_table_context(
        table,
        category
    )

    parts = [context]

    cursor = len(context)

    source_segments = []

    formatting_segments = [{
        "type": "table_context",

        "chunk_start_offset": 0,

        "chunk_end_offset": cursor,

        "text": context
    }]

    unit_mappings = []

    for unit in units:

        separator = "\n\n"

        formatting_segments.append({
            "type": "row_separator",

            "chunk_start_offset": cursor,

            "chunk_end_offset": cursor + len(separator),

            "text": separator
        })

        parts.append(separator)

        cursor += len(separator)

        unit_start = cursor

        parts.append(unit["text"])

        cursor += len(unit["text"])

        unit_mappings.append({
            "unit_id": unit["unit_id"],

            "row_id": unit["row_id"],

            "chunk_start_offset": unit_start,

            "chunk_end_offset": cursor
        })

        for category_name, destination in (

            ("source_segments", source_segments),

            ("formatting_segments", formatting_segments)

        ):

            for segment in unit[category_name]:

                mapped = deepcopy(segment)

                mapped.update({
                    "unit_id": unit["unit_id"],

                    "row_id": unit["row_id"],

                    "page_number": unit["page_number"],

                    "chunk_start_offset": (
                        unit_start
                        + segment["start_offset"]
                    ),

                    "chunk_end_offset": (
                        unit_start
                        + segment["end_offset"]
                    )
                })

                destination.append(mapped)

    return {
        "text": "".join(parts),

        "source_segments": source_segments,

        "formatting_segments": formatting_segments,

        "unit_mappings": unit_mappings
    }


def group_table_chunk_units(
    table: dict,
    units: list[dict],
    budget: TokenBudget
) -> list[list[dict]]:
    """Pack table rows within category and token boundaries."""

    groups = []

    current = []

    for unit in units:

        standalone = render_table_chunk_units(
            table,
            [unit]
        )["text"]

        if not budget.fits(standalone):

            raise ValueError(
                "Table unit exceeds hard token limit"
            )

        if not current:

            current = [unit]

            continue

        same_category = (

            current[0]["category"]
            == unit["category"]

            and current[0]["category_row_id"]
            == unit["category_row_id"]

        )

        if not same_category:

            groups.append(current)

            current = [unit]

            continue

        current_text = render_table_chunk_units(
            table,
            current
        )["text"]

        candidate = current + [unit]

        candidate_text = render_table_chunk_units(
            table,
            candidate
        )["text"]

        reached_target = (

            budget.count_tokens(current_text)

            >= budget.config.target_tokens

        )

        if (
            not reached_target
            and budget.fits(candidate_text)
        ):

            current.append(unit)

        else:

            groups.append(current)

            current = [unit]

    if current:

        groups.append(current)

    return groups


def build_table_chunk_record(
    table: dict,
    units: list[dict],
    chunk_index: int,
    budget: TokenBudget
) -> dict:
    """Construct a retrieval-ready table chunk."""

    rendered = render_table_chunk_units(
        table,
        units
    )

    text = rendered["text"]

    accounting = budget.describe_budget(text)

    if not accounting["fits_budget"]:

        raise ValueError(
            "Table chunk exceeds token budget"
        )

    unit_ids = [
        unit["unit_id"]
        for unit in units
    ]

    if len(unit_ids) != len(set(unit_ids)):

        raise ValueError(
            "Duplicate table units"
        )

    identity = "\0".join([

        table["document_id"],

        table["table_id"],

        "table",

        *unit_ids,

        text

    ])

    digest = sha256(
        identity.encode("utf-8")
    ).hexdigest()[:24]

    chunk_id = (
        f"{table['document_id']}_table_{digest}"
    )

    source_segments = rendered[
        "source_segments"
    ]

    source_cell_ids = list(dict.fromkeys(

        segment["cell_id"]

        for segment in source_segments

    ))

    row_ids = list(dict.fromkeys(

        unit["row_id"]

        for unit in units

    ))

    source_word_ids = list(dict.fromkeys(

        word_id

        for segment in source_segments

        for word_id in segment["source_word_ids"]

    ))

    page_number = table["page_number"]

    boxes = [

        segment["bbox"]

        for segment in source_segments

        if segment["bbox"] is not None

    ]

    if boxes:

        bbox = [
            min(box[0] for box in boxes),

            min(box[1] for box in boxes),

            max(box[2] for box in boxes),

            max(box[3] for box in boxes)
        ]

        geometry_source = "cell"

    else:

        bbox = deepcopy(table["bbox"])

        geometry_source = "table_fallback"

    category_row_id = units[0]["category_row_id"]

    category_rows = [

        row

        for row in table["rows"]

        if row["row_type"] == "category"

        and row["row_id"] == category_row_id

    ]

    category_source_cell_ids = [

        cell_id

        for row in category_rows

        for cell_id in row["source_cell_ids"]

    ]

    return {

        "chunk_id": chunk_id,

        "chunk_index": chunk_index,

        "chunk_type": "table",

        "document_id": table["document_id"],

        "source": table["source"],

        "table_id": table["table_id"],

        "caption": table["caption"],

        "caption_id": table["caption_id"],

        "caption_page_number": (
            table["caption_page_number"]
        ),

        "section_heading": None,

        "category": units[0]["category"],

        "category_row_id": category_row_id,

        "category_cell_id": (
            units[0]["category_cell_id"]
        ),

        "category_source_cell_ids": (
            category_source_cell_ids
        ),

        "header_interpretation": deepcopy(
            table["header_interpretation"]
        ),

        "text": text,

        "embedding_text": text,

        "character_count": len(text),

        "word_count": len(text.split()),

        **accounting,

        "is_below_minimum": (

            accounting["embedding_token_count"]

            < budget.config.minimum_chunk_tokens

        ),

        "page_numbers": [page_number],

        "start_page_number": page_number,

        "end_page_number": page_number,

        "is_cross_page": False,

        "page_bboxes": (
            [{
                "page_number": page_number,

                "bbox": bbox,

                "geometry_source": geometry_source
            }]
            if bbox is not None
            else []
        ),

        "unit_ids": unit_ids,

        "unit_count": len(unit_ids),

        "row_ids": row_ids,

        "row_count": len(row_ids),

        "source_cell_ids": source_cell_ids,

        "source_word_ids": source_word_ids,

        "source_segments": source_segments,

        "formatting_segments": (
            rendered["formatting_segments"]
        ),

        "unit_mappings": rendered["unit_mappings"],

        "contains_split_rows": any(

            unit["is_row_fragment"]

            for unit in units

        ),

        "needs_review": any(

            unit["needs_review"]

            for unit in units

        ),

        "overlap_token_count": 0,

        "overlap_unit_ids": [],

        "new_unit_count": len(units)
    }


def validate_table_chunks(
    table: dict,
    partition: dict,
    units: list[dict],
    chunks: list[dict],
    budget: TokenBudget
) -> dict:
    """Validate row accounting, cell coverage and token budgets."""

    errors = []

    eligible_rows = partition["eligible_rows"]

    represented_rows = (

        eligible_rows

        + partition["category_rows"]

        + partition["header_rows"]

        + [
            entry["row"]
            for entry in partition["withheld_rows"]
        ]

    )

    expected_rows = Counter(

        row["row_id"]

        for row in (
            table["rows"] + table["header_rows"]
        )

    )

    actual_rows = Counter(

        row["row_id"]

        for row in represented_rows

    )

    if expected_rows != actual_rows:

        errors.append(
            "Original row accounting failed"
        )

    expected_cells = Counter(
        table["original_cell_ids"]
    )

    actual_cells = Counter(

        cell["cell_id"]

        for row in represented_rows

        for cell in row["cells"]

    )

    if expected_cells != actual_cells:

        errors.append(
            "Original cell accounting failed"
        )

    if any(
        count != 1
        for count in expected_cells.values()
    ):

        errors.append(
            "Duplicate original cell identity"
        )

    expected_unit_ids = [

        unit["unit_id"]

        for unit in units

    ]

    actual_unit_ids = [

        unit_id

        for chunk in chunks

        for unit_id in chunk["unit_ids"]

    ]

    if expected_unit_ids != actual_unit_ids:

        errors.append(
            "Missing, duplicated or reordered units"
        )

    if len(expected_unit_ids) != len(
        set(expected_unit_ids)
    ):

        errors.append(
            "Original unit identities are not unique"
        )

    unit_lookup = {

        unit["unit_id"]: unit

        for unit in units

    }

    eligible_cell_lookup = {

        cell["cell_id"]: cell

        for row in eligible_rows

        for cell in row["cells"]

        if cell["selected_text"]

    }

    coverage = {}

    chunk_ids = set()

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        text = chunk["text"]

        if chunk_id in chunk_ids:

            errors.append("Duplicate chunk ID")

        chunk_ids.add(chunk_id)

        if chunk["table_id"] != table["table_id"]:

            errors.append("Incorrect table identity")

        if chunk["embedding_text"] != text:

            errors.append(
                "Embedding text mismatch"
            )

        actual_tokens = budget.count_tokens(
            chunk["embedding_text"]
        )

        if actual_tokens > budget.config.max_tokens:

            errors.append("Token budget exceeded")

        if actual_tokens != chunk["embedding_token_count"]:

            errors.append("Incorrect token count")

        if any(

            unit_id not in unit_lookup

            for unit_id in chunk["unit_ids"]

        ):

            errors.append("Unknown unit")

            continue

        expected_render = render_table_chunk_units(
            table,

            [
                unit_lookup[unit_id]

                for unit_id in chunk["unit_ids"]
            ]
        )

        for field in (
            "text",
            "source_segments",
            "formatting_segments",
            "unit_mappings"
        ):

            if chunk[field] != expected_render[field]:

                errors.append(
                    f"Changed chunk rendering: {field}"
                )

        intervals = []

        for segment in (

            chunk["source_segments"]

            + chunk["formatting_segments"]

        ):

            start = segment["chunk_start_offset"]

            end = segment["chunk_end_offset"]

            if not (
                0 <= start < end <= len(text)
            ):

                errors.append("Invalid chunk offsets")

                continue

            if text[start:end] != segment["text"]:

                errors.append(
                    "Chunk source text mismatch"
                )

            intervals.append((start, end))

        cursor = 0

        for start, end in sorted(intervals):

            if start != cursor:

                errors.append(
                    "Chunk character gap or overlap"
                )

            cursor = max(cursor, end)

        if cursor != len(text):

            errors.append(
                "Incomplete chunk character coverage"
            )

        for segment in chunk["source_segments"]:

            cell_id = segment["cell_id"]

            cell = eligible_cell_lookup.get(
                cell_id
            )

            if cell is None:

                errors.append(
                    "Unexpected or withheld cell content"
                )

                continue

            start = segment["cell_start_offset"]

            end = segment["cell_end_offset"]

            original = cell["selected_text"]

            if not (
                0 <= start < end <= len(original)
            ):

                errors.append(
                    "Invalid original cell offsets"
                )

                continue

            if original[start:end] != segment["text"]:

                errors.append(
                    "Original cell value changed"
                )

            coverage.setdefault(
                cell_id,
                []
            ).append((start, end))

    for cell_id, cell in eligible_cell_lookup.items():

        cursor = 0

        for start, end in sorted(
            coverage.get(cell_id, [])
        ):

            if start != cursor:

                errors.append(
                    f"Cell content gap or duplication: {cell_id}"
                )

            cursor = max(cursor, end)

        if cursor != len(cell["selected_text"]):

            errors.append(
                f"Incomplete cell coverage: {cell_id}"
            )

    missing_cells = sorted(

        set(eligible_cell_lookup)

        - set(coverage)

    )

    return {
        "passed": not errors,

        "original_row_count": sum(
            expected_rows.values()
        ),

        "represented_row_count": sum(
            actual_rows.values()
        ),

        "original_cell_count": sum(
            expected_cells.values()
        ),

        "represented_cell_count": sum(
            actual_cells.values()
        ),

        "eligible_row_count": len(
            eligible_rows
        ),

        "withheld_row_count": len(
            partition["withheld_rows"]
        ),

        "eligible_nonempty_cell_count": len(
            eligible_cell_lookup
        ),

        "covered_nonempty_cell_count": len(
            coverage
        ),

        "original_unit_count": len(units),

        "chunk_count": len(chunks),

        "missing_cell_ids": missing_cells,

        "errors": errors
    }


def calculate_table_chunk_statistics(
    chunks: list[dict]
) -> dict:
    """Summarize table chunk token utilization."""

    counts = [

        chunk["embedding_token_count"]

        for chunk in chunks

    ]

    return {
        "chunk_count": len(chunks),

        "minimum_tokens": (
            min(counts) if counts else None
        ),

        "maximum_tokens": (
            max(counts) if counts else None
        ),

        "average_tokens": (

            sum(counts) / len(counts)

            if counts else None

        ),

        "total_embedding_tokens": sum(counts),

        "undersized_chunk_count": sum(

            chunk["is_below_minimum"]

            for chunk in chunks

        ),

        "split_row_chunk_count": sum(

            chunk["contains_split_rows"]

            for chunk in chunks

        ),

        "review_chunk_count": sum(

            chunk["needs_review"]

            for chunk in chunks

        )
    }


def build_table_chunks(
    tables: list[dict],
    budget: TokenBudget,
    header_overrides: dict | None = None,
    recovery_policy: str = "strict",
    approvals: dict | None = None,
    category_labels=None
) -> dict:
    """Generate validated retrieval-ready table chunks."""

    preparation = prepare_document_tables(
        tables=tables,

        config=budget.config,

        header_overrides=header_overrides,

        recovery_policy=recovery_policy,

        approvals=approvals,

        category_labels=category_labels
    )

    chunks = []

    table_results = []

    validations = []

    withheld_rows = []

    eligible_row_count = 0

    for table in preparation["tables"]:

        partition = partition_prepared_rows(
            table
        )

        eligible_row_count += len(
            partition["eligible_rows"]
        )

        units = prepare_table_chunk_units(
            table=table,

            eligible_rows=partition["eligible_rows"],

            budget=budget
        )

        groups = group_table_chunk_units(
            table,

            units,

            budget
        )

        table_chunks = []

        for group in groups:

            chunk = build_table_chunk_record(
                table=table,

                units=group,

                chunk_index=(
                    len(chunks) + len(table_chunks)
                ),

                budget=budget
            )

            table_chunks.append(chunk)

        validation = validate_table_chunks(
            table,

            partition,

            units,

            table_chunks,

            budget
        )

        if not validation["passed"]:

            raise RuntimeError(
                f"Table chunk conservation failed: "
                f"{table['table_id']}: "
                f"{validation['errors']}"
            )

        chunks.extend(table_chunks)

        withheld_rows.extend(
            partition["withheld_rows"]
        )

        validations.append({
            "table_id": table["table_id"],

            **validation
        })

        table_results.append({
            "table_id": table["table_id"],

            "chunk_ids": [

                chunk["chunk_id"]

                for chunk in table_chunks

            ],

            "header_rows": partition["header_rows"],

            "category_rows": partition["category_rows"],

            "withheld_rows": partition["withheld_rows"],

            "eligible_row_count": len(
                partition["eligible_rows"]
            ),

            "statistics": (
                calculate_table_chunk_statistics(
                    table_chunks
                )
            )
        })

    statistics = (
        calculate_table_chunk_statistics(chunks)
    )

    statistics.update({

        "table_count": len(tables),

        "eligible_row_count": eligible_row_count,

        "withheld_row_count": len(withheld_rows),

        "category_row_count": preparation[
            "statistics"
        ]["category_row_count"],

        "header_row_count": preparation[
            "statistics"
        ]["header_row_count"]
    })

    review_required = (

        preparation["processing_status"]
        == "completed_with_review"

        or bool(withheld_rows)

        or statistics["review_chunk_count"] > 0

    )

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):

        raise RuntimeError(
            "Duplicate table chunk identity"
        )

    return {
        "processing_status": (

            "completed_with_review"

            if review_required

            else "completed"

        ),

        "recovery_policy": recovery_policy,

        "chunks": chunks,

        "withheld_rows": withheld_rows,

        "table_results": table_results,

        "preparation": preparation,

        "source_conservation": {
            "passed": all(
                validation["passed"]

                for validation in validations
            ),

            "table_validations": validations
        },

        "statistics": statistics
    }

