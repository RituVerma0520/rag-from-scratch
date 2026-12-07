
"""Generate token-budget-aware prose chunks with source provenance."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256

from src.chunking.config import ChunkingConfig

from src.chunking.token_budget import TokenBudget

from src.chunking.sentence_segmenter import (
    build_sentence_record,
    segment_logical_paragraph,
    validate_sentence_conservation,
    build_sentence_page_bboxes
)


def normalize_section_heading(
    heading: str | None
) -> str | None:
    """Normalize a heading for section comparison."""

    if not heading:
        return None

    normalized = " ".join(
        heading.split()
    ).casefold()

    return normalized or None


def ordered_unique(values):
    """Remove duplicate values while preserving their order."""

    return list(
        dict.fromkeys(values)
    )


def can_group_adjacent_paragraphs(
    previous: dict,
    following: dict,
    page_lookup: dict,
    config: ChunkingConfig
) -> bool:
    """Check whether adjacent paragraphs belong to one prose group."""

    if previous["document_id"] != following["document_id"]:
        return False

    previous_pages = previous["page_numbers"]

    following_pages = following["page_numbers"]

    if not previous_pages or not following_pages:
        return False

    # Do not introduce a new cross-page relationship.
    if previous_pages[-1] != following_pages[0]:
        return False

    if config.respect_section_boundaries:

        previous_section = normalize_section_heading(
            previous.get("section_heading")
        )

        following_section = normalize_section_heading(
            following.get("section_heading")
        )

        if previous_section != following_section:
            return False

        # Avoid guessing whether two unknown sections match.
        if previous_section is None:
            return False

        previous_section_page = previous.get(
            "section_heading_source_page"
        )

        following_section_page = following.get(
            "section_heading_source_page"
        )

        if (
            previous_section_page is not None
            and following_section_page is not None
            and previous_section_page != following_section_page
        ):

            return False

    page_number = previous_pages[-1]

    page = page_lookup.get((
        previous["document_id"],
        page_number
    ))

    if page is None:
        return False

    def get_page_bbox(paragraph):

        return next(
            (
                entry["bbox"]

                for entry in paragraph["page_bboxes"]

                if entry["page_number"] == page_number
            ),
            None
        )

    previous_bbox = get_page_bbox(previous)

    following_bbox = get_page_bbox(following)

    if previous_bbox is None or following_bbox is None:
        return False

    previous_bottom = previous_bbox[3]

    following_top = following_bbox[1]

    if following_top < previous_bottom - 1.0:
        return False

    def interrupts_prose(item):

        bbox = item.get("bbox")

        if bbox is None:
            return True

        return (
            bbox[3] > previous_bottom
            and bbox[1] < following_top
        )

    for category in (
        "headings",
        "tables",
        "table_captions",
        "other_lines"
    ):

        items = page.get(category)

        if items is None:
            return False

        if any(
            interrupts_prose(item)
            for item in items
        ):

            return False

    separation = page.get("span_separation")

    if separation is None:
        return False

    for category in (
        "ambiguous_spans",
        "unavailable_spans"
    ):

        spans = separation.get(category)

        if spans is None:
            return False

        if any(
            interrupts_prose(span)
            for span in spans
        ):

            return False

    return True


def build_prose_groups(
    logical_paragraphs: list[dict],
    page_records: list[dict],
    config: ChunkingConfig | None = None
) -> list[list[dict]]:
    """Group adjacent logical paragraphs conservatively."""

    config = config or ChunkingConfig()

    page_lookup = {}

    for page in page_records:

        key = (
            page["document_id"],
            page["page_number"]
        )

        if key in page_lookup:

            raise ValueError(
                f"Duplicate page record: {key}"
            )

        page_lookup[key] = page

    paragraph_ids = [
        paragraph["logical_paragraph_id"]

        for paragraph in logical_paragraphs
    ]

    if len(paragraph_ids) != len(set(paragraph_ids)):

        raise ValueError(
            "Duplicate logical paragraph IDs"
        )

    if not logical_paragraphs:
        return []

    groups = []

    current_group = [
        logical_paragraphs[0]
    ]

    for paragraph in logical_paragraphs[1:]:

        previous = current_group[-1]

        if can_group_adjacent_paragraphs(
            previous,
            paragraph,
            page_lookup,
            config
        ):

            current_group.append(paragraph)

        else:

            groups.append(current_group)

            current_group = [paragraph]

    groups.append(current_group)

    return groups


def prepare_sentence_units(
    paragraphs: list[dict],
    budget: TokenBudget,
    section_heading: str | None
) -> list[dict]:
    """Create budget-safe sentence units with exact source offsets."""

    units = []

    for paragraph in paragraphs:

        sentences = segment_logical_paragraph(
            paragraph
        )

        validation = validate_sentence_conservation(
            paragraph,
            sentences
        )

        if not validation["passed"]:

            raise RuntimeError(
                "Sentence conservation failed: "
                f"{paragraph['logical_paragraph_id']}"
            )

        for sentence in sentences:

            original_sentence_id = sentence[
                "sentence_id"
            ]

            fragments = budget.split_oversized_text(
                sentence["text"],
                section_heading
            )

            if len(fragments) == 1:

                unit = deepcopy(sentence)

                unit.update({
                    "unit_id": original_sentence_id,

                    "original_sentence_id": (
                        original_sentence_id
                    ),

                    "fragment_index": 0,

                    "fragment_count": 1,

                    "is_sentence_fragment": False,

                    "content_token_count": (
                        budget.count_tokens(
                            sentence["text"],
                            add_special_tokens=False
                        )
                    )
                })

                units.append(unit)

                continue

            for fragment_index, fragment in enumerate(
                fragments
            ):

                paragraph_start = (

                    sentence["paragraph_start_offset"]

                    + fragment["start_offset"]

                )

                paragraph_end = (

                    sentence["paragraph_start_offset"]

                    + fragment["end_offset"]

                )

                fragment_span = {
                    "sentence_index": (
                        sentence["sentence_index"]
                    ),

                    "start_offset": paragraph_start,

                    "end_offset": paragraph_end,

                    "text": fragment["text"]
                }

                unit = build_sentence_record(
                    paragraph,
                    fragment_span
                )

                unit_id = (

                    f"{original_sentence_id}"

                    f"_fragment{fragment_index}"

                )

                unit.update({
                    "unit_id": unit_id,

                    "original_sentence_id": (
                        original_sentence_id
                    ),

                    "fragment_index": fragment_index,

                    "fragment_count": len(fragments),

                    "is_sentence_fragment": True,

                    "content_token_count": (
                        budget.count_tokens(
                            unit["text"],
                            add_special_tokens=False
                        )
                    )
                })

                units.append(unit)

    return units


def render_chunk_units(
    units: list[dict],
    paragraph_lookup: dict
) -> dict:
    """Render source units and preserve their chunk-local offsets."""

    parts = []

    unit_mappings = []

    separator_segments = []

    cursor = 0

    previous = None

    for unit in units:

        paragraph_id = unit[
            "logical_paragraph_id"
        ]

        paragraph = paragraph_lookup[
            paragraph_id
        ]

        start = unit["paragraph_start_offset"]

        end = unit["paragraph_end_offset"]

        if paragraph["text"][start:end] != unit["text"]:

            raise ValueError(
                "Unit text does not match paragraph offsets"
            )

        if previous is not None:

            if previous["logical_paragraph_id"] == paragraph_id:

                previous_end = previous[
                    "paragraph_end_offset"
                ]

                if start < previous_end:

                    raise ValueError(
                        "Overlapping units inside a chunk"
                    )

                separator = paragraph["text"][
                    previous_end:start
                ]

                if separator and not separator.isspace():

                    raise ValueError(
                        "Missing non-whitespace content between units"
                    )

                separator_type = (
                    "original_paragraph_whitespace"
                )

                separator_metadata = {
                    "logical_paragraph_id": paragraph_id,

                    "paragraph_start_offset": previous_end,

                    "paragraph_end_offset": start
                }

            else:

                separator = "\n\n"

                separator_type = (
                    "inserted_paragraph_separator"
                )

                separator_metadata = {}

            if separator:

                parts.append(separator)

                separator_segments.append({
                    **separator_metadata,

                    "type": separator_type,

                    "text": separator,

                    "chunk_start_offset": cursor,

                    "chunk_end_offset": (
                        cursor + len(separator)
                    )
                })

                cursor += len(separator)

        chunk_start = cursor

        parts.append(unit["text"])

        cursor += len(unit["text"])

        unit_mappings.append({
            "unit_id": unit["unit_id"],

            "logical_paragraph_id": paragraph_id,

            "paragraph_start_offset": start,

            "paragraph_end_offset": end,

            "chunk_start_offset": chunk_start,

            "chunk_end_offset": cursor
        })

        previous = unit

    return {
        "text": "".join(parts),

        "unit_mappings": unit_mappings,

        "separator_segments": separator_segments
    }


def select_overlap_units(
    previous_units: list[dict],
    next_unit: dict,
    paragraph_lookup: dict,
    section_heading: str | None,
    budget: TokenBudget
) -> list[dict]:
    """Select a budget-safe suffix of the previous chunk."""

    overlap_limit = budget.config.overlap_tokens

    if overlap_limit == 0:
        return []

    best_suffix = []

    # Exclude the entire previous chunk as an overlap.
    for suffix_size in range(
        1,
        len(previous_units)
    ):

        suffix = previous_units[
            -suffix_size:
        ]

        suffix_text = render_chunk_units(
            suffix,
            paragraph_lookup
        )["text"]

        overlap_tokens = budget.count_tokens(
            suffix_text,
            add_special_tokens=False
        )

        if overlap_tokens > overlap_limit:
            continue

        candidate_units = suffix + [
            next_unit
        ]

        candidate_text = render_chunk_units(
            candidate_units,
            paragraph_lookup
        )["text"]

        if budget.fits(
            candidate_text,
            section_heading
        ):

            best_suffix = suffix

    return best_suffix


def group_sentence_units(
    units: list[dict],
    paragraph_lookup: dict,
    section_heading: str | None,
    budget: TokenBudget
) -> list[dict]:
    """Group sentence units within target and maximum token limits."""

    if not units:
        return []

    groups = []

    current_units = []

    current_overlap_ids = []

    new_unit_count = 0

    def emit_current_group():

        if not current_units:
            return

        if new_unit_count <= 0:

            raise RuntimeError(
                "Cannot emit an overlap-only chunk"
            )

        groups.append({
            "units": list(current_units),

            "overlap_unit_ids": list(
                current_overlap_ids
            )
        })

    for unit in units:

        if not budget.fits(
            unit["text"],
            section_heading
        ):

            raise ValueError(
                "An individual unit exceeds the token budget"
            )

        if not current_units:

            current_units = [unit]

            current_overlap_ids = []

            new_unit_count = 1

            continue

        current_text = render_chunk_units(
            current_units,
            paragraph_lookup
        )["text"]

        candidate_units = current_units + [
            unit
        ]

        candidate_text = render_chunk_units(
            candidate_units,
            paragraph_lookup
        )["text"]

        current_token_count = (
            budget.count_embedding_tokens(
                current_text,
                section_heading
            )
        )

        reached_target = (

            current_token_count

            >= budget.config.target_tokens

        )

        candidate_fits = budget.fits(
            candidate_text,
            section_heading
        )

        if (
            not reached_target
            and candidate_fits
        ):

            current_units.append(unit)

            new_unit_count += 1

            continue

        # Finalize the current chunk.
        previous_units = list(
            current_units
        )

        emit_current_group()

        overlap_units = select_overlap_units(
            previous_units=previous_units,

            next_unit=unit,

            paragraph_lookup=paragraph_lookup,

            section_heading=section_heading,

            budget=budget
        )

        current_overlap_ids = [

            overlap["unit_id"]

            for overlap in overlap_units

        ]

        current_units = overlap_units + [
            unit
        ]

        new_unit_count = 1

    emit_current_group()

    return groups


def generate_prose_chunk_id(
    document_id: str,
    unit_ids: list[str],
    embedding_text: str
) -> str:
    """Generate a deterministic identity for a prose chunk."""

    identity_parts = [
        document_id,
        "prose",
        *unit_ids,
        embedding_text
    ]

    identity = "\0".join(
        identity_parts
    )

    digest = sha256(
        identity.encode("utf-8")
    ).hexdigest()[:24]

    return (
        f"{document_id}_prose_{digest}"
    )


def build_prose_chunk_record(
    units: list[dict],
    overlap_unit_ids: list[str],
    paragraph_lookup: dict,
    section_heading: str | None,
    chunk_index: int,
    budget: TokenBudget
) -> dict:
    """Construct a complete retrieval-ready prose chunk."""

    if not units:

        raise ValueError(
            "Cannot build an empty prose chunk"
        )

    rendered = render_chunk_units(
        units,
        paragraph_lookup
    )

    text = rendered["text"]

    if not text.strip():

        raise ValueError(
            "Prose chunk contains only whitespace"
        )

    embedding_text = budget.render_embedding_text(
        text,
        section_heading
    )

    accounting = budget.describe_budget(
        text,
        section_heading
    )

    if not accounting["fits_budget"]:

        raise ValueError(
            "Prose chunk exceeds the hard token budget"
        )

    unit_ids = [
        unit["unit_id"]
        for unit in units
    ]

    if len(unit_ids) != len(set(unit_ids)):

        raise ValueError(
            "Duplicate units inside one chunk"
        )

    overlap_count = len(overlap_unit_ids)

    if overlap_unit_ids != unit_ids[:overlap_count]:

        raise ValueError(
            "Overlap must be a prefix of chunk units"
        )

    if overlap_count >= len(unit_ids):

        raise ValueError(
            "Chunk contains no new units"
        )

    document_id = units[0]["document_id"]

    if any(
        unit["document_id"] != document_id
        for unit in units
    ):

        raise ValueError(
            "Cannot combine multiple documents"
        )

    source_segments = []

    line_segments = []

    separator_segments = deepcopy(
        rendered["separator_segments"]
    )

    for unit, mapping in zip(
        units,
        rendered["unit_mappings"]
    ):

        offset = mapping[
            "chunk_start_offset"
        ]

        for category, destination in (
            ("source_segments", source_segments),

            ("line_source_segments", line_segments),

            ("separator_segments", separator_segments)
        ):

            for segment in unit[category]:

                mapped = deepcopy(segment)

                mapped.update({
                    "unit_id": unit["unit_id"],

                    "logical_paragraph_id": (
                        unit["logical_paragraph_id"]
                    ),

                    "chunk_start_offset": (

                        offset

                        + segment["sentence_start_offset"]

                    ),

                    "chunk_end_offset": (

                        offset

                        + segment["sentence_end_offset"]

                    )
                })

                destination.append(mapped)

    page_numbers = sorted({

        segment["page_number"]

        for segment in source_segments

    })

    source_paragraph_ids = ordered_unique(

        segment["paragraph_id"]

        for segment in source_segments

    )

    overlap_text = render_chunk_units(
        units[:overlap_count],
        paragraph_lookup
    )["text"]

    overlap_token_count = budget.count_tokens(
        overlap_text,
        add_special_tokens=False
    )

    if overlap_token_count > budget.config.overlap_tokens:

        raise ValueError(
            "Chunk overlap exceeds configured budget"
        )

    separator_segments.sort(
        key=lambda segment: segment["chunk_start_offset"]
    )

    return {
        "chunk_id": generate_prose_chunk_id(
            document_id,
            unit_ids,
            embedding_text
        ),

        "chunk_index": chunk_index,

        "chunk_type": "prose",

        "document_id": document_id,

        "source": units[0]["source"],

        "section_heading": section_heading,

        "text": text,

        "embedding_text": embedding_text,

        "character_count": len(text),

        "word_count": len(text.split()),

        **accounting,

        "is_below_minimum": (

            accounting["embedding_token_count"]

            < budget.config.minimum_chunk_tokens

        ),

        "page_numbers": page_numbers,

        "start_page_number": page_numbers[0],

        "end_page_number": page_numbers[-1],

        "is_cross_page": len(page_numbers) > 1,

        "unit_ids": unit_ids,

        "unit_count": len(unit_ids),

        "sentence_ids": ordered_unique(

            unit["original_sentence_id"]

            for unit in units

        ),

        "logical_paragraph_ids": ordered_unique(

            unit["logical_paragraph_id"]

            for unit in units

        ),

        "source_paragraph_ids": (
            source_paragraph_ids
        ),

        "source_line_ids": ordered_unique(

            line_id

            for unit in units

            for line_id in unit["source_line_ids"]

        ),

        "source_span_ids": ordered_unique(

            span_id

            for unit in units

            for span_id in unit["source_span_ids"]

        ),

        "source_segments": source_segments,

        "line_source_segments": line_segments,

        "separator_segments": separator_segments,

        "unit_mappings": rendered["unit_mappings"],

        "page_bboxes": build_sentence_page_bboxes(
            line_segments,
            source_segments
        ),

        "overlap_unit_ids": overlap_unit_ids,

        "overlap_unit_count": overlap_count,

        "overlap_token_count": overlap_token_count,

        "new_unit_count": (
            len(unit_ids) - overlap_count
        ),

        "contains_split_sentences": any(

            unit["is_sentence_fragment"]

            for unit in units

        )
    }


def validate_prose_chunks(
    chunks: list[dict],
    original_units: list[dict],
    paragraph_lookup: dict,
    budget: TokenBudget
) -> dict:
    """Validate coverage, overlap, token limits and text mappings."""

    errors = []

    expected = Counter(

        unit["unit_id"]

        for unit in original_units

    )

    unit_lookup = {

        unit["unit_id"]: unit

        for unit in original_units

    }

    actual = Counter()

    new_units = Counter()

    chunk_ids = Counter()

    previous_chunk = None

    expected_order = [
        unit["unit_id"]
        for unit in original_units
    ]

    actual_new_order = []

    for chunk in chunks:

        chunk_id = chunk["chunk_id"]

        chunk_ids[chunk_id] += 1

        unit_ids = chunk["unit_ids"]

        overlap_ids = chunk["overlap_unit_ids"]

        actual.update(unit_ids)

        if len(unit_ids) != len(set(unit_ids)):

            errors.append(
                f"Duplicate units in {chunk_id}"
            )

        overlap_count = len(overlap_ids)

        if overlap_ids != unit_ids[:overlap_count]:

            errors.append(
                f"Invalid overlap prefix: {chunk_id}"
            )

        if overlap_count >= len(unit_ids):

            errors.append(
                f"Overlap-only chunk: {chunk_id}"
            )

        if overlap_ids:

            if previous_chunk is None:

                errors.append(
                    f"Unexpected initial overlap: {chunk_id}"
                )

            elif previous_chunk["unit_ids"][
                -overlap_count:
            ] != overlap_ids:

                errors.append(
                    f"Overlap does not match preceding chunk: "
                    f"{chunk_id}"
                )

            elif previous_chunk.get("prose_group_index") != (
                chunk.get("prose_group_index")
            ):

                errors.append(
                    f"Overlap crosses prose groups: {chunk_id}"
                )

        new_ids = unit_ids[overlap_count:]

        new_units.update(new_ids)

        actual_new_order.extend(new_ids)

        reconstructed_embedding = (
            budget.render_embedding_text(
                chunk["text"],
                chunk["section_heading"]
            )
        )

        if reconstructed_embedding != chunk["embedding_text"]:

            errors.append(
                f"Embedding text mismatch: {chunk_id}"
            )

        token_count = budget.count_tokens(
            chunk["embedding_text"]
        )

        if token_count > budget.config.max_tokens:

            errors.append(
                f"Token budget exceeded: {chunk_id}"
            )

        if token_count != chunk["embedding_token_count"]:

            errors.append(
                f"Token count mismatch: {chunk_id}"
            )

        if any(
            unit_id not in unit_lookup
            for unit_id in unit_ids
        ):

            errors.append(
                f"Unknown source unit: {chunk_id}"
            )

            previous_chunk = chunk

            continue

        source_units = [
            unit_lookup[unit_id]
            for unit_id in unit_ids
        ]

        rendered = render_chunk_units(
            source_units,
            paragraph_lookup
        )

        if rendered["text"] != chunk["text"]:

            errors.append(
                f"Chunk text conservation failed: {chunk_id}"
            )

        if rendered["unit_mappings"] != chunk["unit_mappings"]:

            errors.append(
                f"Chunk unit mappings changed: {chunk_id}"
            )

        overlap_text = render_chunk_units(
            source_units[:overlap_count],
            paragraph_lookup
        )["text"]

        overlap_tokens = budget.count_tokens(
            overlap_text,
            add_special_tokens=False
        )

        if (
            overlap_tokens > budget.config.overlap_tokens
            or overlap_tokens != chunk["overlap_token_count"]
        ):

            errors.append(
                f"Invalid overlap token count: {chunk_id}"
            )

        # Validate character coverage at chunk level.
        intervals = []

        source_parts = (

            chunk["source_segments"]

            + chunk["separator_segments"]

        )

        for part in source_parts:

            start = part["chunk_start_offset"]

            end = part["chunk_end_offset"]

            if not (
                0 <= start < end <= len(chunk["text"])
            ):

                errors.append(
                    f"Invalid chunk source offsets: {chunk_id}"
                )

                continue

            if chunk["text"][start:end] != part["text"]:

                errors.append(
                    f"Chunk source text mismatch: {chunk_id}"
                )

            intervals.append(
                (start, end)
            )

        cursor = 0

        for start, end in sorted(intervals):

            if start != cursor:

                errors.append(
                    f"Chunk source coverage gap or overlap: "
                    f"{chunk_id}"
                )

            cursor = max(cursor, end)

        if cursor != len(chunk["text"]):

            errors.append(
                f"Incomplete chunk source coverage: {chunk_id}"
            )

        previous_chunk = chunk

    missing_units = set(expected) - set(actual)

    extra_units = set(actual) - set(expected)

    if missing_units:

        errors.append("Original source units are missing")

    if extra_units:

        errors.append("Unknown source units were introduced")

    if new_units != expected:

        errors.append(
            "New source units were lost or duplicated"
        )

    if actual_new_order != expected_order:

        errors.append(
            "Original unit order changed"
        )

    if any(
        count != 1
        for count in expected.values()
    ):

        errors.append(
            "Original unit identities are not unique"
        )

    if any(
        count != 1
        for count in chunk_ids.values()
    ):

        errors.append(
            "Duplicate chunk identities"
        )

    return {
        "passed": not errors,

        "chunk_count": len(chunks),

        "original_unit_count": sum(
            expected.values()
        ),

        "total_chunk_unit_count": sum(
            actual.values()
        ),

        "new_unit_count": sum(
            new_units.values()
        ),

        "repeated_unit_count": (

            sum(actual.values())

            - sum(new_units.values())

        ),

        "missing_unit_ids": sorted(
            missing_units
        ),

        "extra_unit_ids": sorted(
            extra_units
        ),

        "errors": errors
    }


def calculate_prose_chunk_statistics(
    chunks: list[dict]
) -> dict:
    """Summarize the generated prose chunks."""

    token_counts = [

        chunk["embedding_token_count"]

        for chunk in chunks

    ]

    total_content_tokens = sum(

        chunk["content_token_count"]

        for chunk in chunks

    )

    overlap_tokens = sum(

        chunk["overlap_token_count"]

        for chunk in chunks

    )

    return {
        "chunk_count": len(chunks),

        "minimum_tokens": (
            min(token_counts)
            if token_counts else None
        ),

        "maximum_tokens": (
            max(token_counts)
            if token_counts else None
        ),

        "average_tokens": (
            sum(token_counts) / len(token_counts)
            if token_counts else None
        ),

        "total_embedding_tokens": sum(
            token_counts
        ),

        "total_content_tokens": total_content_tokens,

        "total_overlap_tokens": overlap_tokens,

        "approximate_overlap_ratio": (

            overlap_tokens / total_content_tokens

            if total_content_tokens else 0.0

        ),

        "cross_page_chunk_count": sum(

            chunk["is_cross_page"]

            for chunk in chunks

        ),

        "undersized_chunk_count": sum(

            chunk["is_below_minimum"]

            for chunk in chunks

        ),

        "split_sentence_chunk_count": sum(

            chunk["contains_split_sentences"]

            for chunk in chunks

        )
    }


def build_prose_chunks(
    logical_paragraphs: list[dict],
    page_records: list[dict],
    budget: TokenBudget
) -> dict:
    """Convert logical paragraphs into validated prose chunks."""

    config = budget.config

    prose_groups = build_prose_groups(
        logical_paragraphs=logical_paragraphs,

        page_records=page_records,

        config=config
    )

    paragraph_lookup = {

        paragraph["logical_paragraph_id"]: paragraph

        for paragraph in logical_paragraphs

    }

    chunks = []

    original_units = []

    for group_index, paragraphs in enumerate(
        prose_groups
    ):

        headings = {

            normalize_section_heading(
                paragraph.get("section_heading")
            )

            for paragraph in paragraphs

        }

        # Do not label mixed-section content with
        # the heading of only its first paragraph.
        if len(headings) == 1:

            section_heading = paragraphs[0].get(
                "section_heading"
            )

        else:

            section_heading = None

        units = prepare_sentence_units(
            paragraphs,
            budget,
            section_heading
        )

        original_units.extend(units)

        groups = group_sentence_units(
            units=units,

            paragraph_lookup=paragraph_lookup,

            section_heading=section_heading,

            budget=budget
        )

        for group in groups:

            chunk = build_prose_chunk_record(
                units=group["units"],

                overlap_unit_ids=group[
                    "overlap_unit_ids"
                ],

                paragraph_lookup=paragraph_lookup,

                section_heading=section_heading,

                chunk_index=len(chunks),

                budget=budget
            )

            chunk["prose_group_index"] = (
                group_index
            )

            chunks.append(chunk)

    conservation = validate_prose_chunks(
        chunks=chunks,

        original_units=original_units,

        paragraph_lookup=paragraph_lookup,

        budget=budget
    )

    if not conservation["passed"]:

        raise RuntimeError(
            f"Prose chunk validation failed: "
            f"{conservation['errors']}"
        )

    statistics = calculate_prose_chunk_statistics(
        chunks
    )

    return {
        "processing_status": "completed",

        "prose_group_count": len(
            prose_groups
        ),

        "original_unit_count": len(
            original_units
        ),

        "chunks": chunks,

        "source_conservation": conservation,

        "statistics": statistics
    }
