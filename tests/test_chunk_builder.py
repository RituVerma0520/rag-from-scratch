
"""Tests for unified document chunk generation."""

import json
import re

from copy import deepcopy

import pytest

from src.chunking import (
    ChunkingConfig,
    TokenBudget,
    build_document_chunks,
    validate_document_chunks,
    save_document_chunks,
    load_document_chunks
)

from src.chunking.chunk_builder import (
    normalize_chunk_record,
    is_valid_chunk_bbox,
    order_document_chunks,
    calculate_document_chunk_statistics
)


class FakeTokenizer:

    model_max_length = 384

    name_or_path = "fake-tokenizer"

    def encode(
        self,
        text,
        add_special_tokens=True,
        truncation=False
    ):

        assert truncation is False

        tokens = re.findall(
            r"\w+|[^\w\s]",
            text
        )

        ids = list(range(len(tokens)))

        if add_special_tokens:

            ids = [1000] + ids + [1001]

        return ids


@pytest.fixture
def budget():

    return TokenBudget(
        FakeTokenizer(),
        ChunkingConfig()
    )


def make_chunk(
    budget,
    chunk_type="prose",
    page=1,
    top=100,
    index=0
):

    text = "Iron supports health."

    bbox = [
        50,
        top,
        300,
        top + 20
    ]

    chunk_id = (
        f"doc_{chunk_type}_p{page}_{index}"
    )

    segment = {

        "page_number": page,

        "bbox": bbox,

        "text": text,

        "chunk_start_offset": 0,

        "chunk_end_offset": len(text)

    }

    chunk = {

        "chunk_id": chunk_id,

        "chunk_index": index,

        "chunk_type": chunk_type,

        "document_id": "doc",

        "source": "test.pdf",

        "text": text,

        "embedding_text": text,

        "embedding_token_count": (
            budget.count_tokens(text)
        ),

        "content_token_count": (
            budget.count_tokens(
                text,
                add_special_tokens=False
            )
        ),

        "page_numbers": [page],

        "start_page_number": page,

        "end_page_number": page,

        "is_cross_page": False,

        "page_bboxes": [{
            "page_number": page,
            "bbox": bbox
        }],

        "source_segments": [segment],

        "section_heading": None

    }

    if chunk_type == "prose":

        chunk["logical_paragraph_ids"] = [
            "logical_para0"
        ]

        chunk["sentence_ids"] = [
            "sentence0"
        ]

    else:

        chunk["table_id"] = "table0"

        chunk["source_cell_ids"] = [
            "table0_r0_c0"
        ]

        segment["cell_id"] = (
            "table0_r0_c0"
        )

    return chunk


def test_prose_schema_normalization(budget):

    original = make_chunk(budget)

    normalized = normalize_chunk_record(
        original
    )

    assert normalized["schema_version"] == "1.0.0"

    assert normalized["table_id"] is None

    assert normalized["source_cell_ids"] == []

    assert normalized["sentence_ids"] == [
        "sentence0"
    ]


def test_table_schema_normalization(budget):

    original = make_chunk(
        budget,
        chunk_type="table"
    )

    normalized = normalize_chunk_record(
        original
    )

    assert normalized["logical_paragraph_ids"] == []

    assert normalized["sentence_ids"] == []

    assert normalized["table_id"] == "table0"


def test_normalization_preserves_input(budget):

    chunk = make_chunk(budget)

    original = deepcopy(chunk)

    normalized = normalize_chunk_record(chunk)

    normalized["page_numbers"].append(2)

    assert chunk == original


def test_missing_required_field(budget):

    chunk = make_chunk(budget)

    chunk.pop("embedding_text")

    with pytest.raises(ValueError):

        normalize_chunk_record(chunk)


def test_unsupported_chunk_type(budget):

    chunk = make_chunk(budget)

    chunk["chunk_type"] = "unknown"

    with pytest.raises(ValueError):

        normalize_chunk_record(chunk)


def test_reading_order_by_page(budget):

    chunks = [

        make_chunk(
            budget,
            page=3,
            index=0
        ),

        make_chunk(
            budget,
            page=1,
            index=1
        ),

        make_chunk(
            budget,
            page=2,
            index=2
        )

    ]

    ordered = order_document_chunks(chunks)

    assert [

        chunk["page_numbers"][0]

        for chunk in ordered

    ] == [1, 2, 3]


def test_reading_order_by_geometry(budget):

    chunks = [

        make_chunk(
            budget,
            top=300,
            index=0
        ),

        make_chunk(
            budget,
            chunk_type="table",
            top=50,
            index=1
        )

    ]

    ordered = order_document_chunks(chunks)

    assert ordered[0]["chunk_type"] == "table"

    assert ordered[1]["chunk_type"] == "prose"


def test_global_chunk_indices(budget):

    chunks = [

        make_chunk(
            budget,
            page=2,
            index=10
        ),

        make_chunk(
            budget,
            page=1,
            index=20
        )

    ]

    ordered = order_document_chunks(chunks)

    assert [

        chunk["chunk_index"]

        for chunk in ordered

    ] == [0, 1]

    assert [

        chunk["type_chunk_index"]

        for chunk in ordered

    ] == [20, 10]


def test_missing_geometry_sorted_last(budget):

    first = make_chunk(
        budget,
        index=0
    )

    second = make_chunk(
        budget,
        index=1
    )

    first["page_bboxes"] = []

    ordered = order_document_chunks([
        first,
        second
    ])

    assert ordered[-1]["chunk_id"] == first["chunk_id"]

    assert not ordered[-1][
        "reading_order_geometry_available"
    ]


@pytest.mark.parametrize(

    "bbox,expected",

    [

        ([0, 0, 10, 10], True),

        ([0, 0, 0, 10], False),

        ([10, 0, 0, 10], False),

        ([0, 0, float("nan"), 10], False),

        ([0, 0, float("inf"), 10], False),

        (None, False)

    ]

)
def test_bbox_validation(bbox, expected):

    assert is_valid_chunk_bbox(bbox) == expected


def test_valid_document_chunks(budget):

    chunks = order_document_chunks([

        make_chunk(
            budget,
            chunk_type="prose"
        ),

        make_chunk(
            budget,
            chunk_type="table",
            index=1
        )

    ])

    result = validate_document_chunks(
        chunks,
        budget
    )

    assert result["passed"]

    assert result["chunk_count"] == 2


def test_duplicate_chunk_identity(budget):

    chunk = make_chunk(budget)

    chunks = order_document_chunks([
        chunk,
        chunk
    ])

    result = validate_document_chunks(
        chunks,
        budget
    )

    assert not result["passed"]

    assert result["duplicate_chunk_ids"]


def test_token_count_mismatch(budget):

    chunks = order_document_chunks([
        make_chunk(budget)
    ])

    chunks[0]["embedding_token_count"] += 1

    result = validate_document_chunks(
        chunks,
        budget
    )

    assert not result["passed"]


def test_oversized_chunk_rejected(budget):

    chunk = make_chunk(budget)

    chunk["embedding_text"] = (
        "word " * 300
    )

    chunks = order_document_chunks([
        chunk
    ])

    result = validate_document_chunks(
        chunks,
        budget
    )

    assert not result["passed"]

    assert result["oversized_chunk_ids"]


def test_corrupted_source_offsets(budget):

    chunks = order_document_chunks([
        make_chunk(budget)
    ])

    chunks[0]["source_segments"][0][
        "chunk_end_offset"
    ] = 2

    result = validate_document_chunks(
        chunks,
        budget
    )

    assert not result["passed"]


def test_missing_source_segment(budget):

    chunks = order_document_chunks([
        make_chunk(budget)
    ])

    chunks[0]["source_segments"] = []

    result = validate_document_chunks(
        chunks,
        budget
    )

    assert not result["passed"]


def test_nonsequential_indices(budget):

    chunks = order_document_chunks([
        make_chunk(budget)
    ])

    chunks[0]["chunk_index"] = 9

    result = validate_document_chunks(
        chunks,
        budget
    )

    assert not result["passed"]


def test_missing_geometry_warning(budget):

    chunk = make_chunk(budget)

    chunk["page_bboxes"] = []

    chunks = order_document_chunks([
        chunk
    ])

    result = validate_document_chunks(
        chunks,
        budget
    )

    assert result["passed"]

    assert result["warnings"]

    assert result["missing_geometry_chunk_ids"]


def test_empty_chunk_validation(budget):

    result = validate_document_chunks(
        [],
        budget
    )

    assert result["passed"]

    assert result["chunk_count"] == 0


def test_combined_chunk_statistics(budget):

    chunks = order_document_chunks([

        make_chunk(
            budget,
            chunk_type="prose"
        ),

        make_chunk(
            budget,
            chunk_type="table",
            index=1
        )

    ])

    result = calculate_document_chunk_statistics(
        chunks,
        budget
    )

    assert result["chunk_count"] == 2

    assert result["chunk_type_counts"] == {

        "prose": 1,

        "table": 1

    }

    assert result["total_embedding_tokens"] == sum(

        chunk["embedding_token_count"]

        for chunk in chunks

    )

    assert result["oversized_chunk_count"] == 0


def test_empty_statistics(budget):

    result = calculate_document_chunk_statistics(
        [],
        budget
    )

    assert result["chunk_count"] == 0

    assert result["chunk_type_counts"] == {

        "prose": 0,

        "table": 0

    }

    assert result["total_embedding_tokens"] == 0

    assert result["average_tokens"] is None

    assert result["average_budget_utilization"] == 0.0


def make_empty_document():

    return {

        "document_id": "doc",

        "processing_status": "completed",

        "logical_paragraphs": [],

        "page_records": [],

        "tables": [],

        "source_conservation": {
            "passed": True
        },

        "statistics": {}

    }


def test_empty_document_build(budget):

    result = build_document_chunks(

        make_empty_document(),

        budget

    )

    assert result["chunks"] == []

    assert result["validation"]["passed"]

    assert result["source_conservation"]["passed"]

    assert result["statistics"]["chunk_count"] == 0


def test_failed_ingestion_rejected(budget):

    document = make_empty_document()

    document["processing_status"] = "failed"

    with pytest.raises(ValueError):

        build_document_chunks(
            document,
            budget
        )


def test_failed_source_conservation_rejected(budget):

    document = make_empty_document()

    document["source_conservation"]["passed"] = False

    with pytest.raises(ValueError):

        build_document_chunks(
            document,
            budget
        )


def test_document_input_not_mutated(budget):

    document = make_empty_document()

    original = deepcopy(document)

    build_document_chunks(
        document,
        budget
    )

    assert document == original


def test_multiple_documents_rejected(budget):

    document = make_empty_document()

    document["page_records"] = [

        {"document_id": "doc_a"},

        {"document_id": "doc_b"}

    ]

    with pytest.raises(ValueError):

        build_document_chunks(
            document,
            budget
        )


def test_nonempty_pdf_pipeline(
    budget,
    tmp_path
):

    import pymupdf

    from src.ingestion.document_processor import (
        process_pdf_document
    )

    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:

        page = pdf.new_page(
            width=400,
            height=400
        )

        page.insert_text(

            (50, 80),

            "Minerals support human health.",

            fontsize=10

        )

        page.insert_text(

            (50, 100),

            "Calcium supports bone health.",

            fontsize=10

        )

        pdf.save(pdf_path)

    document = process_pdf_document(

        pdf_path=str(pdf_path),

        document_id="sample"

    )

    result = build_document_chunks(

        document,

        budget

    )

    assert result["validation"]["passed"]

    assert result["source_conservation"]["passed"]

    assert result["statistics"][
        "chunk_type_counts"
    ]["prose"] > 0

    combined_text = "\n".join(

        chunk["text"]

        for chunk in result["chunks"]

    )

    assert "Minerals support human health." in (
        combined_text
    )

    assert "Calcium supports bone health." in (
        combined_text
    )


def test_json_export_and_load(
    budget,
    tmp_path
):

    result = build_document_chunks(

        make_empty_document(),

        budget

    )

    path = save_document_chunks(

        result,

        tmp_path / "nested" / "chunks.json"

    )

    assert path.exists()

    loaded = load_document_chunks(
        path,
        budget
    )

    assert loaded == result


def test_invalid_dataset_export_rejected(
    tmp_path
):

    result = {

        "validation": {
            "passed": False
        }

    }

    with pytest.raises(ValueError):

        save_document_chunks(

            result,

            tmp_path / "invalid.json"

        )


def test_invalid_schema_load_rejected(
    tmp_path
):

    path = tmp_path / "old_schema.json"

    path.write_text(

        json.dumps({
            "schema_version": "0.0.1",
            "chunks": []
        }),

        encoding="utf-8"

    )

    with pytest.raises(ValueError):

        load_document_chunks(path)


def test_failed_export_preserves_existing_file(
    budget,
    tmp_path
):

    result = build_document_chunks(

        make_empty_document(),

        budget

    )

    path = save_document_chunks(

        result,

        tmp_path / "chunks.json"

    )

    original_content = path.read_text(
        encoding="utf-8"
    )

    result["invalid_value"] = float("nan")

    with pytest.raises(ValueError):

        save_document_chunks(
            result,
            path
        )

    assert path.read_text(

        encoding="utf-8"

    ) == original_content


def test_loaded_dataset_revalidation(
    budget,
    tmp_path
):

    chunks = order_document_chunks([
        make_chunk(budget)
    ])

    result = {

        "schema_version": "1.0.0",

        "chunks": chunks,

        "validation": {
            "passed": True
        },

        "source_conservation": {
            "passed": True
        }

    }

    path = save_document_chunks(

        result,

        tmp_path / "chunks.json"

    )

    loaded = load_document_chunks(
        path,
        budget
    )

    assert len(loaded["chunks"]) == 1

