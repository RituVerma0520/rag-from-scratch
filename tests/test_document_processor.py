
"""Integration tests for structure-aware PDF ingestion."""

import json

import pymupdf
import pytest

from src.ingestion.document_processor import (
    extract_raw_page_structure,
    process_document_structure,
    process_pdf_document
)


@pytest.fixture
def continuation_pdf(tmp_path):

    pdf_path = tmp_path / "continuation.pdf"

    with pymupdf.open() as document:

        page = document.new_page(
            width=396,
            height=612
        )

        page.insert_text(
            (50, 450),
            "Minerals",
            fontsize=14,
            fontname="hebo"
        )

        # Bottom-of-page physical paragraph.
        page.insert_text(
            (50, 550),
            "Minerals support important",
            fontsize=9
        )

        page = document.new_page(
            width=396,
            height=612
        )

        page.insert_text(
            (50, 70),
            "functions in the human body.",
            fontsize=9
        )

        document.save(pdf_path)

    return pdf_path


@pytest.fixture
def blank_pdf(tmp_path):

    pdf_path = tmp_path / "blank.pdf"

    with pymupdf.open() as document:

        document.new_page()

        document.save(pdf_path)

    return pdf_path


def test_raw_page_structure(
    continuation_pdf
):

    with pymupdf.open(continuation_pdf) as document:

        result = extract_raw_page_structure(
            page=document[0],
            document_id="doc",
            source=str(continuation_pdf)
        )

        assert result["page_number"] == 1

        assert result["raw_span_count"] == 2

        assert result["span_conservation"]["passed"]

        assert result["tables"] == []


def test_pdf_processing(
    continuation_pdf
):

    result = process_pdf_document(
        continuation_pdf,
        "doc"
    )

    assert result["document_page_count"] == 2

    assert result["processed_page_range"] == [
        1, 2
    ]

    assert not result["is_partial_document"]

    assert result["source_conservation"]["passed"]

    assert len(result["page_records"]) == 2


def test_continuation_pipeline(
    continuation_pdf
):

    result = process_pdf_document(
        continuation_pdf,
        "doc"
    )

    assert len(
        result["discovered_boundaries"]
    ) == 1

    evaluation = result["boundary_evaluations"][0]

    assert evaluation["decision"] == "merge"

    assert result["statistics"]["merge_count"] == 1

    assert len(result["logical_paragraphs"]) == 1

    paragraph = result["logical_paragraphs"][0]

    assert paragraph["text"] == (
        "Minerals support important "
        "functions in the human body."
    )

    assert paragraph["page_numbers"] == [1, 2]

    assert paragraph["section_heading"] == "Minerals"


def test_partial_pdf_processing(
    continuation_pdf
):

    result = process_pdf_document(
        continuation_pdf,
        "doc",
        start_page=2,
        end_page=2
    )

    assert result["is_partial_document"]

    assert result["processed_page_range"] == [
        2, 2
    ]

    assert len(result["page_records"]) == 1

    assert result["discovered_boundaries"] == []

    assert result["source_conservation"]["passed"]


def test_blank_pdf_processing(
    blank_pdf
):

    result = process_pdf_document(
        blank_pdf,
        "blank"
    )

    assert result["body_font_size"] is None

    assert result["logical_paragraphs"] == []

    assert result["tables"] == []

    assert result["source_conservation"]["passed"]


def test_missing_pdf(tmp_path):

    with pytest.raises(FileNotFoundError):

        process_pdf_document(
            tmp_path / "missing.pdf",
            "doc"
        )


@pytest.mark.parametrize(
    "start_page,end_page",
    [
        (0, 2),
        (3, None),
        (1, 3),
        (2, 1),
        (1.5, 2)
    ]
)
def test_invalid_page_range(
    continuation_pdf,
    start_page,
    end_page
):

    with pytest.raises(ValueError):

        process_pdf_document(
            continuation_pdf,
            "doc",
            start_page=start_page,
            end_page=end_page
        )


def test_invalid_document_id(
    continuation_pdf
):

    with pytest.raises(ValueError):

        process_pdf_document(
            continuation_pdf,
            ""
        )


def test_document_result_json_serializable(
    continuation_pdf
):

    result = process_pdf_document(
        continuation_pdf,
        "doc"
    )

    serialized = json.dumps(
        result,
        allow_nan=False
    )

    assert json.loads(serialized)[
        "document_id"
    ] == "doc"



def test_empty_page_record_processing():

    result = process_document_structure([])

    assert result["processing_status"] == "completed"

    assert result["logical_paragraphs"] == []

    assert result["physical_paragraphs"] == []

    assert result["tables"] == []

    assert result["source_conservation"]["passed"]

    assert result["body_font_size"] is None

    assert result["statistics"][
        "processed_page_count"
    ] == 0

    assert result["statistics"][
        "raw_span_count"
    ] == 0

    assert result["statistics"][
        "span_distribution"
    ] == {
        "prose_spans": 0,
        "table_spans": 0,
        "ambiguous_spans": 0,
        "unavailable_spans": 0
    }



def test_duplicate_page_records(
    continuation_pdf
):

    with pymupdf.open(continuation_pdf) as document:

        page = extract_raw_page_structure(
            document[0],
            "doc",
            str(continuation_pdf)
        )

    with pytest.raises(ValueError):

        process_document_structure([
            page,
            page
        ])


from pathlib import Path


def test_human_nutrition_table_regression():

    pdf_path = Path(
        "data/raw/human_nutrition.pdf"
    )

    if not pdf_path.is_file():

        pytest.skip(
            "Human Nutrition reference PDF unavailable"
        )

    result = process_pdf_document(
        pdf_path=pdf_path,

        document_id="human_nutrition",

        start_page=50,

        end_page=54
    )

    assert result["source_conservation"]["passed"]

    assert result["statistics"]["raw_span_count"] == 176

    assert result["statistics"]["table_count"] == 3

    assert result["statistics"]["table_cell_count"] == 82

    distribution = result["statistics"][
        "span_distribution"
    ]

    assert distribution["prose_spans"] == 81

    assert distribution["table_spans"] == 95

    actual_tables = [

        (
            table["page_number"],

            table["row_count"],

            table["column_count"]
        )

        for table in result["tables"]

    ]

    assert actual_tables == [
        (51, 19, 2),
        (53, 16, 2),
        (54, 6, 2)
    ]
