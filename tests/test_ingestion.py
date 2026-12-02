import pytest
import pymupdf

from src.ingestion.pdf_loader import ingest_pdf
from src.ingestion.text_extractor import extract_page_text


def test_extract_page_text(sample_pdf):

    with pymupdf.open(sample_pdf) as doc:

        result = extract_page_text(doc[0])

    assert "Human Nutrition" in result["text"]

    assert "Protein" in result["text"]

    assert "\n" not in result["text"]


def test_ingest_all_pages(sample_pdf):

    records = ingest_pdf(sample_pdf)

    assert len(records) == 3


def test_page_numbering(sample_pdf):

    records = ingest_pdf(sample_pdf)

    assert [
        record["page_number"]
        for record in records
    ] == [1, 2, 3]

    assert [
        record["page_index"]
        for record in records
    ] == [0, 1, 2]


def test_document_metadata(sample_pdf):

    records = ingest_pdf(sample_pdf)

    assert records[0]["document_id"] == "sample"

    assert records[0]["source"] == "sample.pdf"


def test_blank_page(sample_pdf):

    records = ingest_pdf(sample_pdf)

    blank_page = records[2]

    assert blank_page["text"] == ""

    assert blank_page["word_count"] == 0

    assert blank_page["character_count"] == 0


def test_text_statistics(sample_pdf):

    records = ingest_pdf(sample_pdf)

    for record in records:

        text = record["text"]

        assert record["character_count"] == len(text)

        assert record["word_count"] == len(text.split())

        assert record["estimated_token_count"] == len(text) / 4


def test_disable_image_processing(sample_pdf):

    records = ingest_pdf(
        sample_pdf,
        include_images=False
    )

    for record in records:

        assert record["images"] == []

        assert record["image_count"] is None

        assert record["images_processed"] is False


def test_missing_pdf(tmp_path):

    missing_pdf = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):

        ingest_pdf(missing_pdf)