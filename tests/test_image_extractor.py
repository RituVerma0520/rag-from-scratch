import pytest
import pymupdf

from src.ingestion.image_extractor import extract_page_images
from src.ingestion.pdf_loader import ingest_pdf


def test_extract_image(sample_image_pdf):

    with pymupdf.open(sample_image_pdf) as doc:

        images = extract_page_images(
            doc[0],
            "image_sample"
        )

    assert len(images) == 1


def test_image_dimensions(sample_image_pdf):

    with pymupdf.open(sample_image_pdf) as doc:

        images = extract_page_images(
            doc[0],
            "image_sample"
        )

    assert images[0]["width"] == 100

    assert images[0]["height"] == 100


def test_image_bounding_box(sample_image_pdf):

    with pymupdf.open(sample_image_pdf) as doc:

        images = extract_page_images(
            doc[0],
            "image_sample"
        )

    expected_bbox = [50, 100, 150, 200]

    assert images[0]["bbox"] == pytest.approx(
        expected_bbox
    )


def test_image_metadata(sample_image_pdf):

    with pymupdf.open(sample_image_pdf) as doc:

        images = extract_page_images(
            doc[0],
            "image_sample"
        )

    image = images[0]

    assert image["page_number"] == 1

    assert image["image_index"] == 0

    assert image["image_id"] == "image_sample_p1_img1"

    assert image["xref"] > 0


def test_page_without_images(sample_pdf):

    with pymupdf.open(sample_pdf) as doc:

        images = extract_page_images(
            doc[0],
            "sample"
        )

    assert images == []


def test_multimodal_ingestion(sample_image_pdf):

    records = ingest_pdf(
        sample_image_pdf,
        include_images=True
    )

    record = records[0]

    assert "Nutrition illustration" in record["text"]

    assert record["image_count"] == 1

    assert record["images_processed"] is True

    assert len(record["images"]) == 1