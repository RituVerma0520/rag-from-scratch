from src.ingestion.pdf_loader import ingest_pdf

from src.storage.json_store import (
    save_records,
    load_records
)


def test_complete_ingestion_pipeline(
    sample_image_pdf,
    tmp_path
):

    records = ingest_pdf(
        sample_image_pdf,
        include_images=True
    )

    assert len(records) == 1

    assert records[0]["image_count"] == 1

    assert "Nutrition illustration" in records[0]["text"]

    output_path = tmp_path / "processed.json"

    save_records(records, output_path)

    loaded_records = load_records(output_path)

    assert loaded_records == records