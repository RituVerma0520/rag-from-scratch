from pathlib import Path

import pymupdf
from tqdm import tqdm

from src.ingestion.text_extractor import extract_page_text
from src.ingestion.image_extractor import extract_page_images


def ingest_pdf(
    pdf_path: Path,
    include_images: bool = True
) -> list[dict]:
    """Ingest a PDF and return structured page records."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    records = []

    with pymupdf.open(pdf_path) as doc:

        for page in tqdm(doc, desc="Ingesting PDF"):

            page_record = {
                "document_id": pdf_path.stem,
                "source": pdf_path.name,
                "page_index": page.number,
                "page_number": page.number + 1
            }

            page_record.update(
                extract_page_text(page)
            )

            if include_images:

                images = extract_page_images(
                    page,
                    pdf_path.stem
                )

                page_record["images"] = images
                page_record["image_count"] = len(images)

            else:

                page_record["images"] = []
                page_record["image_count"] = None

            page_record["images_processed"] = include_images

            records.append(page_record)

    return records