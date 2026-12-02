import pytest
import pymupdf


@pytest.fixture
def sample_pdf(tmp_path):

    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as doc:

        page = doc.new_page()

        page.insert_text(
            (50, 50),
            "Human Nutrition"
        )

        page.insert_text(
            (50, 80),
            "Protein supports muscle growth."
        )

        page = doc.new_page()

        page.insert_text(
            (50, 50),
            "Vitamins support body functions."
        )

        doc.new_page()

        doc.save(pdf_path)

    return pdf_path

@pytest.fixture
def sample_image_pdf(tmp_path):

    pdf_path = tmp_path / "image_sample.pdf"

    with pymupdf.open() as doc:

        page = doc.new_page()

        page.insert_text(
            (50, 50),
            "Nutrition illustration"
        )

        pixmap = pymupdf.Pixmap(
            pymupdf.csRGB,
            pymupdf.IRect(0, 0, 100, 100),
            False
        )

        pixmap.clear_with(200)

        page.insert_image(
            pymupdf.Rect(50, 100, 150, 200),
            pixmap=pixmap
        )

        doc.save(pdf_path)

    return pdf_path