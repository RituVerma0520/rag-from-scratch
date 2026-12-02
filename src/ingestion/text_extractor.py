import pymupdf

from src.preprocessing.text_cleaner import clean_text


def extract_page_text(page: pymupdf.Page) -> dict:
    """Extract and normalize text from a PDF page."""

    raw_text = page.get_text()
    cleaned_text = clean_text(raw_text)

    return {
        "raw_text": raw_text,
        "text": cleaned_text,
        "character_count": len(cleaned_text),
        "word_count": len(cleaned_text.split()),
        "estimated_token_count": len(cleaned_text) / 4
    }