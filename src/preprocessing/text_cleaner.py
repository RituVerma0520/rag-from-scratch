def clean_text(text: str) -> str:
    """Normalize whitespace in extracted document text."""

    cleaned_text = text.replace("\n", " ")
    cleaned_text = " ".join(cleaned_text.split())

    return cleaned_text