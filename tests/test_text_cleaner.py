from src.preprocessing.text_cleaner import clean_text


def test_remove_newlines():
    text = "Human\nNutrition"

    result = clean_text(text)

    assert result == "Human Nutrition"


def test_remove_multiple_spaces():
    text = "Human    Nutrition"

    result = clean_text(text)

    assert result == "Human Nutrition"


def test_remove_leading_and_trailing_spaces():
    text = "   Human Nutrition   "

    result = clean_text(text)

    assert result == "Human Nutrition"


def test_empty_text():
    assert clean_text("") == ""


def test_whitespace_only():
    assert clean_text("   \n\t   ") == ""


def test_preserve_unicode():
    text = "Vitamin C – 你好"

    assert clean_text(text) == text


def test_preserve_punctuation():
    text = "Nutrition: carbohydrates, proteins, and fats."

    assert clean_text(text) == text


def test_clean_text_is_idempotent():
    text = "  Human\n Nutrition  "

    cleaned_once = clean_text(text)
    cleaned_twice = clean_text(cleaned_once)

    assert cleaned_once == cleaned_twice