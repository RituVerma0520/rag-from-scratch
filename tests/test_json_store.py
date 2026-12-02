import pytest

from src.storage.json_store import (
    save_records,
    load_records
)


def test_save_and_load_records(tmp_path):

    records = [
        {
            "page_number": 1,
            "text": "Human Nutrition"
        }
    ]

    output_path = tmp_path / "records.json"

    save_records(records, output_path)

    assert output_path.exists()

    loaded_records = load_records(output_path)

    assert loaded_records == records


def test_preserve_float_precision(tmp_path):

    records = [
        {
            "page_number": 26,
            "images": [
                {
                    "bbox": [
                        56.692901611328125,
                        318.0751953125,
                        206.69290161132812,
                        543.0751953125
                    ]
                }
            ]
        }
    ]

    output_path = tmp_path / "precision.json"

    save_records(records, output_path)

    assert load_records(output_path) == records


def test_save_empty_records(tmp_path):

    output_path = tmp_path / "empty.json"

    save_records([], output_path)

    assert load_records(output_path) == []


def test_missing_file(tmp_path):

    missing_path = tmp_path / "missing.json"

    with pytest.raises(FileNotFoundError):
        load_records(missing_path)


def test_create_parent_directories(tmp_path):

    output_path = (
        tmp_path / "nested" / "folder" / "records.json"
    )

    save_records([], output_path)

    assert output_path.exists()


def test_preserve_unicode(tmp_path):

    records = [{"text": "Nutrition – 你好"}]

    output_path = tmp_path / "unicode.json"

    save_records(records, output_path)

    assert load_records(output_path) == records


def test_reject_nan(tmp_path):

    records = [{"value": float("nan")}]

    output_path = tmp_path / "invalid.json"

    with pytest.raises(ValueError):
        save_records(records, output_path)