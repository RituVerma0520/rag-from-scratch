import json
from pathlib import Path


def save_records(
    records: list[dict],
    output_path: Path
) -> Path:
    """Persist document records as JSON."""

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("w", encoding="utf-8") as file:

        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    return output_path


def load_records(
    input_path: Path
) -> list[dict]:
    """Load persisted document records."""

    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"File not found: {input_path}"
        )

    with input_path.open("r", encoding="utf-8") as file:
        return json.load(file)