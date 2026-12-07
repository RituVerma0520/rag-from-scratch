
"""Build the five-page Human Nutrition reference chunk dataset."""

import json

from pathlib import Path

from pprint import pprint

from transformers import AutoTokenizer

from src.ingestion.document_processor import (
    process_pdf_document
)

from src.chunking import (
    ChunkingConfig,
    TokenBudget,
    build_document_chunks,
    save_document_chunks,
    load_document_chunks
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


DOCUMENT_ID = "human_nutrition"


MODEL_NAME = (
    "sentence-transformers/all-mpnet-base-v2"
)


PDF_PATH = (

    PROJECT_ROOT

    / "data/raw/human_nutrition.pdf"

)


HEADER_CONFIG_PATH = (

    PROJECT_ROOT

    / "configs/human_nutrition_table_headers.json"

)


REVIEW_CONFIG_PATH = (

    PROJECT_ROOT

    / "configs/human_nutrition_table_reviews.json"

)


OUTPUT_PATH = (

    PROJECT_ROOT

    / "data/processed/human_nutrition_p50_p54_chunks.json"

)


def load_reference_config(path):

    with path.open(
        encoding="utf-8"
    ) as file:

        configuration = json.load(file)

    if configuration["document_id"] != DOCUMENT_ID:

        raise ValueError(

            f"Configuration belongs to another document: "

            f"{path}"

        )

    return configuration


def main():

    # 1. Initialize tokenizer.

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    config = ChunkingConfig()

    budget = TokenBudget(
        tokenizer,
        config
    )

    # 2. Load document-specific configuration.

    headers = load_reference_config(
        HEADER_CONFIG_PATH
    )

    reviews = load_reference_config(
        REVIEW_CONFIG_PATH
    )

    # 3. Process the five-page sample.

    document = process_pdf_document(

        pdf_path=str(PDF_PATH),

        document_id=DOCUMENT_ID,

        start_page=50,

        end_page=54

    )

    # 4. Generate unified chunks.

    result = build_document_chunks(

        document=document,

        budget=budget,

        header_overrides=headers[
            "header_overrides"
        ],

        recovery_policy="reviewed",

        approvals=reviews["approvals"]

    )

    # 5. Inspect processing results.

    print("\nPROCESSING STATUS")

    print(result["processing_status"])


    print("\nINGESTION STATISTICS")

    pprint(result["ingestion_statistics"])


    print("\nUNIFIED CHUNK STATISTICS")

    pprint(result["statistics"])


    print("\nQUALITY REPORT")

    pprint(result["quality_report"])


    print("\nUNIFIED VALIDATION")

    pprint(result["validation"])


    print("\nDOCUMENT READING ORDER")

    for chunk in result["chunks"]:

        print({

            "index": chunk["chunk_index"],

            "type_index": chunk["type_chunk_index"],

            "type": chunk["chunk_type"],

            "section": chunk["section_heading"],

            "category": chunk["category"],

            "pages": chunk["page_numbers"],

            "tokens": chunk["embedding_token_count"],

            "reading_order_key": (
                chunk["reading_order_key"]
            ),

            "preview": chunk["text"][:100]

        })

    # 6. Validate known real-document regression values.

    assert result["source_conservation"]["passed"]

    assert result["validation"]["passed"]

    assert result["statistics"][
        "chunk_type_counts"
    ] == {

        "prose": 6,

        "table": 6

    }

    assert result["statistics"][
        "chunk_count"
    ] == 12

    assert result["statistics"][
        "chunk_type_token_counts"
    ] == {

        "prose": 847,

        "table": 779

    }

    assert result["statistics"][
        "total_embedding_tokens"
    ] == 1626

    assert result["statistics"][
        "maximum_tokens"
    ] == 195

    assert result["statistics"][
        "oversized_chunk_count"
    ] == 0

    assert result["statistics"][
        "undersized_chunk_count"
    ] == 0

    assert result["quality_report"][
        "withheld_row_count"
    ] == 0

    assert result["quality_report"][
        "approved_recovery_cell_count"
    ] == 4

    # 7. Save validated chunk dataset.

    saved_path = save_document_chunks(

        result,

        OUTPUT_PATH

    )

    print("\nSAVED CHUNK DATASET")

    print(saved_path)

    print(

        "File size:",

        round(

            saved_path.stat().st_size / 1024,

            2

        ),

        "KB"

    )

    # 8. Load and independently revalidate stored chunks.

    loaded = load_document_chunks(

        saved_path,

        budget

    )

    assert loaded["chunks"] == result["chunks"]

    assert loaded["statistics"] == result["statistics"]

    print("\nSAVED DATASET VALIDATION PASSED")

    print("\nTOKEN CACHE")

    print(budget.cache_info())

    print("\nAll unified chunking checks passed.")


if __name__ == "__main__":

    main()
