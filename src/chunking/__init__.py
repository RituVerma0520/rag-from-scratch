
"""Structure-aware document chunking for the RAG pipeline."""

from .config import ChunkingConfig

from .token_budget import TokenBudget

from .sentence_segmenter import (
    segment_logical_paragraph,
    segment_document_paragraphs
)

from .prose_chunker import (
    build_prose_chunks
)

from .table_chunker import (
    build_table_chunks
)

from .chunk_builder import (
    build_document_chunks,
    validate_document_chunks,
    save_document_chunks,
    load_document_chunks
)


__all__ = [

    "ChunkingConfig",

    "TokenBudget",

    "segment_logical_paragraph",

    "segment_document_paragraphs",

    "build_prose_chunks",

    "build_table_chunks",

    "build_document_chunks",

    "validate_document_chunks",

    "save_document_chunks",

    "load_document_chunks"

]
