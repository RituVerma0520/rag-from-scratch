
"""Configuration for structure-aware document chunking."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ChunkingConfig:
    """Centralized chunking and embedding budget settings."""

    max_tokens: int = 256

    target_tokens: int = 192

    overlap_tokens: int = 32

    minimum_chunk_tokens: int = 32

    model_max_tokens: int = 384

    include_section_heading: bool = True

    respect_section_boundaries: bool = True

    allow_sentence_splitting: bool = True

    table_serialization_strategy: str = "key_value"

    def __post_init__(self):

        positive_integer_fields = (
            "max_tokens",
            "target_tokens",
            "minimum_chunk_tokens",
            "model_max_tokens"
        )

        for field_name in positive_integer_fields:

            value = getattr(self, field_name)

            if type(value) is not int or value <= 0:

                raise ValueError(
                    f"{field_name} must be a positive integer"
                )

        if (
            type(self.overlap_tokens) is not int
            or self.overlap_tokens < 0
        ):

            raise ValueError(
                "overlap_tokens must be a nonnegative integer"
            )

        if self.max_tokens > self.model_max_tokens:

            raise ValueError(
                "Chunk budget exceeds model input limit"
            )

        if self.target_tokens > self.max_tokens:

            raise ValueError(
                "Target tokens exceed maximum tokens"
            )

        if self.minimum_chunk_tokens > self.target_tokens:

            raise ValueError(
                "Minimum chunk size exceeds target size"
            )

        if self.overlap_tokens >= self.target_tokens:

            raise ValueError(
                "Overlap must be smaller than target size"
            )

        boolean_fields = (
            "include_section_heading",
            "respect_section_boundaries",
            "allow_sentence_splitting"
        )

        for field_name in boolean_fields:

            if type(getattr(self, field_name)) is not bool:

                raise ValueError(
                    f"{field_name} must be boolean"
                )

        if self.table_serialization_strategy not in (
            "key_value",
            "pipe"
        ):

            raise ValueError(
                "Unsupported table serialization strategy"
            )
