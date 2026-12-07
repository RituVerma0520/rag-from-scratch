
"""Configuration for local dense embedding generation."""

from dataclasses import dataclass


SUPPORTED_DEVICES = {
    "auto",
    "cpu",
    "cuda",
    "mps"
}


@dataclass(frozen=True)
class EmbeddingConfig:
    """Configuration for transformer-based embeddings."""

    model_name: str = (
        "sentence-transformers/all-mpnet-base-v2"
    )

    model_revision: str | None = (
        "e8c3b32edf5434bc2275fc9bab85f82640a19130"
    )

    embedding_dimension: int = 768

    max_input_tokens: int = 384

    batch_size: int = 8

    device: str = "auto"

    pooling_strategy: str = "mean"

    normalize_embeddings: bool = True

    local_files_only: bool = False

    def __post_init__(self):

        if (
            not isinstance(self.model_name, str)
            or not self.model_name.strip()
        ):
            raise ValueError(
                "Model name must be nonempty"
            )

        if self.model_revision is not None:

            if (
                not isinstance(self.model_revision, str)
                or not self.model_revision.strip()
            ):
                raise ValueError(
                    "Invalid model revision"
                )

        positive_integer_fields = {
            "embedding_dimension": self.embedding_dimension,
            "max_input_tokens": self.max_input_tokens,
            "batch_size": self.batch_size
        }

        for field, value in positive_integer_fields.items():

            if type(value) is not int or value <= 0:

                raise ValueError(
                    f"{field} must be a positive integer"
                )

        if self.device not in SUPPORTED_DEVICES:

            raise ValueError(
                f"Unsupported device: {self.device}"
            )

        if self.pooling_strategy != "mean":

            raise ValueError(
                "Only mean pooling is supported"
            )

        boolean_fields = {
            "normalize_embeddings": self.normalize_embeddings,
            "local_files_only": self.local_files_only
        }

        for field, value in boolean_fields.items():

            if type(value) is not bool:

                raise ValueError(
                    f"{field} must be a boolean"
                )
