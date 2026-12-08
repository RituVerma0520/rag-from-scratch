
"""Supported embedding model profiles."""

from dataclasses import dataclass
from types import MappingProxyType

from src.embeddings.config import EmbeddingConfig


@dataclass(frozen=True)
class EmbeddingModelProfile:
    """Model-specific semantic configuration."""

    profile_name: str
    model_name: str
    model_revision: str
    embedding_dimension: int
    max_input_tokens: int
    query_prefix: str
    passage_prefix: str
    pooling_strategy: str = "mean"
    normalize_embeddings: bool = True


MPNET_PROFILE = EmbeddingModelProfile(
    profile_name="mpnet",
    model_name="sentence-transformers/all-mpnet-base-v2",
    model_revision="e8c3b32edf5434bc2275fc9bab85f82640a19130",
    embedding_dimension=768,
    max_input_tokens=384,
    query_prefix="",
    passage_prefix=""
)


E5_PROFILE = EmbeddingModelProfile(
    profile_name="e5",
    model_name="intfloat/e5-base-v2",
    model_revision="f52bf8ec8c7124536f0efb74aca902b2995e5bcd",
    embedding_dimension=768,
    max_input_tokens=384,
    query_prefix="query: ",
    passage_prefix="passage: "
)


DEFAULT_MODEL_PROFILE = "e5"


MODEL_PROFILES = MappingProxyType({
    "mpnet": MPNET_PROFILE,
    "e5": E5_PROFILE
})


def get_model_profile(
    profile_name: str = DEFAULT_MODEL_PROFILE
) -> EmbeddingModelProfile:

    if profile_name not in MODEL_PROFILES:

        raise ValueError(
            f"Unsupported embedding profile: {profile_name}"
        )

    return MODEL_PROFILES[profile_name]


def create_embedding_config(
    profile_name: str = DEFAULT_MODEL_PROFILE,
    *,
    batch_size: int = 8,
    device: str = "auto",
    local_files_only: bool = False
) -> EmbeddingConfig:

    profile = get_model_profile(
        profile_name
    )

    return EmbeddingConfig(

        model_name=profile.model_name,

        model_revision=profile.model_revision,

        embedding_dimension=(
            profile.embedding_dimension
        ),

        max_input_tokens=profile.max_input_tokens,

        batch_size=batch_size,

        device=device,

        pooling_strategy=profile.pooling_strategy,

        normalize_embeddings=(
            profile.normalize_embeddings
        ),

        local_files_only=local_files_only
    )
