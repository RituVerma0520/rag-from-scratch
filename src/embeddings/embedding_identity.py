
"""Identity and fingerprinting for embedding configurations."""

import json
import re

from hashlib import sha256

from src.embeddings.model_loader import (
    EmbeddingModelBundle
)
from src.embeddings.model_profiles import (
    EmbeddingModelProfile
)

EMBEDDING_PIPELINE_VERSION = "1.0.0"


def calculate_text_fingerprint(
    text: str
) -> str:
    """Calculate a deterministic hash of exact embedding text."""

    if not isinstance(text, str):
        raise TypeError(
            "Embedding text must be a string"
        )

    return sha256(
        text.encode("utf-8")
    ).hexdigest()


def build_embedding_identity(
    bundle: EmbeddingModelBundle
) -> dict:
    """Describe the semantic configuration of an embedding model."""

    config = bundle.config

    revision = bundle.metadata.get(
        "resolved_revision"
    )

    if (
        not isinstance(revision, str)
        or not re.fullmatch(
            r"[0-9a-fA-F]{40}",
            revision
        )
    ):

        raise ValueError(
            "An exact model commit hash is required"
        )

    if (
        config.model_revision is not None
        and re.fullmatch(
            r"[0-9a-fA-F]{40}",
            config.model_revision
        )
        and config.model_revision.lower()
        != revision.lower()
    ):

        raise ValueError(
            "Requested and resolved model revisions differ"
        )

    return {
        "pipeline_version": (
            EMBEDDING_PIPELINE_VERSION
        ),

        "model_name": config.model_name,

        "model_revision": revision.lower(),

        "model_class": type(
            bundle.model
        ).__name__,

        "tokenizer_class": type(
            bundle.tokenizer
        ).__name__,

        "embedding_dimension": (
            config.embedding_dimension
        ),

        "max_input_tokens": (
            config.max_input_tokens
        ),

        "pooling_strategy": (
            config.pooling_strategy
        ),

        "normalize_embeddings": (
            config.normalize_embeddings
        ),

        "output_dtype": "float32"
    }


def calculate_embedding_fingerprint(
    identity: dict
) -> str:
    """Calculate a deterministic hash of embedding identity."""

    canonical_identity = json.dumps(
        identity,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False
    )

    return sha256(
        canonical_identity.encode("utf-8")
    ).hexdigest()


def build_profile_embedding_identity(
    bundle: EmbeddingModelBundle,
    profile: EmbeddingModelProfile
) -> dict:
    """Build an embedding identity including input conventions."""

    identity = build_embedding_identity(
        bundle
    )

    expected_settings = {
        "model_name": profile.model_name,
        "model_revision": profile.model_revision,
        "embedding_dimension": profile.embedding_dimension,
        "max_input_tokens": profile.max_input_tokens,
        "pooling_strategy": profile.pooling_strategy,
        "normalize_embeddings": profile.normalize_embeddings
    }

    for key, expected in expected_settings.items():

        actual = identity.get(key)

        if actual != expected:

            raise ValueError(
                f"Model profile mismatch for {key}: "
                f"expected {expected}, got {actual}"
            )

    return {
        **identity,

        "identity_schema_version": "2.0.0",

        "model_profile": profile.profile_name,

        "input_formatting": {
            "policy_version": "1.0.0",
            "query_prefix": profile.query_prefix,
            "passage_prefix": profile.passage_prefix,
            "preserve_input_whitespace": True
        }
    }
