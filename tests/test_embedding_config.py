
"""Tests for embedding configuration."""

from dataclasses import FrozenInstanceError

import pytest

from src.embeddings.config import EmbeddingConfig


def test_default_embedding_config():

    config = EmbeddingConfig()

    assert config.embedding_dimension == 768
    assert config.max_input_tokens == 384
    assert config.batch_size == 8
    assert config.device == "auto"
    assert config.pooling_strategy == "mean"
    assert config.normalize_embeddings


@pytest.mark.parametrize(
    "field,value",
    [
        ("embedding_dimension", 0),
        ("embedding_dimension", -1),
        ("embedding_dimension", True),
        ("max_input_tokens", 0),
        ("max_input_tokens", 3.5),
        ("batch_size", 0),
        ("batch_size", -1),
        ("batch_size", False)
    ]
)
def test_invalid_positive_integer(field, value):

    with pytest.raises(ValueError):

        EmbeddingConfig(
            **{field: value}
        )


def test_invalid_device():

    with pytest.raises(ValueError):

        EmbeddingConfig(device="gpu")


def test_invalid_pooling():

    with pytest.raises(ValueError):

        EmbeddingConfig(pooling_strategy="unknown")


def test_empty_model_name():

    with pytest.raises(ValueError):

        EmbeddingConfig(model_name="")


def test_empty_model_revision():

    with pytest.raises(ValueError):

        EmbeddingConfig(model_revision="")


def test_invalid_normalization_flag():

    with pytest.raises(ValueError):

        EmbeddingConfig(
            normalize_embeddings="yes"
        )


def test_invalid_local_files_flag():

    with pytest.raises(ValueError):

        EmbeddingConfig(local_files_only=1)


def test_custom_configuration():

    config = EmbeddingConfig(
        batch_size=16,
        device="cpu",
        normalize_embeddings=False
    )

    assert config.batch_size == 16
    assert config.device == "cpu"
    assert not config.normalize_embeddings


def test_immutable_configuration():

    config = EmbeddingConfig()

    with pytest.raises(FrozenInstanceError):

        config.batch_size = 16
