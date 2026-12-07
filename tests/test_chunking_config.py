
"""Tests for chunking configuration validation."""

from dataclasses import FrozenInstanceError

import pytest

from src.chunking.config import ChunkingConfig


def test_default_configuration():

    config = ChunkingConfig()

    assert config.max_tokens == 256

    assert config.target_tokens == 192

    assert config.overlap_tokens == 32


def test_custom_configuration():

    config = ChunkingConfig(
        max_tokens=320,
        target_tokens=256,
        overlap_tokens=48
    )

    assert config.max_tokens == 320


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tokens": 0},
        {"max_tokens": True},
        {"target_tokens": -1},
        {"overlap_tokens": -1},
        {"overlap_tokens": 192},
        {"max_tokens": 400},
        {"target_tokens": 300},
        {"minimum_chunk_tokens": 200},
        {"include_section_heading": "yes"},
        {"model_max_tokens": 0},
        {"table_serialization_strategy": "invalid"}
    ]
)
def test_invalid_configuration(kwargs):

    with pytest.raises(ValueError):

        ChunkingConfig(**kwargs)


def test_configuration_is_immutable():

    config = ChunkingConfig()

    with pytest.raises(FrozenInstanceError):

        config.max_tokens = 320
