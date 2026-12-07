
"""Tests for embedding identity and fingerprinting."""

from types import SimpleNamespace
from dataclasses import replace

import pytest

from src.embeddings.config import EmbeddingConfig

from src.embeddings.embedding_identity import (
    build_embedding_identity,
    calculate_embedding_fingerprint,
    calculate_text_fingerprint
)


REVISION = "a" * 40


def make_bundle():

    return SimpleNamespace(
        config=EmbeddingConfig(
            model_revision=REVISION
        ),
        model=object(),
        tokenizer=object(),
        metadata={
            "resolved_revision": REVISION
        }
    )


def test_text_fingerprint_is_deterministic():

    text = "Calcium supports bone health."

    assert (
        calculate_text_fingerprint(text)
        == calculate_text_fingerprint(text)
    )

    assert len(
        calculate_text_fingerprint(text)
    ) == 64


def test_text_fingerprint_detects_changes():

    first = calculate_text_fingerprint(
        "Calcium supports bone health."
    )

    second = calculate_text_fingerprint(
        "Calcium supports healthy bones."
    )

    assert first != second


def test_text_fingerprint_preserves_whitespace():

    assert (
        calculate_text_fingerprint("Iron")
        != calculate_text_fingerprint("Iron ")
    )


def test_identity_contains_model_revision():

    identity = build_embedding_identity(
        make_bundle()
    )

    assert identity["model_revision"] == REVISION

    assert identity["embedding_dimension"] == 768


def test_unresolved_revision_rejected():

    bundle = make_bundle()

    bundle.metadata["resolved_revision"] = None

    with pytest.raises(ValueError):

        build_embedding_identity(bundle)


def test_noncommit_revision_rejected():

    bundle = make_bundle()

    bundle.metadata["resolved_revision"] = "main"

    with pytest.raises(ValueError):

        build_embedding_identity(bundle)


def test_revision_mismatch_rejected():

    bundle = make_bundle()

    bundle.metadata["resolved_revision"] = "b" * 40

    with pytest.raises(ValueError):

        build_embedding_identity(bundle)


def test_dictionary_order_does_not_change_fingerprint():

    first = {"a": 1, "b": 2}

    second = {"b": 2, "a": 1}

    assert (
        calculate_embedding_fingerprint(first)
        == calculate_embedding_fingerprint(second)
    )


def test_normalization_changes_fingerprint():

    bundle = make_bundle()

    first = calculate_embedding_fingerprint(
        build_embedding_identity(bundle)
    )

    bundle.config = replace(
        bundle.config,
        normalize_embeddings=False
    )

    second = calculate_embedding_fingerprint(
        build_embedding_identity(bundle)
    )

    assert first != second


def test_batch_size_does_not_change_fingerprint():

    bundle = make_bundle()

    first = calculate_embedding_fingerprint(
        build_embedding_identity(bundle)
    )

    bundle.config = replace(
        bundle.config,
        batch_size=32
    )

    second = calculate_embedding_fingerprint(
        build_embedding_identity(bundle)
    )

    assert first == second


def test_device_does_not_change_fingerprint():

    bundle = make_bundle()

    first = calculate_embedding_fingerprint(
        build_embedding_identity(bundle)
    )

    bundle.config = replace(
        bundle.config,
        device="cpu"
    )

    second = calculate_embedding_fingerprint(
        build_embedding_identity(bundle)
    )

    assert first == second


def test_model_revision_changes_fingerprint():

    bundle = make_bundle()

    first = calculate_embedding_fingerprint(
        build_embedding_identity(bundle)
    )

    new_revision = "b" * 40

    bundle.config = replace(
        bundle.config,
        model_revision=new_revision
    )

    bundle.metadata["resolved_revision"] = new_revision

    second = calculate_embedding_fingerprint(
        build_embedding_identity(bundle)
    )

    assert first != second
