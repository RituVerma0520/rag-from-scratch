
"""Tests for dense embedding matrix validation."""

import torch

from src.embeddings.embedding_validator import (
    validate_embedding_matrix
)


def test_valid_normalized_matrix():

    result = validate_embedding_matrix(
        torch.tensor([
            [1., 0.],
            [0., 1.]
        ]),
        expected_count=2,
        expected_dimension=2
    )

    assert result["passed"]
    assert result["minimum_norm"] == 1.0


def test_incorrect_dimension():

    result = validate_embedding_matrix(
        torch.ones(2, 3),
        expected_count=2,
        expected_dimension=768
    )

    assert not result["passed"]


def test_incorrect_embedding_count():

    result = validate_embedding_matrix(
        torch.ones(3, 2),
        expected_count=2,
        expected_dimension=2
    )

    assert not result["passed"]


def test_nan_detection():

    result = validate_embedding_matrix(
        torch.tensor([[float("nan"), 1.]]),
        expected_count=1,
        expected_dimension=2
    )

    assert not result["passed"]
    assert not result["finite_values"]


def test_infinity_detection():

    result = validate_embedding_matrix(
        torch.tensor([[float("inf"), 1.]]),
        expected_count=1,
        expected_dimension=2
    )

    assert not result["passed"]


def test_zero_vector_detection():

    result = validate_embedding_matrix(
        torch.zeros(1, 2),
        expected_count=1,
        expected_dimension=2
    )

    assert not result["passed"]
    assert result["zero_vector_count"] == 1


def test_unnormalized_vector_rejected():

    result = validate_embedding_matrix(
        torch.tensor([[3., 4.]]),
        expected_count=1,
        expected_dimension=2
    )

    assert not result["passed"]


def test_unnormalized_vector_allowed():

    result = validate_embedding_matrix(
        torch.tensor([[3., 4.]]),
        expected_count=1,
        expected_dimension=2,
        require_normalized=False
    )

    assert result["passed"]
    assert result["average_norm"] == 5.0


def test_incorrect_dtype():

    result = validate_embedding_matrix(
        torch.tensor(
            [[1., 0.]],
            dtype=torch.float64
        ),
        expected_count=1,
        expected_dimension=2
    )

    assert not result["passed"]


def test_empty_matrix():

    result = validate_embedding_matrix(
        torch.empty(0, 768),
        expected_count=0,
        expected_dimension=768
    )

    assert result["passed"]
    assert result["average_norm"] is None
