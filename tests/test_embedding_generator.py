
"""Tests for embedding generation and pooling operations."""

from types import SimpleNamespace

import pytest
import torch

from src.embeddings.config import EmbeddingConfig

from src.embeddings.model_loader import (
    EmbeddingModelBundle
)
from src.embeddings.embedding_generator import (
    generate_text_embeddings
)
from src.embeddings.embedding_generator import (
    tokenize_embedding_batch,
    mean_pool_token_embeddings,
    normalize_embedding_vectors,
    generate_embedding_batch
)


class FakeTokenizer:

    def __call__(self, texts, **kwargs):

        assert kwargs["padding"] is True
        assert kwargs["truncation"] is False

        sequences = [
            [2] * (len(text.split()) + 2)
            for text in texts
        ]

        max_length = max(
            len(sequence)
            for sequence in sequences
        )

        ids = []
        masks = []

        for sequence in sequences:

            padding = max_length - len(sequence)

            ids.append(
                sequence + [1] * padding
            )

            masks.append(
                [1] * len(sequence)
                + [0] * padding
            )

        return {
            "input_ids": torch.tensor(ids),
            "attention_mask": torch.tensor(masks)
        }


class FakeTransformer(torch.nn.Module):

    def forward(
        self,
        input_ids,
        attention_mask
    ):

        features = input_ids.float().unsqueeze(-1)

        hidden_states = torch.cat(
            [
                features,
                features * 2,
                features * 3
            ],
            dim=-1
        )

        return SimpleNamespace(
            last_hidden_state=hidden_states
        )


@pytest.fixture
def bundle():

    model = FakeTransformer()

    model.eval()

    return EmbeddingModelBundle(
        tokenizer=FakeTokenizer(),
        model=model,
        device=torch.device("cpu"),
        config=EmbeddingConfig(
            embedding_dimension=3,
            max_input_tokens=16,
            device="cpu"
        ),
        metadata={}
    )


def test_tokenize_batch(bundle):

    result = tokenize_embedding_batch(
        ["Iron", "Calcium supports bones"],
        bundle
    )

    assert result["batch_size"] == 2
    assert result["sequence_length"] == 5
    assert result["token_counts"] == [3, 5]
    assert result["total_valid_tokens"] == 8
    assert result["total_padding_tokens"] == 2


def test_empty_batch_rejected(bundle):

    with pytest.raises(ValueError):
        tokenize_embedding_batch([], bundle)


@pytest.mark.parametrize(
    "text",
    ["", "   ", None, 123]
)
def test_invalid_text_rejected(bundle, text):

    with pytest.raises(ValueError):
        tokenize_embedding_batch([text], bundle)


def test_oversized_input_rejected(bundle):

    with pytest.raises(ValueError):

        tokenize_embedding_batch(
            ["word " * 20],
            bundle
        )


def test_mean_pooling_without_padding():

    states = torch.tensor([
        [[2., 4.], [4., 6.], [6., 8.]]
    ])

    mask = torch.tensor([[1, 1, 1]])

    result = mean_pool_token_embeddings(
        states,
        mask
    )

    expected = torch.tensor([[4., 6.]])

    assert torch.allclose(result, expected)


def test_mean_pooling_excludes_padding():

    states = torch.tensor([
        [[2., 4.], [4., 6.], [6., 8.], [10., 12.]]
    ])

    mask = torch.tensor([[1, 1, 1, 0]])

    result = mean_pool_token_embeddings(
        states,
        mask
    )

    expected = torch.tensor([[4., 6.]])

    assert torch.allclose(result, expected)


def test_pooling_batch_independence():

    states = torch.tensor([
        [[2., 4.], [4., 6.], [100., 200.]],
        [[1., 2.], [3., 4.], [5., 6.]]
    ])

    mask = torch.tensor([
        [1, 1, 0],
        [1, 1, 1]
    ])

    result = mean_pool_token_embeddings(
        states,
        mask
    )

    expected = torch.tensor([
        [3., 5.],
        [3., 4.]
    ])

    assert torch.allclose(result, expected)


def test_invalid_mask_shape():

    with pytest.raises(ValueError):

        mean_pool_token_embeddings(
            torch.ones(2, 3, 4),
            torch.ones(2, 4)
        )


def test_invalid_mask_values():

    with pytest.raises(ValueError):

        mean_pool_token_embeddings(
            torch.ones(1, 3, 4),
            torch.tensor([[1, 2, 0]])
        )


def test_all_padding_rejected():

    with pytest.raises(ValueError):

        mean_pool_token_embeddings(
            torch.ones(1, 3, 4),
            torch.zeros(1, 3)
        )


def test_l2_normalization():

    vectors = torch.tensor([[3., 4.]])

    result = normalize_embedding_vectors(
        vectors
    )

    assert torch.allclose(
        result,
        torch.tensor([[0.6, 0.8]])
    )


def test_multiple_vector_normalization():

    vectors = torch.tensor([
        [3., 4.],
        [6., 8.],
        [-3., 4.]
    ])

    result = normalize_embedding_vectors(
        vectors
    )

    norms = torch.linalg.vector_norm(
        result,
        dim=1
    )

    assert torch.allclose(
        norms,
        torch.ones(3)
    )


def test_zero_vector_rejected():

    with pytest.raises(ValueError):

        normalize_embedding_vectors(
            torch.zeros(1, 3)
        )


def test_nonfinite_vector_rejected():

    with pytest.raises(ValueError):

        normalize_embedding_vectors(
            torch.tensor([[float("nan"), 1.]])
        )


def test_generate_embedding_batch(bundle):

    result = generate_embedding_batch(
        ["Iron", "Calcium supports bones"],
        bundle
    )

    assert result["hidden_state_shape"] == [2, 5, 3]
    assert result["embedding_shape"] == [2, 3]

    assert result["embeddings"].device.type == "cpu"
    assert result["embeddings"].dtype == torch.float32

    norms = torch.linalg.vector_norm(
        result["embeddings"],
        dim=1
    )

    assert torch.allclose(
        norms,
        torch.ones(2)
    )


def test_training_mode_rejected(bundle):

    bundle.model.train()

    with pytest.raises(RuntimeError):

        generate_embedding_batch(
            ["Iron"],
            bundle
        )


def test_normalization_disabled(bundle):

    bundle.config = EmbeddingConfig(
        embedding_dimension=3,
        device="cpu",
        max_input_tokens=16,
        normalize_embeddings=False
    )

    result = generate_embedding_batch(
        ["Iron"],
        bundle
    )

    assert not result["normalized"]

    assert torch.allclose(
        result["embeddings"],
        torch.tensor([[2., 4., 6.]])
    )


def test_unexpected_hidden_dimension(bundle):

    bundle.config = EmbeddingConfig(
        embedding_dimension=768,
        device="cpu",
        max_input_tokens=16
    )

    with pytest.raises(ValueError):

        generate_embedding_batch(
            ["Iron"],
            bundle
        )


def test_multiple_embedding_batches(bundle):

    bundle.config = EmbeddingConfig(
        embedding_dimension=3,
        max_input_tokens=16,
        batch_size=2,
        device="cpu"
    )

    texts = [
        "Iron",
        "Calcium supports bones",
        "Water",
        "Vitamin D",
        "Protein"
    ]

    result = generate_text_embeddings(
        texts,
        bundle
    )

    assert result["embedding_shape"] == [5, 3]

    assert result["batch_count"] == 3

    assert [
        batch["batch_size"]
        for batch in result["batches"]
    ] == [2, 2, 1]

    assert result["token_counts"] == [
        3, 5, 3, 4, 3
    ]

    assert result["validation"]["passed"]


def test_multibatch_token_conservation(bundle):

    bundle.config = EmbeddingConfig(
        embedding_dimension=3,
        max_input_tokens=16,
        batch_size=2,
        device="cpu"
    )

    result = generate_text_embeddings(
        ["Iron", "Calcium supports bones", "Water"],
        bundle
    )

    assert result["total_valid_tokens"] == 11

    assert result["total_padding_tokens"] == 2

    assert result["total_tensor_positions"] == 13


def test_empty_text_collection(bundle):

    result = generate_text_embeddings(
        [],
        bundle
    )

    assert result["embedding_shape"] == [0, 3]

    assert result["embedding_count"] == 0

    assert result["batch_count"] == 0

    assert result["total_valid_tokens"] == 0

    assert result["validation"]["passed"]


def test_single_and_multibatch_equivalence(bundle):

    texts = [
        "Iron",
        "Calcium supports bones",
        "Water",
        "Vitamin D"
    ]

    single = generate_embedding_batch(
        texts,
        bundle
    )

    bundle.config = EmbeddingConfig(
        embedding_dimension=3,
        max_input_tokens=16,
        batch_size=2,
        device="cpu"
    )

    multiple = generate_text_embeddings(
        texts,
        bundle
    )

    assert torch.allclose(
        single["embeddings"],
        multiple["embeddings"],
        atol=1e-6
    )


def test_multibatch_invalid_text(bundle):

    with pytest.raises(ValueError):

        generate_text_embeddings(
            ["Iron", "", "Calcium"],
            bundle
        )


def test_multibatch_oversized_text(bundle):

    with pytest.raises(ValueError):

        generate_text_embeddings(
            ["Iron", "word " * 20],
            bundle
        )


def test_multibatch_range_boundaries(bundle):

    bundle.config = EmbeddingConfig(
        embedding_dimension=3,
        max_input_tokens=16,
        batch_size=2,
        device="cpu"
    )

    result = generate_text_embeddings(
        ["A", "B", "C", "D", "E"],
        bundle
    )

    ranges = [
        (
            batch["start_index"],
            batch["end_index"]
        )
        for batch in result["batches"]
    ]

    assert ranges == [
        (0, 2),
        (2, 4),
        (4, 5)
    ]
