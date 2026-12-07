
"""Tests for embedding model loading."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from src.embeddings.config import EmbeddingConfig

from src.embeddings.model_loader import (
    resolve_embedding_device,
    validate_loaded_embedding_model,
    load_embedding_model
)


def make_fake_model():

    model = torch.nn.Linear(4, 4)

    model.config = SimpleNamespace(
        hidden_size=768,
        max_position_embeddings=514,
        _commit_hash="test-model-revision"
    )

    return model


def make_fake_tokenizer():

    return SimpleNamespace(
        model_max_length=512,
        pad_token_id=1
    )


def test_cpu_device():

    device = resolve_embedding_device("cpu")

    assert device.type == "cpu"


def test_automatic_cpu_fallback():

    with patch(
        "torch.cuda.is_available",
        return_value=False
    ):

        with patch(
            "torch.backends.mps.is_available",
            return_value=False
        ):

            device = resolve_embedding_device("auto")

    assert device.type == "cpu"


def test_automatic_cuda_selection():

    with patch(
        "torch.cuda.is_available",
        return_value=True
    ):

        device = resolve_embedding_device("auto")

    assert device.type == "cuda"


def test_automatic_mps_selection():

    with patch(
        "torch.cuda.is_available",
        return_value=False
    ):

        with patch(
            "torch.backends.mps.is_available",
            return_value=True
        ):

            device = resolve_embedding_device("auto")

    assert device.type == "mps"


def test_unavailable_cuda_rejected():

    with patch(
        "torch.cuda.is_available",
        return_value=False
    ):

        with pytest.raises(RuntimeError):

            resolve_embedding_device("cuda")


def test_unavailable_mps_rejected():

    with patch(
        "torch.backends.mps.is_available",
        return_value=False
    ):

        with pytest.raises(RuntimeError):

            resolve_embedding_device("mps")


def test_invalid_device_rejected():

    with pytest.raises(ValueError):

        resolve_embedding_device("invalid")


def test_valid_model_configuration():

    result = validate_loaded_embedding_model(
        make_fake_model(),
        make_fake_tokenizer(),
        EmbeddingConfig()
    )

    assert result["passed"]
    assert result["embedding_dimension"] == 768


def test_dimension_mismatch():

    model = make_fake_model()

    model.config.hidden_size = 384

    with pytest.raises(ValueError):

        validate_loaded_embedding_model(
            model,
            make_fake_tokenizer(),
            EmbeddingConfig()
        )


def test_tokenizer_limit_exceeded():

    tokenizer = make_fake_tokenizer()

    tokenizer.model_max_length = 128

    with pytest.raises(ValueError):

        validate_loaded_embedding_model(
            make_fake_model(),
            tokenizer,
            EmbeddingConfig()
        )


def test_model_position_limit_exceeded():

    model = make_fake_model()

    model.config.max_position_embeddings = 128

    with pytest.raises(ValueError):

        validate_loaded_embedding_model(
            model,
            make_fake_tokenizer(),
            EmbeddingConfig()
        )


def test_missing_padding_token():

    tokenizer = make_fake_tokenizer()

    tokenizer.pad_token_id = None

    with pytest.raises(ValueError):

        validate_loaded_embedding_model(
            make_fake_model(),
            tokenizer,
            EmbeddingConfig()
        )


def test_model_loader_inference_setup():

    model = make_fake_model()

    tokenizer = make_fake_tokenizer()

    with patch(
        "src.embeddings.model_loader."
        "AutoModel.from_pretrained",
        return_value=model
    ) as model_loader:

        with patch(
            "src.embeddings.model_loader."
            "AutoTokenizer.from_pretrained",
            return_value=tokenizer
        ) as tokenizer_loader:

            bundle = load_embedding_model(
                EmbeddingConfig(
                    device="cpu",
                    local_files_only=True
                )
            )

    assert bundle.device.type == "cpu"

    assert not bundle.model.training

    assert all(
        not parameter.requires_grad
        for parameter in bundle.model.parameters()
    )

    assert bundle.metadata[
        "resolved_revision"
    ] == "test-model-revision"

    assert model_loader.call_args.kwargs[
        "use_safetensors"
    ] is True

    assert tokenizer_loader.call_args.kwargs[
        "revision"
    ] == "test-model-revision"


def test_loader_metadata():

    model = make_fake_model()

    with patch(
        "src.embeddings.model_loader."
        "AutoModel.from_pretrained",
        return_value=model
    ):

        with patch(
            "src.embeddings.model_loader."
            "AutoTokenizer.from_pretrained",
            return_value=make_fake_tokenizer()
        ):

            bundle = load_embedding_model(
                EmbeddingConfig(device="cpu")
            )

    assert bundle.metadata["embedding_dimension"] == 768

    assert bundle.metadata["pooling_strategy"] == "mean"

    assert bundle.metadata["dtype"] == "torch.float32"

    assert bundle.metadata["parameter_count"] == 20


def test_pinned_model_revision_forwarded():

    revision = "test-pinned-revision"

    model = make_fake_model()

    model.config._commit_hash = None

    with patch(
        "src.embeddings.model_loader."
        "AutoModel.from_pretrained",
        return_value=model
    ) as model_loader:

        with patch(
            "src.embeddings.model_loader."
            "AutoTokenizer.from_pretrained",
            return_value=make_fake_tokenizer()
        ) as tokenizer_loader:

            bundle = load_embedding_model(
                EmbeddingConfig(
                    device="cpu",
                    model_revision=revision,
                    local_files_only=True
                )
            )

    assert (
        model_loader.call_args.kwargs["revision"]
        == revision
    )

    assert (
        tokenizer_loader.call_args.kwargs["revision"]
        == revision
    )

    assert (
        bundle.metadata["resolved_revision"]
        == revision
    )


def test_default_revision_is_pinned():

    config = EmbeddingConfig()

    assert config.model_revision == (
        "e8c3b32edf5434bc2275fc9bab85f82640a19130"
    )
