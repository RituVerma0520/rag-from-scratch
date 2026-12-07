
"""Load and validate local transformer embedding models."""

from dataclasses import dataclass

import torch

from transformers import AutoModel
from transformers import AutoTokenizer

from src.embeddings.config import EmbeddingConfig


@dataclass
class EmbeddingModelBundle:
    """Loaded components required for embedding inference."""

    tokenizer: object

    model: torch.nn.Module

    device: torch.device

    config: EmbeddingConfig

    metadata: dict

def resolve_embedding_device(
    requested_device: str = "auto"
) -> torch.device:
    """Select an available device for embedding inference."""

    supported = {
        "auto",
        "cpu",
        "cuda",
        "mps"
    }

    if requested_device not in supported:

        raise ValueError(
            f"Unsupported device: {requested_device}"
        )

    cuda_available = torch.cuda.is_available()

    mps_available = (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )

    if requested_device == "auto":

        if cuda_available:
            return torch.device("cuda")

        if mps_available:
            return torch.device("mps")

        return torch.device("cpu")

    if requested_device == "cuda":

        if not cuda_available:

            raise RuntimeError(
                "CUDA was requested but is unavailable"
            )

    if requested_device == "mps":

        if not mps_available:

            raise RuntimeError(
                "MPS was requested but is unavailable"
            )

    return torch.device(requested_device)


def validate_loaded_embedding_model(
    model,
    tokenizer,
    config: EmbeddingConfig
) -> dict:
    """Validate model dimensions and token capacity."""

    hidden_size = getattr(
        model.config,
        "hidden_size",
        None
    )

    if hidden_size != config.embedding_dimension:

        raise ValueError(
            "Embedding dimension mismatch: "
            f"expected {config.embedding_dimension}, "
            f"received {hidden_size}"
        )

    tokenizer_limit = getattr(
        tokenizer,
        "model_max_length",
        None
    )

    if (
        type(tokenizer_limit) is int
        and 0 < tokenizer_limit < 1_000_000
    ):

        if config.max_input_tokens > tokenizer_limit:

            raise ValueError(
                "Configured input limit exceeds tokenizer capacity"
            )

    position_limit = getattr(
        model.config,
        "max_position_embeddings",
        None
    )

    if (
        type(position_limit) is int
        and position_limit > 0
        and config.max_input_tokens > position_limit
    ):

        raise ValueError(
            "Configured input limit exceeds model position capacity"
        )

    if getattr(tokenizer, "pad_token_id", None) is None:

        raise ValueError(
            "Tokenizer does not define a padding token"
        )

    return {
        "passed": True,

        "embedding_dimension": hidden_size,

        "tokenizer_model_max_length": tokenizer_limit,

        "model_max_position_embeddings": position_limit,

        "configured_max_input_tokens": config.max_input_tokens,

        "pad_token_id": tokenizer.pad_token_id
    }


def load_embedding_model(
    config: EmbeddingConfig | None = None
) -> EmbeddingModelBundle:
    """Load tokenizer and transformer for local inference."""

    config = config or EmbeddingConfig()

    device = resolve_embedding_device(
        config.device
    )

    loading_options = {
        "local_files_only": config.local_files_only,
        "trust_remote_code": False
    }

    if config.model_revision is not None:

        loading_options["revision"] = (
            config.model_revision
        )

    model = AutoModel.from_pretrained(
        config.model_name,
        use_safetensors=True,
        **loading_options
    )

    resolved_revision = (
        getattr(
            model.config,
            "_commit_hash",
            None
        )
        or config.model_revision
    )

    tokenizer_options = dict(
        loading_options
    )

    if resolved_revision is not None:

        tokenizer_options["revision"] = (
            resolved_revision
        )

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        **tokenizer_options
    )

    validation = validate_loaded_embedding_model(
        model,
        tokenizer,
        config
    )

    model = model.to(
        device=device,
        dtype=torch.float32
    )

    model.eval()

    model.requires_grad_(False)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    metadata = {
        "model_name": config.model_name,

        "requested_revision": config.model_revision,

        "resolved_revision": resolved_revision,

        "model_class": type(model).__name__,

        "tokenizer_class": type(tokenizer).__name__,

        "device": str(device),

        "dtype": str(next(model.parameters()).dtype),

        "parameter_count": parameter_count,

        "embedding_dimension": config.embedding_dimension,

        "pooling_strategy": config.pooling_strategy,

        "normalize_embeddings": config.normalize_embeddings,

        "max_input_tokens": config.max_input_tokens,

        "model_validation": validation
    }

    return EmbeddingModelBundle(
        tokenizer=tokenizer,
        model=model,
        device=device,
        config=config,
        metadata=metadata
    )
