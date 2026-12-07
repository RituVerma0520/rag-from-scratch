
"""Generate dense embeddings using local transformer inference."""

import torch

from src.embeddings.model_loader import EmbeddingModelBundle
from time import perf_counter

from src.embeddings.embedding_validator import (
    validate_embedding_matrix
)
def generate_text_embeddings(
    texts: list[str],
    bundle: EmbeddingModelBundle
) -> dict:
    """Generate embeddings using configurable sequential batches."""

    if not isinstance(texts, list):
        raise TypeError(
            "Texts must be provided as a list"
        )

    for index, text in enumerate(texts):

        if not isinstance(text, str) or not text.strip():

            raise ValueError(
                f"Invalid embedding text at index {index}"
            )

    configured_batch_size = bundle.config.batch_size

    embedding_batches = []

    batch_records = []

    all_token_counts = []

    total_valid_tokens = 0

    total_padding_tokens = 0

    if bundle.device.type == "mps":
        torch.mps.synchronize()

    elif bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)

    start_time = perf_counter()

    for start_index in range(
        0,
        len(texts),
        configured_batch_size
    ):

        end_index = min(
            start_index + configured_batch_size,
            len(texts)
        )

        batch_texts = texts[
            start_index:end_index
        ]

        result = generate_embedding_batch(
            batch_texts,
            bundle
        )

        embedding_batches.append(
            result["embeddings"]
        )

        all_token_counts.extend(
            result["token_counts"]
        )

        total_valid_tokens += (
            result["total_valid_tokens"]
        )

        total_padding_tokens += (
            result["total_padding_tokens"]
        )

        batch_records.append({
            "batch_index": len(batch_records),
            "start_index": start_index,
            "end_index": end_index,
            "batch_size": result["batch_size"],
            "sequence_length": result["sequence_length"],
            "token_counts": result["token_counts"],
            "hidden_state_shape": result["hidden_state_shape"],
            "embedding_shape": result["embedding_shape"],
            "valid_tokens": result["total_valid_tokens"],
            "padding_tokens": result["total_padding_tokens"]
        })

    if embedding_batches:

        embeddings = torch.cat(
            embedding_batches,
            dim=0
        )

    else:

        embeddings = torch.empty(
            (
                0,
                bundle.config.embedding_dimension
            ),
            dtype=torch.float32,
            device="cpu"
        )

    if bundle.device.type == "mps":
        torch.mps.synchronize()

    elif bundle.device.type == "cuda":
        torch.cuda.synchronize(bundle.device)

    elapsed_seconds = (
        perf_counter() - start_time
    )

    validation = validate_embedding_matrix(
        embeddings,
        expected_count=len(texts),
        expected_dimension=(
            bundle.config.embedding_dimension
        ),
        require_normalized=(
            bundle.config.normalize_embeddings
        )
    )

    if not validation["passed"]:

        raise ValueError(
            "Embedding validation failed: "
            f"{validation['errors']}"
        )

    total_positions = (
        total_valid_tokens
        + total_padding_tokens
    )

    return {
        "embeddings": embeddings,

        "embedding_count": len(texts),

        "embedding_shape": list(
            embeddings.shape
        ),

        "configured_batch_size": (
            configured_batch_size
        ),

        "batch_count": len(batch_records),

        "batches": batch_records,

        "token_counts": all_token_counts,

        "total_valid_tokens": total_valid_tokens,

        "total_padding_tokens": total_padding_tokens,

        "total_tensor_positions": total_positions,

        "padding_ratio": (
            total_padding_tokens / total_positions
            if total_positions else 0.0
        ),

        "elapsed_seconds": elapsed_seconds,

        "embeddings_per_second": (
            len(texts) / elapsed_seconds
            if elapsed_seconds > 0 else 0.0
        ),

        "device": str(bundle.device),

        "normalized": (
            bundle.config.normalize_embeddings
        ),

        "validation": validation
    }

def tokenize_embedding_batch(
    texts: list[str],
    bundle: EmbeddingModelBundle
) -> dict:
    """Tokenize texts without silently truncating content."""

    if not isinstance(texts, list):
        raise TypeError(
            "Texts must be provided as a list"
        )

    if not texts:
        raise ValueError(
            "Embedding batch cannot be empty"
        )

    for index, text in enumerate(texts):

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Invalid embedding text at index {index}"
            )

    encoded = bundle.tokenizer(
        texts,
        padding=True,
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt"
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    if input_ids.ndim != 2:
        raise ValueError(
            "Expected a two-dimensional input tensor"
        )

    if input_ids.shape != attention_mask.shape:
        raise ValueError(
            "Input IDs and attention masks have different shapes"
        )

    if input_ids.shape[0] != len(texts):
        raise ValueError(
            "Unexpected tokenized batch size"
        )

    token_counts = attention_mask.sum(dim=1).tolist()

    for index, count in enumerate(token_counts):

        if count <= 0:
            raise ValueError(
                f"Input {index} has no valid tokens"
            )

        if count > bundle.config.max_input_tokens:
            raise ValueError(
                f"Input {index} contains {count} tokens; "
                f"maximum is {bundle.config.max_input_tokens}"
            )

    if input_ids.shape[1] > bundle.config.max_input_tokens:
        raise ValueError(
            "Padded sequence exceeds configured model limit"
        )

    return {
        "model_inputs": dict(encoded),
        "token_counts": token_counts,
        "batch_size": len(texts),
        "sequence_length": input_ids.shape[1],
        "total_valid_tokens": sum(token_counts),
        "total_padding_tokens": (
            input_ids.numel() - sum(token_counts)
        )
    }


def mean_pool_token_embeddings(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor
) -> torch.Tensor:
    """Average valid token representations, excluding padding."""

    if token_embeddings.ndim != 3:
        raise ValueError(
            "Expected token embeddings with shape [B, L, D]"
        )

    if attention_mask.ndim != 2:
        raise ValueError(
            "Expected attention mask with shape [B, L]"
        )

    if token_embeddings.shape[:2] != attention_mask.shape:
        raise ValueError(
            "Token embedding and mask dimensions do not match"
        )

    if not token_embeddings.is_floating_point():
        raise ValueError(
            "Token embeddings must be floating-point tensors"
        )

    if not torch.isfinite(token_embeddings).all().item():
        raise ValueError(
            "Token embeddings contain nonfinite values"
        )

    if token_embeddings.device != attention_mask.device:
        raise ValueError(
            "Token embeddings and mask must use the same device"
        )

    valid_mask = (
        (attention_mask == 0)
        | (attention_mask == 1)
    )

    if not valid_mask.all().item():
        raise ValueError(
            "Attention mask must contain only zeros and ones"
        )

    expanded_mask = attention_mask.unsqueeze(-1)

    expanded_mask = expanded_mask.to(
        dtype=token_embeddings.dtype
    )

    masked_embeddings = (
        token_embeddings * expanded_mask
    )

    summed_embeddings = masked_embeddings.sum(
        dim=1
    )

    valid_token_counts = expanded_mask.sum(
        dim=1
    )

    if (valid_token_counts == 0).any().item():
        raise ValueError(
            "Cannot pool a sequence with no valid tokens"
        )

    pooled_embeddings = (
        summed_embeddings / valid_token_counts
    )

    return pooled_embeddings


def normalize_embedding_vectors(
    embeddings: torch.Tensor,
    epsilon: float = 1e-12
) -> torch.Tensor:
    """Convert embedding vectors to unit L2 norm."""

    if embeddings.ndim != 2:
        raise ValueError(
            "Expected embeddings with shape [B, D]"
        )

    if not embeddings.is_floating_point():
        raise ValueError(
            "Embeddings must be floating-point tensors"
        )

    if not torch.isfinite(embeddings).all().item():
        raise ValueError(
            "Embeddings contain nonfinite values"
        )

    norms = torch.linalg.vector_norm(
        embeddings,
        ord=2,
        dim=1,
        keepdim=True
    )

    if not torch.isfinite(norms).all().item():
        raise ValueError(
            "Embedding norms contain nonfinite values"
        )

    if (norms <= epsilon).any().item():
        raise ValueError(
            "Cannot normalize a zero or near-zero embedding"
        )

    return embeddings / norms


def generate_embedding_batch(
    texts: list[str],
    bundle: EmbeddingModelBundle
) -> dict:
    """Generate one batch of dense semantic embeddings."""

    if bundle.model.training:
        raise RuntimeError(
            "Embedding model must be in evaluation mode"
        )

    tokenized = tokenize_embedding_batch(
        texts,
        bundle
    )

    model_inputs = {
        name: tensor.to(bundle.device)
        for name, tensor in tokenized[
            "model_inputs"
        ].items()
    }

    with torch.inference_mode():

        outputs = bundle.model(
            **model_inputs
        )

        token_embeddings = outputs.last_hidden_state

        expected_shape = (
            tokenized["batch_size"],
            tokenized["sequence_length"],
            bundle.config.embedding_dimension
        )

        if tuple(token_embeddings.shape) != expected_shape:
            raise ValueError(
                "Unexpected transformer output shape: "
                f"{tuple(token_embeddings.shape)}"
            )

        pooled_embeddings = mean_pool_token_embeddings(
            token_embeddings,
            model_inputs["attention_mask"]
        )

        if bundle.config.normalize_embeddings:

            final_embeddings = normalize_embedding_vectors(
                pooled_embeddings
            )

        else:

            final_embeddings = pooled_embeddings

        embeddings_cpu = final_embeddings.to(
            device="cpu",
            dtype=torch.float32
        )

    return {
        "embeddings": embeddings_cpu,
        "batch_size": tokenized["batch_size"],
        "sequence_length": tokenized["sequence_length"],
        "token_counts": tokenized["token_counts"],
        "total_valid_tokens": tokenized[
            "total_valid_tokens"
        ],
        "total_padding_tokens": tokenized[
            "total_padding_tokens"
        ],
        "hidden_state_shape": list(expected_shape),
        "embedding_shape": list(embeddings_cpu.shape),
        "device": str(bundle.device),
        "normalized": bundle.config.normalize_embeddings
    }

