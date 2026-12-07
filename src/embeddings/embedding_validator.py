
"""Validate generated dense embedding matrices."""

import torch


def validate_embedding_matrix(
    embeddings: torch.Tensor,
    expected_count: int,
    expected_dimension: int = 768,
    require_normalized: bool = True,
    norm_tolerance: float = 1e-4
) -> dict:
    """Validate dimensions, numerical values and vector norms."""

    if not isinstance(embeddings, torch.Tensor):
        raise TypeError(
            "Embeddings must be a PyTorch tensor"
        )

    errors = []

    expected_shape = [
        expected_count,
        expected_dimension
    ]

    actual_shape = list(embeddings.shape)

    if actual_shape != expected_shape:
        errors.append(
            "Embedding matrix shape mismatch"
        )

    if not embeddings.is_floating_point():
        errors.append(
            "Embeddings must use a floating-point dtype"
        )

    if embeddings.dtype != torch.float32:
        errors.append(
            "Expected float32 embeddings"
        )

    finite = torch.isfinite(
        embeddings
    ).all().item()

    if not finite:
        errors.append(
            "Embeddings contain NaN or infinity"
        )

    minimum_norm = None
    maximum_norm = None
    average_norm = None
    zero_vector_count = 0

    if (
        embeddings.ndim == 2
        and embeddings.shape[0] > 0
        and embeddings.is_floating_point()
        and finite
    ):

        norms = torch.linalg.vector_norm(
            embeddings,
            ord=2,
            dim=1
        )

        if not torch.isfinite(norms).all().item():

            errors.append(
                "Embedding norms contain nonfinite values"
            )

        else:

            minimum_norm = norms.min().item()
            maximum_norm = norms.max().item()
            average_norm = norms.mean().item()

            zero_vector_count = (
                (norms <= 1e-12).sum().item()
            )

            if zero_vector_count:
                errors.append(
                    "Zero or near-zero embeddings detected"
                )

            if require_normalized:

                deviations = (
                    norms - 1.0
                ).abs()

                if (deviations > norm_tolerance).any().item():

                    errors.append(
                        "Embedding vectors are not unit-normalized"
                    )

    return {
        "passed": not errors,
        "expected_shape": expected_shape,
        "actual_shape": actual_shape,
        "dtype": str(embeddings.dtype),
        "finite_values": finite,
        "minimum_norm": minimum_norm,
        "maximum_norm": maximum_norm,
        "average_norm": average_norm,
        "zero_vector_count": zero_vector_count,
        "normalized_required": require_normalized,
        "norm_tolerance": norm_tolerance,
        "errors": errors
    }

