
"""Model-aware query and passage formatting."""

from src.embeddings.model_profiles import (
    EmbeddingModelProfile,
    get_model_profile
)


def format_embedding_input(
    text: str,
    input_role: str,
    profile: EmbeddingModelProfile
) -> str:
    """Format raw text according to its embedding role."""

    if not isinstance(text, str):

        raise TypeError(
            "Embedding input must be a string"
        )

    if not text.strip():

        raise ValueError(
            "Embedding input cannot be empty"
        )

    if input_role == "query":

        prefix = profile.query_prefix

    elif input_role == "passage":

        prefix = profile.passage_prefix

    else:

        raise ValueError(
            f"Unsupported input role: {input_role}"
        )

    return prefix + text


def format_query(
    query: str,
    profile_name: str = "e5"
) -> str:

    return format_embedding_input(

        query,

        input_role="query",

        profile=get_model_profile(profile_name)
    )


def format_passage(
    passage: str,
    profile_name: str = "e5"
) -> str:

    return format_embedding_input(

        passage,

        input_role="passage",

        profile=get_model_profile(profile_name)
    )


def format_embedding_inputs(
    texts: list[str],
    input_role: str,
    profile: EmbeddingModelProfile
) -> list[str]:

    if not isinstance(texts, list):

        raise TypeError(
            "Embedding inputs must be a list"
        )

    if input_role not in {"query", "passage"}:

        raise ValueError(
            f"Unsupported input role: {input_role}"
        )

    return [

        format_embedding_input(
            text,
            input_role,
            profile
        )

        for text in texts
    ]
