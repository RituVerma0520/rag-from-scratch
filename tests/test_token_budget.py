
"""Tests for model-aware token budget management."""

import re

import pytest

from src.chunking.config import ChunkingConfig

from src.chunking.token_budget import TokenBudget


class FakeTokenizer:

    model_max_length = 384

    def __init__(self):

        self.calls = 0

    def encode(
        self,
        text,
        add_special_tokens=True,
        truncation=False
    ):

        assert truncation is False

        self.calls += 1

        # Deterministic word and punctuation tokens.
        tokens = re.findall(
            r"\w+|[^\w\s]",
            text
        )

        token_ids = list(
            range(len(tokens))
        )

        if add_special_tokens:

            token_ids = (

                [1000]

                + token_ids

                + [1001]
            )

        return token_ids


@pytest.fixture
def budget():

    return TokenBudget(
        FakeTokenizer()
    )


def test_token_count(budget):

    assert budget.count_tokens(
        "Iron supports health."
    ) == 6


def test_count_without_special_tokens(budget):

    assert budget.count_tokens(
        "Iron supports health.",
        add_special_tokens=False
    ) == 4


def test_section_heading_rendering(budget):

    result = budget.render_embedding_text(
        "Iron supports health.",
        "Minerals"
    )

    assert result == (
        "Section: Minerals\n\n"
        "Iron supports health."
    )


def test_heading_disabled():

    config = ChunkingConfig(
        include_section_heading=False
    )

    budget = TokenBudget(
        FakeTokenizer(),
        config
    )

    assert budget.render_embedding_text(
        "Iron supports health.",
        "Minerals"
    ) == "Iron supports health."


def test_heading_increases_token_count(budget):

    plain = budget.count_embedding_tokens(
        "Iron supports health."
    )

    contextual = budget.count_embedding_tokens(
        "Iron supports health.",
        "Minerals"
    )

    assert contextual > plain


def test_text_fits_budget(budget):

    assert budget.fits(
        "Iron supports health."
    )


def test_oversized_input(budget):

    text = "word " * 300

    assert not budget.fits(text)


def test_exact_budget_boundary(budget):

    text = "word " * 254

    assert budget.count_embedding_tokens(
        text
    ) == 256

    assert budget.fits(text)


def test_one_token_over_budget(budget):

    text = "word " * 255

    assert not budget.fits(text)


def test_remaining_capacity(budget):

    assert budget.remaining_tokens(
        "Iron supports health."
    ) == 250


def test_budget_diagnostics(budget):

    result = budget.describe_budget(
        "Iron supports health.",
        "Minerals"
    )

    assert result["content_token_count"] == 4

    assert result["special_token_count"] == 2

    assert result["fits_budget"]


def test_token_count_cache(budget):

    budget.count_tokens(
        "Repeated text."
    )

    calls_before = budget.tokenizer.calls

    budget.count_tokens(
        "Repeated text."
    )

    assert budget.tokenizer.calls == calls_before

    assert budget.cache_info().hits >= 1


def test_invalid_tokenizer():

    with pytest.raises(TypeError):

        TokenBudget(object())


def test_tokenizer_limit_rejected():

    tokenizer = FakeTokenizer()

    tokenizer.model_max_length = 128

    with pytest.raises(ValueError):

        TokenBudget(tokenizer)


def test_small_text_not_split(budget):

    text = "Iron supports health."

    fragments = budget.split_oversized_text(text)

    assert len(fragments) == 1

    assert fragments[0]["text"] == text

    assert fragments[0]["split_reason"] is None


def test_oversized_text_split(budget):

    text = "word " * 700

    fragments = budget.split_oversized_text(
        text,
        "Minerals"
    )

    assert len(fragments) > 1

    for fragment in fragments:

        assert budget.fits(
            fragment["text"],
            "Minerals"
        )


def test_fragment_text_conservation(budget):

    text = "Iron supports health. " * 300

    fragments = budget.split_oversized_text(text)

    reconstructed = "".join(
        fragment["text"]
        for fragment in fragments
    )

    assert reconstructed == text


def test_fragment_offset_conservation(budget):

    text = "Nutrients " * 700

    fragments = budget.split_oversized_text(text)

    cursor = 0

    for fragment in fragments:

        assert fragment["start_offset"] == cursor

        assert fragment["text"] == text[
            fragment["start_offset"]:
            fragment["end_offset"]
        ]

        cursor = fragment["end_offset"]

    assert cursor == len(text)


def test_empty_text_split(budget):

    assert budget.split_oversized_text("") == []


def test_splitting_disabled():

    config = ChunkingConfig(
        allow_sentence_splitting=False
    )

    budget = TokenBudget(
        FakeTokenizer(),
        config
    )

    with pytest.raises(ValueError):

        budget.split_oversized_text(
            "word " * 300
        )


def test_oversized_heading(budget):

    heading = "heading " * 300

    with pytest.raises(ValueError):

        budget.split_oversized_text(
            "Iron supports health.",
            heading
        )
