"""Tests for production lexical tokenization."""

import json

from pathlib import Path

import pytest

from src.retrieval.config import (
    LexicalConfig,
)

from src.retrieval.lexical_tokenizer import (
    LexicalTokenizer,
)


FIXTURE_PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "retrieval"
    / "lexical_tokenizer_reference.json"
)


REFERENCE = json.loads(
    FIXTURE_PATH.read_text(
        encoding="utf-8"
    )
)


@pytest.fixture
def original_tokenizer():

    return LexicalTokenizer(
        LexicalConfig.original()
    )


@pytest.fixture
def normalized_tokenizer():

    return LexicalTokenizer(
        LexicalConfig.normalized()
    )


def test_reference_case_count():

    assert len(REFERENCE["cases"]) == 32


def test_default_tokenizer():

    tokenizer = LexicalTokenizer()

    assert tokenizer.config == (
        LexicalConfig.normalized()
    )


def test_invalid_tokenizer_configuration():

    with pytest.raises(TypeError):

        LexicalTokenizer(
            config="invalid"
        )


@pytest.mark.parametrize(
    "case",
    REFERENCE["cases"],
    ids=[
        f"original-{index:02d}"
        for index in range(
            len(REFERENCE["cases"])
        )
    ],
)
def test_original_notebook_equivalence(
    case,
    original_tokenizer,
):

    actual = original_tokenizer.tokenize(
        case["text"]
    )

    assert actual == case["original_tokens"]

    assert len(actual) == case["original_count"]


@pytest.mark.parametrize(
    "case",
    REFERENCE["cases"],
    ids=[
        f"normalized-{index:02d}"
        for index in range(
            len(REFERENCE["cases"])
        )
    ],
)
def test_normalized_notebook_equivalence(
    case,
    normalized_tokenizer,
):

    actual = normalized_tokenizer.tokenize(
        case["text"]
    )

    assert actual == case["normalized_tokens"]

    assert len(actual) == case["normalized_count"]


@pytest.mark.parametrize(
    "text",
    [None, 123, 1.5, [], {}, True, b"text"],
)
def test_non_string_input(
    text,
    normalized_tokenizer,
):

    with pytest.raises(TypeError):

        normalized_tokenizer.tokenize(text)


def test_preserve_duplicate_tokens(
    normalized_tokenizer,
):

    assert normalized_tokenizer.tokenize(
        "Bones bones and bone"
    ) == [
        "bone",
        "bone",
        "bone",
    ]


def test_preserve_negation(
    normalized_tokenizer,
):

    tokens = normalized_tokenizer.tokenize(
        "Which vitamins are not fat-soluble?"
    )

    assert "not" in tokens


def test_stopword_only_query(
    normalized_tokenizer,
):

    assert normalized_tokenizer.tokenize(
        "the and a is"
    ) == []


def test_stopwords_without_stemming():

    tokenizer = LexicalTokenizer(
        LexicalConfig(
            remove_stopwords=True,
            apply_stemming=False,
        )
    )

    assert tokenizer.tokenize(
        "The nutrients and bones"
    ) == [
        "nutrients",
        "bones",
    ]


def test_stemming_without_stopword_removal():

    tokenizer = LexicalTokenizer(
        LexicalConfig(
            remove_stopwords=False,
            apply_stemming=True,
        )
    )

    assert tokenizer.tokenize(
        "The nutrients and bones"
    ) == [
        "the",
        "nutrient",
        "and",
        "bone",
    ]


def test_custom_stopword_removal():

    tokenizer = LexicalTokenizer(
        LexicalConfig(
            stop_words=frozenset({
                "nutrients"
            }),
            apply_stemming=False,
        )
    )

    assert tokenizer.tokenize(
        "The nutrients and bones"
    ) == [
        "the",
        "and",
        "bones",
    ]


def test_tokenize_many(
    normalized_tokenizer,
):

    texts = [
        "Vitamin B12",
        "The bones",
        "",
    ]

    assert normalized_tokenizer.tokenize_many(
        texts
    ) == [
        ["vitamin", "b12"],
        ["bone"],
        [],
    ]


def test_tokenize_many_generator(
    normalized_tokenizer,
):

    texts = (
        text
        for text in [
            "bones",
            "nutrients",
        ]
    )

    assert normalized_tokenizer.tokenize_many(
        texts
    ) == [
        ["bone"],
        ["nutrient"],
    ]


def test_tokenize_many_empty(
    normalized_tokenizer,
):

    assert normalized_tokenizer.tokenize_many(
        []
    ) == []


@pytest.mark.parametrize(
    "texts",
    ["single text", b"text", None, 123],
)
def test_invalid_batch_input(
    texts,
    normalized_tokenizer,
):

    with pytest.raises(TypeError):

        normalized_tokenizer.tokenize_many(
            texts
        )


def test_invalid_batch_element(
    normalized_tokenizer,
):

    with pytest.raises(TypeError):

        normalized_tokenizer.tokenize_many(
            ["valid", None]
        )


def test_callable_tokenizer(
    normalized_tokenizer,
):

    text = "The nutrients and bones"

    assert normalized_tokenizer(text) == (
        normalized_tokenizer.tokenize(text)
    )


def test_reference_configuration(
    normalized_tokenizer,
):

    identity = normalized_tokenizer.identity()

    for key in [
        "token_pattern",
        "regex_flags",
        "stop_words",
        "stemmer_class",
        "stemmer_mode",
        "nltk_version",
    ]:

        assert identity[key] == REFERENCE[key]


def test_identity_is_json_serializable(
    normalized_tokenizer,
):

    identity = normalized_tokenizer.identity()

    serialized = json.dumps(identity)

    assert json.loads(serialized) == identity


def test_fingerprint_length(
    normalized_tokenizer,
):

    fingerprint = normalized_tokenizer.fingerprint()

    assert len(fingerprint) == 64

    int(fingerprint, 16)


def test_fingerprint_deterministic():

    first = LexicalTokenizer()

    second = LexicalTokenizer()

    assert first.fingerprint() == (
        second.fingerprint()
    )


def test_different_configurations_different_fingerprints(
    original_tokenizer,
    normalized_tokenizer,
):

    assert original_tokenizer.fingerprint() != (
        normalized_tokenizer.fingerprint()
    )


def test_stopword_changes_fingerprint():

    first = LexicalTokenizer()

    second = LexicalTokenizer(
        LexicalConfig(
            stop_words=frozenset({
                "custom"
            })
        )
    )

    assert first.fingerprint() != (
        second.fingerprint()
    )


def test_inactive_stopwords_do_not_change_fingerprint():

    first = LexicalTokenizer(
        LexicalConfig(
            remove_stopwords=False,
        )
    )

    second = LexicalTokenizer(
        LexicalConfig(
            remove_stopwords=False,
            stop_words=frozenset({
                "custom"
            }),
        )
    )

    assert first.fingerprint() == (
        second.fingerprint()
    )


def test_stopword_order_independent_fingerprint():

    first = LexicalTokenizer(
        LexicalConfig(
            stop_words=frozenset([
                "the",
                "and",
                "is",
            ])
        )
    )

    second = LexicalTokenizer(
        LexicalConfig(
            stop_words=frozenset([
                "is",
                "the",
                "and",
            ])
        )
    )

    assert first.fingerprint() == (
        second.fingerprint()
    )


def test_identity_modification_does_not_mutate_tokenizer(
    normalized_tokenizer,
):

    original_fingerprint = (
        normalized_tokenizer.fingerprint()
    )

    identity = normalized_tokenizer.identity()

    identity["stop_words"].append(
        "new_word"
    )

    assert normalized_tokenizer.fingerprint() == (
        original_fingerprint
    )