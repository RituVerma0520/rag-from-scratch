"""Tests for lexical retrieval configuration."""

from dataclasses import FrozenInstanceError

import pytest

from nltk.stem import PorterStemmer

from src.retrieval.config import (
    DEFAULT_STOP_WORDS,
    LexicalConfig,
)


def test_default_lexical_config():

    config = LexicalConfig()

    assert config.remove_stopwords is True

    assert config.apply_stemming is True

    assert config.stop_words == DEFAULT_STOP_WORDS

    assert config.stemmer_mode == (
        PorterStemmer.NLTK_EXTENSIONS
    )


def test_default_stopword_count():

    assert len(DEFAULT_STOP_WORDS) == 33


def test_stopwords_are_immutable():

    assert isinstance(
        DEFAULT_STOP_WORDS,
        frozenset,
    )


def test_negation_is_preserved():

    assert "not" not in DEFAULT_STOP_WORDS

    assert "without" not in DEFAULT_STOP_WORDS

    assert "cannot" not in DEFAULT_STOP_WORDS


def test_original_configuration():

    config = LexicalConfig.original()

    assert config.remove_stopwords is False

    assert config.apply_stemming is False


def test_normalized_configuration():

    config = LexicalConfig.normalized()

    assert config == LexicalConfig()


def test_configuration_is_frozen():

    config = LexicalConfig()

    with pytest.raises(FrozenInstanceError):

        config.apply_stemming = False


@pytest.mark.parametrize(
    "value",
    [None, 0, 1, "True", "False", []],
)
def test_invalid_remove_stopwords(value):

    with pytest.raises(TypeError):

        LexicalConfig(
            remove_stopwords=value
        )


@pytest.mark.parametrize(
    "value",
    [None, 0, 1, "True", "False", []],
)
def test_invalid_apply_stemming(value):

    with pytest.raises(TypeError):

        LexicalConfig(
            apply_stemming=value
        )


@pytest.mark.parametrize(
    "value",
    [
        None,
        ["the"],
        {"the"},
        ("the",),
        "the",
    ],
)
def test_invalid_stopword_collection(value):

    with pytest.raises(TypeError):

        LexicalConfig(
            stop_words=value
        )


@pytest.mark.parametrize(
    "word",
    ["", " ", " the", "the ", "THE"],
)
def test_invalid_stopword_value(word):

    with pytest.raises(ValueError):

        LexicalConfig(
            stop_words=frozenset({word})
        )


def test_non_string_stopword():

    with pytest.raises(TypeError):

        LexicalConfig(
            stop_words=frozenset({123})
        )


def test_custom_stopwords():

    config = LexicalConfig(
        stop_words=frozenset({
            "example",
            "custom",
        })
    )

    assert len(config.stop_words) == 2


def test_empty_stopword_collection():

    config = LexicalConfig(
        stop_words=frozenset()
    )

    assert len(config.stop_words) == 0


@pytest.mark.parametrize(
    "mode",
    [
        PorterStemmer.ORIGINAL_ALGORITHM,
        PorterStemmer.MARTIN_EXTENSIONS,
        PorterStemmer.NLTK_EXTENSIONS,
    ],
)
def test_supported_stemmer_modes(mode):

    config = LexicalConfig(
        stemmer_mode=mode
    )

    assert config.stemmer_mode == mode


def test_unsupported_stemmer_mode():

    with pytest.raises(ValueError):

        LexicalConfig(
            stemmer_mode="unknown"
        )


def test_invalid_stemmer_mode_type():

    with pytest.raises(TypeError):

        LexicalConfig(
            stemmer_mode=None
        )