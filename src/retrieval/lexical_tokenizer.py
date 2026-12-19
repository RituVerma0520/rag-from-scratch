"""Deterministic lexical tokenization for sparse retrieval."""

import json
import re

from collections.abc import Iterable
from hashlib import sha256

import nltk

from nltk.stem import PorterStemmer

from src.retrieval.config import (
    DEFAULT_TOKEN_PATTERN,
    LEXICAL_SCHEMA_VERSION,
    LexicalConfig,
)


_TOKEN_PATTERN = re.compile(
    DEFAULT_TOKEN_PATTERN
)


class LexicalTokenizer:
    """Tokenize text for lexical retrieval and BM25 indexing."""

    def __init__(
        self,
        config: LexicalConfig | None = None,
    ) -> None:

        if config is None:

            config = LexicalConfig.normalized()

        if not isinstance(
            config,
            LexicalConfig,
        ):

            raise TypeError(
                "config must be a LexicalConfig instance"
            )

        self._config = config

        self._stemmer = (
            PorterStemmer(
                mode=config.stemmer_mode
            )
            if config.apply_stemming
            else None
        )

    @property
    def config(self) -> LexicalConfig:
        """Return the tokenizer configuration."""

        return self._config

    @staticmethod
    def tokenize_original(
        text: str,
    ) -> list[str]:
        """Extract casefolded tokens without normalization."""

        if not isinstance(text, str):

            raise TypeError(
                "Expected string input"
            )

        return _TOKEN_PATTERN.findall(
            text.casefold()
        )

    def tokenize(
        self,
        text: str,
    ) -> list[str]:
        """Tokenize using the configured normalization rules."""

        tokens = self.tokenize_original(text)

        if self._config.remove_stopwords:

            tokens = [
                token
                for token in tokens
                if token not in self._config.stop_words
            ]

        if self._stemmer is not None:

            tokens = [
                self._stemmer.stem(token)
                for token in tokens
            ]

        return tokens

    def tokenize_many(
        self,
        texts: Iterable[str],
    ) -> list[list[str]]:
        """Tokenize multiple texts while preserving input order."""

        if isinstance(
            texts,
            (str, bytes),
        ):

            raise TypeError(
                "Expected an iterable of strings, not a single string"
            )

        if not isinstance(
            texts,
            Iterable,
        ):

            raise TypeError(
                "texts must be an iterable of strings"
            )

        return [
            self.tokenize(text)
            for text in texts
        ]

    def identity(self) -> dict:
        """Return the effective lexical processing identity."""

        return {
            "schema_version": LEXICAL_SCHEMA_VERSION,

            "token_pattern": _TOKEN_PATTERN.pattern,

            "regex_flags": int(
                _TOKEN_PATTERN.flags
            ),

            "case_normalization": "casefold",

            "remove_stopwords": (
                self._config.remove_stopwords
            ),

            "stop_words": (
                sorted(self._config.stop_words)
                if self._config.remove_stopwords
                else []
            ),

            "apply_stemming": (
                self._config.apply_stemming
            ),

            "stemmer_class": (
                "PorterStemmer"
                if self._config.apply_stemming
                else None
            ),

            "stemmer_mode": (
                self._config.stemmer_mode
                if self._config.apply_stemming
                else None
            ),

            "nltk_version": (
                nltk.__version__
                if self._config.apply_stemming
                else None
            ),
        }

    def fingerprint(self) -> str:
        """Calculate a deterministic tokenizer fingerprint."""

        serialized_identity = json.dumps(
            self.identity(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

        return sha256(
            serialized_identity.encode("utf-8")
        ).hexdigest()

    def __call__(
        self,
        text: str,
    ) -> list[str]:
        """Allow the tokenizer to be called like a function."""

        return self.tokenize(text)
        