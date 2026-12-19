"""Configuration for lexical and sparse retrieval."""

from dataclasses import dataclass

from nltk.stem import PorterStemmer


LEXICAL_SCHEMA_VERSION = "1.0.0"


DEFAULT_TOKEN_PATTERN = (
    r"[a-z0-9]+(?:[-'][a-z0-9]+)*"
)


DEFAULT_STOP_WORDS = frozenset({
    "a",
    "an",
    "and",
    "are",
    "at",
    "be",
    "been",
    "being",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
})


SUPPORTED_STEMMER_MODES = frozenset({
    PorterStemmer.ORIGINAL_ALGORITHM,
    PorterStemmer.MARTIN_EXTENSIONS,
    PorterStemmer.NLTK_EXTENSIONS,
})


@dataclass(frozen=True)
class LexicalConfig:
    """Immutable configuration for lexical tokenization."""

    remove_stopwords: bool = True

    apply_stemming: bool = True

    stop_words: frozenset[str] = DEFAULT_STOP_WORDS

    stemmer_mode: str = PorterStemmer.NLTK_EXTENSIONS

    def __post_init__(self) -> None:
        """Validate lexical configuration."""

        if not isinstance(
            self.remove_stopwords,
            bool,
        ):
            raise TypeError(
                "remove_stopwords must be a boolean"
            )

        if not isinstance(
            self.apply_stemming,
            bool,
        ):
            raise TypeError(
                "apply_stemming must be a boolean"
            )

        if not isinstance(
            self.stop_words,
            frozenset,
        ):
            raise TypeError(
                "stop_words must be a frozenset"
            )

        for word in self.stop_words:

            if not isinstance(word, str):

                raise TypeError(
                    "Each stopword must be a string"
                )

            if not word.strip():

                raise ValueError(
                    "Stopwords cannot be empty"
                )

            if word != word.strip():

                raise ValueError(
                    "Stopwords cannot contain surrounding whitespace"
                )

            if word != word.casefold():

                raise ValueError(
                    "Stopwords must be casefolded"
                )

        if not isinstance(
            self.stemmer_mode,
            str,
        ):
            raise TypeError(
                "stemmer_mode must be a string"
            )

        if self.stemmer_mode not in SUPPORTED_STEMMER_MODES:

            raise ValueError(
                f"Unsupported stemmer mode: {self.stemmer_mode}"
            )

    @classmethod
    def original(cls) -> "LexicalConfig":
        """Return the original notebook tokenizer settings."""

        return cls(
            remove_stopwords=False,
            apply_stemming=False,
        )

    @classmethod
    def normalized(cls) -> "LexicalConfig":
        """Return the normalized notebook tokenizer settings."""

        return cls(
            remove_stopwords=True,
            apply_stemming=True,
        )