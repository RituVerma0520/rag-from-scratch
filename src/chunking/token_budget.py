
"""Model-aware token counting and chunk budget enforcement."""

from functools import lru_cache

from src.chunking.config import ChunkingConfig


class TokenBudget:
    """Measure embedding inputs using an injected tokenizer."""

    def __init__(
        self,
        tokenizer,
        config: ChunkingConfig | None = None
    ):

        self.tokenizer = tokenizer

        self.config = config or ChunkingConfig()

        if not callable(
            getattr(tokenizer, "encode", None)
        ):

            raise TypeError(
                "Tokenizer must provide encode()"
            )

        tokenizer_limit = getattr(
            tokenizer,
            "model_max_length",
            None
        )

        self.effective_model_limit = (
            self.config.model_max_tokens
        )

        # Some tokenizers use extremely large sentinel
        # values when no model limit is specified.
        if (
            type(tokenizer_limit) is int

            and 0 < tokenizer_limit < 1_000_000
        ):

            self.effective_model_limit = min(
                self.config.model_max_tokens,
                tokenizer_limit
            )

        if self.config.max_tokens > (
            self.effective_model_limit
        ):

            raise ValueError(
                "Configured chunk budget exceeds "
                "the tokenizer input limit"
            )

        self._cached_count = lru_cache(
            maxsize=4096
        )(self._count_uncached)

        special_token_count = self.count_tokens("")

        if special_token_count >= self.config.max_tokens:

            raise ValueError(
                "No content capacity remains"
            )

    def _count_uncached(
        self,
        text: str,
        add_special_tokens: bool
    ) -> int:

        token_ids = self.tokenizer.encode(
            text,

            add_special_tokens=add_special_tokens,

            truncation=False
        )

        return len(token_ids)

    def count_tokens(
        self,
        text: str,
        add_special_tokens: bool = True
    ) -> int:
        """Count tokens without silently truncating input."""

        if not isinstance(text, str):

            raise TypeError(
                "Token counting requires a string"
            )

        return self._cached_count(
            text,
            add_special_tokens
        )

    def render_embedding_text(
        self,
        text: str,
        section_heading: str | None = None
    ) -> str:
        """Render the actual input supplied to the embedding model."""

        if (
            self.config.include_section_heading
            and section_heading
            and section_heading.strip()
        ):

            return (
                f"Section: {section_heading.strip()}\n\n"
                f"{text}"
            )

        return text

    def count_embedding_tokens(
        self,
        text: str,
        section_heading: str | None = None
    ) -> int:
        """Count the complete embedding input."""

        embedding_text = self.render_embedding_text(
            text,
            section_heading
        )

        return self.count_tokens(
            embedding_text,
            add_special_tokens=True
        )

    def fits(
        self,
        text: str,
        section_heading: str | None = None
    ) -> bool:
        """Check whether the embedding input fits the hard budget."""

        return (

            self.count_embedding_tokens(
                text,
                section_heading
            )

            <= self.config.max_tokens
        )

    def remaining_tokens(
        self,
        text: str,
        section_heading: str | None = None
    ) -> int:
        """Return remaining capacity, possibly negative."""

        return (

            self.config.max_tokens

            - self.count_embedding_tokens(
                text,
                section_heading
            )
        )

    def describe_budget(
        self,
        text: str,
        section_heading: str | None = None
    ) -> dict:
        """Return token accounting and budget diagnostics."""

        embedding_text = self.render_embedding_text(
            text,
            section_heading
        )

        content_tokens = self.count_tokens(
            text,
            add_special_tokens=False
        )

        embedding_tokens = self.count_tokens(
            embedding_text,
            add_special_tokens=True
        )

        return {
            "content_token_count": content_tokens,

            "embedding_token_count": embedding_tokens,

            "special_token_count": (
                embedding_tokens

                - self.count_tokens(
                    embedding_text,
                    add_special_tokens=False
                )
            ),

            "formatting_token_overhead": (
                self.count_tokens(
                    embedding_text,
                    add_special_tokens=False
                )
                - content_tokens
            ),

            "max_tokens": self.config.max_tokens,

            "target_tokens": self.config.target_tokens,

            "effective_model_limit": (
                self.effective_model_limit
            ),

            "remaining_tokens": (
                self.config.max_tokens
                - embedding_tokens
            ),

            "fits_budget": (
                embedding_tokens
                <= self.config.max_tokens
            )
        }

    def cache_info(self):

        return self._cached_count.cache_info()

    def clear_cache(self):

        self._cached_count.cache_clear()


    def split_oversized_text(
        self,
        text: str,
        section_heading: str | None = None
    ) -> list[dict]:
        """Split oversized text into budget-safe source fragments."""

        if not isinstance(text, str):

            raise TypeError(
                "Text splitting requires a string"
            )

        if not text:
            return []

        if self.fits(text, section_heading):

            return [{
                "text": text,

                "start_offset": 0,

                "end_offset": len(text),

                "embedding_token_count": (
                    self.count_embedding_tokens(
                        text,
                        section_heading
                    )
                ),

                "split_reason": None
            }]

        if not self.config.allow_sentence_splitting:

            raise ValueError(
                "Oversized sentence splitting is disabled"
            )

        if not self.fits("", section_heading):

            raise ValueError(
                "Section prefix exceeds the token budget"
            )

        fragments = []

        cursor = 0

        while cursor < len(text):

            remaining_text = text[cursor:]

            if self.fits(
                remaining_text,
                section_heading
            ):

                best_end = len(text)

            else:

                low = cursor + 1

                high = len(text)

                best_end = cursor

                # Find a feasible character prefix.
                while low <= high:

                    middle = (low + high) // 2

                    candidate = text[cursor:middle]

                    if self.fits(
                        candidate,
                        section_heading
                    ):

                        best_end = middle

                        low = middle + 1

                    else:

                        high = middle - 1

                if best_end == cursor:

                    if self.fits(
                        text[cursor:cursor + 1],
                        section_heading
                    ):

                        best_end = cursor + 1

                    else:

                        raise ValueError(
                            "Unable to fit the next "
                            "character into the token budget"
                        )

                # Prefer a whitespace boundary without
                # producing an empty fragment.
                preferred_end = None

                for position in range(
                    best_end,
                    cursor,
                    -1
                ):

                    if text[position - 1].isspace():

                        candidate = text[cursor:position]

                        if candidate.strip():

                            preferred_end = position
                            break

                if preferred_end is not None:

                    if self.fits(
                        text[cursor:preferred_end],
                        section_heading
                    ):

                        best_end = preferred_end

            fragment_text = text[
                cursor:best_end
            ]

            token_count = self.count_embedding_tokens(
                fragment_text,
                section_heading
            )

            if token_count > self.config.max_tokens:

                raise RuntimeError(
                    "Fragment exceeds the token budget"
                )

            if best_end <= cursor:

                raise RuntimeError(
                    "Text splitter made no progress"
                )

            fragments.append({
                "text": fragment_text,

                "start_offset": cursor,

                "end_offset": best_end,

                "embedding_token_count": token_count,

                "split_reason": "oversized_text"
            })

            cursor = best_end

        if "".join(
            fragment["text"]
            for fragment in fragments
        ) != text:

            raise RuntimeError(
                "Text conservation failed during splitting"
            )

        return fragments
