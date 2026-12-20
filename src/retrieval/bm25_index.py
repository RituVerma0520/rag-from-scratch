"""Deterministic BM25 inverted index construction."""

import json
import math

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType

import numpy as np

from numpy.typing import NDArray

from src.retrieval.lexical_tokenizer import (
    LexicalTokenizer,
)


BM25_INDEX_SCHEMA_VERSION = "1.0.0"

def calculate_bm25_idf(
    document_count: int,
    document_frequency: int,
) -> float:
    """Calculate positive, smoothed BM25 inverse document frequency."""

    if type(document_count) is not int:

        raise TypeError(
            "document_count must be an integer"
        )

    if type(document_frequency) is not int:

        raise TypeError(
            "document_frequency must be an integer"
        )

    if document_count <= 0:

        raise ValueError(
            "document_count must be positive"
        )

    if not 1 <= document_frequency <= document_count:

        raise ValueError(
            "document_frequency must be between "
            "1 and document_count"
        )

    return math.log1p(

        (
            document_count
            - document_frequency
            + 0.5
        )

        / (
            document_frequency + 0.5
        )
    )

def _update_corpus_hash(
    digest,
    document_id: str,
    text: str,
) -> None:
    """Add an ordered document identity and text to a corpus hash."""

    record = json.dumps(

        [document_id, text],

        ensure_ascii=False,

        separators=(",", ":"),

        allow_nan=False,

    ).encode("utf-8")

    digest.update(
        len(record).to_bytes(
            8,
            byteorder="big",
        )
    )

    digest.update(record)


def calculate_corpus_fingerprint(
    documents: Iterable[tuple[str, str]],
) -> str:
    """Fingerprint ordered document IDs and their exact text."""

    digest = sha256()

    for document_id, text in documents:

        if not isinstance(document_id, str):

            raise TypeError(
                "document_id must be a string"
            )

        if not document_id.strip():

            raise ValueError(
                "document_id cannot be empty"
            )

        if not isinstance(text, str):

            raise TypeError(
                "Document text must be a string"
            )

        _update_corpus_hash(
            digest,
            document_id,
            text,
        )

    return digest.hexdigest()

@dataclass(frozen=True, slots=True, eq=False)
class BM25Index:
    """Structured representation of a BM25 inverted index."""

    document_ids: tuple[str, ...]

    document_lengths: NDArray[np.float64]

    average_document_length: float

    postings: Mapping[
        str,
        Mapping[int, int],
    ]

    document_frequencies: Mapping[
        str,
        int,
    ]

    idf: Mapping[
        str,
        float,
    ]

    tokenizer_fingerprint: str

    corpus_fingerprint: str

    schema_version: str = BM25_INDEX_SCHEMA_VERSION

    @property
    def document_count(self) -> int:
        """Return the number of indexed documents."""

        return len(self.document_ids)

    @property
    def vocabulary_size(self) -> int:
        """Return the number of unique indexed terms."""

        return len(self.postings)

    @property
    def total_tokens(self) -> int:
        """Return the total number of indexed token occurrences."""

        return int(
            self.document_lengths.sum()
        )

    @property
    def total_postings(self) -> int:
        """Return the number of distinct term-document pairs."""

        return sum(

            len(documents)

            for documents in self.postings.values()

        )

    def statistics(self) -> dict:
        """Return descriptive index statistics."""

        return {

            "schema_version": self.schema_version,

            "document_count": self.document_count,

            "vocabulary_size": self.vocabulary_size,

            "total_tokens": self.total_tokens,

            "total_postings": self.total_postings,

            "average_document_length": (
                self.average_document_length
            ),

            "minimum_document_length": float(
                self.document_lengths.min()
            ),

            "maximum_document_length": float(
                self.document_lengths.max()
            ),

            "minimum_idf": min(
                self.idf.values()
            ),

            "maximum_idf": max(
                self.idf.values()
            ),

            "dtype": str(
                self.document_lengths.dtype
            ),

            "tokenizer_fingerprint": (
                self.tokenizer_fingerprint
            ),

            "corpus_fingerprint": (
                self.corpus_fingerprint
            ),

        }

    def validate_tokenizer(
        self,
        tokenizer: LexicalTokenizer,
    ) -> None:
        """Reject tokenizers incompatible with this index."""

        if not isinstance(
            tokenizer,
            LexicalTokenizer,
        ):

            raise TypeError(
                "Expected a LexicalTokenizer"
            )

        if (
            tokenizer.fingerprint()
            != self.tokenizer_fingerprint
        ):

            raise ValueError(
                "Tokenizer fingerprint mismatch"
            )

    def validate_corpus(
        self,
        documents: Iterable[tuple[str, str]],
    ) -> None:
        """Reject stale indexes when the source corpus changes."""

        fingerprint = calculate_corpus_fingerprint(
            documents
        )

        if fingerprint != self.corpus_fingerprint:

            raise ValueError(
                "Corpus fingerprint mismatch"
            )

def validate_bm25_index(
    index: BM25Index,
) -> None:
    """Validate BM25 structural and mathematical invariants."""

    if not isinstance(index, BM25Index):

        raise TypeError(
            "Expected a BM25Index"
        )

    if index.schema_version != BM25_INDEX_SCHEMA_VERSION:

        raise ValueError(
            "Unsupported BM25 index schema"
        )

    if index.document_count <= 0:

        raise ValueError(
            "Empty lexical collection"
        )

    if any(
        not isinstance(document_id, str)
        or not document_id.strip()
        for document_id in index.document_ids
    ):

        raise ValueError(
            "Invalid document ID"
        )

    if (
        len(set(index.document_ids))
        != index.document_count
    ):

        raise ValueError(
            "Duplicate document IDs"
        )

    for fingerprint in (
        index.tokenizer_fingerprint,
        index.corpus_fingerprint,
    ):

        if (

            not isinstance(fingerprint, str)

            or len(fingerprint) != 64

            or any(
                character not in "0123456789abcdef"
                for character in fingerprint
            )

        ):

            raise ValueError(
                "Invalid fingerprint"
            )

    lengths = index.document_lengths

    if not isinstance(lengths, np.ndarray):

        raise TypeError(
            "Document lengths must be a NumPy array"
        )

    if lengths.dtype != np.float64:

        raise ValueError(
            "Document lengths must use float64"
        )

    if lengths.shape != (index.document_count,):

        raise ValueError(
            "Document length shape mismatch"
        )

    if not np.all(np.isfinite(lengths)):

        raise ValueError(
            "Non-finite document lengths"
        )

    if np.any(lengths < 0):

        raise ValueError(
            "Negative document lengths"
        )

    if np.any(lengths != np.floor(lengths)):

        raise ValueError(
            "Document lengths must be integral"
        )

    if not math.isfinite(
        index.average_document_length
    ):

        raise ValueError(
            "Non-finite average document length"
        )

    if index.average_document_length <= 0:

        raise ValueError(
            "Empty lexical collection"
        )

    if not math.isclose(

        index.average_document_length,

        float(lengths.mean()),

        rel_tol=0,

        abs_tol=1e-12,

    ):

        raise ValueError(
            "Average document length mismatch"
        )

    vocabulary = set(index.postings)

    if vocabulary != set(index.document_frequencies):

        raise ValueError(
            "Document frequency vocabulary mismatch"
        )

    if vocabulary != set(index.idf):

        raise ValueError(
            "IDF vocabulary mismatch"
        )

    reconstructed_lengths = np.zeros(

        index.document_count,

        dtype=np.float64,

    )

    for term, documents in index.postings.items():

        if not isinstance(term, str) or not term:

            raise ValueError(
                "Invalid vocabulary term"
            )

        if not documents:

            raise ValueError(
                "Empty posting list"
            )

        frequency = index.document_frequencies[term]

        if type(frequency) is not int:

            raise ValueError(
                "Invalid document frequency"
            )

        if frequency != len(documents):

            raise ValueError(
                "Document frequency mismatch"
            )

        expected_idf = calculate_bm25_idf(

            index.document_count,

            frequency,

        )

        actual_idf = index.idf[term]

        if not math.isfinite(actual_idf):

            raise ValueError(
                "Non-finite IDF"
            )

        if not math.isclose(

            actual_idf,

            expected_idf,

            rel_tol=0,

            abs_tol=1e-12,

        ):

            raise ValueError(
                "IDF mismatch"
            )

        for document_index, term_frequency in (
            documents.items()
        ):

            if type(document_index) is not int:

                raise ValueError(
                    "Invalid posting document index"
                )

            if not (
                0 <= document_index < index.document_count
            ):

                raise ValueError(
                    "Posting document index out of range"
                )

            if (
                type(term_frequency) is not int
                or term_frequency <= 0
            ):

                raise ValueError(
                    "Invalid term frequency"
                )

            reconstructed_lengths[
                document_index
            ] += term_frequency

    if not np.array_equal(

        reconstructed_lengths,

        lengths,

    ):

        raise ValueError(
            "Token conservation failed"
        )

def build_bm25_index(
    documents: Iterable[tuple[str, str]],
    tokenizer: LexicalTokenizer,
) -> BM25Index:
    
    """Build and validate a BM25 index in one corpus pass."""

    if not isinstance(
        tokenizer,
        LexicalTokenizer,
    ):

        raise TypeError(
            "Expected a LexicalTokenizer"
        )

    if isinstance(
        documents,
        (str, bytes),
    ):

        raise TypeError(
            "Expected document ID and text pairs"
        )

    if not isinstance(documents, Iterable):

        raise TypeError(
            "documents must be iterable"
        )

    document_ids = []

    seen_document_ids = set()

    lengths = []

    postings = defaultdict(dict)

    corpus_digest = sha256()

    for document_index, record in enumerate(documents):

        if (
            not isinstance(record, (tuple, list))
            or len(record) != 2
        ):

            raise TypeError(
                "Each document must contain an ID and text"
            )

        document_id, text = record

        if not isinstance(document_id, str):

            raise TypeError(
                "document_id must be a string"
            )

        if not document_id.strip():

            raise ValueError(
                "document_id cannot be empty"
            )

        if document_id in seen_document_ids:

            raise ValueError(
                f"Duplicate document ID: {document_id}"
            )

        if not isinstance(text, str):

            raise TypeError(
                "Document text must be a string"
            )

        seen_document_ids.add(document_id)

        document_ids.append(document_id)

        _update_corpus_hash(

            corpus_digest,

            document_id,

            text,

        )

        tokens = tokenizer(text)

        lengths.append(
            len(tokens)
        )

        term_frequencies = Counter(tokens)

        for term, frequency in term_frequencies.items():

            postings[term][document_index] = frequency

    document_count = len(document_ids)

    if not document_count:

        raise ValueError(
            "Empty lexical collection"
        )

    document_lengths = np.asarray(

        lengths,

        dtype=np.float64,

    )

    average_document_length = float(

        document_lengths.mean()

    )

    if average_document_length <= 0:

        raise ValueError(
            "Empty lexical collection"
        )

    document_frequencies = {

        term: len(document_postings)

        for term, document_postings in postings.items()

    }

    idf = {

        term: calculate_bm25_idf(

            document_count,

            frequency,

        )

        for term, frequency in (
            document_frequencies.items()
        )

    }

    readonly_postings = MappingProxyType({

        term: MappingProxyType(document_postings)

        for term, document_postings in postings.items()

    })

    readonly_lengths = np.frombuffer(

        document_lengths.tobytes(),

        dtype=np.float64,

    )

    index = BM25Index(

        document_ids=tuple(document_ids),

        document_lengths=readonly_lengths,

        average_document_length=average_document_length,

        postings=readonly_postings,

        document_frequencies=MappingProxyType(
            document_frequencies
        ),

        idf=MappingProxyType(
            idf
        ),

        tokenizer_fingerprint=tokenizer.fingerprint(),

        corpus_fingerprint=corpus_digest.hexdigest(),

    )

    validate_bm25_index(index)

    return index