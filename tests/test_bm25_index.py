"""Tests for production BM25 inverted index construction."""

import math

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from src.retrieval.bm25_index import (
    BM25Index,
    build_bm25_index,
    calculate_bm25_idf,
    calculate_corpus_fingerprint,
    validate_bm25_index,
)

from src.retrieval.config import (
    LexicalConfig,
)

from src.retrieval.lexical_tokenizer import (
    LexicalTokenizer,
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


@pytest.fixture
def documents():

    return [

        ("d1", "calcium calcium bone"),

        ("d2", "vitamin bone"),

        ("d3", "water"),

    ]


@pytest.fixture
def index(
    documents,
    original_tokenizer,
):

    return build_bm25_index(
        documents,
        original_tokenizer,
    )


def test_index_type(index):

    assert isinstance(index, BM25Index)


def test_document_count(index):

    assert index.document_count == 3


def test_document_order(index):

    assert index.document_ids == (
        "d1",
        "d2",
        "d3",
    )


def test_document_lengths(index):

    np.testing.assert_array_equal(

        index.document_lengths,

        np.array(
            [3, 2, 1],
            dtype=np.float64,
        ),

    )


def test_document_length_dtype(index):

    assert index.document_lengths.dtype == np.float64


def test_average_document_length(index):

    assert index.average_document_length == 2.0


def test_vocabulary_size(index):

    assert index.vocabulary_size == 4


def test_total_tokens(index):

    assert index.total_tokens == 6


def test_total_postings(index):

    assert index.total_postings == 5


def test_term_frequencies(index):

    assert index.postings["calcium"] == {
        0: 2,
    }

    assert index.postings["bone"] == {
        0: 1,
        1: 1,
    }


def test_document_frequencies(index):

    assert index.document_frequencies == {

        "calcium": 1,

        "bone": 2,

        "vitamin": 1,

        "water": 1,

    }


def test_idf_reference_value():

    assert calculate_bm25_idf(
        41,
        7,
    ) == pytest.approx(
        math.log(5.6),
        abs=1e-12,
    )


def test_rare_terms_have_higher_idf(index):

    assert (
        index.idf["calcium"]
        > index.idf["bone"]
    )


def test_universal_term_has_positive_idf():

    assert calculate_bm25_idf(
        41,
        41,
    ) > 0


def test_idf_monotonically_decreases():

    values = [

        calculate_bm25_idf(41, df)

        for df in range(1, 42)

    ]

    assert all(

        left > right

        for left, right in zip(
            values,
            values[1:],
        )

    )


@pytest.mark.parametrize(
    "count,frequency",
    [

        (0, 1),

        (-1, 1),

        (3, 0),

        (3, -1),

        (3, 4),

    ],
)
def test_invalid_idf_values(
    count,
    frequency,
):

    with pytest.raises(ValueError):

        calculate_bm25_idf(
            count,
            frequency,
        )


@pytest.mark.parametrize(
    "count,frequency",
    [

        (True, 1),

        (3, False),

        (3.0, 1),

        (3, "1"),

        (None, 1),

    ],
)
def test_invalid_idf_types(
    count,
    frequency,
):

    with pytest.raises(TypeError):

        calculate_bm25_idf(
            count,
            frequency,
        )


def test_empty_collection(original_tokenizer):

    with pytest.raises(ValueError):

        build_bm25_index(
            [],
            original_tokenizer,
        )


def test_all_empty_documents(original_tokenizer):

    with pytest.raises(ValueError):

        build_bm25_index(

            [
                ("d1", ""),
                ("d2", "!!!"),
            ],

            original_tokenizer,

        )


def test_all_stopwords(normalized_tokenizer):

    with pytest.raises(ValueError):

        build_bm25_index(

            [
                ("d1", "the and a"),
                ("d2", "is are"),
            ],

            normalized_tokenizer,

        )


def test_individual_empty_document(
    original_tokenizer,
):

    result = build_bm25_index(

        [
            ("d1", ""),
            ("d2", "calcium"),
        ],

        original_tokenizer,

    )

    assert result.document_count == 2

    assert result.average_document_length == 0.5

    assert result.document_lengths[0] == 0

    assert result.postings["calcium"] == {
        1: 1,
    }


def test_duplicate_document_id(
    original_tokenizer,
):

    with pytest.raises(
        ValueError,
        match="Duplicate",
    ):

        build_bm25_index(

            [
                ("d1", "water"),
                ("d1", "bone"),
            ],

            original_tokenizer,

        )


def test_identical_text_different_ids(
    original_tokenizer,
):

    result = build_bm25_index(

        [
            ("d1", "water"),
            ("d2", "water"),
        ],

        original_tokenizer,

    )

    assert result.document_count == 2

    assert result.document_frequencies["water"] == 2


@pytest.mark.parametrize(
    "document_id",
    ["", "  ", "\n"],
)
def test_empty_document_ids(
    document_id,
    original_tokenizer,
):

    with pytest.raises(ValueError):

        build_bm25_index(

            [(document_id, "water")],

            original_tokenizer,

        )


@pytest.mark.parametrize(
    "text",
    [None, 123, [], {}],
)
def test_invalid_document_text(
    text,
    original_tokenizer,
):

    with pytest.raises(TypeError):

        build_bm25_index(

            [("d1", text)],

            original_tokenizer,

        )


def test_invalid_tokenizer(documents):

    with pytest.raises(TypeError):

        build_bm25_index(
            documents,
            None,
        )


def test_generator_input(
    documents,
    original_tokenizer,
    index,
):

    generated = build_bm25_index(

        (record for record in documents),

        original_tokenizer,

    )

    assert generated.postings == index.postings

    assert (
        generated.corpus_fingerprint
        == index.corpus_fingerprint
    )


def test_normalized_index(
    normalized_tokenizer,
):

    result = build_bm25_index(

        [
            ("d1", "Bones bones and bone"),
        ],

        normalized_tokenizer,

    )

    assert result.postings["bone"] == {
        0: 3,
    }

    assert "and" not in result.postings

    assert result.total_tokens == 3


def test_tokenizer_fingerprint(
    index,
    original_tokenizer,
):

    assert (

        index.tokenizer_fingerprint

        == original_tokenizer.fingerprint()

    )


def test_tokenizer_compatibility(
    index,
    original_tokenizer,
):

    index.validate_tokenizer(
        original_tokenizer
    )


def test_tokenizer_mismatch(
    index,
    normalized_tokenizer,
):

    with pytest.raises(
        ValueError,
        match="Tokenizer fingerprint mismatch",
    ):

        index.validate_tokenizer(
            normalized_tokenizer
        )


def test_corpus_fingerprint(
    index,
    documents,
):

    assert (

        index.corpus_fingerprint

        == calculate_corpus_fingerprint(
            documents
        )

    )


def test_corpus_fingerprint_is_deterministic(
    documents,
):

    first = calculate_corpus_fingerprint(
        documents
    )

    second = calculate_corpus_fingerprint(
        documents
    )

    assert first == second


def test_reordering_changes_fingerprint(
    documents,
):

    assert (

        calculate_corpus_fingerprint(documents)

        != calculate_corpus_fingerprint(
            reversed(documents)
        )

    )


def test_document_text_changes_fingerprint(
    documents,
):

    modified = documents.copy()

    modified[0] = (
        "d1",
        "updated calcium",
    )

    assert (

        calculate_corpus_fingerprint(documents)

        != calculate_corpus_fingerprint(modified)

    )


def test_document_id_changes_fingerprint(
    documents,
):

    modified = documents.copy()

    modified[0] = (
        "new_id",
        documents[0][1],
    )

    assert (

        calculate_corpus_fingerprint(documents)

        != calculate_corpus_fingerprint(modified)

    )


def test_corpus_compatibility(
    index,
    documents,
):

    index.validate_corpus(documents)


def test_stale_corpus_detection(
    index,
    documents,
):

    documents.append(
        ("d4", "new content")
    )

    with pytest.raises(
        ValueError,
        match="Corpus fingerprint mismatch",
    ):

        index.validate_corpus(documents)


def test_postings_are_readonly(index):

    with pytest.raises(TypeError):

        index.postings["bone"] = {}


def test_nested_postings_are_readonly(index):

    with pytest.raises(TypeError):

        index.postings["bone"][0] = 999


def test_document_lengths_are_readonly(index):

    with pytest.raises(ValueError):

        index.document_lengths[0] = 999


def test_index_is_frozen(index):

    with pytest.raises(FrozenInstanceError):

        index.average_document_length = 999


def test_index_validation(index):

    validate_bm25_index(index)


def test_invalid_average_length(index):

    corrupted = replace(

        index,

        average_document_length=999.0,

    )

    with pytest.raises(
        ValueError,
        match="Average document length mismatch",
    ):

        validate_bm25_index(corrupted)


def test_invalid_idf_detection(index):

    corrupted_idf = dict(index.idf)

    corrupted_idf["bone"] = 100.0

    corrupted = replace(

        index,

        idf=corrupted_idf,

    )

    with pytest.raises(
        ValueError,
        match="IDF mismatch",
    ):

        validate_bm25_index(corrupted)


def test_token_conservation_detection(index):

    corrupted_postings = {

        term: dict(postings)

        for term, postings in index.postings.items()

    }

    corrupted_postings["calcium"][0] = 10

    corrupted = replace(

        index,

        postings=corrupted_postings,

    )

    with pytest.raises(
        ValueError,
        match="Token conservation failed",
    ):

        validate_bm25_index(corrupted)


def test_statistics(index):

    statistics = index.statistics()

    assert statistics["document_count"] == 3

    assert statistics["vocabulary_size"] == 4

    assert statistics["total_postings"] == 5

    assert statistics["total_tokens"] == 6

    assert statistics["dtype"] == "float64"