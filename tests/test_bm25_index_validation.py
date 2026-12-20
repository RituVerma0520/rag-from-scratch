"""Negative-path tests for BM25 index validation."""
from dataclasses import replace

import numpy as np
import pytest

from src.retrieval.bm25_index import (
    build_bm25_index, calculate_corpus_fingerprint, validate_bm25_index,
)
from src.retrieval.lexical_tokenizer import LexicalTokenizer


@pytest.fixture
def valid_index():
    return build_bm25_index([("a", "bone"), ("b", "bone")], LexicalTokenizer())


@pytest.mark.parametrize("record, error", [
    ((1, "text"), TypeError), ((" ", "text"), ValueError), (("a", None), TypeError),
])
def test_invalid_fingerprint_record(record, error):
    with pytest.raises(error):
        calculate_corpus_fingerprint([record])


@pytest.mark.parametrize("records", ["text", 42, [("a",)], [(1, "text")]])
def test_invalid_builder_records(records):
    with pytest.raises(TypeError):
        build_bm25_index(records, LexicalTokenizer())


def test_wrong_tokenizer_type(valid_index):
    with pytest.raises(TypeError, match="Expected a LexicalTokenizer"):
        valid_index.validate_tokenizer(None)


def test_wrong_index_type():
    with pytest.raises(TypeError, match="Expected a BM25Index"):
        validate_bm25_index(None)


@pytest.mark.parametrize("changes, message", [
    (dict(schema_version="bad"), "Unsupported BM25 index schema"),
    (dict(document_ids=()), "Empty lexical collection"),
    (dict(document_ids=("a", " ")), "Invalid document ID"),
    (dict(document_ids=("a", "a")), "Duplicate document IDs"),
    (dict(corpus_fingerprint="z" * 64), "Invalid fingerprint"),
    (dict(document_lengths=np.ones(2, dtype=np.float32)), "must use float64"),
    (dict(document_lengths=np.ones(3)), "length shape mismatch"),
    (dict(document_lengths=np.array([np.nan, 1.])), "Non-finite document lengths"),
    (dict(document_lengths=np.array([-1., 1.])), "Negative document lengths"),
    (dict(document_lengths=np.array([0.5, 1.])), "must be integral"),
    (dict(average_document_length=np.inf), "Non-finite average"),
    (dict(average_document_length=0.), "Empty lexical collection"),
    (dict(document_frequencies={}), "Document frequency vocabulary mismatch"),
    (dict(idf={}), "IDF vocabulary mismatch"),
    (dict(postings={"": {0: 1}}, document_frequencies={"": 1}, idf={"": 1.}),
     "Invalid vocabulary term"),
    (dict(postings={"bone": {}}), "Empty posting list"),
    (dict(document_frequencies={"bone": 2.0}), "Invalid document frequency"),
    (dict(document_frequencies={"bone": 1}), "Document frequency mismatch"),
    (dict(idf={"bone": np.nan}), "Non-finite IDF"),
    (dict(postings={"bone": {"0": 1, 1: 1}}), "Invalid posting document index"),
    (dict(postings={"bone": {0: 1, 2: 1}}), "Posting document index out of range"),
    (dict(postings={"bone": {0: 0, 1: 1}}), "Invalid term frequency"),
])
def test_corrupt_index(valid_index, changes, message):
    corrupted = replace(valid_index, **changes)
    with pytest.raises(ValueError, match=message):
        validate_bm25_index(corrupted)


def test_document_lengths_must_be_numpy_array(valid_index):
    corrupted = replace(valid_index, document_lengths=[1, 1])
    with pytest.raises(TypeError, match="Document lengths must be a NumPy array"):
        validate_bm25_index(corrupted)
