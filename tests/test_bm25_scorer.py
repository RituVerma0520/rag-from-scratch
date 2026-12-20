import math
import numpy as np
import pytest

from src.retrieval.bm25_index import build_bm25_index
from src.retrieval.config import LexicalConfig
from src.retrieval.lexical_tokenizer import LexicalTokenizer
from src.retrieval.bm25_scorer import BM25Scorer, BM25ScoringConfig


@pytest.fixture
def scorer():
    tok = LexicalTokenizer(LexicalConfig.original())
    docs = [('a', 'bone bone'), ('b', 'bone water'), ('c', 'water'), ('d', '')]
    return BM25Scorer(build_bm25_index(docs, tok), tok)


def test_hand_calculation(scorer):
    scores = scorer.score('bone')
    assert scores.dtype == np.float64
    # N=4, df=2, avgdl=1.25, factor=1.45 for both matching units.
    np.testing.assert_allclose(scores, [math.log(2)*5/4.175, math.log(2)*2.5/3.175, 0, 0])
    assert scorer.score_sparse('bone') == {0: scores[0], 1: scores[1]}


@pytest.mark.parametrize('query', ['', '   ', 'unknown', '!!!'])
def test_no_hits(scorer, query):
    assert scorer.score_sparse(query) == {}
    np.testing.assert_array_equal(scorer.score(query), np.zeros(4))


def test_explanations(scorer):
    scores = scorer.score('water bone')
    np.testing.assert_array_equal(scores, scorer.score('BONE water bone'))
    for pos, uid in enumerate(scorer.index.document_ids):
        result = scorer.explain('water bone', uid)
        assert result['score'] == scores[pos] == sum(t['contribution'] for t in result['terms'])
    assert [t['term'] for t in scorer.explain('water bone', 'b')['terms']] == ['bone', 'water']
    with pytest.raises(ValueError):
        scorer.explain('bone', 'missing')


def test_length_normalization(scorer):
    for b in (0, 1):
        scores = BM25Scorer(scorer.index, scorer.tokenizer, BM25ScoringConfig(b=b)).score('water')
        if b == 0:
            assert scores[1] == scores[2]
        else:
            assert scores[1] < scores[2]


@pytest.mark.parametrize('args', [{'k1': 0}, {'k1': -1}, {'b': -0.1}, {'b': 1.1},
                                  {'k1': float('nan')}, {'b': float('inf')}])
def test_invalid_values(args):
    with pytest.raises(ValueError):
        BM25ScoringConfig(**args)


@pytest.mark.parametrize('args', [{'k1': True}, {'b': False}, {'b': '1'}])
def test_invalid_types(args):
    with pytest.raises(TypeError):
        BM25ScoringConfig(**args)


def test_contracts(scorer):
    with pytest.raises(ValueError):
        BM25Scorer(scorer.index, LexicalTokenizer(LexicalConfig.normalized()))
    with pytest.raises(TypeError):
        scorer.score(None)
    with pytest.raises(TypeError):
        BM25Scorer(None, scorer.tokenizer)
    with pytest.raises(TypeError):
        BM25Scorer(scorer.index, scorer.tokenizer, None)
