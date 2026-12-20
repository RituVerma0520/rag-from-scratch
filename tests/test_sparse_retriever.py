import pytest
from src.retrieval.bm25_index import build_bm25_index
from src.retrieval.bm25_scorer import BM25Scorer
from src.retrieval.lexical_tokenizer import LexicalTokenizer
from src.retrieval.sparse_retriever import SparseRetriever, rank_parents
from src.retrieval.rrf import reciprocal_rank_fusion


@pytest.fixture
def corpus():
    units = [dict(unit_id=str(i), parent_chunk_id=p, embedding_text=text)
             for i, (p, text) in enumerate(zip("azzb", ["bone", "bone", "bone", "water"]))]
    chunks = [dict(chunk_id=p) for p in "zab"]
    tok = LexicalTokenizer()
    idx = build_bm25_index([(u["unit_id"], u["embedding_text"]) for u in units], tok)
    return BM25Scorer(idx, tok), units, chunks


@pytest.mark.parametrize("q", ["bone", "water", "bone water", "", "unknownxyz"])
@pytest.mark.parametrize("positive", [True, False])
def test_parity(corpus, q, positive):
    scorer, units, chunks = corpus
    ret = SparseRetriever(*corpus)
    assert ret.rank(q, top_k=None, positive_only=positive) == rank_parents(
        scorer.score(q), units, chunks, positive_only=positive)


def test_winner_and_fusion(corpus):
    ret = SparseRetriever(*corpus)
    corpus[1][1]["parent_chunk_id"] = "b"
    hit, = ret.search("bone", top_k=1, explain=True)
    assert (hit["chunk_id"], hit["unit_id"], hit["unit_position"]) == ("z", "1", 1)
    assert hit["score"] == hit["explanation"]["score"] > 0
    assert ret.rank("unknownxyz") == []
    assert reciprocal_rank_fusion({"s": ret.rank("bone")})[0]["chunk_id"] == "z"


@pytest.mark.parametrize("k", [True, 0, -1, 1.5])
def test_depth(corpus, k):
    with pytest.raises(ValueError):
        SparseRetriever(*corpus).rank("bone", top_k=k)


@pytest.mark.parametrize("bad", ["order", "text", "link", "duplicate", "orphan", "position"])
def test_integrity(corpus, bad):
    _, units, chunks = corpus
    if bad == "order":
        units.reverse()
    elif bad == "text":
        units[0]["embedding_text"] += " "
    elif bad == "link":
        units[0]["parent_chunk_id"] = "missing"
    elif bad == "duplicate":
        chunks.append(chunks[0])
    elif bad == "orphan":
        chunks.append(dict(chunk_id="unused"))
    else:
        units[0]["parent_chunk_index"] = 0
    with pytest.raises(ValueError):
        SparseRetriever(*corpus)
