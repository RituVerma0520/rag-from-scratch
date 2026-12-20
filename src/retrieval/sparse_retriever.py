"""BM25 retrieval with stable parent pooling and winning child IDs."""
from .bm25_scorer import BM25Scorer
from .bm25_index import validate_bm25_index
from math import isfinite


def rank_parents(scores, units, chunks, *, positive_only):
    ids = [c['chunk_id'] for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate parent IDs')
    best = dict.fromkeys(ids)
    for unit, score in zip(units, scores, strict=True):
        parent = unit['parent_chunk_id']
        value = float(score)
        if parent not in best or not isfinite(value) or value < 0:
            raise ValueError('Unknown parent or invalid BM25 score')
        if best[parent] is None or value > best[parent]:
            best[parent] = value
    if None in best.values():
        raise ValueError('Parent without units')
    ordered = sorted(ids, key=best.get, reverse=True)
    return [p for p in ordered if not positive_only or best[p] > 0]


class SparseRetriever:
    """Bind a validated scorer to a snapshot of ordered corpus identifiers."""

    def __init__(self, scorer, units, chunks, *, text_field="embedding_text"):
        if not isinstance(scorer, BM25Scorer):
            raise TypeError("Expected BM25Scorer")
        index = scorer.index
        validate_bm25_index(index)
        index.validate_tokenizer(scorer.tokenizer)
        units = tuple(units)
        ids = tuple(u["unit_id"] for u in units)
        if ids != index.document_ids:
            raise ValueError("Unit IDs or order differ from index")
        index.validate_corpus((u["unit_id"], u[text_field]) for u in units)
        parents = tuple(c["chunk_id"] for c in chunks)
        if any(not isinstance(x, str) or not x.strip() for x in parents):
            raise ValueError("Invalid parent ID")
        order = {x: i for i, x in enumerate(parents)}
        if len(order) != len(parents):
            raise ValueError("Duplicate parent IDs")
        links = tuple(u["parent_chunk_id"] for u in units)
        if set(links) != set(parents):
            raise ValueError("Unknown parent or parent without units")
        first = {}
        for i, (unit, parent) in enumerate(zip(units, links, strict=True)):
            if unit.get("parent_chunk_index", order[parent]) != order[parent]:
                raise ValueError("Parent index mismatch")
            first.setdefault(parent, i)
        self._scorer = scorer
        self._links = links
        self._order = order
        self._first = first

    def search(self, query, *, top_k=10, positive_only=True, explain=False):
        """Rank by max child score, then chunk order. Child ties use index order."""
        if top_k is not None and (type(top_k) is not int or top_k <= 0):
            raise ValueError("top_k must be a positive integer or None")
        if type(positive_only) is not bool or type(explain) is not bool:
            raise TypeError("Flags must be boolean")
        best = {} if positive_only else {
            parent: (0.0, pos) for parent, pos in self._first.items()
        }
        for pos, value in self._scorer.score_sparse(query).items():
            score = float(value)
            if not isfinite(score) or score < 0:
                raise ValueError("Invalid BM25 score")
            if not score:
                continue
            parent = self._links[pos]
            old = best.get(parent)
            if old is None or (-score, pos) < (-old[0], old[1]):
                best[parent] = (score, pos)
        ordered = sorted(best, key=lambda p: (-best[p][0], self._order[p]))
        results = []
        for rank, parent in enumerate(ordered[:top_k], 1):
            score, pos = best[parent]
            unit = self._scorer.index.document_ids[pos]
            hit = dict(rank=rank, chunk_id=parent, score=score,
                       unit_id=unit, unit_position=pos)
            if explain:
                hit["explanation"] = self._scorer.explain(query, unit)
            results.append(hit)
        return results

    def rank(self, query, **options):
        """Ordered IDs for reciprocal_rank_fusion."""
        return [hit["chunk_id"] for hit in self.search(query, **options)]
