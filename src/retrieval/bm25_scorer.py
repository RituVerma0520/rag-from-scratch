"""BM25 scoring over a validated, ordered retrieval-unit index."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from .bm25_index import BM25Index
from .lexical_tokenizer import LexicalTokenizer


@dataclass(frozen=True, slots=True)
class BM25ScoringConfig:
    k1: float = 1.5
    b: float = 0.75

    def __post_init__(self):
        for name in ('k1', 'b'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f'{name} must be a real number')
            if not isfinite(value):
                raise ValueError(f'{name} must be finite')
            object.__setattr__(self, name, float(value))
        if self.k1 <= 0 or not 0 <= self.b <= 1:
            raise ValueError('Require k1 > 0 and 0 <= b <= 1')


@dataclass(frozen=True, slots=True)
class BM25Scorer:
    index: BM25Index
    tokenizer: LexicalTokenizer
    config: BM25ScoringConfig = BM25ScoringConfig()

    def __post_init__(self):
        if not isinstance(self.index, BM25Index):
            raise TypeError('Expected BM25Index')
        if not isinstance(self.config, BM25ScoringConfig):
            raise TypeError('Expected BM25ScoringConfig')
        self.index.validate_tokenizer(self.tokenizer)

    def _terms(self, query):
        if not isinstance(query, str):
            raise TypeError('query must be a string')
        return sorted(set(self.tokenizer(query)))

    def _weight(self, term, position, tf):
        k1, b = self.config.k1, self.config.b
        length = self.index.document_lengths[position]
        factor = 1 - b + b * length / self.index.average_document_length
        # Preserve notebook operand order for exact float64 comparisons.
        contribution = self.index.idf[term] * tf * (k1 + 1) / (tf + k1 * factor)
        return factor, contribution

    def score_sparse(self, query):
        """Return matching unit positions and scores, not ranked parent IDs."""
        scores = {}
        for term in self._terms(query):
            for pos, tf in self.index.postings.get(term, {}).items():
                _, value = self._weight(term, pos, tf)
                scores[pos] = scores.get(pos, np.float64(0)) + value
        return scores

    def score(self, query):
        scores = np.zeros(self.index.document_count, dtype=np.float64)
        for pos, value in self.score_sparse(query).items():
            scores[pos] = value
        return scores

    def explain(self, query, unit_id):
        """Explain matched terms for one unit. Unknown IDs raise ValueError."""
        pos = self.index.document_ids.index(unit_id)
        total = np.float64(0)
        details = []
        for term in self._terms(query):
            tf = self.index.postings.get(term, {}).get(pos, 0)
            if not tf:
                continue
            factor, value = self._weight(term, pos, tf)
            total += value
            details.append(dict(term=term, tf=tf, idf=self.index.idf[term],
                                length_factor=float(factor), contribution=float(value)))
        return dict(unit_id=unit_id, position=pos, score=float(total), terms=details)
