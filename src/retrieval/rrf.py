"""Reciprocal rank fusion for ordered lists of parent IDs."""
from collections import defaultdict
from math import isfinite


def reciprocal_rank_fusion(rankings, k_rrf=60, candidate_depth=10):
    if isinstance(k_rrf, bool) or not isfinite(k_rrf) or k_rrf <= 0:
        raise ValueError('k_rrf must be positive and finite')
    if type(candidate_depth) is not int or candidate_depth <= 0:
        raise ValueError('Candidate depth must be a positive integer')
    scores = defaultdict(float)
    details = defaultdict(dict)
    for method, ids in rankings.items():
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate retrieval IDs')
        for rank, item in enumerate(ids[:candidate_depth], 1):
            value = 1.0 / (k_rrf + rank)
            scores[item] += value
            details[item][method] = {'rank': rank, 'contribution': value}
    ordered = sorted(scores, key=lambda item: (-scores[item], item))
    return [dict(rank=i, chunk_id=item, rrf_score=scores[item],
                 contributions=details[item]) for i, item in enumerate(ordered, 1)]
