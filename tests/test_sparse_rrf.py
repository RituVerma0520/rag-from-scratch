import pytest
from src.retrieval.sparse_retriever import rank_parents
from src.retrieval.rrf import reciprocal_rank_fusion as fuse

chunks = [dict(chunk_id=x) for x in 'zab']
units = [dict(parent_chunk_id=x) for x in 'azazb']

@pytest.mark.parametrize('positive,expected', [(True,['z','a']), (False,['z','a','b'])])
def test_order(positive,expected):
    assert rank_parents([4,1,4,4,0], units,chunks,positive_only=positive)==expected

@pytest.mark.parametrize('bad', [[], [1]*6, [float('nan')]*5, [-1]*5])
def test_bad(bad):
    with pytest.raises(ValueError):
        rank_parents(bad,units,chunks,positive_only=True)

def test_fusion():
    out=fuse({'d':['z','a'],'s':['a','z']})
    assert [r['chunk_id'] for r in out]==['a','z']
    assert out[0]['rrf_score']==1/61+1/62
    assert out[0]['contributions']['s']==dict(rank=1,contribution=1/61)
    assert len(fuse({'d':['z','a']},candidate_depth=1))==1
    assert fuse({})==[]

def test_duplicate_beyond_depth():
    with pytest.raises(ValueError):
        fuse({'s':['a','a']}, candidate_depth=1)
