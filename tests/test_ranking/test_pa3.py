import math
from types import SimpleNamespace

from src.ranking.features import get_features
from src.ranking.params import PARAMS_BM25F, PARAMS_WINDOW
from src.ranking.ranker import Rank
from src.ranking.scorers import (
    BM25FScorer,
    CosineSimilarityScorer,
    SmallestWindowScorer,
)

from dataclasses import dataclass


class _DummyIdf:
    def __init__(self, scores, default=1.5):
        self.scores = scores
        self.default = default

    def get_idf(self, term=None):
        if term is None:
            return self.default
        return self.scores.get(term.lower(), self.default)

@dataclass(eq=False)
class _DummyDoc:
    url: str
    title: str
    headers: list
    anchors: dict
    body_hits: dict
    body_length: int
    pagerank: float

def _make_sample_data():

    @dataclass(frozen=True)
    class _DummyQuery:
        query_words: tuple

    q = _DummyQuery(query_words=("stanford", "retrieval"))

    d1 = _DummyDoc(
        url="https://cs.stanford.edu/retrieval",
        title="Stanford Retrieval Course",
        headers=["Information Retrieval"],
        anchors={"stanford retrieval": 3},
        body_hits={"stanford": [1, 10], "retrieval": [2, 15]},
        body_length=100,
        pagerank=10.0,
    )
    d2 = _DummyDoc(
        url="https://example.com/other",
        title="Unrelated Page",
        headers=["General Info"],
        anchors={},
        body_hits={"stanford": [50]},
        body_length=200,
        pagerank=1.0,
    )
    
    idf = _DummyIdf({"stanford": 1.2, "retrieval": 2.1})
    query_dict = {q: {d1.url: d1, d2.url: d2}}
    return q, d1, d2, idf, query_dict


def test_cosine_scorer():
    q, d1, d2, idf, query_dict = _make_sample_data()
    params = {
        "url_weight": 2.0,
        "title_weight": 2.0,
        "body_hits_weight": 0.5,
        "header_weight": 1.0,
        "anchor_weight": 1.5,
        "smoothing_body_length": 50,
    }
    scorer = CosineSimilarityScorer(idf, query_dict, params)
    assert scorer.get_sim_score(q, d1) > scorer.get_sim_score(q, d2)


def test_bm25f_and_window_scorers():
    q, d1, d2, idf, query_dict = _make_sample_data()
    bm25f = BM25FScorer(idf, query_dict, PARAMS_BM25F)
    window = SmallestWindowScorer(idf, query_dict, PARAMS_WINDOW)

    assert bm25f.get_sim_score(q, d1) > bm25f.get_sim_score(q, d2)
    assert window.get_smallest_window(q, d1) == 2
    assert math.isinf(window.get_smallest_window(q, d2))
    assert window.get_boost_score(q, d1) > 1.0
    assert window.get_sim_score(q, d1) > bm25f.get_sim_score(q, d1)


def test_ranker_and_features():
    q, d1, d2, idf, query_dict = _make_sample_data()
    ranker = Rank()
    ranked = ranker.score(query_dict, "window", idf, PARAMS_WINDOW)
    assert ranked[q][0].url == d1.url

    feats = get_features(query_dict, idf, weighting="lnnltc")
    assert feats.shape == (2, 5)
    assert feats[0].sum() > feats[1].sum()