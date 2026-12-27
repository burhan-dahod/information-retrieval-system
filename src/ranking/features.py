import math
import numpy as np

from .scorers import AScorer


def get_features(query_dict, idf, weighting="lnnltc"):
    """Extracts (N, 5) field tf-idf dot-product features from `query_dict`."""
    assert len(weighting) == 6, "Invalid weighting scheme."

    doc_tf, doc_df, doc_norm_code = weighting[0], weighting[1], weighting[2]
    q_tf, q_df, q_norm_code = weighting[3], weighting[4], weighting[5]

    def l2_norm_doc_vec(q, d, doc_vec):
        for field in doc_vec:
            norm = math.sqrt(sum(w * w for w in doc_vec[field].values()))
            if norm > 0:
                for term in doc_vec[field]:
                    doc_vec[field][term] /= norm
        return doc_vec

    scorer = AScorer(
        idf,
        query_weight_scheme={
            "tf": q_tf,
            "df": q_df,
            "norm": "c" if q_norm_code == "c" else None,
        },
        doc_weight_scheme={
            "tf": doc_tf,
            "df": doc_df,
            "norm": l2_norm_doc_vec if doc_norm_code == "c" else None,
        },
    )

    feature_vec = []
    for query, url_dict in query_dict.items():
        q_vec = scorer.get_query_vector(query)
        for doc in url_dict.values():
            d_vec = scorer.get_doc_vector(query, doc)
            row = [
                sum(q_vec[term] * d_vec[field].get(term, 0.0) for term in q_vec)
                for field in scorer.TFTYPES
            ]
            feature_vec.append(row)

    return np.asarray(feature_vec, dtype=np.float64)


def get_relevance(ndcg_obj, relevance_file):
    """Extracts relevance scores into a 1D numpy array via `ndcg_obj`."""
    ndcg_obj.get_rel_scores(relevance_file)
    relevance_vec = [
        score
        for url_dict in ndcg_obj.rel_scores.values()
        for score in url_dict.values()
    ]
    return np.asarray(relevance_vec, dtype=np.float64), ndcg_obj