PARAMS_BM25F = {
    "url_weight": 5.0,
    "title_weight": 5.0,
    "body_hits_weight": 0.1,
    "header_weight": 0.5,
    "anchor_weight": 1.0,
    "b_url": 0.25,
    "b_title": 0.5,
    "b_header": 0.75,
    "b_body_hits": 0.75,
    "b_anchor": 0.25,
    "k1": 2.0,
    "pagerank_lambda": 1.5,
    "pagerank_lambda_prime": 1.0,
}

PARAMS_WINDOW = {
    "B": 1.02,
    **PARAMS_BM25F,
}