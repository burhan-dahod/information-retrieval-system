from collections import OrderedDict

from .scorers import BM25FScorer, CosineSimilarityScorer, SmallestWindowScorer


class Rank:
    def score(self, query_dict, score_type, idf, params, baseline_scorer_cls=None):
        """Scores and ranks documents for each query using `score_type`."""
        if score_type == "baseline":
            if baseline_scorer_cls is None:
                raise ValueError("baseline_scorer_cls must be provided for 'baseline'.")
            scorer = baseline_scorer_cls(idf)
        elif score_type == "cosine":
            scorer = CosineSimilarityScorer(idf, query_dict, params)
        elif score_type == "bm25f":
            scorer = BM25FScorer(idf, query_dict, params)
        elif score_type == "window":
            scorer = SmallestWindowScorer(idf, query_dict, params)
        else:
            raise ValueError(f"Unknown score type: {score_type}")

        query_rankings = {}
        for query, docs_map in query_dict.items():
            doc_and_scores = {
                doc: scorer.get_sim_score(query, doc)
                for doc in docs_map.values()
            }
            query_rankings[query] = sorted(
                doc_and_scores.keys(),
                key=lambda d: doc_and_scores[d],
                reverse=True,
            )
        return query_rankings

    def rank_with_score(self, input_dict):
        """Returns an OrderedDict of url -> score sorted descending per query."""
        return {
            query: OrderedDict(
                sorted(url_scores.items(), key=lambda item: item[1], reverse=True)
            )
            for query, url_scores in input_dict.items()
        }

    def write_ranking_to_file(self, query_rankings, ranked_result_file):
        with open(ranked_result_file, "w", encoding="utf-8") as f:
            for query, docs in query_rankings.items():
                f.write(f"query: {query}\n")
                for res in docs:
                    f.write(
                        f"  url: {res.url}\n"
                        f"    title: {res.title or ''}\n"
                        "    debug: \n"
                    )