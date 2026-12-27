class CandidateScorer:
    """Combines LanguageModel and CandidateGenerator to select the most likely query."""

    def __init__(self, lm, cg, mu=1.0):
        self.lm = lm
        self.cg = cg
        self.mu = mu

    def get_score(self, query, log_edit_prob):
        return log_edit_prob + self.mu * self.lm.get_query_logp(query)

    def correct_spelling(self, r):
        best_candidate = r
        best_score = -float("inf")

        for candidate, log_edit_prob in self.cg.get_candidates(r):
            score = self.get_score(candidate, log_edit_prob)
            if score > best_score:
                best_score = score
                best_candidate = candidate

        return best_candidate