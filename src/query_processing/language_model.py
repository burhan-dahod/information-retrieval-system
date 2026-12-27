import math
import os
from collections import Counter


class LanguageModel:
    """Models prior probability of unigrams and bigrams with linear interpolation."""

    def __init__(self, corpus_dir="data/pa2-data/corpus", lambda_=0.1):
        """Iterates over all whitespace-separated tokens in each file in
        `corpus_dir`, counting unigrams, bigrams, and total tokens.
        """
        self.lambda_ = lambda_
        self.total_num_tokens = 0
        self.unigram_counts = Counter()
        self.bigram_counts = Counter()

        for filename in sorted(os.listdir(corpus_dir)):
            if filename.startswith("."):
                continue

            filepath = os.path.join(corpus_dir, filename)
            if not os.path.isfile(filepath):
                continue

            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                tokens = f.read().split()

            self.total_num_tokens += len(tokens)
            self.unigram_counts.update(tokens)
            if len(tokens) > 1:
                self.bigram_counts.update(zip(tokens, tokens[1:]))

    def get_unigram_logp(self, unigram):
        """Computes the log-probability of `unigram`."""
        count = self.unigram_counts[unigram]
        if count == 0:
            return -float("inf")
        return math.log(count / self.total_num_tokens)

    def get_bigram_logp(self, w_1, w_2):
        """Computes the interpolated log-probability of bigram `(w_1, w_2)`."""
        p_w2 = self.unigram_counts[w_2] / self.total_num_tokens
        count_w1 = self.unigram_counts[w_1]
        p_w2_given_w1 = (
            self.bigram_counts[(w_1, w_2)] / count_w1 if count_w1 > 0 else 0.0
        )

        prob = self.lambda_ * p_w2 + (1.0 - self.lambda_) * p_w2_given_w1
        if prob == 0.0:
            return -float("inf")
        return math.log(prob)

    def get_query_logp(self, query):
        """Computes the log-probability of a whitespace-delimited `query`."""
        tokens = query.split()
        if not tokens:
            return 0.0

        log_p = self.get_unigram_logp(tokens[0])
        for w_1, w_2 in zip(tokens, tokens[1:]):
            log_p += self.get_bigram_logp(w_1, w_2)

        return log_p