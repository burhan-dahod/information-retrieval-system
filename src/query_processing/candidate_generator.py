class CandidateGenerator:
    alphabet = [
        "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
        "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        " ", ",", ".", "-",
    ]

    def __init__(self, lm, epm):
        self.lm = lm
        self.epm = epm

    def get_num_oov(self, query):
        """Get the number of out-of-vocabulary (OOV) words in `query`."""
        return sum(1 for w in query.strip().split() if w not in self.lm.unigram_counts)

    def filter_and_yield(self, query, lp):
        if query.strip() and self.get_num_oov(query) == 0:
            yield query, lp

    def _get_edits(self, word, chars):
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        deletes = [L + R[1:] for L, R in splits if R]
        transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
        substitutes = [L + c + R[1:] for L, R in splits if R for c in chars]
        inserts = [L + c + R for L, R in splits for c in chars]
        return set(deletes + transposes + substitutes + inserts)

    def _get_term_candidates(self, word):
        """Generates candidates for a single term categorized by edit distance."""
        cands_by_dist = {0: {}, 1: {}, 2: {}}

        if word in self.lm.unigram_counts:
            cands_by_dist[0][word] = 0.0

        edits1 = self._get_edits(word, self.alphabet)
        for c1 in edits1:
            if c1 in self.lm.unigram_counts:
                lp = self.epm.get_edit_logp(word, c1)
                if c1 not in cands_by_dist[1] or lp > cands_by_dist[1][c1]:
                    cands_by_dist[1][c1] = lp

        if word not in self.lm.unigram_counts or len(cands_by_dist[1]) < 2:
            letters = "abcdefghijklmnopqrstuvwxyz"
            alpha_edits1 = [e for e in edits1 if e.isalpha()]
            for e1 in alpha_edits1:
                edits2 = self._get_edits(e1, letters)
                for c2 in edits2:
                    if (
                        c2 in self.lm.unigram_counts
                        and c2 not in cands_by_dist[0]
                        and c2 not in cands_by_dist[1]
                    ):
                        lp = self.epm.get_edit_logp(word, e1) + self.epm.get_edit_logp(e1, c2)
                        if c2 not in cands_by_dist[2] or lp > cands_by_dist[2][c2]:
                            cands_by_dist[2][c2] = lp

        return cands_by_dist

    def get_candidates(self, query):
        """Generates candidate queries within edit distance <= 2."""
        yield from self.filter_and_yield(query, self.epm.get_edit_logp(query, query))

        seen = set()
        if query.strip() and self.get_num_oov(query) == 0:
            seen.add(query)

        words = query.strip().split()
        if not words:
            return

        # Merge adjacent pairs ('in formation' -> 'information')
        if len(words) > 1:
            for i in range(len(words) - 1):
                joined = words[i] + words[i + 1]
                if joined in self.lm.unigram_counts:
                    cand_words = words[:i] + [joined] + words[i + 2 :]
                    cand_query = " ".join(cand_words)
                    if cand_query not in seen and self.get_num_oov(cand_query) == 0:
                        raw_pair = words[i] + " " + words[i + 1]
                        lp = self.epm.get_edit_logp(raw_pair, joined)
                        seen.add(cand_query)
                        yield cand_query, lp

        # Split a word into two valid in-vocab words ('theend' -> 'the end')
        for i, word in enumerate(words):
            if len(word) > 2:
                for k in range(1, len(word)):
                    w1, w2 = word[:k], word[k:]
                    if w1 in self.lm.unigram_counts and w2 in self.lm.unigram_counts:
                        split_words = words[:i] + [w1, w2] + words[i + 1 :]
                        cand_query = " ".join(split_words)
                        if cand_query not in seen:
                            lp = self.epm.get_edit_logp(word, w1 + " " + w2)
                            seen.add(cand_query)
                            yield cand_query, lp

        term_cands = [self._get_term_candidates(w) for w in words]
        n = len(words)

        def emit_combo(new_words, lp):
            q = " ".join(new_words)
            if q not in seen and self.get_num_oov(q) == 0:
                seen.add(q)
                return q, lp
            return None

        # 1 word edited at distance 1
        for i in range(n):
            for c1, lp in term_cands[i][1].items():
                curr = list(words)
                curr[i] = c1
                res = emit_combo(curr, lp)
                if res:
                    yield res

        # 1 word edited at distance 2
        for i in range(n):
            for c2, lp in term_cands[i][2].items():
                curr = list(words)
                curr[i] = c2
                res = emit_combo(curr, lp)
                if res:
                    yield res

        # 2 distinct words edited at distance 1 each
        if n > 1:
            for i in range(n):
                for j in range(i + 1, n):
                    for c1_i, lp_i in term_cands[i][1].items():
                        for c1_j, lp_j in term_cands[j][1].items():
                            curr = list(words)
                            curr[i] = c1_i
                            curr[j] = c1_j
                            res = emit_combo(curr, lp_i + lp_j)
                            if res:
                                yield res