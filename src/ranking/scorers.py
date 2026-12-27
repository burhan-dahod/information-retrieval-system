import math
import re
from collections import Counter


class AScorer:
    """Abstract base scorer implementing query and document vector construction."""

    def __init__(self, idf, query_weight_scheme=None, doc_weight_scheme=None):
        self.idf = idf
        self.TFTYPES = ["url", "title", "body_hits", "header", "anchor"]

        self.default_query_weight_scheme = {"tf": "b", "df": "t", "norm": None}
        self.default_doc_weight_scheme = {"tf": "n", "df": "n", "norm": None}

        self.query_weight_scheme = (
            dict(query_weight_scheme)
            if query_weight_scheme is not None
            else dict(self.default_query_weight_scheme)
        )
        self.doc_weight_scheme = (
            dict(doc_weight_scheme)
            if doc_weight_scheme is not None
            else dict(self.default_doc_weight_scheme)
        )

    def get_sim_score(self, q, d):
        raise NotImplementedError

    def parse_url(self, url, token=False):
        tokens = re.findall(r"[a-z0-9]+", (url or "").lower())
        return tokens if token else Counter(tokens)

    def parse_title(self, title, token=False):
        if title:
            tokens = title.lower().split()
            return tokens if token else Counter(tokens)
        return [] if token else Counter()

    def parse_headers(self, headers):
        headers_tokens = []
        if headers is not None:
            for header in headers:
                headers_tokens.extend(header.lower().split())
        return Counter(headers_tokens)

    def parse_anchors(self, anchors):
        anchor_count_map = Counter()
        if anchors is not None:
            for anchor, count in anchors.items():
                for anchor_token in anchor.lower().split():
                    anchor_count_map[anchor_token] += count
        return anchor_count_map

    def parse_body_hits(self, body_hits):
        body_hits_count_map = Counter()
        if body_hits is not None:
            for term, positions in body_hits.items():
                body_hits_count_map[term] = len(positions)
        return body_hits_count_map

    def get_query_vector(self, q, query_weight_scheme=None):
        if query_weight_scheme is None:
            query_weight_scheme = self.query_weight_scheme

        query_vec = {}
        term_counts = Counter(w.lower() for w in q.query_words)
        tf_scheme = query_weight_scheme.get("tf", "b")
        df_scheme = query_weight_scheme.get("df", "t")
        norm_scheme = query_weight_scheme.get("norm", None)

        for term, count in term_counts.items():
            if tf_scheme == "b":
                tf = 1.0 if count > 0 else 0.0
            elif tf_scheme == "n":
                tf = float(count)
            elif tf_scheme == "l":
                tf = 1.0 + math.log10(count) if count > 0 else 0.0
            else:
                raise ValueError(f"Unsupported query tf scheme: {tf_scheme}")

            if df_scheme == "t":
                df = self.idf.get_idf(term)
            elif df_scheme == "n":
                df = 1.0
            else:
                raise ValueError(f"Unsupported query df scheme: {df_scheme}")

            query_vec[term] = tf * df

        if norm_scheme == "c":
            norm = math.sqrt(sum(w * w for w in query_vec.values()))
            if norm > 0:
                for term in query_vec:
                    query_vec[term] /= norm

        return query_vec

    def get_doc_vector(self, q, d, doc_weight_scheme=None):
        if doc_weight_scheme is None:
            doc_weight_scheme = self.doc_weight_scheme

        q_words = [w.lower() for w in q.query_words]
        tf_scheme = doc_weight_scheme.get("tf", "n")
        df_scheme = doc_weight_scheme.get("df", "n")

        field_counters = {
            "url": self.parse_url(d.url),
            "title": self.parse_title(d.title),
            "body_hits": self.parse_body_hits(d.body_hits),
            "header": self.parse_headers(d.headers),
            "anchor": self.parse_anchors(d.anchors),
        }

        doc_vec = {}
        for tf_type in self.TFTYPES:
            doc_vec[tf_type] = {}
            counter = field_counters[tf_type]
            for word in q_words:
                raw_tf = counter.get(word, 0)
                if tf_scheme == "n":
                    tf = float(raw_tf)
                elif tf_scheme == "l":
                    tf = 1.0 + math.log10(raw_tf) if raw_tf > 0 else 0.0
                elif tf_scheme == "b":
                    tf = 1.0 if raw_tf > 0 else 0.0
                else:
                    raise ValueError(f"Unsupported doc tf scheme: {tf_scheme}")

                if df_scheme == "n":
                    df = 1.0
                elif df_scheme == "t":
                    df = self.idf.get_idf(word)
                else:
                    raise ValueError(f"Unsupported doc df scheme: {df_scheme}")

                doc_vec[tf_type][word] = tf * df

        if doc_weight_scheme.get("norm"):
            doc_vec = doc_weight_scheme["norm"](q, d, doc_vec)

        return doc_vec

    def get_net_score(self, q, query_vec, d, doc_vec):
        raise NotImplementedError


class CosineSimilarityScorer(AScorer):
    def __init__(self, idf, query_dict, params, query_weight_scheme=None, doc_weight_scheme=None):
        super().__init__(idf, query_weight_scheme, doc_weight_scheme)
        self.url_weight = params["url_weight"]
        self.title_weight = params["title_weight"]
        self.body_hits_weight = params["body_hits_weight"]
        self.header_weight = params["header_weight"]
        self.anchor_weight = params["anchor_weight"]
        self.smoothing_body_length = params["smoothing_body_length"]

    def get_net_score(self, q, query_vec, d, doc_vec):
        field_weights = {
            "url": self.url_weight,
            "title": self.title_weight,
            "body_hits": self.body_hits_weight,
            "header": self.header_weight,
            "anchor": self.anchor_weight,
        }
        score = 0.0
        for term, q_weight in query_vec.items():
            weighted_doc_tf = sum(
                f_weight * doc_vec[field].get(term, 0.0)
                for field, f_weight in field_weights.items()
            )
            score += q_weight * weighted_doc_tf
        return score

    def L1_normalize_doc_vec(self, q, d, doc_vec):
        body_len = d.body_length if d.body_length is not None else 0
        norm_factor = body_len + self.smoothing_body_length
        if norm_factor > 0:
            for field in doc_vec:
                for term in doc_vec[field]:
                    doc_vec[field][term] /= norm_factor
        return doc_vec

    def get_sim_score(self, q, d):
        query_vec = self.get_query_vector(q)
        self.doc_weight_scheme["norm"] = self.L1_normalize_doc_vec
        norm_doc_vec = self.get_doc_vector(q, d, self.doc_weight_scheme)
        return self.get_net_score(q, query_vec, d, norm_doc_vec)


class BM25FScorer(AScorer):
    def __init__(self, idf, query_dict, params, query_weight_scheme=None, doc_weight_scheme=None):
        super().__init__(idf, query_weight_scheme, doc_weight_scheme)
        self.query_dict = query_dict

        self.url_weight = params["url_weight"]
        self.title_weight = params["title_weight"]
        self.body_hits_weight = params["body_hits_weight"]
        self.header_weight = params["header_weight"]
        self.anchor_weight = params["anchor_weight"]

        self.b_url = params["b_url"]
        self.b_title = params["b_title"]
        self.b_header = params["b_header"]
        self.b_body_hits = params["b_body_hits"]
        self.b_anchor = params["b_anchor"]
        self.k1 = params["k1"]
        self.pagerank_lambda = params["pagerank_lambda"]
        self.pagerank_lambda_prime = params["pagerank_lambda_prime"]

        self.length = {}
        self.avg_length = {}
        self.pagerank_scores = {}
        self.calc_avg_length()

    def calc_avg_length(self):
        total_lengths = {field: 0.0 for field in self.TFTYPES}
        num_docs = 0

        for _, docs_map in self.query_dict.items():
            for url, d in docs_map.items():
                if url in self.length:
                    continue

                num_docs += 1
                field_lens = {
                    "url": len(self.parse_url(d.url, token=True)),
                    "title": sum(self.parse_title(d.title).values()),
                    "body_hits": d.body_length if d.body_length is not None else 0,
                    "header": sum(self.parse_headers(d.headers).values()),
                    "anchor": sum(self.parse_anchors(d.anchors).values()),
                }

                self.length[url] = field_lens
                self.pagerank_scores[url] = d.pagerank if d.pagerank is not None else 0
                for field in self.TFTYPES:
                    total_lengths[field] += field_lens[field]

        for field in self.TFTYPES:
            self.avg_length[field] = (
                total_lengths[field] / num_docs if num_docs > 0 else 0.0
            )

    def get_net_score(self, q, query_vec, d, doc_vec):
        field_weights = {
            "url": self.url_weight,
            "title": self.title_weight,
            "body_hits": self.body_hits_weight,
            "header": self.header_weight,
            "anchor": self.anchor_weight,
        }

        score = 0.0
        for term, idf_val in query_vec.items():
            w_dt = sum(
                f_weight * doc_vec[field].get(term, 0.0)
                for field, f_weight in field_weights.items()
            )
            if w_dt > 0 and (self.k1 + w_dt) > 0:
                score += (w_dt / (self.k1 + w_dt)) * idf_val

        pagerank = self.pagerank_scores.get(
            d.url, d.pagerank if d.pagerank is not None else 0
        )
        pr_input = pagerank + self.pagerank_lambda_prime
        if pr_input > 0:
            score += self.pagerank_lambda * math.log(pr_input)

        return score

    def bm25f_normalize_doc_vec(self, q, d, doc_vec):
        b_params = {
            "url": self.b_url,
            "title": self.b_title,
            "body_hits": self.b_body_hits,
            "header": self.b_header,
            "anchor": self.b_anchor,
        }

        if d.url in self.length:
            doc_lengths = self.length[d.url]
        else:
            doc_lengths = {
                "url": len(self.parse_url(d.url, token=True)),
                "title": sum(self.parse_title(d.title).values()),
                "body_hits": d.body_length if d.body_length is not None else 0,
                "header": sum(self.parse_headers(d.headers).values()),
                "anchor": sum(self.parse_anchors(d.anchors).values()),
            }

        for field in self.TFTYPES:
            avlen = self.avg_length.get(field, 0.0)
            b_f = b_params[field]
            len_df = doc_lengths[field]

            if avlen == 0:
                for term in doc_vec[field]:
                    doc_vec[field][term] = 0.0
            else:
                denom = 1.0 + b_f * ((len_df / avlen) - 1.0)
                for term in doc_vec[field]:
                    doc_vec[field][term] = (
                        doc_vec[field][term] / denom if denom > 0 else 0.0
                    )

        return doc_vec

    def get_sim_score(self, q, d):
        query_vec = self.get_query_vector(q)
        self.doc_weight_scheme["norm"] = self.bm25f_normalize_doc_vec
        norm_doc_vec = self.get_doc_vector(q, d, self.doc_weight_scheme)
        return self.get_net_score(q, query_vec, d, norm_doc_vec)


class SmallestWindowScorer(BM25FScorer):
    """Extends BM25FScorer with a proximity boost based on smallest covering window."""

    def __init__(self, idf, query_dict, params, query_weight_scheme=None, doc_weight_scheme=None):
        super().__init__(idf, query_dict, params, query_weight_scheme, doc_weight_scheme)
        self.B = params["B"]

    def _min_window_in_tokens(self, tokens, unique_q_terms):
        required = len(unique_q_terms)
        if required == 0 or len(tokens) < required:
            return math.inf

        counts = {}
        formed = 0
        left = 0
        min_win = math.inf

        for right, tok in enumerate(tokens):
            if tok in unique_q_terms:
                counts[tok] = counts.get(tok, 0) + 1
                if counts[tok] == 1:
                    formed += 1

            while formed == required and left <= right:
                win_len = right - left + 1
                if win_len < min_win:
                    min_win = win_len
                if min_win == required:
                    return min_win

                left_tok = tokens[left]
                if left_tok in unique_q_terms:
                    counts[left_tok] -= 1
                    if counts[left_tok] == 0:
                        formed -= 1
                left += 1

        return min_win

    def _min_window_in_body_hits(self, body_hits, unique_q_terms):
        required = len(unique_q_terms)
        if required == 0 or not body_hits:
            return math.inf

        postings = []
        for term in unique_q_terms:
            positions = body_hits.get(term)
            if not positions:
                return math.inf
            postings.append(positions)

        if required == 1:
            return 1

        pointers = [0] * required
        min_win = math.inf

        while True:
            min_pos = math.inf
            max_pos = -math.inf
            min_idx = -1

            for i in range(required):
                pos = postings[i][pointers[i]]
                if pos < min_pos:
                    min_pos = pos
                    min_idx = i
                if pos > max_pos:
                    max_pos = pos

            win_len = max_pos - min_pos + 1
            if win_len < min_win:
                min_win = win_len
            if min_win == required:
                return min_win

            pointers[min_idx] += 1
            if pointers[min_idx] >= len(postings[min_idx]):
                break

        return min_win

    def get_smallest_window(self, q, d):
        unique_q_terms = set(w.lower() for w in q.query_words)
        if not unique_q_terms:
            return math.inf

        min_win = math.inf
        min_win = min(min_win, self._min_window_in_tokens(self.parse_url(d.url, token=True), unique_q_terms))
        min_win = min(min_win, self._min_window_in_tokens(self.parse_title(d.title, token=True), unique_q_terms))

        if d.headers:
            for header in d.headers:
                min_win = min(min_win, self._min_window_in_tokens(header.lower().split(), unique_q_terms))

        if d.anchors:
            for anchor in d.anchors:
                min_win = min(min_win, self._min_window_in_tokens(anchor.lower().split(), unique_q_terms))

        min_win = min(min_win, self._min_window_in_body_hits(d.body_hits, unique_q_terms))
        return min_win

    def get_boost_score(self, q, d):
        num_unique = len(set(w.lower() for w in q.query_words))
        if num_unique == 0:
            return 1.0

        smallest_win = self.get_smallest_window(q, d)
        if math.isinf(smallest_win):
            return 1.0

        return 1.0 + (self.B - 1.0) * math.exp(-(smallest_win - num_unique))

    def get_sim_score(self, q, d):
        boost = self.get_boost_score(q, d)
        query_vec = self.get_query_vector(q)
        self.doc_weight_scheme["norm"] = self.bm25f_normalize_doc_vec
        norm_doc_vec = self.get_doc_vector(q, d, self.doc_weight_scheme)
        return boost * self.get_net_score(q, query_vec, d, norm_doc_vec)