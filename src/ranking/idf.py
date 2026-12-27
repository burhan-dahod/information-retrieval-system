import math
import os
import pickle as pkl


class Idf:
    """Builds an IDF dictionary from BSBI index metadata with Laplace add-one smoothing."""

    def __init__(self, index_dir="data/output_compressed", index_name="BSBI"):
        docs_path = os.path.join(index_dir, "docs.dict")
        terms_path = os.path.join(index_dir, "terms.dict")
        postings_path = os.path.join(index_dir, f"{index_name}.dict")

        try:
            with open(docs_path, "rb") as f:
                docs = pkl.load(f)
            self.total_doc_num = len(docs)

            with open(terms_path, "rb") as f:
                terms = pkl.load(f)
            self.total_term_num = len(terms)

            with open(postings_path, "rb") as f:
                postings_dict, _ = pkl.load(f)

            self.idf = {}
            for term_id in postings_dict:
                term = terms[term_id]
                df = postings_dict[term_id][1]
                self.idf[term] = math.log10((self.total_doc_num + 1) / (df + 1))
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Missing index dictionary files in '{index_dir}'."
            ) from exc

    def get_idf(self, term=None):
        """Returns smoothed IDF for `term` (handles unseen terms)."""
        default_idf = math.log10((self.total_doc_num + 1) / 1.0)
        if term is None:
            return default_idf
        return self.idf.get(term.lower(), default_idf)