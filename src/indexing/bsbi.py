import contextlib
import heapq
import os
import pickle as pkl

from .id_map import IdMap
from .inverted_index import (
    InvertedIndexIterator,
    InvertedIndexMapper,
    InvertedIndexWriter,
)
from .postings import UncompressedPostings
from src.retrieval.boolean_ops import sorted_intersect


class BSBIIndex:
    """Block-Sort-Based Indexing (BSBI) implementation."""

    def __init__(
        self,
        data_dir,
        output_dir,
        index_name="BSBI",
        postings_encoding=None,
    ):
        self.term_id_map = IdMap()
        self.doc_id_map = IdMap()
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.index_name = index_name
        self.postings_encoding = (
            postings_encoding if postings_encoding is not None else UncompressedPostings
        )

        self.intermediate_indices = []
        self.terms_dict = os.path.join(self.output_dir, "terms.dict")
        self.docs_dict = os.path.join(self.output_dir, "docs.dict")

    def save(self):
        """Dumps doc_id_map and term_id_map into output directory."""
        os.makedirs(self.output_dir, exist_ok=True)
        with open(self.terms_dict, "wb") as f:
            pkl.dump(self.term_id_map, f)
        with open(self.docs_dict, "wb") as f:
            pkl.dump(self.doc_id_map, f)

    def load(self):
        """Loads doc_id_map and term_id_map from output directory."""
        with open(self.terms_dict, "rb") as f:
            self.term_id_map = pkl.load(f)
        with open(self.docs_dict, "rb") as f:
            self.doc_id_map = pkl.load(f)

    def index(self):
        """Indexes the full corpus in `self.data_dir` using BSBI."""
        os.makedirs(self.output_dir, exist_ok=True)

        for block_dir_relative in sorted(next(os.walk(self.data_dir))[1]):
            td_pairs = self.parse_block(block_dir_relative)
            index_id = f"intermediate_index_{block_dir_relative}"
            self.intermediate_indices.append(index_id)
            with InvertedIndexWriter(
                index_id,
                directory=self.output_dir,
                postings_encoding=self.postings_encoding,
            ) as index:
                self.invert_write(td_pairs, index)

        self.save()

        with InvertedIndexWriter(
            self.index_name,
            directory=self.output_dir,
            postings_encoding=self.postings_encoding,
        ) as merged_index:
            with contextlib.ExitStack() as stack:
                indices = [
                    stack.enter_context(
                        InvertedIndexIterator(
                            index_id,
                            directory=self.output_dir,
                            postings_encoding=self.postings_encoding,
                        )
                    )
                    for index_id in self.intermediate_indices
                ]
                self.merge(indices, merged_index)

    def parse_block(self, block_dir_relative):
        """Parses tokenized text files in a block into termID-docID pairs."""
        td_pairs = []
        block_path = os.path.join(self.data_dir, block_dir_relative)

        for filename in sorted(os.listdir(block_path)):
            full_file_path = os.path.join(block_path, filename)
            doc_relative_path = os.path.join(block_dir_relative, filename)
            doc_id = self.doc_id_map[doc_relative_path]

            with open(full_file_path, "r", encoding="utf-8", errors="ignore") as f:
                for token in f.read().split():
                    term_id = self.term_id_map[token]
                    td_pairs.append((term_id, doc_id))

        return td_pairs

    def invert_write(self, td_pairs, index):
        """Inverts td_pairs into deduplicated postings lists and writes them to `index`."""
        if not td_pairs:
            return

        td_pairs.sort()
        current_term = td_pairs[0][0]
        current_postings = [td_pairs[0][1]]

        for term_id, doc_id in td_pairs[1:]:
            if term_id == current_term:
                if doc_id != current_postings[-1]:
                    current_postings.append(doc_id)
            else:
                index.append(current_term, current_postings)
                current_term = term_id
                current_postings = [doc_id]

        if current_postings:
            index.append(current_term, current_postings)

    def merge(self, indices, merged_index):
        """Merges multiple block InvertedIndexIterators into a single InvertedIndexWriter."""
        current_term = None
        current_postings = []

        for term_id, postings in heapq.merge(*indices, key=lambda x: x[0]):
            if current_term is None:
                current_term = term_id
                current_postings = postings
            elif term_id == current_term:
                current_postings.extend(postings)
            else:
                merged_index.append(current_term, current_postings)
                current_term = term_id
                current_postings = postings

        if current_term is not None:
            merged_index.append(current_term, current_postings)

    def retrieve(self, query):
        """Retrieves documents matching all tokens in a conjunctive query."""
        if len(self.term_id_map) == 0 or len(self.doc_id_map) == 0:
            self.load()

        tokens = query.split()
        if not tokens:
            return []

        term_ids = []
        for token in tokens:
            if token not in self.term_id_map:
                return []
            term_ids.append(self.term_id_map[token])

        with InvertedIndexMapper(
            self.index_name,
            directory=self.output_dir,
            postings_encoding=self.postings_encoding,
        ) as mapper:
            postings_lists = [mapper[t_id] for t_id in term_ids]

        if any(not p for p in postings_lists):
            return []

        # Intersect shortest postings lists first
        postings_lists.sort(key=len)

        result_doc_ids = postings_lists[0]
        for p in postings_lists[1:]:
            result_doc_ids = sorted_intersect(result_doc_ids, p)
            if not result_doc_ids:
                break

        return [self.doc_id_map[doc_id] for doc_id in result_doc_ids]