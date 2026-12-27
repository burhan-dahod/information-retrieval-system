import os
import pickle as pkl

from .postings import UncompressedPostings


class InvertedIndex:
    """Base class for reading/writing an inverted index to disk."""

    def __init__(self, index_name, postings_encoding=None, directory=""):
        self.index_file_path = os.path.join(directory, f"{index_name}.index")
        self.metadata_file_path = os.path.join(directory, f"{index_name}.dict")

        self.postings_encoding = (
            postings_encoding if postings_encoding is not None else UncompressedPostings
        )
        self.directory = directory
        self.postings_dict = {}
        self.terms = []

    def __enter__(self):
        self.index_file = open(self.index_file_path, "rb+")
        with open(self.metadata_file_path, "rb") as f:
            self.postings_dict, self.terms = pkl.load(f)
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        self.index_file.close()
        with open(self.metadata_file_path, "wb") as f:
            pkl.dump([self.postings_dict, self.terms], f)


class InvertedIndexWriter(InvertedIndex):
    def __enter__(self):
        self.index_file = open(self.index_file_path, "wb+")
        return self

    def append(self, term, postings_list):
        """Encodes and appends a term's postings list to the end of the index file."""
        encoded_postings = self.postings_encoding.encode(postings_list)
        start_position = self.index_file.tell()
        num_postings = len(postings_list)
        byte_length = len(encoded_postings)

        self.terms.append(term)
        self.postings_dict[term] = (start_position, num_postings, byte_length)

        self.index_file.write(encoded_postings)


class InvertedIndexIterator(InvertedIndex):
    def __enter__(self):
        super().__enter__()
        self._initialization_hook()
        return self

    def _initialization_hook(self):
        self._current_term_idx = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self._current_term_idx >= len(self.terms):
            raise StopIteration

        term = self.terms[self._current_term_idx]
        self._current_term_idx += 1

        start_pos, _, byte_len = self.postings_dict[term]
        self.index_file.seek(start_pos)
        raw_bytes = self.index_file.read(byte_len)
        postings = self.postings_encoding.decode(raw_bytes)
        return term, postings

    def delete_from_disk(self):
        """Marks the index files for deletion upon context exit."""
        self.delete_upon_exit = True

    def __exit__(self, exception_type, exception_value, traceback):
        self.index_file.close()
        if getattr(self, "delete_upon_exit", False):
            os.remove(self.index_file_path)
            os.remove(self.metadata_file_path)
        else:
            with open(self.metadata_file_path, "wb") as f:
                pkl.dump([self.postings_dict, self.terms], f)


class InvertedIndexMapper(InvertedIndex):
    def __getitem__(self, key):
        return self._get_postings_list(key)

    def _get_postings_list(self, term):
        """Reads and decodes only the byte slice for `term` from disk."""
        if term not in self.postings_dict:
            return []

        start_pos, _, byte_len = self.postings_dict[term]
        self.index_file.seek(start_pos)
        raw_bytes = self.index_file.read(byte_len)
        return self.postings_encoding.decode(raw_bytes)