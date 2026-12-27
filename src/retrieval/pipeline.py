from src.indexing.bsbi import BSBIIndex
from src.indexing.postings import CompressedPostings
from src.query_processing.candidate_generator import CandidateGenerator
from src.query_processing.candidate_scorer import CandidateScorer
from src.query_processing.edit_model import (
    EmpiricalEditProbabilityModel,
    UniformEditProbabilityModel,
)
from src.query_processing.language_model import LanguageModel
from src.ranking.idf import Idf


class SearchPipeline:
    """Orchestrates query spell-correction, BSBI retrieval, and IDF metadata."""

    def __init__(
        self,
        data_dir="data/pa1-data",
        index_dir="data/output_compressed",
        lm_corpus_dir="data/pa2-data/corpus",
        edit_model_type="uniform",
        edit_training_path="data/pa2-data/training_set/edit1s.txt",
        lambda_=0.1,
        mu=1.0,
        edit_prob=0.05,
        postings_encoding=CompressedPostings,
    ):
        # Load compressed BSBI index metadata
        self.bsbi = BSBIIndex(
            data_dir=data_dir,
            output_dir=index_dir,
            postings_encoding=postings_encoding,
        )
        self.bsbi.load()

        # Load language model & noisy-channel spelling corrector
        self.lm = LanguageModel(corpus_dir=lm_corpus_dir, lambda_=lambda_)
        if edit_model_type == "empirical":
            self.epm = EmpiricalEditProbabilityModel(
                training_set_path=edit_training_path
            )
        else:
            self.epm = UniformEditProbabilityModel(edit_prob=edit_prob)

        self.cg = CandidateGenerator(self.lm, self.epm)
        self.spell_checker = CandidateScorer(self.lm, self.cg, mu=mu)

        # Load IDF statistics from the built index
        self.idf = Idf(index_dir=index_dir, index_name=self.bsbi.index_name)

    def search(self, query, spellcheck=True, top_k=10):
        """Runs a query end-to-end.

        Returns:
            tuple[list[dict], str]: (top_k result dicts, corrected_query)
        """
        raw = query.strip().lower()
        if not raw:
            return [], raw

        corrected_query = (
            self.spell_checker.correct_spelling(raw) if spellcheck else raw
        )
        matched_paths = self.bsbi.retrieve(corrected_query)

        results = [
            {"rank": rank, "document": doc_path}
            for rank, doc_path in enumerate(matched_paths[:top_k], start=1)
        ]
        return results, corrected_query