import math
from src.query_processing.candidate_generator import CandidateGenerator
from src.query_processing.candidate_scorer import CandidateScorer
from src.query_processing.edit_model import (
    Edit,
    EmpiricalEditProbabilityModel,
    UniformEditProbabilityModel,
)
from src.query_processing.language_model import LanguageModel


def _build_toy_lm(tmp_path):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "doc1.txt").write_text(
        "stanford information retrieval stanford university information retrieval"
    )
    (corpus_dir / "doc2.txt").write_text("the end of information retrieval")
    return LanguageModel(corpus_dir=str(corpus_dir), lambda_=0.1)


def test_language_model(tmp_path):
    lm = _build_toy_lm(tmp_path)
    assert lm.total_num_tokens == 12
    assert lm.unigram_counts["stanford"] == 2
    assert lm.bigram_counts[("information", "retrieval")] == 3
    assert lm.get_unigram_logp("nonexistent") == -float("inf")
    assert math.isfinite(lm.get_query_logp("stanford information retrieval"))


def test_uniform_edit_model():
    epm = UniformEditProbabilityModel(edit_prob=0.05)
    assert math.isclose(epm.get_edit_logp("cat", "cat"), math.log(0.95))
    assert math.isclose(epm.get_edit_logp("bat", "cat"), math.log(0.05))


def test_empirical_edit_model(tmp_path):
    train_file = tmp_path / "edit1s.txt"
    train_file.write_text(
        "ac\tac\n"
        "ca\tac\n"      # transposition
        "bat\tcat\n"    # substitution
        "ct\tcat\n"     # deletion
        "caat\tcat\n"   # insertion
    )
    epm = EmpiricalEditProbabilityModel(training_set_path=str(train_file))
    assert epm.get_edit("ca", "ac").edit_type == Edit.TRANSPOSITION
    assert epm.get_edit("bat", "cat").edit_type == Edit.SUBSTITUTION
    assert epm.get_edit("ct", "cat").edit_type == Edit.DELETION
    assert epm.get_edit("caat", "cat").edit_type == Edit.INSERTION
    assert math.isfinite(epm.get_edit_logp("bat", "cat"))


def test_candidate_generator_and_scorer(tmp_path):
    lm = _build_toy_lm(tmp_path)
    epm = UniformEditProbabilityModel(edit_prob=0.05)
    cg = CandidateGenerator(lm, epm)
    scorer = CandidateScorer(lm, cg, mu=1.0)

    assert cg.get_num_oov("stanfrd retrieval") == 1
    assert scorer.correct_spelling("stanfrd retrieval") == "stanford retrieval"
    assert scorer.correct_spelling("theend") == "the end"