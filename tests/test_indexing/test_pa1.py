from src.indexing.bsbi import BSBIIndex
from src.indexing.id_map import IdMap
from src.indexing.inverted_index import (
    InvertedIndexIterator,
    InvertedIndexMapper,
    InvertedIndexWriter,
)
from src.indexing.postings import CompressedPostings, UncompressedPostings
from src.retrieval.boolean_ops import sorted_intersect


def test_id_map():
    m = IdMap()
    assert m["apple"] == 0
    assert m["banana"] == 1
    assert m["apple"] == 0
    assert m[0] == "apple"
    assert m[1] == "banana"
    assert "apple" in m
    assert "cherry" not in m
    assert len(m) == 2  # `__contains__` must not insert


def test_postings_roundtrip():
    sample = [1, 5, 130, 1000, 100000]
    for enc in (UncompressedPostings, CompressedPostings):
        raw = enc.encode(sample)
        assert enc.decode(raw) == sample
    assert CompressedPostings.decode(CompressedPostings.encode([])) == []


def test_sorted_intersect():
    assert sorted_intersect([1, 2, 4, 8], [2, 3, 4, 9]) == [2, 4]
    assert sorted_intersect([], [1, 2]) == []
    assert sorted_intersect([1, 3], [2, 4]) == []


def test_inverted_index_io(tmp_path):
    out_dir = str(tmp_path)
    data = {0: [1, 3, 5], 1: [2, 4, 6, 100]}

    with InvertedIndexWriter("test", postings_encoding=CompressedPostings, directory=out_dir) as w:
        for term_id, postings in data.items():
            w.append(term_id, postings)

    with InvertedIndexIterator("test", postings_encoding=CompressedPostings, directory=out_dir) as it:
        assert dict(it) == data

    with InvertedIndexMapper("test", postings_encoding=CompressedPostings, directory=out_dir) as m:
        assert m[0] == [1, 3, 5]
        assert m[1] == [2, 4, 6, 100]
        assert m[999] == []


def test_bsbi_end_to_end(tmp_path):
    corpus = tmp_path / "corpus"
    b0 = corpus / "block_0"
    b1 = corpus / "block_1"
    b0.mkdir(parents=True)
    b1.mkdir(parents=True)

    (b0 / "d1.txt").write_text("stanford information retrieval")
    (b0 / "d2.txt").write_text("information systems")
    (b1 / "d3.txt").write_text("stanford retrieval engine")

    out_dir = str(tmp_path / "index")
    bsbi = BSBIIndex(str(corpus), out_dir, postings_encoding=CompressedPostings)
    bsbi.index()

    hits = bsbi.retrieve("stanford retrieval")
    assert len(hits) == 2
    assert any("d1.txt" in h for h in hits)
    assert any("d3.txt" in h for h in hits)
    assert bsbi.retrieve("nonexistentterm") == []