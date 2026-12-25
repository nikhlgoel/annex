import threading
from collections import Counter

import pytest

from annex.text import BM25Index, Tokenizer
from annex.text.tokenizer import stem


def test_tokenizer_lowercases_and_splits():
    assert Tokenizer(use_stemmer=False, stopwords=None).tokenize("Hello, World!") == [
        "hello",
        "world",
    ]


def test_tokenizer_removes_stopwords():
    assert "the" not in Tokenizer().tokenize("the cat sat on the mat")


def test_tokenizer_is_deterministic():
    tok = Tokenizer()
    assert tok.tokenize("Running quickly") == tok.tokenize("Running quickly")


def test_stemmer_conflates_forms():
    assert stem("running") == stem("runner")[: len(stem("running"))] or stem("running") == "runn"
    assert stem("studies") == "study"
    assert stem("cat") == "cat"


def test_empty_text_is_empty():
    assert Tokenizer().tokenize("") == []


@pytest.fixture
def index():
    idx = BM25Index()
    idx.add(0, "the quick brown fox jumps over the lazy dog")
    idx.add(1, "vector databases index embeddings for similarity search")
    idx.add(2, "approximate nearest neighbour search with graph indexes")
    idx.add(3, "a quick brown dog")
    return idx


def test_search_ranks_relevant_documents_first(index):
    top = index.search("quick brown dog", k=2)
    assert {key for key, _ in top} == {0, 3}
    assert top[0][1] >= top[1][1]


def test_rarer_terms_score_higher(index):
    assert index.idf("embedding") > index.idf("search")


def test_unknown_term_returns_nothing(index):
    assert index.search("quantum chromodynamics") == []


def test_remove_document(index):
    index.remove(3)
    assert 3 not in {key for key, _ in index.search("quick brown dog", k=5)}
    assert index.num_docs == 3


def test_reindex_replaces_old_content(index):
    index.add(1, "completely different subject matter")
    assert index.search("embeddings", k=5) == []
    assert index.search("subject", k=5)[0][0] == 1


def test_allow_predicate_filters(index):
    hits = index.search("search", k=5, allow=lambda key: key == 2)
    assert [key for key, _ in hits] == [2]


def test_stats(index):
    stats = index.stats()
    assert stats["docs"] == 4
    assert stats["terms"] > 0
    assert stats["avg_doc_len"] > 0


def test_empty_index_returns_nothing():
    assert BM25Index().search("anything") == []


# ---- the statistics beside a writer (limit L23) --------------------------------------------------


@pytest.mark.parametrize("change", ["add", "uncount", "remove"])
def test_idf_beside_a_writer_never_mixes_two_states(change):
    """``N`` and ``df`` used to be read while a writer was between changing one and the other."""
    index = BM25Index()
    for i in range(10):
        index.add(i, "alpha", group="a")
    inside, go_on = threading.Event(), threading.Event()

    def pause():
        inside.set()
        go_on.wait(0.5)  # (a reader that waits for this writer lets it time out)

    class Slow(Counter):
        def update(self, *args, **kwargs):
            pause()
            super().update(*args, **kwargs)

        def __setitem__(self, term, count):
            pause()
            super().__setitem__(term, count)

    for groups in (None, lambda g: g == "a"):
        before = index.idf("alpha", groups)
        if groups is None:
            index._df = Slow(index._df)
        else:
            index._df = Counter(index._df)
            index._group_df["a"] = Slow(index._group_df["a"])
        inside.clear()
        go_on.clear()
        n = index.num_docs
        args = (n, "alpha", "a") if change == "add" else (n - 1,)
        writer = threading.Thread(target=getattr(index, change), args=args)
        writer.start()
        assert inside.wait(10)
        seen = index.idf("alpha", groups)
        go_on.set()
        writer.join(10)
        after = index.idf("alpha", groups)
        assert before != after and seen in (before, after)


def test_idf_does_not_run_the_callers_predicate_under_its_lock():
    index = BM25Index()
    for i in range(5):
        index.add(i, "alpha", group="a")
    done = []

    def groups(name):
        writer = threading.Thread(target=lambda: (index.add(99, "beta", "a"), done.append(1)))
        writer.start()
        writer.join(10)
        return True

    before = index.idf("alpha")
    assert index.idf("alpha", groups) == before  # one state of the counters, taken before the write
    assert done
