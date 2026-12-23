"""annex-tok-v2: one definition, four implementations (the engine, the stdlib verifier, JavaScript, and a loop written straight from
the specification), checked against shared vectors; and certificates over non-ASCII text."""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from annex import Database
from annex.text import Tokenizer, tables_v2

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "spec"
TOOL = ROOT / "tools" / "verify_certificate.py"
VECTORS = json.loads((SPEC / "tokenizer-v2-vectors.json").read_text(encoding="ascii"))
TABLES = json.loads((SPEC / "tokenizer-v2.json").read_text(encoding="ascii"))


def _tool():
    spec = importlib.util.spec_from_file_location("verify_certificate_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TOOL_MOD = _tool()

STOP = set(
    "a an and are as at be but by for from has have he her his i if in into is it its of on or she that the their them there these they this to was were will with you your".split()  # noqa: SIM905
)
SUFFIXES = "ational iveness fulness ousness ization ation ingly edly ing ies ied ess ers er ly es s".split()  # noqa: SIM905


def spec_reference(text: str) -> list[str]:
    """The specification, read literally: loops and dictionaries, no regular expression, no str.translate, no str.lower."""
    word = set()
    for lo, hi in TABLES["word_ranges"]:
        word.update(range(lo, hi + 1))
    word.update((ord("_"), ord("'")))
    lower = {int(k): v for k, v in TABLES["lower"].items()}
    low = "".join(lower.get(ord(c), c) for c in text)
    tokens, run = [], []
    for c in low + "\x00":  # a sentinel that is not a word character ends the last run
        if ord(c) in word and c != "\x00":
            run.append(c)
        else:
            if run:
                tokens.append("".join(run))
            run = []
    out = []
    for t in tokens:
        if t in STOP:
            continue
        if len(t) > 3:
            for u in SUFFIXES:
                if t.endswith(u) and len(t) - len(u) >= 3:
                    t = t[: -len(u)] + ("y" if u in ("ies", "ied") else "")
                    break
        out.append(t)
    return out


def test_the_vectors_cover_the_awkward_corners():
    assert len(VECTORS) > 1500
    texts = "".join(c["text"] for c in VECTORS)
    for needle in ("İ", "Σ", "𐐀", "𝐀", "٣", "’", "́", "😀", "Ａ", "ǅ"):
        assert needle in texts, needle


def test_the_engine_reproduces_every_vector():
    tok = Tokenizer()
    bad = [c for c in VECTORS if tok.tokenize(c["text"]) != c["tokens"]]
    assert not bad, bad[:3]


def test_the_standalone_verifier_reproduces_every_vector():
    bad = [c for c in VECTORS if TOOL_MOD.tokenize(c["text"]) != c["tokens"]]
    assert not bad, bad[:3]


def test_a_loop_written_from_the_specification_reproduces_every_vector():
    bad = [c for c in VECTORS if spec_reference(c["text"]) != c["tokens"]]
    assert not bad, bad[:3]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_reproduces_every_vector():
    out = subprocess.run(
        ["node", str(SPEC / "tokenizer_v2.js")], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stdout + out.stderr
    assert f"{len(VECTORS)} of {len(VECTORS)} vectors agree" in out.stdout


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_disagrees_when_a_table_entry_is_wrong(tmp_path):
    """The check can fail: a JavaScript copy whose table lacks the lower-case mapping of U+0130 must be caught."""
    mutated = copy.deepcopy(TABLES)
    del mutated["lower"][str(0x130)]
    (tmp_path / "tokenizer-v2.json").write_text(json.dumps(mutated), encoding="utf-8")
    (tmp_path / "tokenizer_v2.js").write_text(
        (SPEC / "tokenizer_v2.js").read_text(encoding="utf-8"), encoding="utf-8"
    )
    out = subprocess.run(
        ["node", str(tmp_path / "tokenizer_v2.js"), str(SPEC / "tokenizer-v2-vectors.json")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert out.returncode == 1 and "MISMATCH" in out.stdout


@pytest.mark.parametrize("seed", range(8))
def test_random_strings_agree_across_all_python_implementations(seed):
    rng = random.Random(seed)
    tok = Tokenizer()
    pool = [chr(c) for c in range(0x20, 0x250)] + list("ΣσςİıΑΩαω日本語٣٤ǅǈ𐐀𐐨𝐀😀́‍’_'") + [" "] * 40
    for _ in range(400):
        s = "".join(rng.choice(pool) for _ in range(rng.randint(0, 30)))
        want = spec_reference(s)
        assert tok.tokenize(s) == want == TOOL_MOD.tokenize(s), repr(s)


def test_all_copies_of_the_tables_are_the_same():
    ranges = [list(r) for r in tables_v2.WORD_RANGES]
    lower = {str(k): v for k, v in tables_v2.LOWER.items()}
    assert ranges == TABLES["word_ranges"] and lower == TABLES["lower"]
    assert [list(r) for r in TOOL_MOD.WORD_RANGES] == ranges
    assert {str(k): v for k, v in TOOL_MOD.LOWER.items()} == lower
    assert tables_v2.UNICODE_VERSION == TABLES["unicode"] == TOOL_MOD.UNICODE_VERSION == "16.0.0"


@pytest.mark.skipif(
    unicodedata.unidata_version != "16.0.0", reason="the tables are pinned to Unicode 16.0.0"
)
def test_the_tables_are_what_unicode_16_says():
    word = set()
    for lo, hi in tables_v2.WORD_RANGES:
        word.update(range(lo, hi + 1))
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            assert cp not in word
            continue
        c = chr(cp)
        assert (cp in word) == c.isalnum(), hex(cp)
        assert tables_v2.LOWER.get(cp, c) == c.lower(), hex(cp)


def test_the_definition_does_not_use_the_runtimes_unicode():
    """The source of the tokenizer contains no ``\\w`` class and no ``str.lower`` call: both would tie it to the Python that runs it."""
    for path in (ROOT / "src/annex/text/tokenizer.py", TOOL):
        code = "\n".join(
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if not line.lstrip().startswith(("#", '"""', "*")) and "``" not in line
        )
        assert r"[\w" not in code and "re.UNICODE" not in code, path
    # str.lower() appears in the engine only on the ASCII path, where it is the same in every runtime
    engine = (ROOT / "src/annex/text/tokenizer.py").read_text(encoding="utf-8")
    assert engine.count("text.lower()") == 1 and "if text.isascii():" in engine
    assert "text.lower()" not in TOOL.read_text(encoding="utf-8")


def test_final_sigma_and_dotted_i_are_defined_not_inherited():
    tok = Tokenizer()
    assert tok.tokenize("ΑΣ") == [
        "ασ"
    ]  # Python's own str.lower would give "ας"; the definition has no context rule
    assert tok.tokenize("İstanbul") == [
        "stanbul"
    ]  # i + U+0307, where "i" is a stop word and U+0307 separates


# ---- end to end: certificates over non-ASCII text -----------------------------------------------------------

TEXTS = [
    "ΟΔΥΣΣΕΥΣ returns home ΑΣ always",
    "İstanbul naïve café ǅungla",
    "日本語 と ひらがな 検索",
    "٣٤٥ numbers ² ½ and Ａｌｌ fullwidth",
    "𐐀𐐁 deseret 𝐀𝐁 math running graphs",
    "plain english text about graphs and indexes",
]


@pytest.fixture
def world(tmp_path):
    db = Database(tmp_path / "db")
    c = db.create_collection("c", 4, metric="l2", index="flat")
    rng = np.random.default_rng(1)
    for i, t in enumerate(TEXTS * 4):
        c.upsert(f"d{i}", rng.standard_normal(4).astype(np.float32), {}, text=t + f" w{i % 5}")
    yield c, rng.standard_normal(4).astype(np.float32), tmp_path
    db.close()


@pytest.mark.parametrize(
    "query",
    [
        "ΑΣ",
        "ΟΔΥΣΣΕΥΣ home",
        "İstanbul café",
        "日本語 検索",
        "٣٤٥ fullwidth",
        "𐐀𐐁 deseret",
        "graphs running",
    ],
)
def test_certificates_over_non_ascii_text_verify_in_the_library_and_the_standalone_tool(
    world, query
):
    c, q, tmp = world
    for vec in (None, q):
        res = c.search(vec, text=query, k=5, certify=True)
        assert res.hits, (
            query
        )  # the query finds something: index time and query time tokenize alike
        assert res.certificate["lexical"]["tokenizer"] == "annex-tok-v2"
        report = c.verify(res.certificate, vec)
        assert report["ok"], [x for x in report["checks"] if not x[1]]
        (tmp / "b.json").write_text(json.dumps(c.export_proof_bundle(res.certificate, vec)))
        out = subprocess.run(
            [sys.executable, "-I", str(TOOL), str(tmp / "b.json")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert out.returncode == 0 and "VERIFIED" in out.stdout, out.stdout


def test_a_certificate_naming_another_tokenizer_is_refused(world):
    c, q, _ = world
    cert = c.search(q, text="graphs", k=3, certify=True).certificate
    for label in ("annex-tok-v1", "annex-tok-v3", "", None):
        bad = copy.deepcopy(cert)
        bad["lexical"]["tokenizer"] = label
        assert c.verify(bad, q)["ok"] is False, label


@pytest.mark.parametrize("seed", range(4))
def test_the_ascii_fast_path_is_the_definition(seed):
    """Every ASCII string tried (all 128 characters, punctuation and control characters included) tokenizes as the specification says."""
    rng = random.Random(seed)
    tok = Tokenizer()
    pool = [chr(c) for c in range(128)] + list("abcdefgh ABCDEFGH  '_-,.0123") * 6
    words = ["running", "IES", "ational", "the", "Is", "graphs", "e-mail", "don't"]
    for _ in range(1500):
        s = " ".join(
            rng.choice(words)
            if rng.random() < 0.3
            else "".join(rng.choice(pool) for _ in range(rng.randint(0, 9)))
            for _ in range(rng.randint(0, 8))
        )
        assert s.isascii() and tok.tokenize(s) == spec_reference(s) == TOOL_MOD.tokenize(s), repr(s)
    # and with lower-casing switched off, the ASCII path keeps case
    raw = Tokenizer(lowercase=False, use_stemmer=False, stopwords=None)
    assert raw.tokenize("Hello World_1 don't") == ["Hello", "World_1", "don't"]
