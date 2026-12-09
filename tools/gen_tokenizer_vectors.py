#!/usr/bin/env python3
"""Generate spec/tokenizer-v2-vectors.json: strings and the tokens the Python reference returns.

    python3 tools/gen_tokenizer_vectors.py

Deterministic (fixed seed). The vectors are what other implementations must reproduce (spec/TOKENIZER.md).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from annex.text import Tokenizer  # noqa: E402

HAND = [
    "",
    " ",
    "a",
    "The cat sat on the mat",
    "Hello, World! don't stop",
    "running graphs ies ied is as",
    "ational iveness ation",
    "İstanbul İİ",
    "ΑΣ ΣΑΣ Σ ΟΔΥΣΣΕΥΣ",
    "ǅ ǈ ǋ ǲ",
    "ß ẞ ŉ ǰ",
    "Ა Ბ ა",
    "𐐀𐐁 𐐨𐐩",
    "𝐀𝐁𝐂 𝐚𝐛𝐜",
    "日本語 한국어 ひらがな カタカナ",
    "٣٤٥ ² ½ ¾ Ⅷ ① ⑩",
    "ＦＵＬＬＷＩＤＴＨ ｆｕｌｌ",
    "x́ é कि अं",
    "naïve café Ünïcode",
    "don’t can't 'quoted' ''",
    "foo_bar _x_ __",
    "a1 A1 1a 007",
    "😀 emoji 👍🏽 text",
    "tab\there\nnewline\r\nend",
    "e-mail user@example.com http://x.y/z?q=1",
    "ﷺ ﬃ ﬁ ǆ",
    "ꭰꭱ Ꭰ",
    "ǈ ǉ",
    "ᾈ ᾀ ᾼ ᾳ",
    "ΐ ΰ",
    "\u0000a\u0001b\u007f",
    "ⅰⅱⅲ ⓐⓑ",
    "𞤀 𞤢",
    "ᲀ Ა",
    "ꞌ Ꞌ",
    "ʼn",
]

POOLS = [
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    "abcdefghij ABCDEFGHIJ      ,.;:!?-()",
    "àéîõüÀÉÎÕÜßÿŸœŒ",
    "αβγδεζηθικλμνξοπρσςτυφχψωΑΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ",
    "абвгдежзийклмнопрстуфхцчшщъыьэюяАБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ",
    "日本語中文字漢字한국어ひらがなカタカナ",
    "العربية٠١٢٣٤٥٦٧٨٩שלום",
    "हिन्दीिंः्",
    "̀́̂̃̇̈‍‌’‘'_",
    "😀👍🏽🎉\U0001f9ec",
    "𐐀𐐁𐐨𐐩𝐀𝐁𝐚𝐛𞤀𞤢𐲀𐳀",
    "İıǅǈǋǲᾈᾼΐΰẞﬃﬁ",
    "ＡＢＣａｂｃ０１２",
    "²³¹½¼¾Ⅷⅷ①⑩ⓐ",
    " \t\n\r  　",
]
WORDS = [
    "running",
    "graphs",
    "ies",
    "ied",
    "ational",
    "iveness",
    "fulness",
    "ousness",
    "ization",
    "ation",
    "ingly",
    "edly",
    "ing",
    "ess",
    "ers",
    "er",
    "ly",
    "es",
    "s",
    "the",
    "is",
    "an",
    "a",
    "IES",
    "Ation",
    "ὈΔΥΣΣΕΎΣ",
    "ΑΣ",
]


def main() -> int:
    rng = random.Random(8032)
    tok = Tokenizer()
    texts = list(HAND)
    for _ in range(1800):
        parts = []
        for _ in range(rng.randint(0, 14)):
            if rng.random() < 0.25:
                parts.append(rng.choice(WORDS))
            else:
                pool = rng.choice(POOLS)
                parts.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 8))))
        texts.append(rng.choice(["", " ", "-"]).join(parts))
    cases = [{"text": t, "tokens": tok.tokenize(t)} for t in texts]
    out = ROOT / "spec" / "tokenizer-v2-vectors.json"
    out.write_text(
        json.dumps(cases, ensure_ascii=True, separators=(",", ":")) + "\n", encoding="ascii"
    )
    print(f"{len(cases)} vectors, {sum(len(c['tokens']) for c in cases)} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
