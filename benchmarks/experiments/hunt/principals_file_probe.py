# ruff: noqa
import json, tempfile, pathlib
from annex.authority import Authority, hash_key
tmp = pathlib.Path(tempfile.mkdtemp())
h = hash_key("k1")
def load(text):
    p = tmp / "p.json"; p.write_text(text)
    try:
        a = Authority.load(p); return "loaded " + ", ".join(f"{x.id}(admin={x.admin})" for x in a.principals())
    except Exception as e:  # noqa
        return f"{type(e).__name__}: {str(e)[:80]}"
print("duplicate JSON key admin false then true :", load('{"principals":[{"id":"a","key_sha256":"%s","admin":false,"admin":true}]}' % h))
print("duplicate key in the id                    :", load('{"principals":[{"id":"a","id":"root","key_sha256":"%s"}]}' % h))
print("same digest in two cases                   :", load('{"principals":[{"id":"a","key_sha256":"%s"},{"id":"b","key_sha256":"%s","admin":true}]}' % (h, h.upper())))
print("uppercase digest alone                     :", load('{"principals":[{"id":"a","key_sha256":"%s"}]}' % h.upper()))
a = Authority.load(tmp / "p.json") if False else None
print("NaN / huge numbers in limits               :", load('{"principals":[{"id":"a","key_sha256":"%s","limits":{"max_k":NaN}}]}' % h))
print("trailing garbage                           :", load('{"principals":[{"id":"a","key_sha256":"%s"}]} xx' % h))
print("BOM at start                               :", load('﻿{"principals":[{"id":"a","key_sha256":"%s"}]}' % h))
print("deep nesting                               :", load('{"principals":' + '[' * 100000))
# the case-folded duplicate really authenticates ambiguously?
try:
    from annex.authority import Principal
    au = Authority([(Principal("a"), h), (Principal("b", admin=True), h.upper())])
    print("constructed with the same key twice (cases) -> authenticates as:", au.authenticate("k1").id)
except Exception as e:
    print("constructor refused:", e)
