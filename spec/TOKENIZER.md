# annex-tok-v2: the tokenizer, as a specification

ANNEX scores text with BM25, and a certificate (`claim: "exact_hybrid"`) says that a set of scores is correct. A claim like that can only be
checked by someone who splits text into the same words as the engine did. So the tokenizer is not "whatever Python's `re` and `str.lower` do
on this machine": it is the definition below, and anyone may implement it in any language. `annex-tok-v2` depends on no runtime's Unicode data.

The data is `tokenizer-v2.json` (generated once, from Unicode 16.0.0, by `tools/gen_tokenizer_tables.py`):

* `word_ranges`: inclusive `[first, last]` code point ranges of the **word characters**.
* `lower`: a map from a code point (as a decimal string) to the string that replaces it when lower-casing.

## Definition

Input: a string, a sequence of Unicode code points. Output: a list of tokens (strings).

1. **Lower-case.** Replace each code point `c` that is a key of `lower` by `lower[c]` (one code point at a time: no context rules, no
   locale; `U+03A3` always becomes `U+03C3`; `U+0130` becomes the two code points `U+0069 U+0307`). All other code points are unchanged.
2. **Split.** Take every maximal run of characters that are word characters, `_` (`U+005F`) or `'` (`U+0027`). Each run is a raw token.
   Every other character (spaces, punctuation, combining marks that are not in `word_ranges`) separates tokens and is dropped.
3. **Stop words.** Drop a raw token that is exactly one of: `a an and are as at be but by for from has have he her his i if in into is it its
   of on or she that the their them there these they this to was were will with you your`.
4. **Stem** each remaining token `t` (lengths are counted in code points):
   * if `len(t) <= 3`, the token is `t`;
   * otherwise try these suffixes in this order: `ational iveness fulness ousness ization ation ingly edly ing ies ied ess ers er ly es s`;
     for the first suffix `u` that `t` ends with and for which `len(t) - len(u) >= 3`, let `b` be `t` without `u`; the token is `b + "y"` if `u` is
     `ies` or `ied`, otherwise `b`; stop at that first suffix.
   * if no suffix applies, the token is `t`.

That is all. A raw token that is a stop word is dropped before stemming (so `"is"` is dropped, while `"ies"` survives, being too short to stem).

## Checking an implementation

`tokenizer-v2-vectors.json` lists strings and the tokens a correct implementation returns, built from the awkward corners (astral
letters with lower-case forms, `U+0130`, final sigma, combining marks, other scripts' digits, fullwidth forms, the apostrophe `U+2019`, which
is not `U+0027`). The Python reference in `src/annex/text/tokenizer.py`, the standard-library verifier `tools/verify_certificate.py` (which
carries the tables as a generated block) and `spec/tokenizer_v2.js` (Node.js, no dependencies) all pass them; `tests/test_tokenizer_v2.py`
runs all three on every change.

## Changing it

`annex-tok-v2` never changes. A newer Unicode, a different stem rule, other stop words: that is `annex-tok-v3`, with its own tables and
vectors, named in the certificates that use it.
