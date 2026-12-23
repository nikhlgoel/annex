# S5 prototype: lossless 8-bit skip in the layer-0 beam search (limit L43)

Status: prototype behind the cargo feature `s5` (off by default). Code: `src/lvq8.rs` (code, query preparation, bound),
`src/lvq8_search.rs` (the search; a child module of `graph`, declared at the end of `src/graph.rs`). Outcome and
numbers: `benchmarks/experiments/s5/RESULTS.md`.

## What it does

`search_layer_core` (layer 0) computes the canonical f64 distance to every unvisited neighbour of an expanded node and
then rejects the neighbour if the result set is full and `dd >= worst`. The variant `search_layer_core_lvq8` first asks
an 8-bit copy of the rows whether the canonical distance is *certainly* `>= worst`; if so, the neighbour is dropped
before the gather: no float32 row is read and no canonical distance is computed for it. It must, and does, return the
same `(distance, key)` list bit for bit, with the same heap order, the same filter-callback calls and the same
`distance_calls`.

## Why dropping is a no-op (the search argument, S)

The skip is only tried when an expansion **starts** with `results.len() >= ef` and `results` non-empty (`ef = 0` is
excluded: its worst would be `+inf`). Let `worst0` be the largest result distance at that moment.

* During the expansion the set stays full: an accepted neighbour is pushed and the largest popped (size stays `ef`); a
  neighbour refused by the filter is pushed only to `candidates`. So `worst` never grows: `worst_t <= worst0`.
* A dropped neighbour has `canonical >= worst0 >= worst_t` at the time the original loop would look at it, with the set
  full, so the original loop executes `continue` for it: it is not pushed anywhere and `allow` is not consulted (the
  filter is only called after the rejection test).
* Visited marks are set for all fresh neighbours before the gather, in both versions.
* The survivors keep their relative order, and `canon_gather` gives each row the same bits whatever the batch it is in
  (each AVX2 lane / scalar lane is its own strictly sequential chain; `core.rs` tests this).

So the original loop over `fresh` and the new loop over `fresh` minus the dropped keys perform the same state changes in
the same order. While the set is not full nothing is skipped (about 8-10 % of evaluations on the benchmark data).

Implementation of the skip pass (mode `SKIP`): prefetch the code row and the four f64 of every fresh neighbour, then
decide each skip and compact `fresh` without a data-dependent branch (`fresh[len] = n; len += !skip`), then gather the
survivors. Two more modes exist for the benchmark only (`#[cfg(test)]`): `SKIP_NAIVE` (the first version: `retain`, no
prefetch; same results, slower) and `BOUND_ONLY` (decide and count, gather everything; isolates the cost of the bound).
The differential tests check that all three modes return the same list and make the same decisions.

`distance_calls` still counts every fresh neighbour, skipped or not. It is the algorithm's count, defined by the Python
specification (`annex.index.hnsw` adds `len(keys)` per expansion) and compared by the Python/Rust differential tests
(`tests/test_native_graph.py`, `tests/test_batch_build.py`); a skip is an implementation shortcut that decides the same
comparison, so it does not change the count. Skipped evaluations are reported separately (`SkipStats::skipped`).

## The code of a row (B)

For a row `x` (f32, `d` values, all finite):

* `lo = min x_i`, `hi = max x_i` (exact in f64), `range = hi - lo`.
* `step` = the smallest power of two with `254 * step >= range` (if `range = 0`: the f32 spacing at `lo`, a power of
  two dividing `lo`; or 1 for a zero row).
* `L = floor(lo / step)` (`lo / step` is exact: division by a power of two inside the normal range). Rows with
  `|L| > 2^52` are marked unusable (never observed; see "special values").
* `c_i = clamp(round(x_i / step - L), 0, 255)`.
* **B1, exact reconstruction.** `x_hat_i = step * (L + c_i)`: `L + c_i` is an integer below `2^53`, exact in f64, and a
  power of two times it is exact (no overflow, no underflow: `2^-157 <= step <= 2^122` for finite f32 rows). So
  `x_hat` is a real vector known exactly, and `a = step * L` is exact, with `x_hat_i = a + step * c_i`. The rounding in
  computing `c_i` affects only the quality of the code, never soundness: everything below is measured from the actual
  `c_i`.
* **B2, eps.** `e2 = sum (x_i - x_hat_i)^2` in f64 sequentially. Per term: one rounded subtraction and one rounded
  square, `term_c >= e_i^2 (1-u)^3`; then `d - 1` additions of non-negative terms. Hence
  `||x - x_hat||^2 <= e2 / (1-u)^(d+2)`, and `eps = next_up(sqrt(inflate(e2, d+2)))`. No underflow: a nonzero `e_i`
  is a multiple of `min(step, 2^-149) >= 2^-157`, so `e_i^2 >= 2^-314` is normal.
* **B3 (L2).** `aux = deflate(r0, d) <= ||x_hat||^2`, where `r0 = sum x_hat_i^2` sequentially (each square rounded once,
  `d - 1` additions: `r0 <= ||x_hat||^2 (1+u)^d`, and `1/(1+u) >= 1-u`).
* **B4 (cosine, dot).** `aux = next_up(sqrt(inflate(x2, d))) >= ||x||_2`, `x2 = sum x_i^2` (squares of f32 exact in f64).

Storage: `d` bytes of code plus four f64 (`a, step, eps, aux`) = `d + 32` bytes per row (160 at 128-d, 416 at 384-d,
against 512 and 1536 for the float32 row).

### Lemma R (directed helpers)

`u = 2^-53`. For a computed `v >= 0`:

* `inflate(v, k) = next_up(v * (1 + (k+1) 2^-52)) >= v / (1-u)^k`. Proof: `fl(v f) >= v f (1-u)` when the product is
  normal, and `next_up` covers a subnormal result (absolute error below one subnormal spacing);
  `(1 + 2(k+1)u)(1-u) >= 1 + 2ku >= 1/(1-u)^k` for `2(k+1)u <= 1` and `ku <= 1/2`. The factor `1 + (k+1) 2^-52` is
  exactly representable.
* `deflate(v, k) = next_down(v * (1 - (k+1) 2^-52)) <= v (1-u)^k`, symmetrically (`(1 - 2(k+1)u)(1+u) <= 1 - ku <= (1-u)^k`).
* For any real `y` and `r = RN(y)`: `next_up(r) >= y` and `next_down(r) <= y` (true at every magnitude, including
  subnormals and at powers of two). `RN` is monotone: `y1 <= y2 => RN(y1) <= RN(y2)`.

## The query (Q)

* **Q1.** `K = min(32767, floor((2^31 - 1) / (255 d)))`; `s` = a power of two with `max|q_i| <= K s`; `k_i =
  clamp(round(q_i / s), -K, K)` (`q_i / s` is exact). A query with a non-finite value, `d = 0` or `K < 1` switches the
  skip off for that query.
* **Q2, exact integer dot product.** `KC = sum k_i c_i`. `|KC| <= d K 255 < 2^31`, so the true sum fits an i32; the
  code adds in wrapping i32 arithmetic, which is associative, so **every summation order** (scalar, or AVX2 `vpmaddwd`
  with per-lane sums: each `vpmaddwd` pair is at most `2 * 32767 * 255 < 2^31`, no overflow inside the instruction)
  gives exactly `KC`. A test checks scalar and AVX2 against an i64 reference at `|k_i| = K`, `c_i = 255`, `d` up to 8191.
* **Q3.** `r_i = q_i - s k_i` (`s k_i` exact; one rounding, which keeps the sign). Because `0 <= c_i <= 255`,
  `r . c <= 255 * sum max(r_i, 0)`. `c3 = next_up(255 * inflate(rp, d)) >= 255 * sum max(r_i, 0)` with `rp` the
  computed sum.
* **Q4.** `sq = sum q_i` (sequential f64, terms exact): `|sum q_i - sq| <= gamma_(d-1) sum |q_i|`, and
  `esq = next_up(inflate(a1, d) * d 2^-52)` bounds it (`gamma_(d-1) <= d 2^-52` while `d u <= 1/8`, enforced).
* **Q5.** `q2_lo = deflate(q2, d) <= ||q||^2`; `nq = next_up(sqrt(inflate(q2, d))) >= ||q||_2`;
  `gnq = next_up(nq * d 2^-52) >= gamma_(d-1) ||q||_2`.

## The bound (E, L, T, D)

Identity (exact reals): `q . x_hat = a * sum q_i + step * (q . c)` and `q . c = s * KC + r . c`. Hence

`q . x_hat <= U := a*sq + (step*s)*KC + |a|*esq + step*c3`  (four terms t1..t4).

**E, evaluating U in f64.** `t2` is exact (power of two times an integer below `2^31`); the others are one rounded
product each; then three additions in a fixed order (scalar code, no reassociation). With `t^` the computed terms:
`|fl(sum) - U| <= gamma_3 sum|t^| + sum|t^ - t| <= 5u sum|t^| (1+O(u)) + 4 eta` (`eta = 2^-1075`, a product's
worst underflow loss). The code adds `fl(fl(mag * KAPPA) + TAU)` with `mag = fl(sum |t^|)` (`mag >= (1-u)^3 sum|t^|`),
`KAPPA = 128u`, `TAU = 1e-300`, which is at least `127u sum|t^| + TAU/2`, more than enough; then `next_up` of the
rounded sum. Result: a float `v >= q . x_hat`. For cosine and dot two more non-negative terms are added (`t5 =
eps*nq`, `t6 = aux*gnq`), five additions, same allowance (needs `<= 7u`).

**D, cosine and dot.** Canonical raw dot `P^ = fl_seq(sum x_i q_i)`; products of f32 are exact in f64 and nonzero
partial sums are multiples of `2^-298` (never subnormal), so `P^ <= q.x + gamma_(d-1) sum|x_i q_i|`. Cauchy-Schwarz:
`q.x <= q.x_hat + ||q|| ||x - x_hat|| <= q.x_hat + nq*eps`, and `sum|x_i q_i| <= ||x|| ||q|| <= aux*nq`, so
`P^ <= v`. Dot: the canonical distance is `-P^ >= -v`. Cosine: it is `fl(1 - P^)`, and by monotonicity of rounding
`fl(1 - P^) >= fl(1 - v)`, which is exactly what the code computes. Skip iff that value `>= worst`.

**L, L2.** `||q - x_hat||^2 = ||q||^2 + ||x_hat||^2 - 2 q.x_hat >= B := q2_lo + aux - 2v` (exact reals). The code
computes `A_c = fl(fl(q2_lo + aux) - 2v)` (`2v` exact), whose error is at most `2.01u (base + 2|v|)`; it subtracts
`fl(fl(mag2 * KAPPA) + TAU)` with `mag2 = fl(base + 2|v|)` and takes `next_down`: `a_low <= ||q - x_hat||^2`.

**T, L2 threshold.** The canonical L2 sum satisfies `D >= (1-u)^(d+2) T >= F T`, `T = ||q - x||^2` exact,
`F = 1 - (d+3) 2^-52` (exact in f64): per term one rounded subtraction (the difference of two f32 widened to f64 is not
always exact) and one rounded square, then `d - 1` additions of non-negative terms; nonzero terms are at least
`2^-298` (differences of f32 are multiples of `2^-149`), so there is no underflow, and `T <= d (2^129)^2` cannot
overflow. Per expansion `w = next_up(sqrt(next_up(worst / F))) >= sqrt(worst / F)`; per row
`need = next_up(t*t)`, `t = next_up(eps + w)`. If `a_low >= need` then `||q - x_hat|| >= eps + w`, so by the triangle
inequality `||q - x|| >= ||q - x_hat|| - ||x - x_hat|| >= w`, `T >= worst / F` and `D >= F T >= worst`. A negative or
non-finite `worst` switches the skip off (canonical L2 is never negative).

**The comparison is `>=`.** A tie at exactly `worst` is a rejection in the original (`dd >= worst`) and the bound
proves `D >= worst`, so ties are handled by the same inequality; nothing needs to be strict.

## Summation order of SIMD

* The integer part `KC` is exact in any order (Q2).
* The float parts of the bound are scalar, in a fixed order, a handful of operations per candidate; their error is
  bounded term by term (E, L), so even a reordering would be covered (the `gamma_3`/`gamma_5` bound holds for any order
  of a sum of that many terms).
* The canonical side is the sequential sum by definition; its AVX2 form computes the same bits. The bound uses the
  error of that sequential sum (`gamma` per term position, at most `d - 1` additions), which is also an upper bound for
  any other order.

## Special values and edge cases

* **NaN / infinity.** A row with a non-finite value gets `eps = +inf` (and `aux = +inf` for cosine/dot): the L2 test
  becomes `a_low >= inf` (false; `a_low` is finite or `-inf`), and the cosine/dot `v` becomes `+inf` or NaN (false).
  A non-finite query switches the skip off. Every test is written `bound >= worst`, false on NaN. The engine validates
  inputs as finite anyway.

  **Correction after the independent review (Opus 5.5).** "A bad row never skips" is not enough: argument S (once the
  result set is full, `worst` never grows) assumes every distance is a number. A NaN distance from a row that is
  evaluated, not skipped, is pushed into the result set (`NaN >= worst` is false), the pop then removes a finite maximum
  and `worst` becomes NaN; every later neighbour passes `dd >= NaN == false`, including ones the skip had rightly dropped
  against the earlier worst, so the result differs from the plain search (reproducer: L2, d = 1, q = [-7], rows
  [6, -8, NaN, -5], ef = 1; plain `[(4.0, 3)]`, skipping `[(NaN, 2)]`). Cosine and dot can reach it from an infinity
  alone (inf * 0). Fix: `Lvq8::build` records whether every value is finite, and `skip` is false for every row of a
  matrix that is not. For finite inputs the canonical distance is finite (L2 at most d * 2^258), so S holds. Tests:
  `a_nan_row_anywhere_switches_the_skip_off_for_the_whole_matrix`,
  `an_infinite_row_switches_the_skip_off_for_every_metric`.
* **Denormals.** f32 subnormals are handled: step and every intermediate stay in the f64 normal range (B1, B2), and the
  directed helpers are valid for subnormal results (lemma R). The adversarial tests include rows of f32 subnormals.
* **Zero vectors.** Zero row: `step = 1`, `L = 0`, codes 0, `eps = 0`. Zero query: `k = 0`, `r = 0`, `nq = 0`; for dot
  and cosine `v = TAU`-sized, so a zero query only skips against a worst below `-TAU` (never, since all its distances
  are `-0.0`/`1.0`); sound, rarely useful.
* **Constant rows** (`hi = lo`, step would be 0): `step` = the f32 spacing at `lo`, so `lo / step` is an integer and
  `eps = 0` (up to the directed `next_up`, about `1e-162`).
* **Duplicate rows / many equal distances / ties at worst:** the argument above needs no strictness; tested.
* **dim = 1:** all constants are valid for `d = 1` (`gamma_0 = 0`, `F = 1 - 4 * 2^-52`); tested.
* **Huge / tiny magnitudes:** f32 inputs keep every f64 quantity finite and normal (squares of differences up to
  `2^258`, products down to `2^-321`). Rows with a value near `1e30` next to values near `1e-30`, rows of size `1e18`,
  `1e-20` and subnormals are in the tests.
* **eps larger than the gap to worst** (one huge coordinate in a row of small ones): the bound is then weak, the row is
  simply not skipped; tested for soundness.

## Tests (cargo test --features s5)

* `lvq8::tests::the_bound_never_skips_a_row_the_search_would_accept`: for every (row, query) pair from adversarial
  generators (plain, zero, constant, last-ulp, huge dynamic range, 1e18, f32 subnormal, grid rows with `eps = 0`,
  one-outlier rows, 1e-20, negative grid, coarse values with ties) at d = 1, 2, 3, 7, 16, 33, 128, all three metrics,
  queries = each row, each row one ulp up, random at five scales, grid queries with `r = 0`, the zero query: the skip at
  `worst = next_up(canonical)` (the smallest worst at which the search would accept the row) never fires. 126,000 pairs.
* `without_the_rounding_margin_the_bound_is_unsound_on_this_data`: with every allowance off (`Margins::NONE`: no
  gamma factors, `KAPPA = TAU = 0`, no directed rounding), the same generators produce unsound skips (8,075 of 126,000).
* `shrinking_the_allowances_is_caught`: with the gamma factors off and `KAPPA` shrunk from `128u` to `8u` (24 unsound),
  or to 0 with directed rounding kept (128 unsound), the generators catch it.
* Not caught: removing only the gamma factors (KAPPA = 128u then covers everything on this data) or only KAPPA/TAU (the
  gamma factors, which are loose, then cover the per-candidate rounding). The proof needs both; the data cannot
  separate them. `explore_margins` (ignored) prints the whole grid; the result is recorded in RESULTS.md.
* Demonstration that the main soundness test fails without the margin: `Margins::FULL` was temporarily edited to the
  values of `Margins::NONE` and the test failed (see RESULTS.md for the output), then restored.
* `graph::lvq8_search::tests::*`: differential tests of the whole search (`Graph::search` vs `Graph::search_lvq8`:
  same `(key, f64 bits)` lists and the same `distance_calls`) and of the cores directly (same list in heap order, same
  count, same sequence of filter-callback calls), for L2/cosine/dot, d = 1, 3, 16, 33, 128, ef = 1, 2, 5, 10, 32, 64,
  128, filters All / Mask / Callback, with and without `skip_deleted`, deleted keys, several entry points, on clustered
  data and on awkward data (duplicates, constant rows, last-ulp neighbours, grid rows, huge dynamic range, one-outlier
  rows, coarse values); they assert that the skip actually happens (at least 10 % of evaluations on clustered data).
  Plus ties at exactly worst (every row at the same distance) and refusal of a mismatched code.

## What production integration would need

* Maintain the code under `add` / `add_batch` (encode the new rows), erase/purge (zero the code row; `deleted` already
  excludes it from results, but erasure must also shred the 8-bit copy: it is a lossy copy of the vector), overwrite,
  rebuild, compaction, and save/load (a new segment file with its own checksum; versioned format).
* Expose it through `lib.rs` (a flag or a separate method), decide whether ACORN (`search_layer_filtered`) gets the same
  skip (same argument applies) and the upper-layer greedy descent (a different rejection rule: `d < best`).
* Memory: `d + 32` bytes per row in addition to the float32 rows (the four f64 could be packed: `step` as an exponent
  byte, `eps`/`aux` as f32 rounded outward, `a` as an i64 `L`).
* A Python-side oracle is not needed for correctness (the results are identical by construction and by test), but the
  Python differential suite should run once with the skip on.
* Only worth doing if it is faster. Measured (RESULTS.md): +26-31 % at ef 64 on 384-d cosine embeddings, only +6-9 %
  on 128-d L2 data (in or out of L3); the bound pass costs about 0.5-0.7 of an exact distance per candidate.
