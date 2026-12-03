"""Product quantisation gives the same codebooks, codes and ADC scores whatever the BLAS thread count and the batch shape.

This is a guard (T040, issue #33), not the reproduction of a failure: on the machine where it was written (OpenBLAS 0.3.34,
Haswell kernels) every digest is already equal for 1 to 16 threads and for every batch size, which is what the test pins.
It cannot see a difference between CPUs or BLAS builds, only between thread counts and call shapes on this one; the other
half of the issue, that the matrix products come from BLAS, so their bits belong to the machine, is still open."""

import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from annex.config import PQConfig
from annex.index.pq import ProductQuantizer
from annex.types import Metric
from annex.util.math import l2_normalize

DIGEST_SCRIPT = textwrap.dedent(
    """
    import hashlib
    import numpy as np
    from annex.config import PQConfig
    from annex.index.pq import ProductQuantizer
    from annex.types import Metric
    from annex.util.math import l2_normalize

    rng = np.random.default_rng(5)
    centers = l2_normalize(rng.normal(size=(24, 64)).astype("float32"))
    data = l2_normalize(
        centers[rng.integers(0, 24, size=4000)] + rng.normal(scale=0.08, size=(4000, 64)).astype("float32")
    )
    pq = ProductQuantizer(64, PQConfig(subvectors=8, bits=8, train_iters=12), Metric.COSINE).train(data)
    codes = pq.encode(data)
    table, const = pq.distance_table(data[3])
    scores = pq.adc(table, const, codes)
    h = hashlib.sha256()
    for a in (pq.codebooks, codes, scores):
        h.update(np.ascontiguousarray(a).tobytes())
    print(h.hexdigest())
    """
)


def digest_with_threads(threads: int) -> str:
    env = {**os.environ}
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[var] = str(threads)
    out = subprocess.run(
        [sys.executable, "-c", DIGEST_SCRIPT],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    return out.stdout.strip()


def test_training_encoding_and_scores_do_not_depend_on_the_blas_thread_count():
    digests = {t: digest_with_threads(t) for t in (1, 2, 4, 8)}
    assert len(set(digests.values())) == 1, digests


@pytest.fixture(scope="module")
def trained():
    rng = np.random.default_rng(6)
    centers = l2_normalize(rng.normal(size=(16, 32)).astype("float32"))
    data = l2_normalize(
        centers[rng.integers(0, 16, size=3000)]
        + rng.normal(scale=0.08, size=(3000, 32)).astype("float32")
    )
    pq = ProductQuantizer(32, PQConfig(subvectors=4, bits=8, train_iters=10), Metric.COSINE).train(
        data
    )
    return pq, data


@pytest.mark.parametrize("batch", [1, 2, 3, 7, 16, 64, 1000])
def test_a_vector_gets_the_same_code_whatever_batch_it_is_encoded_in(trained, batch):
    pq, data = trained
    whole = pq.encode(data)
    pieces = [pq.encode(data[i : i + batch]) for i in range(0, len(data), batch)]
    assert np.array_equal(np.vstack(pieces), whole)


def test_adc_scores_do_not_depend_on_how_the_codes_are_blocked(trained):
    pq, data = trained
    codes = pq.encode(data)
    table, const = pq.distance_table(data[11])
    whole = pq.adc(table, const, codes)
    pieces = np.concatenate(
        [pq.adc(table, const, codes[i : i + 13]) for i in range(0, len(codes), 13)]
    )
    assert np.array_equal(pieces, whole)
