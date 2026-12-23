"""An interrupt anywhere in ``Collection._rewriting`` leaves the rewrite bookkeeping as it found it (L54).

The bookkeeping is what tells a lock-free search that an erasure, rebuild or repair overlapped it. Left with a depth
above zero, later erasures would no longer move the epoch.
"""

from __future__ import annotations

import sys

import pytest

from annex import Database


def _interrupt_at(n, action):
    """Run ``action`` raising ``KeyboardInterrupt`` before the ``n``-th line executed inside ``_rewriting``; whether
    that line was reached."""
    seen = [0]

    def trace(frame, event, arg):
        if frame.f_code.co_name != "_rewriting":
            return None

        def line(frame, event, arg):
            if event == "line":
                if seen[0] == n:
                    seen[0] += 1
                    raise KeyboardInterrupt
                seen[0] += 1
            return line

        return line

    before = sys.gettrace()
    sys.settrace(trace)
    try:
        action()
    except KeyboardInterrupt:
        return True
    finally:
        sys.settrace(before)
    return False


@pytest.mark.parametrize("depth", [1, 2])
def test_an_interrupt_on_any_line_leaves_depth_zero_and_the_epoch_even_and_live(tmp_path, depth):
    with Database(tmp_path / "db") as db:
        col = db.create_collection("c", 2, index="flat", metric="l2")

        def rewrite(left=depth):
            with col._lock, col._rewriting():
                if left > 1:
                    rewrite(left - 1)

        n = 0
        while _interrupt_at(n, rewrite):
            assert col._rewrite_depth == 0, f"line event {n}: depth {col._rewrite_depth}"
            assert col._epoch % 2 == 0, f"line event {n}: epoch {col._epoch} left odd"
            before = col._epoch
            rewrite(1)
            assert col._epoch == before + 2, (
                f"line event {n}: a later rewrite no longer moves the epoch"
            )
            n += 1
        assert n >= 6  # the injection really walked the function
