"""The signing key file: created atomically, never read through a symlink, owner checked (L39, T104)."""

from __future__ import annotations

import os
import sys
import threading

import pytest

from annex.errors import ConfigError
from annex.signing import load_or_create


def test_servers_creating_the_key_at_once_all_get_the_same_key(tmp_path):
    path = tmp_path / "key"
    barrier = threading.Barrier(8)
    keys: list[str] = []
    errors: list[BaseException] = []

    def go():
        barrier.wait()
        try:
            keys.append(load_or_create(path).public_hex)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert len(set(keys)) == 1 and len(keys) == 8
    assert not [
        p for p in tmp_path.iterdir() if p.name != "key"
    ]  # no temporary file is left behind
    assert load_or_create(path).public_hex == keys[0]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and symlinks")
def test_a_key_path_that_is_a_symlink_is_refused(tmp_path):
    real = tmp_path / "real"
    load_or_create(real)
    link = tmp_path / "link"
    os.symlink(real, link)
    with pytest.raises(ConfigError):
        load_or_create(link)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_a_key_readable_by_others_is_refused_and_a_new_key_is_private(tmp_path):
    path = tmp_path / "key"
    load_or_create(path)
    assert os.stat(path).st_mode & 0o077 == 0
    os.chmod(path, 0o644)
    with pytest.raises(ConfigError):
        load_or_create(path)


def test_a_new_key_is_on_the_disk_before_it_is_used(tmp_path, monkeypatch):
    """Without that, a power cut leaves an empty file under the name, and an empty file is not a key."""
    synced = set()
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.add(os.fstat(fd).st_ino), real(fd)))
    load_or_create(tmp_path / "key")
    assert (tmp_path / "key").stat().st_ino in synced
    assert os.name == "nt" or tmp_path.stat().st_ino in synced
