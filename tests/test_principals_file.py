"""The principals file is security configuration: a repeated key or a nesting bomb must be an error, not a surprise."""

from __future__ import annotations

import pytest

from annex.authority import Authority, hash_key
from annex.errors import ConfigError

H = hash_key("k1")


def load(tmp_path, text: str) -> Authority:
    p = tmp_path / "principals.json"
    p.write_text(text, encoding="utf-8")
    return Authority.load(p)


def test_a_repeated_key_is_refused_not_resolved_to_the_last(tmp_path):
    with pytest.raises(ConfigError, match="twice"):
        load(
            tmp_path,
            '{"principals":[{"id":"a","key_sha256":"' + H + '","admin":false,"admin":true}]}',
        )
    with pytest.raises(ConfigError, match="twice"):
        load(tmp_path, '{"principals":[{"id":"a","id":"root","key_sha256":"' + H + '"}]}')
    with pytest.raises(ConfigError, match="twice"):
        load(tmp_path, '{"principals":[],"principals":[{"id":"a","key_sha256":"' + H + '"}]}')


def test_a_nesting_bomb_is_a_config_error(tmp_path):
    with pytest.raises(ConfigError):
        load(tmp_path, '{"principals":' + "[" * 100000)


def test_a_good_file_still_loads(tmp_path):
    a = load(tmp_path, '{"principals":[{"id":"a","key_sha256":"' + H + '","write":["user:a"]}]}')
    assert a.authenticate("k1").id == "a"
