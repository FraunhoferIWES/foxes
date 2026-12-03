"""Serialization of named dictionaries containing raw nested mappings."""

import copy
import pickle

import pytest

from foxes.utils import Dict, FDict


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize("dict_type", [Dict, FDict])
def test_pickle_preserves_raw_nested_mappings_and_references(protocol, dict_type):
    # Model output payloads may deliberately retain ordinary dictionaries.
    original = dict_type(_name="output")
    nested = {"values": [1, 2]}
    dict.update(original, {"payload": nested, "alias": nested})
    original["self"] = original

    # Round-trip without wrapping raw entries or losing object identity.
    restored = pickle.loads(pickle.dumps(original, protocol=protocol))
    assert type(restored) is dict_type
    assert restored.name == "output"
    assert type(restored["payload"]) is dict
    assert restored["payload"] == nested
    assert restored["payload"] is restored["alias"]
    assert restored["self"] is restored
    if dict_type is FDict:
        assert restored.factories == []
        assert restored.store_created


def test_deepcopy_preserves_raw_nested_mappings():
    # Deep copies must retain the same raw mapping semantics as transport.
    original = Dict(_name="output")
    dict.update(original, {"payload": {"values": [1, 2]}})

    restored = copy.deepcopy(original)
    assert restored.name == "output"
    assert type(restored["payload"]) is dict
    assert restored["payload"] == original["payload"]
    assert restored["payload"] is not original["payload"]
