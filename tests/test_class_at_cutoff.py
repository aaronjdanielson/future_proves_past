"""D-121: feature schema v10 does not read the provider's eligibility class (a hindsight label); v9 is unchanged."""
import pandas as pd

from fpp.model import features as F


def _units():
    return pd.DataFrame({"class": ["Fr", "RS-Fr", "RS-Jr", "Jr", "Fr (Ineligible)", "Sr", None], "position": ["G"] * 7, "conference": ["A"] * 7,
                         "role": ["x"] * 7, "recruit_status": ["r"] * 7, "prior_league": ["intl"] * 7})


def test_v10_drops_the_class_and_nothing_else():
    v9, v10 = F.feature_schema("v9"), F.feature_schema("v10")
    assert "class" in v9.static_categorical and "class" not in v10.static_categorical
    assert list(v10.static_categorical) == [c for c in v9.static_categorical if c != "class"]
    assert v10.static_names == v9.static_names and v10.field_names == v9.field_names and v10.blocks == v9.blocks


def test_v10_vocabulary_and_codes_have_no_class_column():
    u = _units(); v9, v10 = F.feature_schema("v9"), F.feature_schema("v10")
    vocab9, vocab10 = F.static_vocab(u, v9), F.static_vocab(u, v10)
    assert set(vocab9["class"]) == {"Fr", "RS-Fr", "RS-Jr", "Jr", "Fr (Ineligible)", "Sr"}      # v9 still reads the raw label
    assert "class" not in vocab10 and len(vocab10) == len(vocab9) - 1
    assert F.static_codes(u, vocab10).shape == (len(u), len(vocab9) - 1)
    for c in vocab10:                                                                          # the other columns code identically
        assert (F.static_codes(u, vocab10)[:, list(vocab10).index(c)] == F.static_codes(u, vocab9)[:, list(vocab9).index(c)]).all()


def test_v10_resolves_from_a_run_config_and_takes_blocks():
    fs = F.schema_from_config({"feature_schema": {"name": "v10", "blocks": ["prior_league", "destination", "on3"]}})
    assert fs.name == "v10" and "class" not in fs.static_categorical and fs.blocks == F.feature_schema("v9").blocks
