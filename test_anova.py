import math

from anova_test import eta_squared, load, tukey_hsd


def test_load_rejects_single_group(tmp_path):
    p = tmp_path / "one.csv"
    p.write_text("g,v\na,1\na,2\n")
    try:
        load(p, "g", "v")
    except SystemExit:
        return
    raise AssertionError("expected SystemExit for a single group")


def test_load_drops_non_numeric_values(tmp_path):
    p = tmp_path / "messy.csv"
    p.write_text("g,v\na,1\na,oops\nb,3\nb,\n")
    df = load(p, "g", "v")
    assert list(df["v"]) == [1.0, 3.0]


def test_eta_squared_is_one_when_groups_have_no_spread():
    assert math.isclose(eta_squared({"a": [1, 1, 1], "b": [5, 5, 5]}), 1.0)


def test_tukey_flags_the_separated_pair():
    samples = {
        "a": [10, 11, 9, 10, 11],
        "b": [10, 9, 11, 10, 10],
        "c": [40, 41, 39, 40, 41],
    }
    res = tukey_hsd(samples).set_index(["group_a", "group_b"])
    assert not res.loc[("a", "b"), "reject_h0"]
    assert res.loc[("a", "c"), "reject_h0"]
    assert res.loc[("b", "c"), "reject_h0"]
