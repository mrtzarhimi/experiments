from jango_rnn.preflight import common_unit_order, validate_disjoint, trial_slices


def test_common_units_follow_day0_order():
    assert common_unit_order(("b", "a", "c"), (("a", "b", "c"), ("c", "b"))) == ("b", "c")


def test_split_roles_are_disjoint():
    validate_disjoint((1, 2), (3,))


def test_trial_slices_preserve_planned_blocks():
    assert trial_slices(((10, 12), (14, 17))) == (slice(0, 2), slice(2, 5))
