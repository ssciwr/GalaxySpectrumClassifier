import numpy as np
import pandas as pd
import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st
from sklearn.ensemble import RandomForestClassifier

from GalaxySpectrumClassifier.utils import load_type, resolve_type_kwargs, to_numbers


def test_load_type_module_level_name():
    assert load_type("sklearn.ensemble.RandomForestClassifier") is (
        RandomForestClassifier
    )
    assert load_type("numpy.abs") is np.abs


def test_load_type_resolves_attributes_nested_below_a_module():
    # The module/attribute boundary is not at the last dot here - the
    # importable prefix is only "pandas".
    assert load_type("pandas.DataFrame.dropna") is pd.DataFrame.dropna
    assert load_type("sklearn.ensemble.RandomForestClassifier.fit") is (
        RandomForestClassifier.fit
    )


def test_load_type_unknown_attribute_raises_attributeerror():
    with pytest.raises(AttributeError):
        load_type("pandas.does_not_exist")

    with pytest.raises(AttributeError):
        load_type("pandas.DataFrame.does_not_exist")


def test_load_type_unknown_module_raises_modulenotfound():
    with pytest.raises(ModuleNotFoundError):
        load_type("not_a_real_package.submodule.Thing")


def test_resolve_type_kwargs_leaves_plain_values_unchanged():
    kwargs = {"n_estimators": 10, "random_state": 42, "name": "rf"}

    assert resolve_type_kwargs(kwargs) == kwargs


def test_resolve_type_kwargs_resolves_type_spec():
    kwargs = {
        "estimator": {"type": "sklearn.ensemble.RandomForestClassifier"},
        "n_estimators": 10,
    }

    resolved = resolve_type_kwargs(kwargs)

    assert resolved["estimator"] is RandomForestClassifier
    assert resolved["n_estimators"] == 10


def test_resolve_type_kwargs_resolves_bare_type_string():
    resolved = resolve_type_kwargs(
        {
            "module": "torch.nn.Linear",
            "average": "binary",
        }
    )

    assert resolved["module"] is torch.nn.Linear
    assert resolved["average"] == "binary"


def test_resolve_type_kwargs_ignores_dicts_with_extra_keys():
    # Only a dict shaped *exactly* {"type": ...} is treated as a type
    # reference - anything else (e.g. a dict that happens to have a "type"
    # key among others) is passed through unchanged.
    kwargs = {
        "estimator": {"type": "sklearn.ensemble.RandomForestClassifier", "extra": 1}
    }

    assert resolve_type_kwargs(kwargs) == kwargs


def test_resolve_type_kwargs_empty():
    assert resolve_type_kwargs({}) == {}


# Words that cannot be read as a number. The prefix keeps pandas from reading
# generated words such as "inf" or "nan" as numbers.
WORDS = st.text(alphabet="abcdefghijklmnopqrstuvwxyz_", min_size=1).map("x{}".format)
FINITE_FLOATS = st.floats(
    min_value=-1e6, max_value=1e6, allow_nan=False, allow_subnormal=False
)


def test_to_numbers_turns_numeric_strings_into_integers() -> None:
    # MLflow stores every param as text, which would sort "100" before "20".
    column = pd.Series(["100", "20"])

    numbers = to_numbers(column)

    pd.testing.assert_series_equal(numbers, pd.Series([100, 20]))
    assert numbers.sort_values().tolist() == [20, 100]


def test_to_numbers_turns_a_mix_of_integers_and_decimals_into_decimals() -> None:
    numbers = to_numbers(pd.Series(["1", "0.5"]))

    pd.testing.assert_series_equal(numbers, pd.Series([1.0, 0.5]))


@pytest.mark.parametrize(
    "values",
    [
        ["balanced", "balanced_subsample"],
        ["True", "False"],
        # One word keeps the whole column as text, numbers included.
        ["1", "balanced"],
    ],
)
def test_to_numbers_leaves_a_column_with_non_numeric_entries_unchanged(
    values: list[str],
) -> None:
    column = pd.Series(values)

    pd.testing.assert_series_equal(to_numbers(column), column)


@given(st.lists(FINITE_FLOATS, min_size=1))
def test_to_numbers_recovers_the_numbers_written_as_text(values: list[float]) -> None:
    column = pd.Series([repr(value) for value in values])

    numbers = to_numbers(column)

    assert numbers.tolist() == pytest.approx(values, rel=1e-12)


@given(
    st.lists(st.one_of(FINITE_FLOATS.map(repr), WORDS), min_size=1),
    WORDS,
)
def test_to_numbers_never_changes_a_column_that_contains_a_word(
    entries: list[str], word: str
) -> None:
    column = pd.Series([*entries, word])

    pd.testing.assert_series_equal(to_numbers(column), column)
