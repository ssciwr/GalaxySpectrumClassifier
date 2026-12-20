import itertools
import math

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from GalaxySpectrumClassifier.config_utils import (
    ConfigHandler,
    assign_at_path,
    get_loader,
)


@pytest.fixture
def yaml_text_nonsweep() -> str:
    return """
        model:
            name: test_model
            layers: 1
            type: !pyobject sklearn.preprocessing.StandardScaler
            bs: 16
            foo:
                - 3
                - x: 1
                  y: 2

        trainer:
            epochs: 2
        """


@pytest.fixture
def yaml_text() -> str:
    return """
        model:
            name: test_model
            layers: !sweep
                values: [1, 2]

            type: !pyobject sklearn.preprocessing.StandardScaler
            convtype: !pyobject sklearn.decomposition.PCA
            bs: !coupled-sweep
                target: model.layers
                values: [16, 32]
            lr: !sweep
                values: [0.1, 0.01, 0.001]
            foo:
                -
                    x: 3
                    y: 5
                -
                    x: !sweep
                        values: [1, 2]
                    y: 2
            bar:
                - x: !coupled-sweep
                    target: model.foo[1].x
                    values: [-1, -2]
            baz:
                - x: !coupled-sweep
                    target: model.foo[1].x
                    values: [-10, -20]
        """


def load(text: str) -> dict:
    return yaml.load(text, Loader=get_loader())


def test_read_yaml(yaml_text) -> None:
    config = load(yaml_text)
    model = config["model"]

    assert model["layers"] == {"type": "sweep", "values": [1, 2]}
    assert model["foo"][0] == {"x": 3, "y": 5}
    assert model["foo"][1] == {"x": {"type": "sweep", "values": [1, 2]}, "y": 2}

    assert model["bs"] == {
        "type": "coupled-sweep",
        "target": ["model", "layers"],
        "values": [16, 32],
    }
    for name, values in (("bar", [-1, -2]), ("baz", [-10, -20])):
        assert model[name][0]["x"] == {
            "type": "coupled-sweep",
            "target": ["model", "foo", 1, "x"],
            "values": values,
        }

    assert model["type"] is StandardScaler
    assert model["convtype"] is PCA


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("sklearn.DoesNotExist", "Could not load name DoesNotExist from sklearn"),
        ("DoesNotExist.Irrelevant", "Importing module DoesNotExist unsuccessful"),
    ],
)
def test_read_yaml_rejects_an_unloadable_object(name, message) -> None:
    with pytest.raises(ValueError, match=message):
        load(f"model:\n  type: !pyobject {name}\n")


def test_assign_at_path() -> None:
    config = {"a": {"b": {"c": 3}}, "d": 42}

    assign_at_path(config, ["a", "b", "c"], 12)
    assert config["a"]["b"]["c"] == 12

    assign_at_path(config, ["a", "b"], {"x": 42})
    assert config["a"]["b"] == {"x": 42}

    with pytest.raises(KeyError):
        assign_at_path(config, ["v", "z"], 12)


def test_config_without_sweeps_stays_as_it_is(yaml_text_nonsweep) -> None:
    config = load(yaml_text_nonsweep)

    assert ConfigHandler(config).run_configs == [load(yaml_text_nonsweep)]


def test_sweeps_are_expanded_with_their_coupled_partners(yaml_text) -> None:
    run_configs = ConfigHandler(load(yaml_text)).run_configs

    observed = [
        (
            run["model"]["layers"],
            run["model"]["bs"],
            run["model"]["lr"],
            run["model"]["foo"][1]["x"],
            run["model"]["bar"][0]["x"],
            run["model"]["baz"][0]["x"],
        )
        for run in run_configs
    ]
    expected = [
        (layers, bs, lr, x, bar, baz)
        for layers, bs in [(1, 16), (2, 32)]
        for lr in [0.1, 0.01, 0.001]
        for x, bar, baz in [(1, -1, -10), (2, -2, -20)]
    ]
    assert observed == expected
    assert {run["model"]["name"] for run in run_configs} == {"test_model"}


def test_values_can_be_null_or_lists() -> None:
    config = load(
        "excluded: [a, b]\nsubset: !sweep\n  values: [null, [6.8, 6.9], [7.0]]\n"
    )

    assert ConfigHandler(config).run_configs == [
        {"excluded": ["a", "b"], "subset": subset}
        for subset in (None, [6.8, 6.9], [7.0])
    ]


@pytest.mark.parametrize(
    "text",
    [
        "a: !sweep\n  values: []\n",
        "a: !sweep\n  values: [1, 2]\nb: !sweep\n  values: []\n",
    ],
)
def test_empty_sweep_is_rejected(text) -> None:
    with pytest.raises(ValueError, match="has no values"):
        ConfigHandler(load(text))


@given(lengths=st.lists(st.integers(1, 4), min_size=1, max_size=4))
def test_runs_are_the_cartesian_product_of_the_sweeps(lengths) -> None:
    text = "".join(
        f"s{index}: !sweep\n  values: {list(range(length))}\n"
        for index, length in enumerate(lengths)
    )
    partner = list(range(100, 100 + lengths[0]))
    text += f"partner: !coupled-sweep\n  target: s0\n  values: {partner}\n"

    run_configs = ConfigHandler(load(text)).run_configs

    assert len(run_configs) == math.prod(lengths)
    assert [
        tuple(run[f"s{index}"] for index in range(len(lengths))) for run in run_configs
    ] == list(itertools.product(*(range(length) for length in lengths)))
    assert all(run["partner"] == 100 + run["s0"] for run in run_configs)


def test_coupled_sweep_of_another_length_is_rejected() -> None:
    config = load(
        "a: !sweep\n  values: [1, 2]\n"
        "b: !coupled-sweep\n  target: a\n  values: [1, 2, 3]\n"
    )

    with pytest.raises(ValueError, match="Incompatible lengths for coupled-sweep"):
        ConfigHandler(config)


@pytest.mark.parametrize(
    "text",
    [
        "a: 1\nb: !coupled-sweep\n  target: a\n  values: [1, 2]\n",
        "b: !coupled-sweep\n  target: missing\n  values: [1, 2]\n",
        (
            "a: !sweep\n  values: [1, 2]\n"
            "b: !coupled-sweep\n  target: missing\n  values: [1, 2]\n"
        ),
    ],
)
def test_coupled_sweep_without_a_sweep_target_is_rejected(text) -> None:
    with pytest.raises(ValueError, match="is not a !sweep"):
        ConfigHandler(load(text))
