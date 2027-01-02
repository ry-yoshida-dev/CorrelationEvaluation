import inspect
from abc import ABC
from importlib.resources import files
from importlib.resources.abc import Traversable

import numpy as np
import pytest
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

import correlation_evaluation as ce
from correlation_evaluation import (
    CorrelationMethod,
    CorrelationMethodConfig,
    CorrelationMetric,
)

CONFIG: Traversable = files("correlation_evaluation") / "config"


def find_presets() -> dict[str, Traversable]:
    presets: dict[str, Traversable] = {}
    pending: list[Traversable] = [CONFIG]
    while pending:
        for entry in pending.pop().iterdir():
            if entry.is_dir():
                pending.append(entry)
            elif entry.name.endswith(".yaml"):
                presets[entry.name.removesuffix(".yaml")] = entry
    return presets


def build_preset(preset: Traversable) -> CorrelationMethodConfig:
    cfg = OmegaConf.create({"metric": OmegaConf.create(preset.read_text())})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg).build_dataclass(CorrelationMethodConfig, "metric")


PRESETS: dict[str, Traversable] = find_presets()


@pytest.mark.parametrize("method", list(CorrelationMethod))
def test_every_method_has_a_preset_of_its_defaults(method: CorrelationMethod) -> None:
    config: CorrelationMethodConfig = build_preset(PRESETS[method.name.lower()])
    metric_type: type[CorrelationMetric] = CorrelationMetric.type_of(method)
    assert config.method is method
    assert type(config.build_metric()) is metric_type
    assert config.build_metric() == metric_type()
    assert config == CorrelationMethodConfig(method)


def test_every_preset_names_a_method() -> None:
    assert sorted(PRESETS) == sorted(
        method.name.lower() for method in CorrelationMethod
    )


def test_every_concrete_metric_is_registered() -> None:
    concrete: set[type[CorrelationMetric]] = set()
    pending: list[type[CorrelationMetric]] = CorrelationMetric.__subclasses__()
    while pending:
        current: type[CorrelationMetric] = pending.pop()
        pending.extend(current.__subclasses__())
        if not inspect.isabstract(current):
            concrete.add(current)
    assert concrete == {
        CorrelationMetric.type_of(method) for method in CorrelationMethod
    }


def test_missing_parameters_take_the_defaults() -> None:
    config: CorrelationMethodConfig = DataclassInitializer.build(
        CorrelationMethodConfig, {"method": "Pearson"}
    )
    assert config.build_metric() == ce.Pearson()


def test_parameters_reach_the_metric() -> None:
    config: CorrelationMethodConfig = DataclassInitializer.build(
        CorrelationMethodConfig,
        {
            "method": "KendallTau",
            "parameters": {"variant": "c", "alternative": "greater"},
        },
    )
    assert config.build_metric() == ce.KendallTau(
        variant=ce.KendallVariant.C, alternative=ce.Alternative.GREATER
    )


def test_covariate_adjusted_metric_builds_without_covariates() -> None:
    config: CorrelationMethodConfig = DataclassInitializer.build(
        CorrelationMethodConfig,
        {"method": "Partial", "parameters": {"is_rank_based": True}},
    )
    metric: CorrelationMetric = config.build_metric()
    assert isinstance(metric, ce.Partial)
    covariates: np.ndarray[tuple[int], np.dtype[np.float64]] = np.arange(10.0)
    assert metric.with_covariates(covariates) == ce.Partial(
        is_rank_based=True, covariates=covariates
    )


def test_invalid_parameters_are_rejected_on_construction() -> None:
    with pytest.raises(ValueError, match="confidence_level"):
        _ = CorrelationMethodConfig(
            CorrelationMethod.PEARSON, {"confidence_level": 1.5}
        )
    with pytest.raises(ValueError, match="Unexpected keys"):
        _ = CorrelationMethodConfig(CorrelationMethod.SPEARMAN, {"unknown": 1})


def test_a_method_registers_one_metric() -> None:
    with pytest.raises(TypeError, match="already has a metric"):

        class Duplicate(CorrelationMetric, ABC, method=CorrelationMethod.PEARSON):  # pyright: ignore[reportUnusedClass]
            pass


def test_configs_are_equal_when_they_build_equal_metrics() -> None:
    default: CorrelationMethodConfig = CorrelationMethodConfig(
        CorrelationMethod.WINSORIZED
    )
    written_out: CorrelationMethodConfig = CorrelationMethodConfig(
        CorrelationMethod.WINSORIZED, {"limit": 0.2}
    )
    assert default == written_out
    assert hash(default) == hash(written_out)
    assert default != CorrelationMethodConfig(
        CorrelationMethod.WINSORIZED, {"limit": 0.1}
    )
    assert default != CorrelationMethodConfig(CorrelationMethod.PEARSON)
    assert default != "winsorized"
