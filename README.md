# CorrelationEvaluation

## Overview

CorrelationEvaluation (`correlation_evaluation`) is a Python package of metrics that measure the relationship between two variables, behind one API. Each metric is a frozen dataclass of its options, buildable from a YAML config section, with `evaluate` for one pair of variables, `evaluate_matrix` for every pair of columns, and `evaluate_with_scaling` to scale the variables first. It wraps SciPy and scikit-learn, and computes from the published formula only what they lack.

Metrics are divided by what they measure the distance from: independence, for measures of association, or equal values, y = x, for measures of agreement. Measures of association are grouped further by how far the relationship they capture extends, each extent including the previous one. Linear ones divide by whether they correlate the observed values as they are or the underlying values they stand for: the bulk of the data past a few outliers, or the normal variables that labels were cut from.

| Group | number × number | numbers × numbers | label × number | label × label |
| --- | --- | --- | --- | --- |
| [association](src/correlation_evaluation/metrics/association/README.md) › [linear](src/correlation_evaluation/metrics/association/linear/README.md): straight line | Observed values: `Pearson`, `Cosine`, `LaggedPearson`, `Partial`, `Semipartial`<br>Underlying values: `BiweightMidcorrelation`, `PercentageBend`, `Winsorized` | Observed values: `RVCoefficient`, `Canonical` | Observed values: `PointBiserial`<br>Underlying values: `Biserial`, `Polyserial` | Observed values: `Phi`, `Matthews`<br>Underlying values: `Tetrachoric`, `Polychoric` |
| [association](src/correlation_evaluation/metrics/association/README.md) › [monotonic](src/correlation_evaluation/metrics/association/monotonic/README.md): monotonic curve | `Spearman`, `KendallTau`, `WeightedTau`, `SomersD`, `GoodmanKruskalGamma`, `BlomqvistBeta`, `NormalScores` | | `RankBiserial` | |
| [association](src/correlation_evaluation/metrics/association/README.md) › [arbitrary](src/correlation_evaluation/metrics/association/arbitrary/README.md): any form | `ChatterjeeXi`, `HoeffdingD`, `NearestNeighborMutualInformation` | `DistanceCorrelation`, `HilbertSchmidt`, `MultiscaleGraph` | `CorrelationRatio` | `CramersV`, `TschuprowT`, `ContingencyCoefficient`, `MutualInformation`, `NormalizedMutualInformation`, `AdjustedMutualInformation`, `TheilsU`, `GoodmanKruskalLambda`, `GoodmanKruskalTau` |
| [agreement](src/correlation_evaluation/metrics/agreement/README.md): equal values, y = x | `LinConcordance`, `Intraclass` | | | `CohenKappa` |

`columns` accepts one or more numeric columns, so those metrics also apply to two numbers. `label` covers binary, ordinal, and nominal labels; the README of each group names the kind each metric takes.

## Installation

```bash
pip install .
```

Git must be available, because the [DataScaler](https://github.com/ry-yoshida-dev/DataScaler) and [DataclassInitializer](https://github.com/ry-yoshida-dev/DataclassInitializer) dependencies install from their repositories.

## Usage

Evaluate one pair of variables:

```python
from correlation_evaluation import Alternative, Pearson, Spearman

result = Pearson(confidence_level=0.9).evaluate(x, y)
print(result.statistic, result.p_value, result.confidence_interval)

print(Spearman(alternative=Alternative.GREATER).evaluate(x, y).p_value)
```

Compute a correlation matrix over the columns of `X`:

```python
from correlation_evaluation import KendallTau

matrix = KendallTau().evaluate_matrix(X)
print(matrix.statistics)
print(matrix.p_values)
```

Scale the variables first with a method of DataScaler:

```python
from correlation_evaluation import DistanceCorrelation
from data_scaler import FeatureScaling

print(
    DistanceCorrelation().evaluate_with_scaling(X, Y, FeatureScaling.STANDARD).statistic
)
```

Remove covariates first; their values are data, so they attach to the metric rather than to its options:

```python
from correlation_evaluation import Partial

print(Partial(is_rank_based=True).with_covariates(Z).evaluate(x, y).statistic)
```

Build a metric from a config section, named by `method` with its `parameters`. [config/](src/correlation_evaluation/config/README.md) holds a preset of every metric at its defaults:

```yaml
metric:
  method: Pearson
  parameters:
    alternative: two-sided
    confidence_level: 0.9
```

```python
from correlation_evaluation import CorrelationMethodConfig
from dictconfig_handler import DictConfigHandler

metric = (
    DictConfigHandler(cfg)
    .build_dataclass(CorrelationMethodConfig, "metric")
    .build_metric()
)
```
