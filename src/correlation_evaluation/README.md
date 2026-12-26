# correlation_evaluation

## Overview

Metrics of the relationship between two variables behind one API: the `CorrelationMetric` base class, the concrete metrics, the config that builds a metric from a YAML section, and the values, options, and computations they share.

## Components

| Component | Description |
|-----------|-------------|
| [metric.py](./metric.py) | `CorrelationMetric`, the abstract metric that handles validation and undefined cases. |
| [method.py](./method.py) | `CorrelationMethod`, the enumeration of concrete metrics. |
| [method_config.py](./method_config.py) | `CorrelationMethodConfig`, a method and its parameters as written in a config section. |
| [alternative.py](./alternative.py) | `Alternative`, the alternative hypothesis of the tests that metrics attach. |
| [variable_kind.py](./variable_kind.py) | `VariableKind`, the validation and encoding of each measurement scale. |
| [result.py](./result.py) | `CorrelationResult`, the outcome for one pair of variables, also built from a test. |
| [matrix.py](./matrix.py) | `CorrelationMatrix`, the outcomes for all pairs of columns. |
| [confidence_interval.py](./confidence_interval.py) | `ConfidenceInterval`. |
| [metrics/](./metrics/README.md) | Concrete metrics, grouped by what they measure. |
| [config/](./config/README.md) | YAML presets of every metric, mirroring the groups of `metrics/`. |
| [validation/](./validation/README.md) | Runtime checks of metric options. |
| [scaling/](./scaling/README.md) | The scaling methods that metrics accept, and the restrictions they set. |
| [computation/](./computation/README.md) | Numerical building blocks of metrics. |
| [protocols/](./protocols/README.md) | Result shapes of the backing significance tests. |
