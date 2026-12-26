# config

## Overview

YAML presets holding every option at its default, one per `CorrelationMethod`, split into the same groups as [metrics/](../metrics/README.md) and named after the metric. Each preset names the method and its parameters and builds `CorrelationMethodConfig`. `Partial` and `Semipartial` sit in `association/linear/` beside the other linear metrics, and the mutual information metrics in `association/arbitrary/mutual_information/` as in the code; their covariates are data rather than options, so a preset leaves them out and `with_covariates` attaches them. Copy a preset into an application config to change it.

## Components

| Component | Presets |
|-----------|---------|
| [association/linear/](./association/linear) | One per metric of [metrics/association/linear/](../metrics/association/linear/README.md) |
| [association/monotonic/](./association/monotonic) | One per metric of [metrics/association/monotonic/](../metrics/association/monotonic/README.md) |
| [association/arbitrary/](./association/arbitrary) | One per metric of [metrics/association/arbitrary/](../metrics/association/arbitrary/README.md) |
| [agreement/](./agreement) | One per metric of [metrics/agreement/](../metrics/agreement/README.md) |

## Examples

```yaml
metric:
  method: KendallTau
  parameters:
    variant: c
    alternative: greater
```

```python
config = DictConfigHandler(cfg).build_dataclass(CorrelationMethodConfig, "metric")
result = config.build_metric().evaluate(x, y)
```
