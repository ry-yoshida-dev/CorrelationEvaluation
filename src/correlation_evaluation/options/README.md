# options

## Overview

Options that several metrics share, each translating to the name its backing library expects, and the runtime checks of metric options. Options of a single metric live with that metric.

## Components

| Component | Description |
|-----------|-------------|
| [alternative.py](./alternative.py) | `Alternative`, the hypothesis of a significance test. |
| [entropy_average.py](./entropy_average.py) | `EntropyAverage`, the normalizer of mutual information. |
| [validator.py](./validator.py) | `ParameterValidator`, runtime checks of metric options. |
