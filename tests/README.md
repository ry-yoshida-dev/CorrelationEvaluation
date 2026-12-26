# Tests

## Overview

Unit tests for the `correlation_evaluation` package: hand-computed values, agreement with mathematical identities, undefined cases, and input validation.

## Components

| Component | Description |
| --- | --- |
| [`test_metric.py`](test_metric.py) | Tests for validation, label encoding, undefined cases, and matrices, across all metrics. |
| [`test_config_presets.py`](test_config_presets.py) | Tests that every metric is registered, has a preset of its defaults, and builds from a config section. |
| [`test_scaling.py`](test_scaling.py) | Tests for `evaluate_with_scaling`. |
| [`test_invariance.py`](test_invariance.py) | Tests that values do not depend on variable order, sample order, or units, and that undefined results stay consistent. |
| [`test_linear.py`](test_linear.py) | Tests for `metrics/association/linear`. |
| [`test_monotonic.py`](test_monotonic.py) | Tests for `metrics/association/monotonic`. |
| [`test_arbitrary.py`](test_arbitrary.py) | Tests for `metrics/association/arbitrary`. |
| [`test_agreement.py`](test_agreement.py) | Tests for `metrics/agreement`. |
| [`two_by_two_table.py`](two_by_two_table.py) | A 2 × 2 table shared by the tests of categorical metrics. |
