# computation

## Overview

Numerical building blocks that metrics share or rely on, with no knowledge of the metric API.

## Components

| Component | Description |
|-----------|-------------|
| [bivariate_normal.py](./bivariate_normal.py) | `BivariateNormal`, the distribution function behind latent likelihoods. |
| [column_correlation_calculator.py](./column_correlation_calculator.py) | `ColumnCorrelationCalculator`, the Pearson correlation and test of all column pairs at once. |
| [column_space.py](./column_space.py) | `ColumnSpace`, the unit-independent span of data columns. |
| [contingency_table.py](./contingency_table.py) | `ContingencyTable`, joint counts of categorical variables. |
| [pairwise_matrix_operations.py](./pairwise_matrix_operations.py) | `PairwiseMatrixOperations`, shared distance and centering operations. |
