# mutual_information

## Overview

Mutual information between two variables, and the entropy average that normalizes it.

## Components

| Component | Description |
|-----------|-------------|
| [categorical.py](./categorical.py) | `MutualInformation`, between labels, in nats. |
| [normalized.py](./normalized.py) | `NormalizedMutualInformation`, divided by an average entropy. |
| [adjusted.py](./adjusted.py) | `AdjustedMutualInformation`, normalized and corrected for chance. |
| [nearest_neighbor.py](./nearest_neighbor.py) | `NearestNeighborMutualInformation`, between numbers, by nearest neighbor estimation. |
| [entropy_average.py](./entropy_average.py) | `EntropyAverage`, the average of two entropies that normalizes mutual information. |
