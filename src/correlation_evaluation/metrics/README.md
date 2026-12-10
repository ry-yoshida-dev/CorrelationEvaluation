# metrics

## Overview

Concrete metrics, each a frozen dataclass of its options, divided by what they measure the distance from: independence, for measures of association, or equal values, for measures of agreement. Perfect agreement implies association, but the two measure distances from different references.

## Components

| Component | Description |
|-----------|-------------|
| [association/](./association/README.md) | Measures of association, the distance from independence. |
| [agreement/](./agreement/README.md) | Measures of agreement, the distance from equal values, y = x. |
