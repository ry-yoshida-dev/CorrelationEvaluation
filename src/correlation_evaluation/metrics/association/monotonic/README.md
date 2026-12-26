# monotonic

## Overview

Association that extends to a relationship that only rises or only falls, measured from ranks or orderings, so that monotonic transformations leave it unchanged. Ordinal labels apply as ordered integer codes.

## Components

| Component | Data | Description |
|-----------|------|-------------|
| [spearman.py](./spearman.py) | number × number | `Spearman`, the Pearson correlation of ranks. |
| [kendall_tau/](./kendall_tau/README.md) | number × number | `KendallTau`, from concordant and discordant pairs. |
| [weighted_tau.py](./weighted_tau.py) | number × number | `WeightedTau`, emphasizing top ranks. |
| [somers_d.py](./somers_d.py) | number × number | `SomersD`, of y given x. |
| [goodman_kruskal_gamma.py](./goodman_kruskal_gamma.py) | number × number | `GoodmanKruskalGamma`, ignoring ties. |
| [blomqvist_beta.py](./blomqvist_beta.py) | number × number | `BlomqvistBeta`, from signs around medians. |
| [normal_scores.py](./normal_scores.py) | number × number | `NormalScores`, from normal quantiles of ranks. |
| [rank_biserial.py](./rank_biserial.py) | binary × number | `RankBiserial`, the Mann-Whitney effect size. |
