# linear

## Overview

Association that extends to a straight line, y = a + bx. Numbers enter directly; labels enter through their 0/1 codes or through the normal variable assumed to underlie them. For the same data, metrics differ by the values they correlate: the observed values as they are, or the underlying values the observations stand for, which are the bulk of the data past a few outliers, or the normal variables that labels were cut from.

## Components

| Component | Data | Values | Description |
|-----------|------|-----------|-------------|
| [pearson.py](./pearson.py) | number × number | Observed | `Pearson`, with p-value and confidence interval. |
| [cosine.py](./cosine.py) | number × number | Observed | `Cosine`, closeness to a line through the origin, y = bx. |
| [lagged_pearson.py](./lagged_pearson.py) | number × number | Observed | `LaggedPearson`, with y shifted in time. |
| [covariate_adjusted.py](./covariate_adjusted.py) | number × number | Observed | `CovariateAdjusted`, the abstract correlation after removing covariates. |
| [covariate_adjustments/](./covariate_adjustments/README.md) | number × number | Observed | `Partial` and `Semipartial`, the concrete adjustments. |
| [biweight_midcorrelation.py](./biweight_midcorrelation.py) | number × number | Underlying, past outliers | `BiweightMidcorrelation`, down-weighting values far from the median. |
| [percentage_bend.py](./percentage_bend.py) | number × number | Underlying, past outliers | `PercentageBend`, capping the farthest share of values. |
| [winsorized.py](./winsorized.py) | number × number | Underlying, past outliers | `Winsorized`, pulling each tail to a quantile. |
| [rv_coefficient.py](./rv_coefficient.py) | numbers × numbers | Observed | `RVCoefficient`, generalizing the squared Pearson correlation. |
| [canonical.py](./canonical.py) | numbers × numbers | Observed | `Canonical`, the correlation of the best linear combinations. |
| [point_biserial.py](./point_biserial.py) | binary × number | Observed | `PointBiserial`, the Pearson correlation of 0/1 codes. |
| [biserial.py](./biserial.py) | binary × number | Underlying, before the cut | `Biserial`. |
| [polyserial.py](./polyserial.py) | ordinal × number | Underlying, before the cut | `Polyserial`. |
| [phi.py](./phi.py) | binary × binary | Observed | `Phi`, the Pearson correlation of 0/1 codes; equal to Cramér's V in magnitude. |
| [matthews.py](./matthews.py) | label × label, one label set | Observed | `Matthews`, generalizing `Phi` to true and predicted classes. |
| [tetrachoric.py](./tetrachoric.py) | binary × binary | Underlying, before the cut | `Tetrachoric`. |
| [polychoric.py](./polychoric.py) | ordinal × ordinal | Underlying, before the cut | `Polychoric`. |
