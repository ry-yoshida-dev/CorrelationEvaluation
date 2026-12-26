# agreement

## Overview

Measures of agreement: the distance of two measurements or raters of the same subjects from equal values, y = x. Unlike association, a shift or a rescaling lowers them.

## Components

| Component | Data | Description |
|-----------|------|-------------|
| [lin_concordance.py](./lin_concordance.py) | number × number | `LinConcordance`, closeness to the identity line. |
| [intraclass/](./intraclass/README.md) | number × number | `Intraclass`, the share of variance between subjects. Its consistency form, ICC(3,1), allows a constant shift and so measures y = x + a. |
| [cohen_kappa/](./cohen_kappa/README.md) | label × label, one label set | `CohenKappa`, agreement beyond chance; weighted for ordinal labels. |
