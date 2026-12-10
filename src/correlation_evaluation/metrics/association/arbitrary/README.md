# arbitrary

## Overview

Association of arbitrary form, beyond monotonic relationships, so that it also detects dependence that only rises or falls in parts. Two metrics see only part of the dependence and can be 0 for dependent variables: `CorrelationRatio` sees differences in the mean of y, and `GoodmanKruskalLambda` changes in its most frequent class.

## Components

| Component | Data | Description |
|-----------|------|-------------|
| [chatterjee_xi.py](./chatterjee_xi.py) | number × number | `ChatterjeeXi`, how closely y is a function of x. |
| [hoeffding_d.py](./hoeffding_d.py) | number × number | `HoeffdingD`, from joint ranks. |
| [nearest_neighbor_mutual_information.py](./nearest_neighbor_mutual_information.py) | number × number | `NearestNeighborMutualInformation`. |
| [distance_correlation.py](./distance_correlation.py) | numbers × numbers | `DistanceCorrelation`, zero only under independence. |
| [hilbert_schmidt.py](./hilbert_schmidt.py) | numbers × numbers | `HilbertSchmidt`, the normalized independence criterion. |
| [multiscale_graph.py](./multiscale_graph.py) | numbers × numbers | `MultiscaleGraph`, with a permutation test. |
| [correlation_ratio.py](./correlation_ratio.py) | label × number | `CorrelationRatio`, the share of the variance of y between the groups of x. |
| [cramers_v.py](./cramers_v.py) | label × label | `CramersV`, from 0 to 1 for any table size. |
| [tschuprow_t.py](./tschuprow_t.py) | label × label | `TschuprowT`, reaching 1 only for square tables. |
| [contingency_coefficient.py](./contingency_coefficient.py) | label × label | `ContingencyCoefficient`, whose maximum depends on the table size. |
| [mutual_information.py](./mutual_information.py) | label × label | `MutualInformation`, in nats. |
| [normalized_mutual_information.py](./normalized_mutual_information.py) | label × label | `NormalizedMutualInformation`. |
| [adjusted_mutual_information.py](./adjusted_mutual_information.py) | label × label | `AdjustedMutualInformation`, corrected for chance. |
| [theils_u.py](./theils_u.py) | label × label | `TheilsU`, of y given x. |
| [goodman_kruskal_lambda.py](./goodman_kruskal_lambda.py) | label × label | `GoodmanKruskalLambda`, of y given x. |
| [goodman_kruskal_tau.py](./goodman_kruskal_tau.py) | label × label | `GoodmanKruskalTau`, of y given x. |
