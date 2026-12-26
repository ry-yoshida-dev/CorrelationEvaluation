"""Correlation metric, written by its class name in a config section."""

from enum import Enum


class CorrelationMethod(Enum):
    """
    Correlation metric, written by its class name in a config section.

    Attributes
    ----------
    BISERIAL
        Biserial correlation, the polyserial correlation of a binary x with a numeric y.
    BIWEIGHT_MIDCORRELATION
        Median-based correlation that smoothly down-weights outliers.
    CANONICAL
        First canonical correlation between linear combinations of x and y.
    COSINE
        Cosine similarity, a Pearson correlation that does not center the variables.
    PARTIAL
        Partial correlation, with the covariates removed from both x and y.
    SEMIPARTIAL
        Semipartial (part) correlation, with the covariates removed from y only.
    LAGGED_PEARSON
        Pearson correlation between x at time t and y at time t + lag.
    MATTHEWS
        Matthews correlation coefficient between true and predicted classes.
    PEARSON
        Pearson product-moment correlation, the strength of a linear relationship.
    PERCENTAGE_BEND
        Wilcox's percentage bend correlation, which bounds the influence of outliers.
    PHI
        Phi coefficient of two binary variables, signed by their label order.
    POINT_BISERIAL
        Point-biserial correlation of a binary x with a numeric y.
    POLYCHORIC
        Polychoric correlation between two ordinal variables.
    POLYSERIAL
        Polyserial correlation of an ordinal x with a numeric y.
    RV_COEFFICIENT
        RV coefficient, a multivariate generalization of the squared Pearson correlation.
    TETRACHORIC
        Tetrachoric correlation, the polychoric correlation of two binary variables.
    WINSORIZED
        Pearson correlation after pulling each tail of each variable to its quantile.
    BLOMQVIST_BETA
        Blomqvist's beta (quadrant correlation), the agreement of signs around medians.
    GOODMAN_KRUSKAL_GAMMA
        Goodman and Kruskal's gamma, which ignores tied pairs entirely.
    KENDALL_TAU
        Kendall's rank correlation, based on concordant and discordant pairs.
    NORMAL_SCORES
        Van der Waerden correlation, Pearson's correlation of normal quantiles of ranks.
    RANK_BISERIAL
        Rank-biserial correlation of a binary x with a numeric or ordinal y.
    SOMERS_D
        Somers' D of y given x, Kendall's tau normalized by pairs untied on x.
    SPEARMAN
        Spearman's rank correlation, the strength of a monotonic relationship.
    WEIGHTED_TAU
        Kendall's tau with hyperbolic weights that emphasize top-ranked items.
    ADJUSTED_MUTUAL_INFORMATION
        Normalized mutual information corrected for chance, near 0 under independence.
    CHATTERJEE_XI
        Chatterjee's xi, near 1 when y is a noiseless function of x.
    CONTINGENCY_COEFFICIENT
        Pearson's contingency coefficient, whose maximum depends on the table size.
    CORRELATION_RATIO
        Correlation ratio (eta) of a categorical x with a numeric y.
    CRAMERS_V
        Cramér's V, a chi-square association that ranges from 0 to 1 for any table size.
    DISTANCE_CORRELATION
        Distance correlation, zero only under independence for finite-moment variables.
    GOODMAN_KRUSKAL_LAMBDA
        Goodman and Kruskal's lambda of y given x.
    GOODMAN_KRUSKAL_TAU
        Goodman and Kruskal's tau of y given x.
    HILBERT_SCHMIDT
        Normalized Hilbert-Schmidt independence criterion with Gaussian kernels.
    HOEFFDING_D
        Hoeffding's D, scaled by 30 so that it ranges from -0.5 to 1.
    MULTISCALE_GRAPH
        Multiscale graph correlation, a distance correlation over local neighborhoods.
    MUTUAL_INFORMATION
        Mutual information between categorical variables, in nats.
    NEAREST_NEIGHBOR_MUTUAL_INFORMATION
        Mutual information between continuous variables, by nearest neighbor estimation.
    NORMALIZED_MUTUAL_INFORMATION
        Mutual information divided by an average entropy, ranging from 0 to 1.
    THEILS_U
        Theil's U (uncertainty coefficient) of y given x.
    TSCHUPROW_T
        Tschuprow's T, a chi-square association that reaches 1 only for square tables.
    COHEN_KAPPA
        Cohen's kappa, the agreement of two raters corrected for chance.
    INTRACLASS
        Single-measure intraclass correlation of two raters.
    LIN_CONCORDANCE
        Lin's concordance correlation, closeness to the identity line.
    """

    BISERIAL = "Biserial"
    BIWEIGHT_MIDCORRELATION = "BiweightMidcorrelation"
    CANONICAL = "Canonical"
    COSINE = "Cosine"
    PARTIAL = "Partial"
    SEMIPARTIAL = "Semipartial"
    LAGGED_PEARSON = "LaggedPearson"
    MATTHEWS = "Matthews"
    PEARSON = "Pearson"
    PERCENTAGE_BEND = "PercentageBend"
    PHI = "Phi"
    POINT_BISERIAL = "PointBiserial"
    POLYCHORIC = "Polychoric"
    POLYSERIAL = "Polyserial"
    RV_COEFFICIENT = "RVCoefficient"
    TETRACHORIC = "Tetrachoric"
    WINSORIZED = "Winsorized"
    BLOMQVIST_BETA = "BlomqvistBeta"
    GOODMAN_KRUSKAL_GAMMA = "GoodmanKruskalGamma"
    KENDALL_TAU = "KendallTau"
    NORMAL_SCORES = "NormalScores"
    RANK_BISERIAL = "RankBiserial"
    SOMERS_D = "SomersD"
    SPEARMAN = "Spearman"
    WEIGHTED_TAU = "WeightedTau"
    ADJUSTED_MUTUAL_INFORMATION = "AdjustedMutualInformation"
    CHATTERJEE_XI = "ChatterjeeXi"
    CONTINGENCY_COEFFICIENT = "ContingencyCoefficient"
    CORRELATION_RATIO = "CorrelationRatio"
    CRAMERS_V = "CramersV"
    DISTANCE_CORRELATION = "DistanceCorrelation"
    GOODMAN_KRUSKAL_LAMBDA = "GoodmanKruskalLambda"
    GOODMAN_KRUSKAL_TAU = "GoodmanKruskalTau"
    HILBERT_SCHMIDT = "HilbertSchmidt"
    HOEFFDING_D = "HoeffdingD"
    MULTISCALE_GRAPH = "MultiscaleGraph"
    MUTUAL_INFORMATION = "MutualInformation"
    NEAREST_NEIGHBOR_MUTUAL_INFORMATION = "NearestNeighborMutualInformation"
    NORMALIZED_MUTUAL_INFORMATION = "NormalizedMutualInformation"
    THEILS_U = "TheilsU"
    TSCHUPROW_T = "TschuprowT"
    COHEN_KAPPA = "CohenKappa"
    INTRACLASS = "Intraclass"
    LIN_CONCORDANCE = "LinConcordance"
