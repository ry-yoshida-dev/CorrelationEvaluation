"""Type aliases for correlation data."""

from data_scaler import FeatureScaling, ScalingParameters

type ScalingMethod = FeatureScaling | ScalingParameters
