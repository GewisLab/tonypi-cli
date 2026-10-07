from .surrogate import SurrogateModel, GaussianProcessModel
from .acquisition import AcquisitionFunction, UCB, ExpectedImprovement, ThompsonSampling

__all__ = [
    "SurrogateModel",
    "GaussianProcessModel",
    "AcquisitionFunction",
    "UCB",
    "ExpectedImprovement",
    "ThompsonSampling"
]
