"""Quasi-Newton and Newton-type optimisers for small neural networks, in NumPy."""

from .mlp import MLP
from .optimizers import LBFGS, Adam, GradientDescent, NewtonCG, SteihaugTR

__all__ = ["MLP", "LBFGS", "Adam", "GradientDescent", "NewtonCG", "SteihaugTR"]
__version__ = "1.0.0"
