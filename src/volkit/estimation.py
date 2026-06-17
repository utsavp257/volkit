"""MLE driver: parameter transforms, optimization, standard errors.

Strategy (preferred): optimize UNCONSTRAINED transformed parameters and map back
to the constrained space, so scipy's L-BFGS-B/BFGS can be used without explicit
constraints. Alternative: SLSQP with inequality constraints. Pick one, document it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize


@dataclass
class FitOutput:
    params: dict[str, float]
    loglik: float
    sigma2: np.ndarray
    std_errors: dict[str, float]
    converged: bool
    n_obs: int


def transform_params(theta: np.ndarray, spec) -> dict[str, float]:
    """Map unconstrained theta -> constrained named params.

    e.g. omega = softplus(theta0); (alpha, beta) via a logistic map into the
    region alpha,beta>=0, alpha+beta<1; nu = 2 + softplus(theta_nu).
    TODO(impl): one transform per model spec; keep it invertible for warm starts.
    """
    raise NotImplementedError


def negloglik(theta: np.ndarray, eps: np.ndarray, spec) -> float:
    """Build sigma2 via the spec's recursion, evaluate the dist loglik, negate.

    TODO(impl): transform_params -> recursion -> distribution loglik. Return
    +inf on non-finite sigma2 so the optimizer backs away from bad regions.
    """
    raise NotImplementedError


def fit_mle(eps: np.ndarray, spec, x0: np.ndarray | None = None) -> FitOutput:
    """Run the optimizer and compute standard errors.

    TODO(impl):
      1. choose sensible starting values (e.g. omega=var*0.1, alpha=0.05,
         beta=0.9 mapped through the inverse transform).
      2. optimize.minimize(negloglik, ...) with L-BFGS-B.
      3. std errors: invert the numerical Hessian of negloglik at the optimum
         (numdifftools.Hessian), or use the OPG/BHHH estimator.
      4. delta-method the SEs through the parameter transform.
    """
    raise NotImplementedError
