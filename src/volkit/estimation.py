"""MLE driver: parameter transforms, optimization, standard errors.

Strategy: optimize **unconstrained** transformed parameters and map them back
to the constrained space, so SciPy's L-BFGS-B can be used without explicit
constraint machinery. The transforms below guarantee, by construction:

* ``omega > 0``                    (softplus)               [GARCH/GJR]
* ``alpha, beta >= 0``, ``alpha + beta < 1``    (persistence x simplex split)
* ``alpha, gamma, beta >= 0``, ``alpha + beta + gamma/2 < 1``   (GJR, 3-way split)
* ``|beta| < 1``                   (tanh)                   [EGARCH; omega, alpha,
                                                             gamma are free reals]
* ``nu > 2``                       (2 + softplus)           [Student-t]
* ``mu`` free real                                          [constant mean]

Standard errors come from the inverse numerical Hessian of the negative
log-likelihood in the *unconstrained* space, pushed through the transform with
the delta method (numerical Jacobian), so the reported SEs are in the natural
(constrained) parameter space.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import optimize

from volkit.distributions import (
    normal_loglik,
    normal_loglik_obs,
    skewt_loglik,
    skewt_loglik_obs,
    student_t_loglik,
    student_t_loglik_obs,
)

_BIG = 1e10  # finite penalty handed to the optimizer for invalid parameter regions


@dataclass
class FitOutput:
    params: dict[str, float]
    loglik: float
    sigma2: np.ndarray
    std_errors: dict[str, float]
    converged: bool
    n_obs: int
    eps: np.ndarray


# --------------------------------------------------------------------------- #
# Scalar transform helpers (numerically stable)                               #
# --------------------------------------------------------------------------- #
def _softplus(x: float) -> float:
    return float(np.logaddexp(0.0, x))


def _inv_softplus(y: float) -> float:
    # inverse of log(1+e^x); softplus output is always > 0, but floor the input
    # so a boundary parameter (e.g. omega -> 0) maps to a finite theta, not -inf.
    y = max(float(y), 1e-12)
    return float(y + np.log1p(-np.exp(-y)))


def _sigmoid(x: float) -> float:
    return float(0.5 * (1.0 + np.tanh(0.5 * x)))


def _logit(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return float(np.log(p / (1.0 - p)))


def _atanh(x: float) -> float:
    # clamp into (-1, 1) so |beta| or |lambda| at the boundary stays finite
    x = min(max(float(x), -1.0 + 1e-12), 1.0 - 1e-12)
    return float(np.arctanh(x))


def _log_ratio(num: float, den: float) -> float:
    # warm-start-safe log(num/den) with both shares floored away from zero
    return float(np.log(max(num, 1e-12) / max(den, 1e-12)))


# --------------------------------------------------------------------------- #
# Parameter layout                                                            #
# --------------------------------------------------------------------------- #
def _core_names(family: str) -> list[str]:
    if family == "garch":
        return ["omega", "alpha", "beta"]
    if family in ("gjr", "egarch"):
        return ["omega", "alpha", "gamma", "beta"]
    raise ValueError(f"unknown family {family!r}")


def _tail_names(dist: str) -> list[str]:
    if dist == "t":
        return ["nu"]
    if dist == "skewt":
        return ["nu", "lambda"]
    return []


def param_layout(spec) -> list[str]:
    """Ordered names of the estimated parameters (matches the theta vector)."""
    names: list[str] = []
    if spec.mean == "constant":
        names.append("mu")
    names += _core_names(spec.family)
    names += _tail_names(spec.dist)
    return names


# --------------------------------------------------------------------------- #
# Transforms: unconstrained theta  <->  constrained named params              #
# --------------------------------------------------------------------------- #
def transform_params(theta: np.ndarray, spec) -> dict[str, float]:
    """Map an unconstrained ``theta`` vector to a constrained named-param dict."""
    theta = np.asarray(theta, dtype=float)
    out: dict[str, float] = {}
    i = 0
    if spec.mean == "constant":
        out["mu"] = float(theta[i])
        i += 1

    if spec.family == "garch":
        out["omega"] = _softplus(theta[i])
        persistence = _sigmoid(theta[i + 1])          # alpha + beta in (0, 1)
        split = _sigmoid(theta[i + 2])                # alpha share
        out["alpha"] = persistence * split
        out["beta"] = persistence * (1.0 - split)
        i += 3
    elif spec.family == "gjr":
        out["omega"] = _softplus(theta[i])
        s = _sigmoid(theta[i + 1])                    # alpha + beta + gamma/2 in (0,1)
        e1, e2 = np.exp(theta[i + 2]), np.exp(theta[i + 3])
        z = e1 + e2 + 1.0                             # softmax over (alpha, gamma/2, beta)
        out["alpha"] = s * (e1 / z)
        out["gamma"] = s * (e2 / z) * 2.0
        out["beta"] = s * (1.0 / z)
        i += 4
    elif spec.family == "egarch":
        out["omega"] = float(theta[i])                # log-variance intercept (free)
        out["alpha"] = float(theta[i + 1])            # magnitude effect (free)
        out["gamma"] = float(theta[i + 2])            # sign/leverage effect (free)
        out["beta"] = float(np.tanh(theta[i + 3]))    # |beta| < 1
        i += 4
    else:  # pragma: no cover - guarded earlier
        raise ValueError(f"unknown family {spec.family!r}")

    if spec.dist in ("t", "skewt"):
        out["nu"] = 2.0 + _softplus(theta[i])
        i += 1
    if spec.dist == "skewt":
        out["lambda"] = float(np.tanh(theta[i]))  # |lambda| < 1
        i += 1
    return out


def inverse_transform(params: dict[str, float], spec) -> np.ndarray:
    """Map constrained named params back to an unconstrained ``theta`` (warm starts)."""
    theta: list[float] = []
    if spec.mean == "constant":
        theta.append(params["mu"])

    if spec.family == "garch":
        persistence = params["alpha"] + params["beta"]
        theta.append(_inv_softplus(params["omega"]))
        theta.append(_logit(persistence))
        theta.append(_logit(params["alpha"] / persistence))
    elif spec.family == "gjr":
        s = params["alpha"] + params["beta"] + params["gamma"] / 2.0
        w_a = params["alpha"] / s
        w_g = (params["gamma"] / 2.0) / s
        w_b = params["beta"] / s
        theta.append(_inv_softplus(params["omega"]))
        theta.append(_logit(s))
        theta.append(_log_ratio(w_a, w_b))
        theta.append(_log_ratio(w_g, w_b))
    elif spec.family == "egarch":
        theta.append(params["omega"])
        theta.append(params["alpha"])
        theta.append(params["gamma"])
        theta.append(_atanh(params["beta"]))

    if spec.dist in ("t", "skewt"):
        theta.append(_inv_softplus(params["nu"] - 2.0))
    if spec.dist == "skewt":
        theta.append(_atanh(params["lambda"]))
    return np.asarray(theta, dtype=float)


# --------------------------------------------------------------------------- #
# Backcast (variance recursion seed)                                          #
# --------------------------------------------------------------------------- #
def backcast(eps: np.ndarray, lam: float = 0.94, tau: int = 75) -> float:
    """Seed ``sigma2[0]`` with an exponentially weighted average of ``eps^2``.

    We use the RiskMetrics-style EWMA backcast (decay ``lam=0.94`` over the
    first ``tau`` observations) rather than a flat sample variance. Both are
    defensible seeds for the unobserved pre-sample variance, but the EWMA
    weighting matches the ``arch`` oracle and standard practice, which removes
    an otherwise O(1) level offset in the log-likelihood (the seed only
    perturbs the first handful of ``sigma2[t]`` before the recursion forgets
    it). The choice does not affect parameter estimates beyond rounding.
    """
    e2 = eps ** 2
    m = min(tau, e2.shape[0])
    w = lam ** np.arange(m)
    w /= w.sum()
    return float(np.dot(w, e2[:m]))


# --------------------------------------------------------------------------- #
# Objective                                                                   #
# --------------------------------------------------------------------------- #
def _sigma2_and_eps(params: dict[str, float], y: np.ndarray, spec):
    mu = params.get("mu", 0.0)
    eps = y - mu
    sigma2 = spec.recursion(params, eps, backcast(eps))
    return sigma2, eps


def negloglik(theta: np.ndarray, y: np.ndarray, spec) -> float:
    """Transform -> recursion -> distribution log-likelihood -> negate.

    Returns a large finite penalty (not inf) on invalid parameter regions so
    L-BFGS-B steps away rather than failing on a NaN.
    """
    params = transform_params(theta, spec)
    sigma2, eps = _sigma2_and_eps(params, y, spec)
    if not np.all(np.isfinite(sigma2)) or np.any(sigma2 <= 0.0):
        return _BIG
    if spec.dist == "t":
        ll = student_t_loglik(eps, sigma2, params["nu"])
    elif spec.dist == "skewt":
        ll = skewt_loglik(eps, sigma2, params["nu"], params["lambda"])
    else:
        ll = normal_loglik(eps, sigma2)
    if not np.isfinite(ll):
        return _BIG
    return -float(ll)


# --------------------------------------------------------------------------- #
# Starting values                                                             #
# --------------------------------------------------------------------------- #
def _default_params(y: np.ndarray, spec) -> dict[str, float]:
    var = float(np.var(y))
    params: dict[str, float] = {}
    if spec.mean == "constant":
        params["mu"] = float(np.mean(y))

    if spec.family == "garch":
        alpha, beta = 0.05, 0.90
        params.update(omega=var * (1.0 - alpha - beta), alpha=alpha, beta=beta)
    elif spec.family == "gjr":
        alpha, gamma, beta = 0.03, 0.06, 0.90
        persistence = alpha + beta + gamma / 2.0
        params.update(
            omega=var * (1.0 - persistence), alpha=alpha, gamma=gamma, beta=beta
        )
    elif spec.family == "egarch":
        beta = 0.95
        params.update(
            omega=float(np.log(var)) * (1.0 - beta),
            alpha=0.10,
            gamma=-0.05,
            beta=beta,
        )

    if spec.dist in ("t", "skewt"):
        params["nu"] = 8.0
    if spec.dist == "skewt":
        params["lambda"] = -0.1  # mild negative skew start (typical for equities)
    return params


# --------------------------------------------------------------------------- #
# Standard errors                                                             #
# --------------------------------------------------------------------------- #
_MAX_COND = 1e12  # reject SEs from a Hessian this ill-conditioned


def _transform_vec(theta: np.ndarray, spec) -> np.ndarray:
    p = transform_params(theta, spec)
    return np.asarray([p[n] for n in param_layout(spec)], dtype=float)


def _boundary_params(params: dict[str, float], spec) -> set[str]:
    """Names of parameters sitting on a constraint boundary.

    Standard asymptotic (symmetric) standard errors are invalid for a parameter
    on the edge of its feasible set, so these are flagged and their SEs voided.
    """
    tol = 1e-4
    flagged: set[str] = set()
    if spec.family in ("garch", "gjr"):
        for k in ("alpha", "gamma", "beta"):
            if k in params and params[k] < tol:
                flagged.add(k)
        persistence = params.get("alpha", 0.0) + params.get("beta", 0.0)
        if spec.family == "gjr":
            persistence += params.get("gamma", 0.0) / 2.0
        if persistence > 1.0 - tol:  # near the stationarity boundary
            flagged.update(k for k in ("alpha", "beta", "gamma") if k in params)
    else:  # egarch: only |beta| < 1 is a hard constraint
        if abs(params["beta"]) > 1.0 - tol:
            flagged.add("beta")
    if spec.dist in ("t", "skewt") and params["nu"] < 2.0 + 1e-3:
        flagged.add("nu")
    if spec.dist == "skewt" and abs(params["lambda"]) > 1.0 - tol:
        flagged.add("lambda")
    return flagged


def _loglik_contribs(theta: np.ndarray, y: np.ndarray, spec) -> np.ndarray:
    """Per-observation log-likelihood contributions at ``theta`` (for the OPG)."""
    params = transform_params(theta, spec)
    sigma2, eps = _sigma2_and_eps(params, y, spec)
    if spec.dist == "t":
        return student_t_loglik_obs(eps, sigma2, params["nu"])
    if spec.dist == "skewt":
        return skewt_loglik_obs(eps, sigma2, params["nu"], params["lambda"])
    return normal_loglik_obs(eps, sigma2)


def _standard_errors(
    theta_hat: np.ndarray, y: np.ndarray, spec, cov_type: str = "robust"
) -> dict[str, float]:
    """Standard errors in the natural (constrained) parameter space.

    ``cov_type``:

    * ``"robust"`` — Bollerslev-Wooldridge sandwich ``H^{-1} (G'G) H^{-1}``,
      where ``H`` is the Hessian of the negative log-likelihood (observed
      information) and ``G`` is the matrix of per-observation score vectors.
      Valid under distributional misspecification (QMLE); this is ``arch``'s
      default and ours.
    * ``"hessian"`` — inverse observed information ``H^{-1}`` (valid only if the
      innovation distribution is correctly specified).

    Returns NaNs (and warns) if the Hessian is too ill-conditioned to trust —
    e.g. a parameter sitting on its constraint boundary.
    """
    names = param_layout(spec)
    nan = {n: float("nan") for n in names}
    try:
        import numdifftools as nd

        hess = nd.Hessian(lambda th: negloglik(th, y, spec))(theta_hat)
        if not np.all(np.isfinite(hess)) or np.linalg.cond(hess) > _MAX_COND:
            warnings.warn(
                f"{type(spec).__name__}: Hessian is ill-conditioned; standard "
                "errors are unreliable (a parameter may be on its boundary).",
                stacklevel=2,
            )
            return nan
        h_inv = np.linalg.inv(hess)

        if cov_type == "robust":
            scores = nd.Jacobian(lambda th: _loglik_contribs(th, y, spec))(theta_hat)
            opg = scores.T @ scores
            cov_theta = h_inv @ opg @ h_inv
        elif cov_type == "hessian":
            cov_theta = h_inv
        else:
            raise ValueError(f"unknown cov_type {cov_type!r}")

        # delta method: cov(g(theta)) = J cov(theta) J^T
        jac = nd.Jacobian(lambda th: _transform_vec(th, spec))(theta_hat)
        cov = jac @ cov_theta @ jac.T
        se = np.sqrt(np.diag(cov))

        # Void SEs for parameters on a constraint boundary (e.g. alpha -> 0):
        # the transform Jacobian collapses and the asymptotic-normal SE does not
        # hold there, so report NaN rather than false precision and flag them.
        on_boundary = _boundary_params(transform_params(theta_hat, spec), spec)
        out: dict[str, float] = {}
        boundary: list[str] = []
        for n, s in zip(names, se):
            if not np.isfinite(s) or s <= 1e-8 or n in on_boundary:
                out[n] = float("nan")
                boundary.append(n)
            else:
                out[n] = float(s)
        if boundary:
            warnings.warn(
                f"{type(spec).__name__}: standard error(s) undefined for "
                f"{', '.join(boundary)} (parameter on a constraint boundary).",
                stacklevel=2,
            )
        return out
    except np.linalg.LinAlgError:
        return nan


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #
def fit_mle(
    y: np.ndarray, spec, x0: np.ndarray | None = None, se: bool = True,
    warn: bool = True, cov_type: str = "robust",
) -> FitOutput:
    """Maximum-likelihood estimation for a GARCH-family ``spec``.

    Parameters
    ----------
    y : np.ndarray
        Return series (already in the desired scale).
    spec : BaseGARCH
        Provides ``family``, ``dist``, ``mean``, ``param_names``, ``recursion``.
    x0 : np.ndarray, optional
        Unconstrained warm-start vector (e.g. ``inverse_transform`` of a prior
        fit). Used by the rolling backtest to accelerate re-estimation.
    se : bool
        Compute standard errors (numerical Hessian + delta method). Set to
        ``False`` in the rolling backtest, where only point estimates are
        needed and the Hessian dominates the per-refit cost.
    warn : bool
        Emit a warning if the optimizer reports non-convergence. The rolling
        backtest sets this ``False`` and tracks failures itself.
    cov_type : {"robust", "hessian"}
        Standard-error estimator; "robust" is the Bollerslev-Wooldridge
        sandwich (default), "hessian" the inverse observed information.
    """
    y = np.ascontiguousarray(y, dtype=np.float64)
    if x0 is None:
        x0 = inverse_transform(_default_params(y, spec), spec)

    res = optimize.minimize(
        negloglik, x0, args=(y, spec), method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8},
    )

    # L-BFGS-B frequently reports ABNORMAL_TERMINATION_IN_LNSRCH at a perfectly
    # flat optimum (the line search can't improve a point that is already
    # optimal). Treat a small gradient as converged so the warning flags real
    # failures, not these false alarms. The threshold is relative to the
    # objective so it scales with the sample size.
    converged = bool(res.success)
    grad = getattr(res, "jac", None)
    if not converged and grad is not None and np.all(np.isfinite(grad)):
        gtol = 1e-4 * max(1.0, abs(float(res.fun)))
        converged = float(np.max(np.abs(grad))) <= gtol

    if warn and not converged:
        warnings.warn(
            f"{type(spec).__name__} MLE did not converge: {res.message}",
            stacklevel=2,
        )

    params = transform_params(res.x, spec)
    sigma2, eps = _sigma2_and_eps(params, y, spec)
    std_errors = (
        _standard_errors(res.x, y, spec, cov_type=cov_type)
        if se
        else {n: float("nan") for n in param_layout(spec)}
    )

    return FitOutput(
        params=params,
        loglik=-float(res.fun),
        sigma2=sigma2,
        std_errors=std_errors,
        converged=converged,
        n_obs=int(y.shape[0]),
        eps=eps,
    )
