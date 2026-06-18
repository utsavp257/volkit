"""EGARCH(1,1): log-variance, asymmetric, no positivity constraints."""
from __future__ import annotations

import numpy as np

from volkit.distributions import e_abs_standardized_t
from volkit.models.base import BaseGARCH
from volkit.recursions import egarch_recursion


class EGARCH(BaseGARCH):
    family = "egarch"

    @property
    def param_names(self):
        names = ["omega", "alpha", "gamma", "beta"]
        return names + (["nu"] if self.dist == "t" else [])

    def recursion(self, params, eps, backcast):
        if self.dist == "t":
            e_abs_z = e_abs_standardized_t(params["nu"])
        else:
            e_abs_z = np.sqrt(2.0 / np.pi)  # E|z| for a standard normal
        return egarch_recursion(params["omega"], params["alpha"], params["gamma"],
                                params["beta"], eps, backcast, e_abs_z)
