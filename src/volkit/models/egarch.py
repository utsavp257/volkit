"""EGARCH(1,1): log-variance, asymmetric, no positivity constraints."""
from __future__ import annotations

import numpy as np

from volkit.models.base import BaseGARCH
from volkit.recursions import egarch_recursion


class EGARCH(BaseGARCH):
    @property
    def param_names(self):
        names = ["omega", "alpha", "gamma", "beta"]
        return names + (["nu"] if self.dist == "t" else [])

    def recursion(self, params, eps, backcast):
        e_abs_z = np.sqrt(2.0 / np.pi)  # Gaussian; adjust for t innovations
        return egarch_recursion(params["omega"], params["alpha"], params["gamma"],
                                params["beta"], eps, backcast, e_abs_z)
