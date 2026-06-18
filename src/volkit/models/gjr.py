"""GJR-GARCH(1,1,1): adds a leverage term for negative shocks."""
from __future__ import annotations

from volkit.models.base import BaseGARCH
from volkit.recursions import gjr_recursion


class GJRGARCH(BaseGARCH):
    family = "gjr"

    @property
    def param_names(self):
        names = ["omega", "alpha", "gamma", "beta"]
        return names + (["nu"] if self.dist == "t" else [])

    def recursion(self, params, eps, backcast):
        return gjr_recursion(params["omega"], params["alpha"], params["gamma"],
                             params["beta"], eps, backcast)
