"""GARCH(p, q). v0 targets GARCH(1,1); general (p,q) is a stretch goal."""
from __future__ import annotations


from volkit.models.base import BaseGARCH
from volkit.recursions import garch_recursion


class GARCH(BaseGARCH):
    family = "garch"

    def __init__(self, p: int = 1, q: int = 1, dist: str = "normal",
                 mean: str = "constant"):
        super().__init__(dist=dist, mean=mean)
        if (p, q) != (1, 1):
            raise NotImplementedError("v0 supports GARCH(1,1); generalize in M-stretch")
        self.p, self.q = p, q

    @property
    def param_names(self) -> list[str]:
        names = ["omega", "alpha", "beta"]
        return names + (["nu"] if self.dist == "t" else [])

    def recursion(self, params, eps, backcast):
        return garch_recursion(params["omega"], params["alpha"], params["beta"], eps, backcast)
