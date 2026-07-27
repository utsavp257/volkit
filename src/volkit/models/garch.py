"""GARCH(p, q). Only GARCH(1,1) is implemented; general lag orders are not."""
from __future__ import annotations

from volkit.models.base import BaseGARCH
from volkit.recursions import garch_recursion


class GARCH(BaseGARCH):
    family = "garch"

    def __init__(self, p: int = 1, q: int = 1, dist: str = "normal",
                 mean: str = "constant"):
        super().__init__(dist=dist, mean=mean)
        if (p, q) != (1, 1):
            raise NotImplementedError("only GARCH(1,1) is supported")
        self.p, self.q = p, q

    @property
    def param_names(self) -> list[str]:
        return ["omega", "alpha", "beta"] + self._tail_param_names()

    def recursion(self, params, eps, backcast):
        return garch_recursion(
            params["omega"], params["alpha"], params["beta"], eps, backcast
        )
