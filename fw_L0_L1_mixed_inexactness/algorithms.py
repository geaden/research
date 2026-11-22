"""Frank-Wolfe algorithms for (L0, L1)-smooth optimization with mixed gradient inexactness."""

from typing import Optional
import numpy as np

from common.algorithmx import Result
from common.algorithmx.fw import BaseFrankWolfe
from common.objectives import Objective
from common.oracles.lmo import LMO
from common.math_utils import ensure_non_zero

try:
    from .stopping_rules import InexactDualGapStoppingRule
except ImportError:
    from stopping_rules import InexactDualGapStoppingRule


class ProposedMixedInexactFW(BaseFrankWolfe):
    r"""Frank-Wolfe method with adaptive step size for (L0, L1)-smooth problems
    under mixed gradient inexactness (Algorithm 1 in the paper).

    Step size:
        h_k = min(1, G̃(x_k) / (e * L̂_k * ||d_k||^2)) when G̃(x_k) > 0,
        h_k = 0 when G̃(x_k) <= 0,
    where L̂_k = L0 + L1 * (||ĝ_k|| + δ) / (1 - α).
    """

    def __init__(
        self,
        obj: Objective,
        lmo: LMO,
        L0: float,
        L1: float,
        stopping_rule: InexactDualGapStoppingRule,
        max_iter: int = 300,
        tol: float = 1e-14,
        stop_on_rule: bool = False,
    ):
        super().__init__(obj=obj, lmo=lmo)
        assert L0 >= 0.0, "L0 must be non-negative"
        assert L1 >= 0.0, "L1 must be non-negative"

        self.L0 = L0
        self.L1 = L1
        self.stopping_rule = stopping_rule
        self.max_iter = max_iter
        self.tol = tol
        self.stop_on_rule = stop_on_rule

        self.gap_history: list[dict[str, float]] = []
        self.step_history: list[float] = []
        self.stopped_at: Optional[int] = None

    def _smoothness_bound(self, M_k: float) -> float:
        alpha = self.stopping_rule.alpha
        delta = self.stopping_rule.delta
        return self.L0 + self.L1 * (M_k + delta) / (1.0 - alpha)

    def run(self, x0: np.ndarray) -> Result:
        x = x0.copy()
        self.track(x)
        self.stopped_at = None

        for k in range(self.max_iter):
            g_hat = self._obj.grad(x)
            M_k = float(np.linalg.norm(g_hat))

            s_k = self._lmo(g_hat)
            d_k = s_k - x
            D_k = float(np.linalg.norm(d_k))

            gap_info = self.stopping_rule.compute_inexact_gap(g_hat, d_k)
            L_hat_k = self._smoothness_bound(M_k)
            gap_info["L_hat"] = L_hat_k
            self.gap_history.append(gap_info)

            if self.stopped_at is None and self.stopping_rule.check(g_hat, d_k):
                self.stopped_at = k
                if self.stop_on_rule:
                    break

            tilde_G = gap_info["tilde_G"]
            if tilde_G <= 0.0 or D_k <= 1e-12:
                h_k = 0.0
            elif L_hat_k <= 0.0:
                h_k = 1.0
            else:
                h_raw = tilde_G / (np.e * ensure_non_zero(L_hat_k) * (D_k ** 2))
                h_k = min(1.0, h_raw)

            self.step_history.append(h_k)
            x = x + h_k * d_k
            self.track(x)

        return Result(x0=x0.copy(), x_opt=x.copy())

    @property
    def metrics(self) -> dict:
        return {
            "gap_history": self.gap_history,
            "step_history": self.step_history,
            "stopped_at": self.stopped_at,
            "iterations": (
                self.stopped_at
                if self.stopped_at is not None and self.stop_on_rule
                else len(self.history) - 1
            ),
        }


class ClassicalMixedInexactFW(BaseFrankWolfe):
    """Classical Frank-Wolfe with 2/(k+2) step size under mixed gradient inexactness."""

    def __init__(
        self,
        obj: Objective,
        lmo: LMO,
        alpha: float = 0.0,
        delta: float = 0.0,
        max_iter: int = 300,
        tol: float = 1e-14,
        stopping_rule: Optional[InexactDualGapStoppingRule] = None,
    ):
        super().__init__(obj=obj, lmo=lmo)
        assert 0.0 <= alpha < 1.0, f"Alpha must be in [0, 1), got {alpha}"
        assert delta >= 0.0, f"Delta must be non-negative, got {delta}"

        self.alpha = alpha
        self.delta = delta
        self.max_iter = max_iter
        self.tol = tol
        self.stopping_rule = stopping_rule

        self.gap_history: list[dict[str, float]] = []
        self.step_history: list[float] = []
        self.stopped_at: Optional[int] = None

    def run(self, x0: np.ndarray) -> Result:
        x = x0.copy()
        self.track(x)
        self.stopped_at = None

        for k in range(self.max_iter):
            g_hat = self._obj.grad(x)
            M_k = float(np.linalg.norm(g_hat))

            s_k = self._lmo(g_hat)
            d_k = s_k - x
            D_k = float(np.linalg.norm(d_k))

            hat_G_k = float(-np.dot(g_hat, d_k))
            noise_bound = (self.alpha * M_k + self.delta) / (1.0 - self.alpha)
            tilde_G_k = hat_G_k - noise_bound * D_k

            self.gap_history.append(
                {
                    "tilde_G": tilde_G_k,
                    "hat_G": hat_G_k,
                    "M": M_k,
                    "D": D_k,
                    "noise_bound": noise_bound,
                }
            )

            if (
                self.stopping_rule is not None
                and self.stopped_at is None
                and self.stopping_rule.check(g_hat, d_k)
            ):
                self.stopped_at = k

            h_k = 2.0 / (k + 2.0)
            self.step_history.append(h_k)

            x = x + h_k * d_k
            self.track(x)

        return Result(x0=x0.copy(), x_opt=x.copy())

    @property
    def metrics(self) -> dict:
        return {
            "gap_history": self.gap_history,
            "step_history": self.step_history,
            "stopped_at": self.stopped_at,
            "iterations": len(self.history) - 1,
        }
