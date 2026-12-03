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


class AdaptiveMixedInexactFW(BaseFrankWolfe):
    r"""Adaptive Frank-Wolfe method with automatic selection of local (L0, L1)
    parameters under mixed gradient inexactness.

    At each iteration k with \widetilde{G}(x_k) > 0, local parameters (L_{0,k}, L_{1,k})
    are first relaxed and then adjusted via backtracking until the quadratic upper
    bound (1.10):
        f(x_k + h_k d_k) <= f(x_k) - h_k \widetilde{G}(x_k) + 0.5 * e * \widehat{L}_k * h_k^2 * D_k^2
    is satisfied, where \widehat{L}_k = L_{0,k} + L_{1,k} * (M_k + \delta) / (1 - \alpha).
    """

    _L_MAX = 1e10

    def __init__(
        self,
        obj: Objective,
        lmo: LMO,
        L0: float,
        L1: float,
        stopping_rule: InexactDualGapStoppingRule,
        rho: float = 2.0,
        max_iter: int = 300,
        tol: float = 1e-14,
        stop_on_rule: bool = False,
    ):
        super().__init__(obj=obj, lmo=lmo)
        assert rho > 1.0, "rho must be > 1"
        assert L0 >= 0.0, "L0 must be non-negative"
        assert L1 >= 0.0, "L1 must be non-negative"

        self.L0 = L0
        self.L1 = L1
        self.rho = rho
        self.stopping_rule = stopping_rule
        self.max_iter = max_iter
        self.tol = tol
        self.stop_on_rule = stop_on_rule

        self.gap_history: list[dict[str, float]] = []
        self.step_history: list[float] = []
        self.stopped_at: Optional[int] = None

    def _conv_factor(self, M_k: float, l0: float, l1: float) -> float:
        alpha = self.stopping_rule.alpha
        delta = self.stopping_rule.delta
        return ensure_non_zero(l0 + l1 * (M_k + delta) / (1.0 - alpha))

    def run(self, x0: np.ndarray) -> Result:
        x = x0.copy()
        self.track(x)
        self.stopped_at = None
        l0 = ensure_non_zero(self.L0)
        l1 = ensure_non_zero(self.L1)
        flip = False

        alpha = self.stopping_rule.alpha
        delta = self.stopping_rule.delta

        for k in range(self.max_iter):
            g_hat = self._obj.grad(x)
            M_k = float(np.linalg.norm(g_hat))

            s_k = self._lmo(g_hat)
            d_k = s_k - x
            D_k = float(np.linalg.norm(d_k))

            gap_info = self.stopping_rule.compute_inexact_gap(g_hat, d_k)
            tilde_G = gap_info["tilde_G"]

            if self.stopped_at is None and self.stopping_rule.check(g_hat, d_k):
                self.stopped_at = k
                if self.stop_on_rule:
                    gap_info["L_hat"] = self._conv_factor(M_k, l0, l1)
                    self.gap_history.append(gap_info)
                    break

            if tilde_G <= 0.0 or D_k <= 1e-12:
                gap_info["L_hat"] = self._conv_factor(M_k, l0, l1)
                self.gap_history.append(gap_info)
                self.step_history.append(0.0)
                self.track(x)
                continue

            grad_bound = (M_k + delta) / (1.0 - alpha)
            conv_factor = self._conv_factor(M_k, l0, l1)
            l0 /= self.rho + l0 / conv_factor
            l1 /= self.rho + l1 * grad_bound / conv_factor

            f_curr = float(self._obj(x))
            h_k = 0.0
            x_next = x
            for _ in range(60):
                conv_factor = self._conv_factor(M_k, l0, l1)
                h_k = min(1.0, tilde_G / (np.e * conv_factor * (D_k ** 2)))
                x_next = x + h_k * d_k
                rhs = (
                    f_curr
                    - h_k * tilde_G
                    + 0.5 * np.e * conv_factor * (h_k ** 2) * (D_k ** 2)
                )
                if float(self._obj(x_next)) <= rhs + 1e-15:
                    break
                if not flip:
                    l0 = min(l0 * (self.rho - l0 / conv_factor), self._L_MAX)
                else:
                    l1 = min(
                        l1 * (self.rho - l1 * grad_bound / conv_factor),
                        self._L_MAX,
                    )
                flip = not flip

            gap_info["L_hat"] = conv_factor
            self.gap_history.append(gap_info)
            self.step_history.append(h_k)
            x = x_next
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
