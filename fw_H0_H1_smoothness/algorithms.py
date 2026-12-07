"""Frank-Wolfe algorithms for optimization under (H0, H1)-smoothness."""

from typing import Optional
import numpy as np

from common.algorithmx import Result
from common.algorithmx.fw import BaseFrankWolfe
from common.objectives import Objective
from common.oracles.lmo import LMO
from common.math_utils import ensure_non_zero

try:
    from .stopping_rules import DualGapStoppingRule, GapClippedStoppingRule
except ImportError:
    from stopping_rules import DualGapStoppingRule, GapClippedStoppingRule


StoppingRuleType = DualGapStoppingRule


class GapDenominatorH0H1FW(BaseFrankWolfe):
    r"""Frank-Wolfe method for (H0, H1)-smooth functions with dual-gap curvature bound.

    For a \gamma-quasar-convex function f on Q (\gamma \in (0, 1], with \gamma = 1
    for standard convex functions) and s^k \in \argmin_{s \in Q} \langle \nabla f(x^k), s \rangle,
    one has
        0 <= f(x^k) - f* <= (1 / \gamma) \langle \nabla f(x^k), x^k - s^k \rangle
                         = (1 / \gamma) |\langle \nabla f(x^k), d^k \rangle| = G_k / \gamma.
    In Regime 1 (for \gamma-quasar-convex functions where f(x^k) - f* <= G_k / \gamma),
    replacing the gradient norm in the (L0, L1)-smooth denominator by G_k / \gamma
    and using the quadratic upper bound from Lemma 7 of Vaswani, Sun, and Babanezhad (2026)
    yields the curvature bound and short step size without any estimate of f* or factor e:
        \widehat{H}_k = H0 + (H1 / \gamma) * G_k,
        h_k = min(1, G_k / (2 * \widehat{H}_k * ||d^k||^2)).
    """

    def __init__(
        self,
        obj: Objective,
        lmo: LMO,
        H0: float,
        H1: float,
        stopping_rule: Optional[DualGapStoppingRule] = None,
        gamma: float = 1.0,
        max_iter: int = 300,
        tol: float = 1e-14,
        stop_on_rule: bool = True,
        use_phi_in_denom: bool = False,
    ):
        super().__init__(obj=obj, lmo=lmo)
        assert H0 >= 0, "H0 must be non-negative"
        assert H1 >= 0, "H1 must be non-negative"
        assert 0.0 < gamma <= 1.0, "gamma must be in (0, 1]"

        self.H0 = H0
        self.H1 = H1
        self.gamma = gamma
        self.stopping_rule = stopping_rule
        self.max_iter = max_iter
        self.tol = tol
        self.stop_on_rule = stop_on_rule
        self.use_phi_in_denom = use_phi_in_denom

        self.gap_history: list[dict[str, float]] = []
        self.step_history: list[float] = []
        self.stopped_at: Optional[int] = None
        self.T1: int = 0
        self.T2: int = 0
        self.T3: int = 0

    def _smoothness_bound(self, r_bound: float) -> float:
        """Compute upper curvature bound H0 + H1 * r_bound."""
        return self.H0 + self.H1 * max(0.0, r_bound)

    def run(self, x0: np.ndarray) -> Result:
        x = x0.copy()
        self.track(x)
        self.stopped_at = None
        self.T1 = 0
        self.T2 = 0
        self.T3 = 0

        for k in range(self.max_iter):
            f_val = float(self._obj(x))
            grad = self._obj.grad(x)
            s_k = self._lmo(grad)
            d_k = s_k - x
            D_k = float(np.linalg.norm(d_k))

            if self.stopping_rule is not None:
                info = self.stopping_rule.compute_metrics(f_val, grad, d_k)
                self.gap_history.append(info)
                if self.stopped_at is None and self.stopping_rule.check(
                    f_val, grad, d_k
                ):
                    self.stopped_at = k
                    if self.stop_on_rule:
                        break
                G_k = info["G"]
                r_check = info["r_check"]
                phi_k = info["phi"]
                has_f_low = self.stopping_rule.f_low is not None
            else:
                G_k = float(abs(np.dot(grad, d_k)))
                M_k = float(np.linalg.norm(grad))
                r_check = G_k
                phi_k = G_k
                has_f_low = False
                self.gap_history.append(
                    {"G": G_k, "r_check": G_k, "phi": G_k, "D": D_k, "M": M_k}
                )

            if not has_f_low:
                denom_residual = G_k / self.gamma
                numerator = G_k
            elif self.use_phi_in_denom:
                denom_residual = phi_k / self.gamma
                numerator = G_k
            else:
                denom_residual = r_check
                numerator = phi_k


            H_hat_k = self._smoothness_bound(denom_residual)

            if D_k > 1e-12 and numerator > 0:
                h_raw = numerator / (2.0 * ensure_non_zero(H_hat_k) * (D_k ** 2))
                h_k = min(1.0, h_raw)
            else:
                h_k = 0.0

            if self.stopped_at is None or k < self.stopped_at:
                if h_k < 1.0:
                    if self.H1 * denom_residual >= self.H0:
                        self.T1 += 1
                    else:
                        self.T2 += 1
                else:
                    self.T3 += 1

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
            "T1": self.T1,
            "T2": self.T2,
            "T3": self.T3,
            "iterations": (
                self.stopped_at
                if self.stopped_at is not None
                else len(self.history) - 1
            ),
        }


# Backward-compatible alias
GapClippedH0H1FW = GapDenominatorH0H1FW


class L0L1FW(BaseFrankWolfe):
    r"""Frank-Wolfe method with (L0, L1)-smooth step size for comparison.

    Uses ||\nabla f(x^k)|| in the denominator:
        \widehat{L}_k = L0 + L1 * ||\nabla f(x^k)||,
        h_k = min(1, G(x^k) / (e * \widehat{L}_k * ||d^k||^2)).
    """

    def __init__(
        self,
        obj: Objective,
        lmo: LMO,
        L0: float,
        L1: float,
        stopping_rule: Optional[DualGapStoppingRule] = None,
        max_iter: int = 300,
        tol: float = 1e-14,
        stop_on_rule: bool = True,
    ):
        super().__init__(obj=obj, lmo=lmo)
        assert L0 >= 0, "L0 must be non-negative"
        assert L1 >= 0, "L1 must be non-negative"

        self.L0 = L0
        self.L1 = L1
        self.stopping_rule = stopping_rule
        self.max_iter = max_iter
        self.tol = tol
        self.stop_on_rule = stop_on_rule

        self.gap_history: list[dict[str, float]] = []
        self.step_history: list[float] = []
        self.stopped_at: Optional[int] = None
        self.T1: int = 0
        self.T2: int = 0
        self.T3: int = 0

    def run(self, x0: np.ndarray) -> Result:
        x = x0.copy()
        self.track(x)
        self.stopped_at = None
        self.T1 = 0
        self.T2 = 0
        self.T3 = 0

        for k in range(self.max_iter):
            f_val = float(self._obj(x))
            grad = self._obj.grad(x)
            s_k = self._lmo(grad)
            d_k = s_k - x
            D_k = float(np.linalg.norm(d_k))
            M_k = float(np.linalg.norm(grad))

            if self.stopping_rule is not None:
                info = self.stopping_rule.compute_metrics(f_val, grad, d_k)
                self.gap_history.append(info)
                if self.stopped_at is None and self.stopping_rule.check(
                    f_val, grad, d_k
                ):
                    self.stopped_at = k
                    if self.stop_on_rule:
                        break
                G_k = info["G"]
            else:
                G_k = float(abs(np.dot(grad, d_k)))
                self.gap_history.append(
                    {"G": G_k, "r_check": G_k, "phi": G_k, "D": D_k, "M": M_k}
                )

            L_hat_k = self.L0 + self.L1 * M_k

            if D_k > 1e-12 and G_k > 0:
                h_raw = G_k / (np.e * ensure_non_zero(L_hat_k) * (D_k ** 2))
                h_k = min(1.0, h_raw)
            else:
                h_k = 0.0

            if self.stopped_at is None or k < self.stopped_at:
                if h_k < 1.0:
                    if self.L1 * M_k >= self.L0:
                        self.T1 += 1
                    else:
                        self.T2 += 1
                else:
                    self.T3 += 1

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
            "T1": self.T1,
            "T2": self.T2,
            "T3": self.T3,
            "iterations": (
                self.stopped_at
                if self.stopped_at is not None
                else len(self.history) - 1
            ),
        }


class ClassicalH0H1FW(BaseFrankWolfe):
    """Classical Frank-Wolfe with step h_k = 2 / (k + 2) for baseline comparison."""

    def __init__(
        self,
        obj: Objective,
        lmo: LMO,
        max_iter: int = 300,
        tol: float = 1e-14,
        stopping_rule: Optional[StoppingRuleType] = None,
    ):
        super().__init__(obj=obj, lmo=lmo)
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
            f_val = float(self._obj(x))
            grad = self._obj.grad(x)
            s_k = self._lmo(grad)
            d_k = s_k - x

            if self.stopping_rule is not None:
                info = self.stopping_rule.compute_metrics(f_val, grad, d_k)
                self.gap_history.append(info)
                if self.stopped_at is None and self.stopping_rule.check(
                    f_val, grad, d_k
                ):
                    self.stopped_at = k
            else:
                G_k = float(-np.dot(grad, d_k))
                self.gap_history.append(
                    {
                        "G": G_k,
                        "D": float(np.linalg.norm(d_k)),
                        "M": float(np.linalg.norm(grad)),
                    }
                )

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


class AdaptiveH0H1FW(BaseFrankWolfe):
    """Backtracking adaptive (H0, H1)-Frank-Wolfe algorithm."""

    _H_0_max = 1e10
    _H_1_max = 1e10

    def __init__(
        self,
        obj: Objective,
        lmo: LMO,
        H0: float,
        H1: float,
        stopping_rule: GapClippedStoppingRule,
        rho: float = 2.0,
        max_iter: int = 300,
        tol: float = 1e-14,
        stop_on_rule: bool = True,
    ):
        super().__init__(obj=obj, lmo=lmo)
        assert rho >= 1.0, "rho must be >= 1"
        assert H0 >= 0, "H0 must be non-negative"
        assert H1 >= 0, "H1 must be non-negative"
        self.H0 = H0
        self.H1 = H1
        self.rho = rho
        self.stopping_rule = stopping_rule
        self.max_iter = max_iter
        self.tol = tol
        self.stop_on_rule = stop_on_rule

        self.gap_history: list[dict[str, float]] = []
        self.step_history: list[float] = []
        self.stopped_at: Optional[int] = None

    @staticmethod
    def _conv_factor(r_check: float, H0: float, H1: float) -> float:
        return ensure_non_zero(H0 + H1 * max(0.0, r_check))

    def run(self, x0: np.ndarray) -> Result:
        x = x0.copy()
        self.track(x)
        self.stopped_at = None
        H0 = ensure_non_zero(self.H0)
        H1 = ensure_non_zero(self.H1)
        flip = False

        for _ in range(self.max_iter):
            f_val = float(self._obj(x))
            grad = self._obj.grad(x)
            s_k = self._lmo(grad)
            d_k = s_k - x
            D_k = float(np.linalg.norm(d_k))

            info = self.stopping_rule.compute_metrics(f_val, grad, d_k)
            self.gap_history.append(info)
            phi_k = info["phi"]
            r_check = info["r_check"]

            if self.stopped_at is None and self.stopping_rule.check(f_val, grad, d_k):
                self.stopped_at = len(self.gap_history) - 1
                if self.stop_on_rule:
                    break

            if D_k <= 1e-12 or phi_k <= 0:
                self.step_history.append(0.0)
                self.track(x)
                continue

            conv_factor = self._conv_factor(r_check, H0, H1)
            H0 /= self.rho + H0 / conv_factor
            H1 /= self.rho + H1 * r_check / conv_factor

            for _ in range(60):
                conv_factor = self._conv_factor(r_check, H0, H1)
                h_k = min(1.0, phi_k / (2.0 * conv_factor * (D_k ** 2)))
                x_next = x + h_k * d_k
                if (
                    float(self._obj(x_next))
                    <= f_val
                    - h_k * phi_k
                    + conv_factor * (h_k ** 2) * (D_k ** 2)
                ):
                    break
                if not flip:
                    H0 = min(H0 * (self.rho - H0 / conv_factor), self._H_0_max)
                else:
                    H1 = min(
                        H1 * (self.rho - H1 * r_check / conv_factor),
                        self._H_1_max,
                    )
                flip = not flip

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
                if self.stopped_at is not None
                else len(self.history) - 1
            ),
        }
