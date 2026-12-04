"""Objective functions for (H0, H1)-smooth optimization problems."""

import numpy as np
from common.objectives import Objective


class RegularizedLogisticRegression(Objective):
    r"""L2-regularized empirical logistic regression objective.

    Minimizes:
        f(x) = (1 / m) \sum_{i=1}^m \ln(1 + \exp(-y_i \langle a_i, x \rangle))
               + (\mu / 2) \|x\|_2^2.
    """

    def __init__(self, A: np.ndarray, y: np.ndarray, mu: float = 0.0) -> None:
        from common.objectives import LogisticRegression

        assert mu >= 0.0, "mu must be non-negative"
        self._base = LogisticRegression(A, y)
        self.mu = float(mu)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.float64(
            float(self._base(x)) + 0.5 * self.mu * float(np.dot(x, x))
        )

    def grad(self, x: np.ndarray) -> np.ndarray:
        return self._base.grad(x) + self.mu * x


class QuarticH0H1Problem(Objective):
    r"""Synthetic convex problem satisfying (H0, H1)-smoothness.

    Minimizes:
        f(x) = (H0 / 2) * ||x - x*||^2 + (H1 / 12) * ||x - x*||^4

    where ||\nabla^2 f(x)|| = H0 + H1 * ||x - x*||^2.
    For small ||x - x*|| or bounded domain, ||\nabla^2 f(x)|| is controlled
    affinely by f(x) - f*.
    """

    def __init__(
        self,
        dim: int = 50,
        H0: float = 1e-3,
        H1: float = 4.0,
        shift_scale: float = 1.2,
        seed: int = 42,
    ):
        rng = np.random.RandomState(seed)
        self.dim = dim
        self.H0 = H0
        self.H1 = H1
        raw_shift = rng.randn(dim)
        self.x_star = shift_scale * raw_shift / np.linalg.norm(raw_shift)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        diff = x - self.x_star
        norm_sq = float(np.dot(diff, diff))
        return np.float64(0.5 * self.H0 * norm_sq + (self.H1 / 12.0) * (norm_sq ** 2))

    def grad(self, x: np.ndarray) -> np.ndarray:
        diff = x - self.x_star
        norm_sq = float(np.dot(diff, diff))
        return (self.H0 + (self.H1 / 3.0) * norm_sq) * diff

    @property
    def x_optimal(self) -> np.ndarray:
        return self.x_star.copy()


class QuasarH0H1Problem(Objective):
    r"""Non-convex \gamma-quasar-convex objective satisfying (H0, H1)-smoothness.

    Minimizes on a compact set Q:
        f(x) = f_0(x) + \alpha * \sin^2(\omega * ||x - x*||^2),
    where f_0(x) = (H0 / 2) * ||x - x*||^2 + (H1_base / 12) * ||x - x*||^4.
    For suitable \alpha > 0 and \omega > 0, f is non-convex (its Hessian has
    negative eigenvalues on concentric shells) while remaining \gamma-quasar-convex
    with respect to x* and (H0, H1)-smooth.
    """

    def __init__(
        self,
        dim: int = 50,
        H0: float = 0.2,
        H1: float = 6.0,
        alpha: float = 0.04,
        omega: float = 3.0,
        shift_scale: float = 0.5,
        seed: int = 42,
    ):
        rng = np.random.RandomState(seed)
        self.dim = dim
        self.H0 = H0
        self.H1 = H1
        self.alpha = alpha
        self.omega = omega
        raw_shift = rng.randn(dim)
        self.x_star = shift_scale * raw_shift / np.linalg.norm(raw_shift)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        diff = x - self.x_star
        r2 = float(np.dot(diff, diff))
        base = 0.5 * self.H0 * r2 + (self.H1 / 12.0) * (r2 ** 2)
        osc = self.alpha * (np.sin(self.omega * r2) ** 2)
        return np.float64(base + osc)

    def grad(self, x: np.ndarray) -> np.ndarray:
        diff = x - self.x_star
        r2 = float(np.dot(diff, diff))
        coeff = (
            self.H0
            + (self.H1 / 3.0) * r2
            + 2.0 * self.alpha * self.omega * np.sin(2.0 * self.omega * r2)
        )
        return coeff * diff

    @property
    def x_optimal(self) -> np.ndarray:
        return self.x_star.copy()

