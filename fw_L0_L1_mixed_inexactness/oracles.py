"""Inexact gradient oracles with mixed (relative and absolute) noise."""

import numpy as np
from common.objectives import Objective
from common.oracles.base import Oracle


class MixedInexactOracle(Oracle):
    r"""Mixed inexact gradient oracle with relative and absolute noise.

    Implements an oracle returning \hat{g}(x) that satisfies:
        \|\hat{g}(x) - \nabla f(x)\| \le \alpha \|\nabla f(x)\| + \delta,
    which implies the computable upper bound:
        \|\hat{g}(x) - \nabla f(x)\| \le \varepsilon_k := \frac{\alpha \|\hat{g}(x)\| + \delta}{1 - \alpha},
    where \alpha \in [0, 1) and \delta \ge 0.
    """

    def __init__(
        self,
        obj: Objective,
        alpha: float = 0.0,
        delta: float = 0.0,
        rng: np.random.Generator | None = None,
    ):
        assert 0.0 <= alpha < 1.0, f"Alpha must be in [0, 1), got {alpha}"
        assert delta >= 0.0, f"Delta must be non-negative, got {delta}"

        self.obj = obj
        self.alpha = alpha
        self.delta = delta
        self.rng = rng if rng is not None else np.random.default_rng()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Compute inexact gradient at x."""
        exact_grad = self.obj.grad(x)
        if self.alpha == 0.0 and self.delta == 0.0:
            return exact_grad.copy()

        norm_grad = float(np.linalg.norm(exact_grad))
        noise_dir = self.rng.standard_normal(size=x.shape)
        noise_norm = float(np.linalg.norm(noise_dir))
        if noise_norm > 0.0:
            noise_dir /= noise_norm

        max_noise = self.alpha * norm_grad + self.delta
        noise_magnitude = self.rng.uniform(0.0, max_noise)
        return exact_grad + noise_dir * noise_magnitude

    @property
    def parameters(self) -> dict[str, float]:
        """Return oracle inexactness parameters."""
        return {"alpha": self.alpha, "delta": self.delta}


class MixedInexactObjectiveWrapper(Objective):
    """Wrapper that equips an Objective with a MixedInexactOracle."""

    def __init__(self, obj: Objective, oracle: MixedInexactOracle):
        self._obj = obj
        self._oracle = oracle

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Evaluate exact objective value f(x)."""
        return self._obj(x)

    def grad(self, x: np.ndarray) -> np.ndarray:
        """Return inexact gradient from oracle."""
        return self._oracle(x)

    @property
    def exact_grad(self):
        """Access exact gradient function of the underlying objective."""
        return self._obj.grad

    @property
    def oracle_params(self) -> dict[str, float]:
        """Return oracle parameters."""
        return self._oracle.parameters
