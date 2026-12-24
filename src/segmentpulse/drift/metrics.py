"""PSI and its noise floor."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.stats import chi2


@lru_cache(maxsize=64)
def _chi2_quantile(level: float, dof: int) -> float:
    return float(chi2.ppf(level, dof))


def psi(expected, actual, smooth: float = 0.5) -> float:
    """Population stability index from bin counts.

    ``smooth`` adds half an observation to each bin so that an empty bin does not
    give an infinite result.
    """
    e = np.asarray(expected, float) + smooth
    a = np.asarray(actual, float) + smooth
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def psi_noise_floor(n_expected: float, n_actual: float, bins: int, level: float = 0.99) -> float:
    """PSI that sampling noise alone exceeds only (1 - level) of the time.

    With no real change, PSI / (1/n + 1/m) is approximately chi-squared with
    (bins - 1) degrees of freedom. This is why PSI is noisy for small segments.
    """
    return _chi2_quantile(level, bins - 1) * (1 / n_expected + 1 / n_actual)
