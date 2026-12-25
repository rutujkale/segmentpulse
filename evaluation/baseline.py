"""What the project is compared against."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rfm_matrix(snap: pd.DataFrame) -> np.ndarray:
    """Recency, frequency and monetary value: the usual first segmentation."""
    return np.column_stack(
        [snap["recency_days"], np.log1p(snap["order_count"]), np.log1p(snap["total_spend"])]
    ).astype(float)


# Same detector and alert rules, but every significant change counts as unexpected.
NO_FESTIVAL_LOGIC = {"drift.festival_logic": False}
# The common guide value, without festival logic, a noise floor or a
# return-to-normal rule.
TEXTBOOK = {
    "drift.festival_logic": False,
    "drift.psi_alert": 0.25,
    "drift.noise_multiplier": 0.0,
    "drift.returning_ratio": 0,
    "drift.reversal_weeks": 0,
}
