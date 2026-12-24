"""Turn snapshots into one weighted vector per customer, with frozen scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .snapshot import NUMERIC

LOG = {"total_spend", "avg_order_value", "order_count", "account_age_days"}
RATES = ["cod_share", "discount_pct", "return_rate"]
STATIC_LEVELS = {
    "city_tier": [1, 2, 3],
    "age_band": ["18-24", "25-34", "35-44", "45+"],
    "acquisition_channel": ["instagram", "google", "marketplace", "referral", "offline"],
}


class Combiner:
    """Fit once on the reference period, then only transform.

    Each block is standardised and multiplied by weight / sqrt(columns), so a block's
    total variance is weight squared whatever its width. Text cannot win by having
    more columns.
    """

    def __init__(self, weights: dict, pca_dims: int, rate_prior_orders: float = 0.0):
        self.weights, self.pca_dims = weights, pca_dims
        self.prior = rate_prior_orders

    def _numeric(self, df):
        """Log-transform skewed columns and shrink rates that rest on very few orders.

        One COD order gives cod_share = 1.0, which says little about the customer. Rates
        are pulled towards the reference average as if ``prior`` average orders were added.
        """
        cols = NUMERIC
        x = df[cols].astype(float).copy()
        n = df["order_count"].to_numpy(float)
        for c in RATES:
            x[c] = (x[c] * n + self.rate_mean_[c] * self.prior) / (n + self.prior)
        for c in cols:
            if c in LOG:
                x[c] = np.log1p(x[c])
        return x.to_numpy()

    @staticmethod
    def _static(df):
        parts = [
            (df[c].to_numpy()[:, None] == np.asarray(v)[None, :]).astype(float)
            for c, v in STATIC_LEVELS.items()
        ]
        parts.append(np.log1p(df["account_age_days"].to_numpy(float))[:, None])
        return np.hstack(parts)

    def _text(self, df, vectors):
        rating = df["avg_rating"].fillna(self.rating_mean_).to_numpy()[:, None]
        cols = [rating, df["has_review"].to_numpy(float)[:, None]]
        if self.pca_ is not None:
            filled = np.where(np.isnan(vectors), self.text_mean_, vectors)
            cols.append(self.pca_.transform(filled))
        return np.hstack(cols)

    def fit(self, frames: list[pd.DataFrame], vectors: list | None):
        df = pd.concat(frames)
        self.rate_mean_ = {c: float(df[c].mean()) for c in RATES}
        self.rating_mean_ = float(df["avg_rating"].mean())
        self.pca_, vec = None, None
        if vectors is not None and self.weights.get("text", 0) > 0:
            vec = np.vstack(vectors)
            known = vec[~np.isnan(vec[:, 0])]
            self.text_mean_ = known.mean(axis=0)
            self.pca_ = PCA(min(self.pca_dims, *known.shape), random_state=0).fit(known)
        self.scale_ = {}
        for name, x in self._blocks(df, vec).items():
            sd = x.std(axis=0)
            if name == "text" and x.shape[1] > 2:
                # Keep the relative size of principal components: later ones are mostly noise.
                sd[2:] = np.sqrt((x[:, 2:].var(axis=0)).mean())
            self.scale_[name] = (x.mean(axis=0), np.where(sd > 1e-9, sd, 1.0))
        return self

    def _blocks(self, df, vec):
        blocks = {
            "static": self._static(df),
            "numeric": self._numeric(df),
            "text": self._text(df, vec),
        }
        return {k: v for k, v in blocks.items() if self.weights.get(k, 0) > 0}

    def transform(self, df, vectors) -> np.ndarray:
        out = []
        for name, x in self._blocks(df, vectors).items():
            mean, sd = self.scale_[name]
            z = np.clip((x - mean) / sd, -5, 5)
            out.append(z * self.weights[name] / np.sqrt(x.shape[1]))
        return np.hstack(out)
