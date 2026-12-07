"""Small numeric helpers for charts: margin %, simple OLS fit with a 95% confidence band."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

Z_95: float = 1.96


@dataclass(frozen=True)
class OLSFit:
    """Result of a straight-line least-squares fit y = intercept + slope * x."""

    slope: float
    intercept: float
    r: float
    n: int
    s: float  # residual standard error
    x_mean: float
    sxx: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Fitted values at x.

        Args:
            x: Points to evaluate.

        Returns:
            intercept + slope * x.
        """
        return self.intercept + self.slope * x

    def band(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """95% confidence band for the mean prediction: yhat +/- 1.96 * s * sqrt(1/n + (x - xbar)^2 / Sxx).

        Args:
            x: Points to evaluate.

        Returns:
            (lower, upper) arrays.
        """
        se = self.s * np.sqrt(1 / self.n + (x - self.x_mean) ** 2 / self.sxx)
        yhat = self.predict(x)
        return yhat - Z_95 * se, yhat + Z_95 * se


def margin_pct(profit: pd.Series | float, revenue: pd.Series | float) -> pd.Series | float:
    """Margin % = total Profit / total Revenue * 100, with 0 where revenue is 0.

    Args:
        profit: Profit total(s).
        revenue: Revenue total(s).

    Returns:
        The margin in percent (same shape as the inputs).
    """
    if isinstance(revenue, pd.Series):
        return (profit / revenue.where(revenue != 0) * 100).fillna(0.0)
    return float(profit) / float(revenue) * 100 if revenue else 0.0


def fit_ols(x: pd.Series, y: pd.Series) -> OLSFit | None:
    """Fit y = a + b * x with numpy.polyfit on all rows where both values are present.

    Args:
        x: Predictor values.
        y: Response values.

    Returns:
        The OLSFit, or None when there are fewer than 3 rows or x has no variation.
    """
    pair = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(pair)
    if n < 3:
        return None
    xs, ys = pair["x"].to_numpy(float), pair["y"].to_numpy(float)
    x_mean = float(xs.mean())
    sxx = float(((xs - x_mean) ** 2).sum())
    if sxx == 0 or float(ys.std()) == 0:
        return None
    slope, intercept = np.polyfit(xs, ys, 1)
    residuals = ys - (intercept + slope * xs)
    s = float(np.sqrt((residuals**2).sum() / (n - 2)))
    r = float(np.corrcoef(xs, ys)[0, 1])
    return OLSFit(float(slope), float(intercept), r, n, s, x_mean, sxx)
