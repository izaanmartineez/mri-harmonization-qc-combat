from __future__ import annotations

import numpy as np
import pandas as pd


def combat_like_harmonize(
    df: pd.DataFrame,
    feature_cols: list[str],
    batch_col: str = "site",
    covariate_col: str | None = "label",
    shrinkage: float = 0.5,
    eps: float = 1e-8,
) -> pd.DataFrame:
    """Apply an empirical location/scale batch harmonization inspired by ComBat.

    Preserves biological covariates (when provided) using a simple one-hot design
    before estimating site shifts/scales, and shrinks site variance toward the
    pooled variance to avoid over-correction on small sites.
    """
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be between 0.0 and 1.0")

    out = df.copy()
    X = out[feature_cols].to_numpy(dtype=float)

    # Biological signal to protect during batch estimation
    if covariate_col is not None and covariate_col in out.columns:
        cov_design = pd.get_dummies(
            out[covariate_col].astype(str), drop_first=False, dtype=float
        ).to_numpy()
        # Residualize X against covariates using least squares
        beta, _, _, _ = np.linalg.lstsq(cov_design, X, rcond=None)
        X_bio = cov_design @ beta
        X_resid = X - X_bio
    else:
        X_bio = np.zeros_like(X)
        X_resid = X

    pooled_std = np.std(X_resid, axis=0, ddof=1)
    pooled_std = np.where(pooled_std < eps, 1.0, pooled_std)

    batches = out[batch_col].astype(str)
    X_harmonized_resid = np.empty_like(X_resid)

    for batch in batches.unique():
        mask = (batches == batch).to_numpy()
        sub = X_resid[mask]
        n_b = sub.shape[0]

        batch_mean = np.mean(sub, axis=0)
        if n_b > 1:
            batch_std = np.std(sub, axis=0, ddof=1)
        else:
            batch_std = pooled_std.copy()
        batch_std = np.where(batch_std < eps, pooled_std, batch_std)

        # Empirical Bayes-like shrinkage toward pooled variance
        weight = n_b / (n_b + 5.0) * (1.0 - shrinkage) + shrinkage * 0.0
        eff_std = weight * batch_std + (1.0 - weight) * pooled_std

        # Standardize within batch, then rescale to pooled scale
        z = (sub - batch_mean) / np.where(batch_std < eps, 1.0, batch_std)
        X_harmonized_resid[mask] = z * eff_std

    out[feature_cols] = X_bio + X_harmonized_resid
    return out


def compute_batch_centroid_spread(
    df: pd.DataFrame,
    feature_cols: list[str],
    batch_col: str = "site",
) -> float:
    """Compute mean pairwise Euclidean distance between batch centroids."""
    centroids = [
        grp[feature_cols].to_numpy(dtype=float).mean(axis=0)
        for _, grp in df.groupby(batch_col)
    ]
    if len(centroids) < 2:
        return 0.0

    dists = []
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            dists.append(float(np.linalg.norm(centroids[i] - centroids[j])))
    return float(np.mean(dists))
