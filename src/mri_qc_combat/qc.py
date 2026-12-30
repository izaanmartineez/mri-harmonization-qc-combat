from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class QCReport:
    status: str  # PASS | WARN | FAIL
    n_rows: int
    n_features: int
    missing_values: int
    infinite_values: int
    constant_features: list[str]
    site_counts: dict[str, int]
    reasons: list[str]


def audit_feature_table(
    df: pd.DataFrame,
    required_cols: Iterable[str] = ("subject_id", "site", "label"),
    min_subjects_per_site: int = 5,
) -> QCReport:
    reasons: list[str] = []
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        return QCReport(
            status="FAIL",
            n_rows=len(df),
            n_features=0,
            missing_values=0,
            infinite_values=0,
            constant_features=[],
            site_counts={},
            reasons=[f"Missing required columns: {missing_cols}"],
        )

    feature_cols = [c for c in df.columns if c not in set(required_cols)]
    if not feature_cols:
        return QCReport(
            status="FAIL",
            n_rows=len(df),
            n_features=0,
            missing_values=0,
            infinite_values=0,
            constant_features=[],
            site_counts=df["site"].value_counts(dropna=False).to_dict(),
            reasons=["No feature columns found"],
        )

    numeric = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)

    missing_values = int(np.isnan(values).sum())
    infinite_values = int(np.isinf(values).sum())

    stds = np.nanstd(values, axis=0)
    constant_features = [
        col for col, std in zip(feature_cols, stds) if np.isclose(std, 0.0)
    ]

    site_counts = {
        str(k): int(v) for k, v in df["site"].value_counts(dropna=False).items()
    }

    status = "PASS"
    if missing_values > 0:
        reasons.append(f"Found {missing_values} missing/non-numeric values")
        status = "WARN"
    if infinite_values > 0:
        reasons.append(f"Found {infinite_values} infinite values")
        status = "FAIL"
    if constant_features:
        reasons.append(f"Constant features detected: {constant_features}")
        if status != "FAIL":
            status = "WARN"

    small_sites = {s: c for s, c in site_counts.items() if c < min_subjects_per_site}
    if small_sites:
        reasons.append(
            f"Sites below min_subjects_per_site ({min_subjects_per_site}): {small_sites}"
        )
        if status != "FAIL":
            status = "WARN"

    if df["subject_id"].duplicated().any():
        reasons.append("Duplicate subject_id values detected")
        if status != "FAIL":
            status = "WARN"

    return QCReport(
        status=status,
        n_rows=len(df),
        n_features=len(feature_cols),
        missing_values=missing_values,
        infinite_values=infinite_values,
        constant_features=constant_features,
        site_counts=site_counts,
        reasons=reasons,
    )
