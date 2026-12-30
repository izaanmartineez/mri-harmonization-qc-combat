import numpy as np
import pandas as pd
import pytest

from mri_qc_combat.harmonize import (
    combat_like_harmonize,
    compute_batch_centroid_spread,
)


def _synthetic_batch_df() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    shifts = {"site_A": 0.0, "site_B": 3.0, "site_C": -2.5}
    rows = []
    for site, shift in shifts.items():
        for i in range(20):
            bio = rng.normal(0.0, 1.0)
            label = int(bio > 0.0)
            rows.append(
                {
                    "subject_id": f"{site}_{i}",
                    "site": site,
                    "label": label,
                    "feat_00": bio + rng.normal(0.0, 0.3) + shift,
                    "feat_01": bio * 0.5 + rng.normal(0.0, 0.3) - shift,
                }
            )
    return pd.DataFrame(rows)


def test_harmonize_reduces_batch_spread():
    df = _synthetic_batch_df()
    feats = ["feat_00", "feat_01"]

    before = compute_batch_centroid_spread(df, feats, batch_col="site")
    harm = combat_like_harmonize(df, feats, batch_col="site", covariate_col="label")
    after = compute_batch_centroid_spread(harm, feats, batch_col="site")

    assert after < before
    assert np.isfinite(harm[feats].to_numpy()).all()


def test_harmonize_invalid_shrinkage_raises():
    df = _synthetic_batch_df()
    with pytest.raises(ValueError, match="shrinkage"):
        combat_like_harmonize(df, ["feat_00"], shrinkage=1.5)
