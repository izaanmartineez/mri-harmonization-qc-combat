import numpy as np
import pandas as pd

from mri_qc_combat.qc import audit_feature_table


def _base_df() -> pd.DataFrame:
    rows = []
    for site in ("site_A", "site_B"):
        for i in range(6):
            rows.append(
                {
                    "subject_id": f"{site}_{i}",
                    "site": site,
                    "label": i % 2,
                    "feat_00": float(i + 1),
                    "feat_01": float(i) * 0.5,
                }
            )
    return pd.DataFrame(rows)


def test_audit_feature_table_pass():
    df = _base_df()
    report = audit_feature_table(df, min_subjects_per_site=5)

    assert report.status == "PASS"
    assert report.n_rows == 12
    assert report.n_features == 2
    assert report.missing_values == 0
    assert report.infinite_values == 0
    assert report.constant_features == []
    assert report.reasons == []


def test_audit_feature_table_detects_constant_and_missing():
    df = _base_df()
    df["feat_01"] = 3.0  # feature constante -> WARN
    df.loc[0, "feat_00"] = np.nan  # missing -> WARN

    report = audit_feature_table(df, min_subjects_per_site=5)

    assert report.status == "WARN"
    assert report.missing_values == 1
    assert "feat_01" in report.constant_features


def test_audit_feature_table_fail_on_inf():
    df = _base_df()
    df.loc[2, "feat_00"] = np.inf

    report = audit_feature_table(df, min_subjects_per_site=5)

    assert report.status == "FAIL"
    assert report.infinite_values == 1
