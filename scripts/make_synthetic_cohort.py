from pathlib import Path

import numpy as np
import pandas as pd


def generate_synthetic_features(
    n_subjects_per_site: int = 25,
    n_features: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sites = {
        "site_A": {"shift": 0.0, "scale": 1.0},
        "site_B": {"shift": 2.2, "scale": 1.6},
        "site_C": {"shift": -1.8, "scale": 0.7},
    }

    rows = []
    for site, params in sites.items():
        for i in range(n_subjects_per_site):
            subject_id = f"{site}_sub_{i:03d}"
            bio_signal = rng.normal(0.0, 1.0)
            label = int(bio_signal > 0.2)

            feats = (
                bio_signal * 0.8 + rng.normal(0.0, 0.5, size=n_features)
            ) * params["scale"] + params["shift"]

            row = {
                "subject_id": subject_id,
                "site": site,
                "label": label,
            }
            for f_idx, val in enumerate(feats):
                row[f"feat_{f_idx:02d}"] = float(val)
            rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    out_dir = Path("data/synthetic")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "features.csv"
    df = generate_synthetic_features()
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
