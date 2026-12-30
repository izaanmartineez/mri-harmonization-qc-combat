# MRI Harmonization, QC & Batch-Effect Auditing (`mri-harmonization-qc-combat`)

Lightweight, reproducible Python toolkit for **pre-harmonization quality control (QC)** and **empirical batch-effect reduction** on quantitative MRI feature tables before downstream biomarker modeling.

Designed as a companion repository to `radiogenomics-glioma-biomarkers`, focusing on the engineering checks that often block translation from research prototypes to multi-center clinical pipelines: data integrity, site/scanner shift auditing, covariate preservation, and automated CI.

## What It Covers

- **Feature-table QC (`src/mri_qc_combat/qc.py`):** Audits required metadata columns, numeric validity (NaNs/infs), zero-variance features, duplicate subjects, and minimum cohort size per site, returning a structured `PASS` / `WARN` / `FAIL` report.
- **ComBat-style harmonization (`src/mri_qc_combat/harmonize.py`):** Applies location/scale adjustment with empirical-style variance shrinkage toward the pooled scale while residualizing a biological covariate (e.g., `label`) to reduce over-correction risk.
- **Batch-spread metric:** Computes mean pairwise Euclidean distance between site centroids before and after harmonization.
- **Synthetic smoke cohort (`scripts/make_synthetic_cohort.py`):** Generates a self-contained 3-site dataset with shift/scale bias so tests and demos run without external downloads.

## Repository Layout

```text
.github/workflows/ci.yml        # Ruff lint + pytest on push/PR
scripts/make_synthetic_cohort.py
src/mri_qc_combat/
  __init__.py
  qc.py
  harmonize.py
tests/
  test_qc.py
  test_harmonize.py
pyproject.toml
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e ".[dev]"

# 1. Generate synthetic multi-site features
python scripts/make_synthetic_cohort.py

# 2. Run linter and test suite
ruff check src tests scripts
pytest -v
import pandas as pd
from mri_qc_combat.harmonize import combat_like_harmonize, compute_batch_centroid_spread
from mri_qc_combat.qc import audit_feature_table

df = pd.read_csv("data/synthetic/features.csv")
qc = audit_feature_table(df)
assert qc.status in {"PASS", "WARN"}

feats = [c for c in df.columns if c.startswith("feat_")]
before = compute_batch_centroid_spread(df, feats, batch_col="site")
harmonized = combat_like_harmonize(df, feats, batch_col="site", covariate_col="label")
after = compute_batch_centroid_spread(harmonized, feats, batch_col="site")

print(f"Batch centroid spread: {before:.3f} -> {after:.3f}")
### Cierre rápido antes del primer commit
Añade un `.gitignore` mínimo para no subir `.venv/` ni `data/synthetic/`:

```bash
cat <<'EOF' > .gitignore
.venv/
__pycache__/
*.pyc
*.egg-info/
.pytest_cache/
.ruff_cache/
data/synthetic/
