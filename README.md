# ProtoIR

Reference implementation of **ProtoIR**: prototype-guided statistical learning for imbalanced regression. The method selects relevance-weighted prototypes in rare target regions and generates synthetic training samples via manifold-aware interpolation.

## Installation

Python 3.8+ recommended.

```bash
pip install -r requirements.txt
```

## Quick start

```python
from protoir import ProtoIR

protoir = ProtoIR(n_prototypes=10, beta=2.0, gamma=1.0, random_state=42)
X_aug, y_aug = protoir.fit_transform(X_train, y_train)
# Train your regressor on (X_aug, y_aug)
```

Smoke test on synthetic data (no external datasets required):

```bash
python protoir.py
```

Optional: load manuscript-aligned defaults from `configs/default.json` and print hyperparameters before the smoke run:

```bash
python scripts/smoke_from_config.py
# or
python protoir.py --config configs/default.json
```

## Reproducibility / scope

This repository ships the **ProtoIR augmenter** (`ProtoIR` in `protoir.py`) plus a **synthetic smoke demo** (`python protoir.py`). It is intended as a compact reference implementation, not a full experiment harness.

- **Included:** core augmentation logic, Hopkins guardrail, optional UCI-style CSVs under `datasets/` for local exploration.
- **Not included:** multi-baseline cross-validation pipelines, Table-style result reproduction, or precomputed metrics from the paper.
- **Excluded dataset:** Boston Housing is intentionally omitted from `datasets/`.

To reproduce paper-scale tables you need your own training/evaluation stack, baselines, splits, and seeds beyond what this repo provides.

## Defaults (code-aligned)

| Setting | Default | Notes |
|---------|---------|--------|
| `n_prototypes` | 10 | Adjusted downward on very small training sets |
| `relevance_threshold` | 0.5 | Quantile gate for rare prototypes |
| `synthetic_per_prototype` | 10 | Cap per rare prototype (also limited by cluster size) |
| `beta` | 2.0 | Beta interpolation concentration |
| `gamma` | 1.0 | Neighbor locality |
| `theta` | 0.8 | Manifold projection linearity threshold |
| `hopkins_threshold` | 0.6 | Below this, skip prototype augmentation |
| `random_state` | 42 | Seed for Hopkins, clustering, and synthesis |

**Relevance weights:** inverse target density via `scipy.stats.gaussian_kde` with Scott bandwidth (`bw_method='scott'`). On KDE failure, a z-score fallback is used.

**Hopkins fallback:** if Hopkins statistic `< hopkins_threshold`, augmentation uses **Gaussian noise** on high-relevance (rare) training points instead of prototype-guided synthesis.

See `configs/default.json` for the same defaults in machine-readable form.

## Hyperparameters

| Parameter | Default | Typical range | Role |
|-----------|---------|---------------|------|
| `n_prototypes` | 10 | 8-15 | Number of prototype clusters |
| `beta` | 2.0 | 1.5-3.0 | Interpolation concentration near prototypes |
| `gamma` | 1.0 | 0.5-2.0 | Neighbor locality |
| `theta` | 0.8 | 0.7-0.85 | Manifold projection linearity threshold |
| `hopkins_threshold` | 0.6 | 0.55-0.65 | Minimum Hopkins statistic to use full method |

Performance is generally stable within these ranges. The Hopkins threshold follows common practice in cluster-tendency diagnostics; it is not tuned per dataset in the reference code.

## Hopkins guardrail

Before applying prototype-based augmentation, the implementation computes the Hopkins statistic on the training features. If Hopkins is below `hopkins_threshold` (default 0.6), ProtoIR falls back to simple noise-based augmentation instead of imposing prototype structure on data without sufficient cluster tendency.

## Repository layout

- `protoir.py` - main API (`ProtoIR`) and optional `__main__` smoke example
- `configs/default.json` - default hyperparameters and documented relevance/KDE settings
- `scripts/smoke_from_config.py` - smoke demo with config logging
- `datasets/` - optional UCI-style CSVs for local exploration (Boston Housing is excluded)
- `requirements.txt` - core dependencies

No manuscript sources (`.tex`, `.bib`, PDFs), experiment logs, or precomputed result tables are included in this repository.

## Citation

If you use this code in research, please cite the ProtoIR paper (bibtex to be added when the reference is finalized).

## License

MIT License
