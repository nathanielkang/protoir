# ProtoIR

Reference implementation of **ProtoIR**: prototype-guided statistical learning for tabular imbalanced regression. The method selects relevance-weighted medoid prototypes in rare target regions and generates synthetic training rows via prototype-guided interpolation with an adaptive principal-subspace projection gate and a clustering-tendency guardrail.

![ProtoIR pipeline: relevance, Hopkins guardrail, prototype interpolation, and local-plane projection](figures/protoir_pipeline.png)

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

Optional: load reference defaults from `configs/default.json` and print hyperparameters before the smoke run:

```bash
python scripts/smoke_from_config.py
# or
python protoir.py --config configs/default.json
```

## Defaults

| Setting | Default | Role |
|---------|---------|-------|
| `n_prototypes` | 10 | Fixed on every training fold |
| `relevance_threshold` | 0.5 | Quantile gate for rare prototypes |
| `synthetic_per_prototype` | 10 | Cap per rare prototype (also limited by cluster size) |
| `beta` | 2.0 | Beta interpolation concentration |
| `gamma` | 1.0 | Neighbor locality |
| `theta` | 0.8 | Variance-and-size projection threshold |
| `hopkins_threshold` | 0.6 | Default benchmark table cut (`HOPKINS_CUT_TABLES`) |
| `hopkins_threshold` calibrated | 0.73 | Calibrated operational cut (`HOPKINS_CUT_CALIBRATED`), selectable via `hopkins_cut_value("calibrated")` or `--hopkins-cut calibrated` |
| `kde_bandwidth` | `silverman` | Automatic normal-reference bandwidth (`bw_method='silverman'`) |
| `tie_rule` | `tie_aware` | Quantile-defined region indicators include boundary ties in the outer tails |
| `random_state` | 42 | Seed for Hopkins, clustering, and synthesis |
| BodyFat predictors | 13 | Anthropometric predictors (Density excluded by default). Pass `bodyfat_path="with_density"` to include Density (`d=14`) |

**Relevance weights:** inverse target density via `scipy.stats.gaussian_kde` with automatic normal-reference bandwidth (`bw_method='silverman'`). On KDE failure, a z-score fallback is used.

**Hopkins fallback:** if the Hopkins statistic is below `hopkins_threshold`, augmentation uses **Gaussian feature jitter** on high-relevance (rare) training points instead of prototype-guided synthesis.

See `configs/default.json` for the default benchmark configuration (`hopkins_threshold = 0.6`, calibrated operational reference `0.73`, normal-reference KDE bandwidth, anthropometric BodyFat `d=13`, and tie-aware region indicators).

## Hyperparameters

| Parameter | Default | Typical range | Role |
|-----------|---------|---------------|------|
| `n_prototypes` | 10 | 8-15 | Number of prototype clusters |
| `beta` | 2.0 | 1.5-3.0 | Interpolation concentration near prototypes |
| `gamma` | 1.0 | 0.5-2.0 | Neighbor locality |
| `theta` | 0.8 | 0.7-0.85 | Variance-and-size projection threshold |
| `hopkins_threshold` | 0.6 | calibrated 0.73 | Minimum Hopkins statistic to use the prototype branch |

The default cut of 0.6 matches the eight-benchmark evaluation protocol. The calibrated operational cut of 0.73 sits above isotropic Gaussian Hopkins levels near 0.67 (`d=8`) and 0.62 (`d=40`) and remains directly selectable without editing code.

## Hopkins guardrail

Before applying prototype-based augmentation, ProtoIR computes the Hopkins statistic on the training features. If Hopkins is below `hopkins_threshold` (default 0.6), ProtoIR falls back to Gaussian feature jitter instead of imposing prototype structure on weakly clustered data. To select the calibrated operational cut of 0.73:

```python
from protoir import ProtoIR, HOPKINS_CUT_CALIBRATED

protoir = ProtoIR(hopkins_threshold=HOPKINS_CUT_CALIBRATED, random_state=42)
```

## Protocol

Each outer training fold first holds out an inner validation split. Feature scaling, target min-max scaling, relevance KDE, Hopkins, silhouette, medoids, local PCA, and synthesis use the inner training rows only. Validation and test rows are transformed with those scalers and are never augmented. The downstream MLP early-stops on the held-out validation split.

Reported MAE inverts the training-fold min-max map and is therefore in the original target unit, except Forest, which can also emit the transformed-scale MAE.

```bash
python scripts/run_paper_protocol.py
python scripts/run_paper_protocol.py --hopkins-cut calibrated
python scripts/run_paper_protocol.py --bodyfat-path with_density
python scripts/run_paper_protocol.py --hopkins-cut tables --bodyfat-path anthropometric --out-dir results/paper_protocol_tables
python scripts/run_paper_protocol.py --hopkins-cut calibrated --bodyfat-path anthropometric --out-dir results/paper_protocol_calibrated
python scripts/regenerate_metrics_from_oof.py
python scripts/regenerate_metrics_from_oof.py --method ProtoIR
python scripts/run_baseline_protocol.py --hopkins-cut tables --out-dir results/paper_protocol_tables_baselines
```

`artifacts/oof_predictions.csv` is the paired out-of-fold table for ProtoIR and Calibrated Mixup (5 repetitions × 5 folds). `artifacts/region_indicators.csv` stores the matching tie-aware membership indicators, and `artifacts/region_counts.csv` stores the full-file observation counts. `scripts/regenerate_metrics_from_oof.py` reads those files by default, concatenates the five folds of each repetition, and writes `results/oof_regen/oof_regenerated_metrics.csv` plus `results/oof_regen/oof_protocol_summary.csv`. Running `scripts/run_paper_protocol.py` writes a fresh protocol dump under `results/`. Baseline dumps write per-method out-of-fold files under `results/paper_protocol_tables_baselines/`. Nested scalar selection writes `results/nested_selection.csv`. Mixed-type k-medoids diagnostics write `results/mixed_type_diagnostic.csv`. Dataset checksums write `results/dataset_checksums.csv`. File hashes for the tracked tables are listed in `artifacts/SHA256SUMS`.

## California medoids and box exit

`artifacts/california_k10_medoids.csv` joins each K=10 California medoid to the source row. The California table SHA-256 is `6220ff06b9c4af8873d8e94b64add4063b793cd1ce1f95ba44f55d652175f804`. Repetition 0, fold 1 includes observed rows 18681 (MedInc 2.1719, AveRooms 28.6, target 4.2, cluster size 63), 18144, and 11517.

```bash
python scripts/write_california_medoid_provenance.py --verify-only
python scripts/write_california_medoid_provenance.py
python scripts/make_fig_open15.py
python scripts/write_pure_smoter_box_exit.py
```

The California box-exit diagnostic draws 100 synthetic rows on each of the five folds of repetition 0. Inner-training features are standardized for generation and restored to original units before the coordinate min-max box test. Pure SMOTER (`baselines.pure_convex_smoter`, aliased by `baselines.smoter`) interpolates rare rows with one convex weight, so synthetic features stay inside the training box. SMOGN uses the same interpolation when the neighbour is close and otherwise adds Gaussian jitter at 0.05 times the rare-set standard deviation. A separate named diagnostic applies unclipped Gaussian jitter at 0.13 times the standardized inner-training feature standard deviation after convex interpolation.

## Schema and snapping

`schema.py` lists predictors, coding, snap flags, and target scale for each benchmark, with BodyFat defaulting to the 13 anthropometric predictors (Density excluded). After generation, Forest snaps grid coordinates, month, and weekday, and AutoMPG snaps cylinder codes 0 to 4 and origin codes 0 to 2. Energy and SocMob coded fields enter as numbers and are not snapped.

## Repository layout

- `protoir.py` - main API (`ProtoIR`, default Hopkins cut 0.6, normal-reference KDE bandwidth) and optional `__main__` smoke example
- `schema.py` - executable column, coding, snap, and target-scale records (BodyFat default `d=13`)
- `loaders.py` - schema-aligned loaders (BodyFat anthropometric `d=13` default; `with_density` `d=14` optional)
- `protocol.py` - inner-split fold, tie-aware region indicators, MLP early stopping, inverse min-max reporting
- `baselines.py` - Pure SMOTER, SMOGN, Calibrated Mixup, and the remaining reference trainers
- `artifacts.py` - writers for predictions, regions, medoids, and synthetic rows
- `artifacts/` - California K=10 medoid rows, paired out-of-fold predictions, region indicators, counts, and SHA-256 checksums
- `figures/protoir_pipeline.png` - method pipeline
- `configs/default.json` - default hyperparameters (Hopkins cut 0.6, calibrated operational reference 0.73, Silverman KDE, BodyFat `d=13`, tie-aware regions)
- `configs/historical_cut.json` - legacy configuration retaining the 14-predictor BodyFat path with Hopkins cut 0.6
- `scripts/smoke_from_config.py` - smoke demo with config logging
- `scripts/run_paper_protocol.py` - benchmark protocol runner and artifact writer
- `scripts/regenerate_metrics_from_oof.py` - regenerates overall and regional MAE from the paired out-of-fold table
- `scripts/run_baseline_protocol.py` - baseline dumps under the same outer splits and inner-split order
- `scripts/run_nested_selection.py` - nested scalar selection on inner validation MAE
- `scripts/run_mixed_type_diagnostic.py` - Gower-style mixed-type k-medoids diagnostic
- `scripts/write_dataset_checksums.py` - SHA-256 checksums for the benchmark files
- `scripts/write_california_medoid_provenance.py` - California K=10 medoid rows joined to the source table
- `scripts/write_pure_smoter_box_exit.py` - California box-exit diagnostic with 100 synthetic rows per fold
- `scripts/make_fig_open15.py` - California medoid-location plate from the tracked K=10 table
- `scripts/write_paired_regional_intervals.py` - paired regional MAE and within-file resampling intervals
- `scripts/run_hopkins_threshold.py` - Hopkins-threshold diagnostic under the inner-split protocol (BodyFat `d=13` default)
- `datasets/` - benchmark CSV files used by the loaders
- `requirements.txt` - core dependencies

## License

MIT License
