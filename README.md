# Tabular XAI Benchmark

A reproducible research framework for comparing predictive performance, explanation agreement and stability in supervised tabular classification.

**Status:** Block 00 — repository setup. Training, preprocessing, feature selection and XAI are not implemented yet.

## Scientific scope

- Elastic-net logistic regression, Random Forest and XGBoost.
- Nested stratified cross-validation (10 outer × 10 inner folds).
- Permutation Feature Importance (PFI), SHAP and first-order Accumulated Local Effects (ALE).
- Global and class-specific explanations; agreement and stability across models and folds.

The initial case study concerns cognitive status classification. The framework does not depend on clinical column names or private data. See [experimental protocol](EXPERIMENT_PROTOCOL.md).

## Installation

Python 3.11 or 3.12 is recommended for the eventual scientific stack. The setup package also supports Python 3.13.

```bash
python -m venv .venv
```

Linux/macOS: `source .venv/bin/activate`  
Windows PowerShell: `.venv\Scripts\Activate.ps1`

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pytest -q
```

The optional scientific dependencies can be installed with `python -m pip install -e ".[experiment]"`; their joint compatibility and exact versions will be verified in later blocks.

## Configuration

Copy the public example to a private configuration and edit the dataset path, target and feature schema:

```bash
# Linux/macOS
cp configs/example.yaml configs/local.yaml
# Windows PowerShell: Copy-Item configs/example.yaml configs/local.yaml
python -m tabular_xai --config configs/local.yaml
```

This command validates configuration only. It does not read data, train models or create scientific results. `configs/debug.yaml` is for smoke tests only; `configs/default.yaml` defines the official defaults. Both are complete configurations except for the dataset path and target, which must be supplied locally. Configurations do not inherit from one another.

## Repository layout

```text
configs/       Public configuration templates
src/tabular_xai/  Python package and planned modules
scripts/       Command-line entry points
notebooks/     Planned execution and analysis notebooks
tests/         Automated tests
docs/          Implementation roadmap and decisions
article/       Manuscript workspace
data/          Local-only data (ignored)
results/       Local-only artifacts (ignored)
```

## Privacy and reproducibility

Never commit private data, fitted pipelines, individual predictions, SHAP values, or participant identifiers. The ignore rules are a safeguard, not a substitute for reviewing `git status` and `git diff --cached`. Store private configurations in `configs/local.yaml` or `configs/private/`. Official runs will use unique run IDs, configuration snapshots, data hashes, seeds, environment versions and result manifests. Debug runs are never used in the paper.

## Development

See [roadmap](docs/ROADMAP.md) and [decision log](docs/DECISIONS.md). The first tests validate configuration, package imports and the separation between debug and full modes. They do not establish the scientific validity of future implementations.

## License

License selection is pending author approval. No open-source license is granted by this draft repository.

## Block 01 — Input and audit

Install `python -m pip install -e ".[dev,data]"` from the repository root.
For a synthetic smoke test, run `python scripts/generate_synthetic_data.py` once, then
`python -m tabular_xai --config configs/example.yaml --audit`.
For private data, copy `configs/default.yaml` to `configs/local.yaml`, set the dataset path and target, explicitly declare identifiers, exclusions, categorical columns and ordered ordinal levels, then run
`python -m tabular_xai --config configs/local.yaml --audit`.
Relative paths are interpreted from the working directory (use the repository root).
CSV separator and encoding are configurable. Pandas default CSV missing tokens apply;
review coded missing values and numeric-coded categories before training.
When numeric_columns is `auto`, unassigned numeric columns are numerical and
unassigned string/bool columns categorical. With an explicit numeric list, every
column must have a declared role. No automatic clinical exclusions or row deletions.
The audit checks class counts for nested stratification, rejects missing targets,
invalid ordinal levels, infinite numeric values and duplicate/missing declared IDs.
Duplicate rows/profiles are flagged for review, not automatically removed. Grouped
or repeated-measures CV is not supported. Audit summaries are descriptive and must
not be used for data-driven feature selection before CV.
Each audit writes a fresh private directory under `results/<run_id>/audit/` with
`summary.json`, `schema.json`, `columns.csv`, and `classes.csv`.
Keep output root under the ignored `results/` directory. Copy the notebook to
`notebooks/01_data_audit.local.ipynb` before execution; do not commit clinical outputs.

## Block 02 — Preprocessing

Install with `python -m pip install -e ".[dev,data,preprocessing]"`.
Generate the advanced synthetic fixture with `python scripts/generate_synthetic_data.py --advanced` and open `notebooks/02_preprocessing.ipynb`. The notebook uses a synthetic stratified holdout only; it is not the official nested experiment.

`TabularPreprocessor(schema, settings)` implements `fit`, `transform`, `fit_transform`, `get_feature_names_out`, and `inverse_numeric`. Pass only `frame[schema.features]`. Fit inside each training split, never on the complete dataset. The output is a dense DataFrame with stable fold-local names; `feature_mapping_` maps original columns to encoded columns, `category_tokens_` records nominal levels, and `dropped_features_` records training-only exclusions. Mapping IDs can differ across folds; compare original feature names, not encoded IDs. Unknown nominal levels become all-zero groups. Ordinal ranks use declared order and mode imputation (no scaling). Numeric inverse transformation restores units, not original missingness.

## Block 03 — Feature selection

Install `python -m pip install -e ".[dev,data,preprocessing,selection]"`, then run `python -m pytest -q`. Generate the advanced fixture once with `python scripts/generate_synthetic_data.py --advanced` and run `notebooks/03_feature_selection.ipynb`. This synthetic demonstration uses an 80/20 split only; it is not the official nested CV experiment.

`FoldFeatureSelector(schema, preprocessing_settings, selection_settings, seed=42)` accepts raw predictor DataFrames. Its `fit(X_train, y_train)` creates a new preprocessor and original-variable screening report; `transform(X_test)` applies the fitted transforms and selected columns. Use this estimator directly as a pipeline step, not after another preprocessor. Inspect `selection_report_`, `selected_features_`, `feature_mapping_`, and `preprocessor_`. The selection report is private for real data. No feature threshold is relaxed automatically. See the protocol for test choice and limitations.

## Block 04 — Nested cross-validation

Install `python -m pip install -e ".[dev,data,preprocessing,selection]"`.
Generate `advanced.csv` as above and run `notebooks/04_nested_cross_validation.ipynb`.
`build_nested_plan(y, cfg['validation'])` returns an immutable shared plan. All
indices are zero-based positions in the original loaded frame (use `.iloc`, not
`.loc`). Inner indices are never relative to an outer slice. `validate_plan`
checks disjointness, exhaustive coverage and class presence. `prepare_inner_folds`
fits a fresh cloned selector per inner training set and returns reusable matrices
for model search; treat them as read-only, keep only one outer fold in memory.
`prepare_fold` also supports the final outer refit after hyperparameter selection.
`write_plan(plan, y, destination, dataset_sha256=...)` writes private Parquet
membership and JSON metadata to a new directory; `read_plan` verifies the input
hash and partition integrity. Supply the hash of the exact loaded input file.
No persistent transform cache or model search is implemented yet. Do not publish
split indices or transformed matrices for private data. Parquet requires PyArrow.

## Block 05 — Models and optimization

Install `python -m pip install -e ".[dev,data,preprocessing,selection,models]"`. Generate the advanced synthetic dataset and run `notebooks/05_models_and_optimization.ipynb`. `search_model` accepts only prepared inner folds and returns best parameters, mean balanced accuracy and all candidate scores; `history_frame` converts the history to a CSV-ready table. `TabularClassifier` supports binary and multiclass original labels and `aligned_probabilities` explicitly reorders probability columns. Outer refitting and artifact persistence belong to Block 06.

## Block 06 — Predictive experiment

Install `python -m pip install -e ".[dev,data,preprocessing,selection,models,predictive]"`.
Generate the advanced synthetic data once (`python scripts/generate_synthetic_data.py --advanced`), then run:

```bash
python -m tabular_xai --config configs/synthetic_advanced.yaml --predictive
```

This executes all three outer folds in debug mode, writes nine fitted pipelines,
inner search histories, selection reports, OOF probabilities, fold metrics,
mean/sample SD summaries, pooled OOF metrics, environment and artifact hashes.
The official configuration retains 10 × 10 CV and Parquet persistence. An
explicit `output.table_format: csv` is available only in debug mode for
installations without PyArrow. No automatic fallback occurs. The default is Parquet.

Only complete manifests represent successful predictive runs. Failed runs are
retained for diagnosis, never silently reused. `classes.json` maps zero-based
prediction codes and probability columns to original labels. Joblib files contain
fitted preprocessing (including KNN donor records); keep them private and load
only artifacts you trust. Keep any custom output directory outside the public
repository or explicitly ignored. Do not commit executed private notebooks.

## Blocks 07–09: held-out explanations

Install `python -m pip install -e ".[dev,data,preprocessing,selection,models,predictive,xai]"`. Generate synthetic data and run the predictive experiment as above. Copy the exact directory printed by the predictive command:

```bash
python -m tabular_xai --explain-run results/<predictive-run-id> --methods pfi shap ale
```

Run one method alone by specifying `--methods pfi`, `--methods shap` or `--methods ale`. Optionally use `--dataset-path` for a relocated, byte-identical input dataset. The run verifies hashes, reconstructed split membership and OOF probabilities; it does not retrain or modify the source. **Only load trusted local Joblib artifacts.** Use a compatible environment with the same dependency versions. Results are stored separately under `results/xai/<run-id>/`.

The explanation boundary is the imputed and selected representation, not the full raw-input pipeline. Original nominal groups are atomic features. SHAP uses probability outputs and training-only empirical backgrounds. ALE uses explicit finite differences (no Alibi dependency), with training quantile grids and external support checks; ordinal ranks are mapped by the stored feature metadata. See the protocol for conventions and limitations.

Outputs: `pfi.{parquet,csv}`, `pfi_summary.csv`, per-fold repetition tables; `shap.{parquet,csv}`, `shap_summary.csv`, per-fold `shap_values.npz` and `shap_metadata.json`; `ale.{parquet,csv}`, `ale_support.{parquet,csv}`; feature metadata, environment and manifest. CSV is allowed only for debug. `class_index=-1` denotes global importance; `true_class_index=-1` denotes all test observations. Fold summaries condition on selection; absent variables are not assigned zero. Keep all artifacts private. Notebooks 07–09 can be used independently by supplying the predictive run path.

## Blocks 10–11: agreement, stability and statistics

Install the existing scientific dependencies (`python -m pip install -e ".[dev,data,preprocessing,selection,models,predictive,xai]"`). No new dependencies are required. For a multi-feature synthetic exercise, use:

```bash
python scripts/generate_synthetic_data.py --agreement
python -m tabular_xai --config configs/synthetic_agreement.yaml --predictive
python -m tabular_xai --explain-run results/PREDICTIVE_ID --methods pfi shap ale
python -m tabular_xai --analyze-run results/PREDICTIVE_ID results/xai/XAI_ID
```

Replace IDs with exact printed paths. The synthetic agreement configuration is debug-only. Existing completed advanced synthetic runs can also be analyzed. Analysis does not retrain or load raw data or models; it verifies source hashes and requires a single XAI run with all three methods. Output is under `results/analysis/<run-id>/`, with a new manifest. Notebooks 10 and 11 illustrate execution and inspection.

Output tables: `selection_frequency.csv`, `selection_pairs.csv`, `importance_stability.csv`, `rank_agreement.csv`, `rank_stability.csv`, corresponding rank summaries, `ale_agreement.csv`, `ale_stability.csv` and corresponding summaries, `friedman.csv`, `wilcoxon_holm.csv`. Summary tables record valid and total comparisons and mean/sample SD/median/quartiles. Missing correlations are not zero. Top-k Jaccard is not a ranking correlation; inspect actual top-list sizes. ALE comparisons require shared support and preserve unavailable statuses. Friedman/Wilcoxon results are exploratory because training folds overlap; Holm is applied within each metric's gated post-hoc family. Keep all output private.

## Blocks 12–13: article output and complete workflow

Install `.[dev,data,preprocessing,selection,models,predictive,xai,visualization]`.

```sh
python scripts/generate_synthetic_data.py --agreement
python -m tabular_xai --config configs/synthetic_agreement.yaml --all
```

The complete workflow writes four separate immutable runs (predictive, XAI, analysis, visualization) and a workflow manifest under `results/workflows/`. For existing runs, use `python -m tabular_xai --visualize-run PREDICTIVE_RUN XAI_RUN ANALYSIS_RUN`. Visualization validates provenance and artifact hashes, then exports PNG (300 dpi), vector PDF and CSV/LaTeX table fragments. SHAP individual displays use fold 0, and ALE plots retain native fold support. All outputs are private by default. See [private execution guide](docs/PRIVATE_EXECUTION.md) before accessing real data. `--all` does not imply the full protocol: the YAML mode determines the budget. Only the approved full configuration may be used for scientific reporting.
