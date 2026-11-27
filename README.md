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
