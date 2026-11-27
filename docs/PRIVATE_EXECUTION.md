# Private execution guide

Use a clean clone and a dedicated virtual environment (Python 3.11 or 3.12 recommended for CI parity). Run all commands from the repository root. Never upload private input, configurations, logs, fitted pipelines, explanations, predictions or generated figures without an explicit disclosure review. The KNN imputer retains training information. Git ignore is not an access-control mechanism; check `git status --short` and `git diff --cached` before every commit. Use trusted local Joblib artifacts only.

## 1. Synthetic smoke test

```sh
python -m pip install -e ".[dev,data,preprocessing,selection,models,predictive,xai,visualization]"
python -m pytest -q
python scripts/generate_synthetic_data.py --agreement
python -m tabular_xai --config configs/synthetic_agreement.yaml --all
```

If the synthetic file already exists, skip generation. Parquet is the normal storage format; CSV is explicitly allowed only in debug. Never interpret debug results as clinical results.

## 2. Prepare and freeze the private protocol

Copy `configs/default.yaml` to `configs/local.yaml`. Fill in `dataset.path`, `target`, identifiers, nominal and ordinal variables (explicit level order), exclusions and numerical variables as appropriate. Keep the input outside the public repository or under ignored `data/`. Use an ignored output root such as `results/`. Review target circularity, diagnostic criteria/proxies, repeated participants, feature availability at intended inference, and inclusion/exclusion rules with the clinical team before the full run. This framework assumes independent rows and does not implement grouped CV. Do not change thresholds after inspecting external performance. Verify that the default full 10 x 10 configuration and search budgets match the approved protocol.

```sh
python -m tabular_xai --config configs/local.yaml --audit
```

Inspect the private audit. Resolve schema and participant-level problems before training. Freeze the code revision and environment; save a private record of approved exclusions and class meanings. The default configuration deliberately leaves the private schema unset.

## 3. Official run

```sh
python -m tabular_xai --config configs/local.yaml --all
```

The workflow writes `results/workflows/<id>/manifest.json`, referencing four immutable stage directories relative to the configured output root. It captures installed package versions using pip freeze, but this is an environment snapshot, not a portable lock with verified hashes. Use a fresh environment and keep the snapshot private (it can contain local paths). Inspect each stage manifest for `complete`. No automatic resume: completed stages may be reused via standalone CLI commands; failed runs remain for diagnosis. Never silently rerun with looser thresholds after selection failure.

## 4. Review before publication

Review `visualization/<id>/figures/` and `tables/`. The LaTeX files are tabular fragments, not a compiled LNCS article. Individual SHAP distributions and waterfall plots are private. Even aggregate outputs may reveal rare cases or sensitive feature names; manually approve any exported output. Review missing rankings, number of valid folds, ALE support and post-hoc status. Use fold-level mean and sample SD for primary reporting; pooled OOF curves are supplementary. Inference is exploratory because training partitions overlap.
