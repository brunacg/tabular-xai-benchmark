# Decision log

2026-11-27 — Block 00

- English code and documentation; Portuguese article.
- New independent experiment, no prior folds or models required.
- Python src layout, YAML configuration, CLI validation and pytest CI.
- Full defaults follow protocol v1.0; debug reduces folds, grids and XAI budgets.
- Dependency bounds are provisional, not a lockfile. Scientific stack not tested in Block 00.
- License and citation metadata await author approval; no fabricated author or DOI.
- Operational issues: selection rules, XAI boundary (KNN indirect dependencies), ALE support, actual dataset schema, clinical exclusions and runtime remain open. See protocol.

## Block 01 operational decisions
- CSV parser defaults to comma, UTF-8 with optional BOM and pandas standard NA tokens. No automatic conversion of sentinel codes or clinical exclusions.
- Explicit feature roles override inference; explicit numeric lists require complete role assignments. Numeric-coded categories must be declared.
- Missing target and insufficient class support fail before training; duplicate profiles are flagged without deletion. Declared composite IDs must be unique and nonmissing; grouped CV is outside scope.
- Audit is descriptive only, private and separate from future training runs. No full-data statistics are used to fit transformations or select features.

## Block 02
- Remove all-missing and single-observed-level predictors using training rows only, before imputation. Missingness alone is not encoded as a predictor.
- Use dense encoded DataFrames and opaque fold-local feature names with explicit original-column mapping. Nominal scalar values are type-tagged to avoid collisions; ties in mode imputation follow the estimator's deterministic ordering. Unknown nominal categories are all-zero groups. Ordinal levels follow the declared order (zero-based ranks), mode imputation in rank space, no additional scaling.
- Numeric inverse transformation restores units of imputed values, not missingness. XAI boundary remains unresolved until feature selection is implemented.
- Synthetic advanced fixture uses known nonlinear and interaction terms, correlated features, missingness and constant columns. Unknown test categories are exercised by a controlled unit test, not injected into the random dataset.

## Block 03 — Feature selection

- Use a cloneable `FoldFeatureSelector` combining preprocessing and selection; fit only on the supplied training rows. Tests are applied to imputed values, not raw complete cases.
- ANOVA gate: Shapiro–Wilk in every class, median-centered Levene, minimum three nonconstant observations per class; otherwise Kruskal–Wallis. Ordinals always use rank tests.
- Rank effect formula: max(0, (H-k+1)/(n-k)), termed epsilon squared in this project; nomenclature varies.
- Pearson chi-square without continuity correction; any expected count below five triggers conditional Monte Carlo (9,999 draws, plus-one correction, feature-specific deterministic seed).
- BH across all eligible original variables, then effect thresholds, then numeric-only greedy redundancy filtering. Strict |rho| > 0.90. Ties: smaller q, then feature name.
- Empty selection raises an error. Selection report retains removed features and reasons.
- Univariate screening can miss nonlinear effects and interactions; adaptive testing and imputation limit statistical inference. The advanced synthetic fixture demonstrates this limitation.
- XAI boundary remains pending: excluded predictors can indirectly influence KNN imputation.

## Block 04
- Use zero-based original row positions throughout; never use index labels as split positions.
- Outer seed is the configured seed; inner seeds are derived via NumPy SeedSequence([seed, outer_fold, 1]).
- Validate exhaustive disjoint partitions, class presence, and one-time held-out coverage at both levels.
- Reuse fitted inner transformations only within an explicit outer-fold preparation call; no disk cache or cross-run reuse. Callers must not mutate matrices.
- Persist membership as Parquet and metadata with dataset SHA-256; no overwrite. Parquet round-trip requires local PyArrow testing.

## Block 05

- Preserve configured grid and TPE search spaces; first candidate wins exact score ties.
- Use serial TPE and deterministic fold seeds; no pruning or early stopping.
- Encode labels internally and validate probability order; compute sample weights only on training labels.
- Fail fast on invalid candidate fits; no hidden fallback. Outer refit and run persistence deferred to Block 06.

## Block 06

- Save fitted selector + classifier as one pipeline, private by design.
- Finish inner searches before the outer refit; share only fold-local transforms.
- Macro OvR includes both classes for binary classification; zero undefined precision.
- Separate pooled OOF scores from unweighted fold averages and sample SDs.
- Preserve failed runs with a failure manifest; no automatic resume or overwrite.
- Explicit CSV persistence is permitted in debug only; Parquet is the full-mode default.
- Git revision is recorded when available; dependency locking remains pending.

### Block 06 patch: nullable nominal values
Normalize nominal scalars directly into object arrays with `numpy.nan` for missing entries, avoiding pandas extension-dtype inference during mapping. This is a compatibility fix, not a change to the imputation protocol.

### Block 06 patch 2: explicit DataFrame dtype
Force `dtype=object` in the nominal DataFrame constructor, not just the underlying arrays, to prevent pandas 3.x default string inference. Retain all four nullable regression tests.

## Blocks 07–09

- Explain the post-imputation selected classifier, not the full raw-input pipeline. Atomic categorical codes preserve complete dummy groups; numeric ALE is reported in original imputed units.
- PFI uses paired fold seeds and signed drops in balanced accuracy and class recall. SHAP uses a shared training-only background and independent masker, explaining all class probabilities.
- ALE uses a direct finite-difference implementation instead of Alibi; see protocol for deterministic bin merging, ordinal support and centering. No unsupported regions are extrapolated.
- XAI outputs use separate private run directories; the predictive manifest and artifacts are not modified. Only trusted serialized models may be loaded.
- ANOVA invalid numerical output falls back to Kruskal–Wallis; thresholds remain unchanged.
- Full 10 x 10 runtime and Parquet integration remain unverified in the development environment.

## Blocks 10–11

- Rank correlations require at least three shared features; undefined or constant rankings are missing. Top-k sets use lexical tie breaks and actual available sizes. Keep signed PFI and separate SHAP output/true-class dimensions.
- Selection frequency uses all input predictors; magnitude stability is conditional on selection. Pairwise fold comparisons are descriptive.
- ALE uses 101-point shared numeric grids or exact shared ordinal levels; save primary RMSE and complementary common-centered shape RMSE, with support and valid counts.
- Friedman per global metric (BA primary), descriptive Kendall W, gated two-sided Wilcoxon and Holm within each metric. No independent-fold or confirmatory interpretation. No omnibus family-wide correction.
- Analysis requires matched complete source manifests and all three XAI methods; no model loading or raw-data access. Separate private output directory, no source mutation.
- Add a multi-feature synthetic fixture to test rank comparisons without relaxing the selection thresholds.

## Blocks 12–13

- Figures are rendered headlessly to vector PDF and 300 dpi PNG; tables use escaped LaTeX tabular fragments plus CSV, not a complete manuscript.
- Primary performance summaries remain fold-level; pooled OOF curves and confusion matrices are separately labeled. Missing agreement stays missing.
- ALE shortlist uses eligible curves, selection frequency, global SHAP and lexical tie-break; curves retain native support. No extrapolation or pooled ALE centering is introduced.
- SHAP distribution uses deterministic jitter in fold zero; numeric/ordinal values are colored within feature when available, nominal values gray. New private NPZ artifacts retain compact feature values; legacy runs remain readable. Waterfall uses lowest row position and predicted output.
- Workflow runs stages sequentially, preserves separate manifests and records installed environment with pip freeze. No automatic resume, portable hash lock or release publication. Official full run and Parquet integration require local/CI validation.

### ALE original-grid robustness hotfix
Distinct standardized quantile knots may collapse after inverse scaling in finite precision. Invalid original-scale curves (duplicate/nonmonotone coordinates or nonfinite effects) are not averaged or repaired. New XAI runs record unavailable support; legacy runs retain invalid comparisons with NaN distances and explicit issue codes. Visualization excludes invalid curves. No selection thresholds or predictive settings change.
