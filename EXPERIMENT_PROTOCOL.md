# Experimental protocol — v1.0

**Status:** scientific scope fixed; operational freeze pending the checks in Section 12. No experimental results are included. Changes must be documented before the official run.

## 1. Scope and research questions

Exploratory comparative study of tabular classification, using cognitive status as the first case study. Article in Portuguese, BRACIS/LNCS layout, maximum 15 pages including references (conservative assumption), target completion 2026-12-02.

RQ1: predictive performance across models. RQ2: agreement of feature rankings across models. RQ3: agreement between PFI and SHAP. RQ4: differences in learned feature effects. RQ5: stability across folds and class outputs. H1: similar performance may coexist with different rankings. H2: PFI and SHAP may partially agree. H3: learned effects may differ. H4: stability may vary by model and class. These are exploratory expectations, not equivalence or causal hypotheses.

## 2. Input and audit

CSV or Parquet; binary or multiclass; one independent observation per row. User specifies target, identifiers, exclusions, nominal and ordinal variables, and ordinal levels. Remaining numeric columns may be inferred. Fail on unresolved nonnumeric columns, missing targets, invalid schema or insufficient class counts. Audit dimensions, class counts, missingness, duplicates, constants, cardinality and SHA-256. Do not silently remove duplicate participants; review before splitting. Grouped or longitudinal data require a different validation protocol. Clinical exclusions and potential diagnostic circularity must be reviewed before training. Previously reported case-study dimensions (302 rows, 414 columns, class counts 151/87/64) are historical only; re-audit from scratch.

## 3. Validation

Stratified shuffled nested CV, 10 outer and 10 inner folds, seed 42, identical splits for all models, one outer repetition. Optimize mean inner balanced accuracy. Fit every preprocessing and supervised selection step only on each inner training subset, then refit the chosen pipeline on the outer training subset. Outer test data are reserved for predictive evaluation and explanation. Cache transformations per training partition and configuration, never across incompatible splits. Deterministic seeds and class ordering; record all splits. Debug mode uses reduced folds and search budgets and is not scientific evidence.

## 4. Preprocessing

Training-only removal of all-missing and constant features. Numeric: StandardScaler → KNNImputer (5 neighbors, uniform weights, nan-euclidean) → StandardScaler. Nominal: mode imputation, one-hot encoding, ignore unseen categories. Ordinal: explicit order, mode imputation, ordered numeric encoding. Maintain original-feature mapping. No resampling or SMOTE. Missing/unknown category and tie behavior must be deterministic and tested.

## 5. Feature selection

Original-feature level univariate screening using ANOVA or Kruskal–Wallis for numeric data, contingency association for nominal data; ordinal treatment follows declared order. Benjamini–Hochberg FDR 0.05, minimum eta squared 0.06, epsilon squared 0.08, Cramer's V 0.10. Remove redundant numeric pairs with absolute Spearman correlation above 0.90, retaining higher effect size with deterministic ties. Categorical one-hot columns are selected as groups. No VIF, mutual information or fixed feature count. No selected features means explicit fold failure, not silent threshold relaxation. Block 03 operational rules: screen on the imputed, encoded training representation only. Exclude constants/all-missing variables during preprocessing, then test each remaining original feature once. Numerical ANOVA requires at least three nonconstant observations per class, Shapiro–Wilk p >= 0.05 in every group and median-centered Levene p >= 0.05; otherwise use Kruskal–Wallis. Ordinals always use Kruskal–Wallis. Eta squared = between-group SS / total SS; adjusted rank effect (called epsilon squared here) = max(0, (H-k+1)/(n-k)), clipped to [0,1]; uncorrected Cramer's V uses Pearson chi-square. Nominal groups use Pearson chi-square without continuity correction; if any expected count < 5, use 9,999 conditional Monte Carlo tables with fixed margins and plus-one p-value, seeded by the experiment seed and feature name. Apply BH jointly to all tested original features, then require q <= FDR and effect >= type-specific threshold. Greedily retain numeric features in descending effect size, ascending q-value and lexicographic name, removing candidates correlated above the strict absolute threshold with an already retained feature. Ordinals and nominal groups are excluded from this redundancy stage. Mixed effect estimates are a heuristic ranking, not equivalent estimands. The screen is exploratory: imputation, adaptive test choice, dependence, and limited power constrain inferential interpretation; marginal tests can miss interactions and nonmonotonic effects. An empty selection raises an explicit error and does not relax thresholds.

## 6. Models and search

Elastic-net logistic regression: Grid Search, C [0.001, 0.01, 0.1, 1, 10, 100], l1_ratio [0.1, 0.5, 0.9], class_weight [null, balanced], saga, max_iter 10000. Multinomial objective where applicable.

Random Forest: Grid Search, n_estimators [200, 500], max_depth [5, 10, null], min_samples_split [2, 5], min_samples_leaf [1, 3], max_features [sqrt, log2], class_weight [null, balanced], bootstrap true.

XGBoost: Optuna TPE, 20 trials per outer fold. Integer n_estimators 100–600, max_depth 2–6, min_child_weight 1–10; log learning_rate 0.01–0.3, reg_alpha and reg_lambda 1e-5–10; uniform subsample and colsample_bytree 0.6–1.0, gamma 0–5; hist tree method. Class/sample weighting may be searched (none or balanced, computed on the training subset only). Binary/multiclass objective chosen from class count. No early stopping on outer test. Record convergence warnings and failed trials. Deterministic search tie rules to be finalized in Block 05.

## 7. Predictive metrics

Primary balanced accuracy. Secondary macro-F1, MCC, macro OvR ROC-AUC and macro OvR average precision (not trapezoidal PR-AUC), accuracy. Per class precision, recall, F1, specificity, ROC-AUC and average precision. Report mean and sample SD across outer folds; separately report pooled out-of-fold metrics and confusion matrix. Undefined metrics are recorded as missing with reason. Binary OvR convention: both class outputs evaluated and macro-averaged.

## 8. Explainability

All three methods applied to all three final models, on outer test observations. **Boundary finalized in Blocks 07–09:** explain the fitted classifier conditional on the imputed and selected representation. Transform the intact raw observations once with the saved fold-local selector, then freeze these transformed values during perturbations. Numerical features retain their transformed scale internally (ALE reports original imputed units); a nominal one-hot group is represented by one atomic code, including an all-zero unknown state. Ordinal codes preserve declared order. No imputation is rerun during perturbations; unselected raw features may still have influenced the original imputation, and their irrelevance to the full pipeline is not claimed. Verify packed/unpacked probabilities against saved OOF predictions. All explanations are model behavior, not causal effects.

### PFI

20 repetitions, paired permutations across models, global balanced accuracy drop and class-specific recall drop. Preserve signed importances. Save each repetition and mean/SD. Permute original feature groups jointly.

### SHAP

PermutationExplainer, predict_proba for all classes, identity link, up to 50 outer-training background observations, all outer-test observations, 10 full permutation cycles (initial budget 10 × (2p + 1) evaluations, where p is the number of explained features). Original-feature masking, valid nominal levels, deterministic fold seeds. Check local additivity. Global mean absolute attribution over observations and class outputs; separately report each output and each true-class subgroup. Use a numeric compact representation with atomic nominal codes and an independent empirical masker. Save actual background row positions and additivity residuals; probability reconstruction tolerance is 1e-5. Marginal masking may create implausible combinations across variables. Synthetic pilot passed; clinical runtime remains pending.

### ALE

First-order ALE of class probabilities, implemented directly with NumPy/Pandas rather than Alibi (unavailable in the development environment). Numeric grids use unique training quantiles (initially five intervals); restrict held-out observations to the training range, merge the least-supported interval with its right neighbor (left if last) until each contains at least five observations; require at least two remaining intervals. Otherwise record unavailable support. Use local mean differences of class probabilities at interval endpoints, accumulate, linearly interpolate and center against the supported external observations. Ordinal ALE uses contiguous training-observed levels with at least five external observations each, averaging adjacent-level differences over observations at either endpoint; gaps or insufficient levels are recorded as unavailable. Nominal features are not eligible. Record support counts, original numeric units or declared ordinal ranks and level mapping. Compare curves only on shared support, using a common grid and consistent centering reference (Block 10). No extrapolation. Compute all eligible features; display up to five selected by selection frequency then global SHAP importance (exploratory). These are explicitly specified finite-difference conventions, not a claim of numerical identity with Alibi.

XAI runs are separate from predictive runs, verify source hashes and split membership, recover trusted local Joblib pipelines without refitting, and have independent manifests. Preserve absent features as missing, not zero. PFI and SHAP fold summaries use selected folds only; `class_index=-1` denotes global output, and SHAP `true_class_index=-1` denotes all test participants. Full mode keeps Parquet and the original numerical budgets.

## 9. Agreement and stability

Within fold: Spearman and Kendall tau-b on shared selected features, Jaccard Top-5 and Top-10 on original ranking sets. Compare same method across models, PFI vs SHAP within model, and cross-model/method combinations as supplementary. Preserve PFI negatives; do not compare raw PFI and SHAP magnitudes. Across folds: selection frequency, Jaccard of selected sets, ranking agreement and per-feature magnitude SD conditional on selection; report intersection sizes and valid fold counts. Unselected is missing, not zero; distinguish failed explanations. Constant rankings or insufficient common features produce missing correlation. Use deterministic ties and report actual top-k size when fewer features are available. ALE curve RMSE on a common grid with shared support. Stability reflects variation in training, feature selection and fitted model, not independent replicates.

## 10. Statistical analysis and reporting

Descriptive mean/SD and median/IQR. Exploratory Friedman on paired outer-fold scores, Wilcoxon paired post-hoc when appropriate, Holm correction, alpha 0.05. Overlapping training folds violate independence assumptions; p-values are exploratory, not proof of superiority or equivalence. No causal claims or clinical validation. SHAP class-output explanations and true-class subgroup summaries are separate. Individual examples of correct/incorrect predictions are exploratory and private.

## 11. Artifacts and privacy

Unique run ID, no overwrite; YAML resolved config; audit JSON/CSV; splits Parquet; search history CSV; best parameters JSON; fitted pipelines Joblib; selection CSV/mapping JSON; OOF predictions Parquet; global/class metrics CSV; PFI Parquet; SHAP NPZ and aggregate CSV; ALE Parquet; agreement CSV; figures PDF/PNG; tables CSV/LaTeX; environment JSON, logs and manifest with hashes, seeds, code version. All artifacts private by default. Publish only reviewed aggregates, code and synthetic/public authorized examples. Never load untrusted serialized models. Required tests: split disjointness, training-only fitting, class probability alignment, valid masking, SHAP additivity, ALE centering and repeatability.

## 12. Operational freeze checklist

- [ ] Audit actual input and confirm independent participant rows.
- [ ] Freeze clinical exclusions, target provenance and feature schema.
- [x] Resolve univariate test rules and selection edge cases (Block 03; synthetic tests).
- [x] Resolve XAI explanation boundary and sparse ALE rules (Blocks 07–09).
- [ ] Pilot runtime and library compatibility; lock actual versions.
- [ ] Freeze final configuration and record deviations before official run.

Block 00 establishes repository and configuration validation only. No full run is permitted until the relevant operational decisions are recorded.

### Block 02 operational addendum
Training-only removal of predictors with zero or one distinct observed value precedes imputation. Nominal variables use type-preserving tokens and unknown categories map to all-zero dummy groups. Ordinal variables use declared zero-based ranks, mode imputation and no scaling. The transformer exposes original-to-encoded feature groups and inverse numerical scaling. The synthetic holdout is a software test only; official nested CV remains unchanged. The explanation boundary was subsequently frozen in Section 8.

### Block 04 operational addendum
All split indices refer to original loaded row positions, zero-based. Outer
StratifiedKFold uses the configured seed; inner seeds are derived from
SeedSequence([seed, outer_fold, 1]). Inner folds partition only outer training.
Every row occurs once as outer test, and once as inner validation per outer
training set. All models use the same plan. Fit a fresh selector clone on each
inner training set, then transform its validation set; prepared matrices may be
reused for candidate models within that outer fold, not across runs. Final outer
refit occurs only after search. Split files are private and bound to the exact
input-file SHA-256. The synthetic debug notebook is not an official run.

### Block 05 operational decisions

Search uses unweighted mean inner-fold balanced accuracy. Grid candidates are evaluated in ParameterGrid order; ties choose the first evaluated candidate. XGBoost uses serial seeded Optuna TPE, no pruning or early stopping, with the configured trial budget. Each candidate uses the same deterministic per-inner-fold model seed. Class weighting is calculated only from inner training labels; final fitting will recalculate it on outer training labels. Binary XGBoost uses binary:logistic; multiclass uses multi:softprob. Original labels are encoded internally and decoded on prediction. Search failures propagate rather than silently dropping candidates. Prepared training matrices are copied on fit; no outer test data enter the search API. For scikit-learn >=1.8 the elastic-net penalty is inferred from l1_ratio; older versions receive penalty=elasticnet.

### Block 06 operational decisions

All inner searches finish before the outer selector is refitted. The refitted
selector is shared across classifiers within the same outer fold. Saved Joblib
pipelines accept original predictor columns. Global and class-specific metrics
are computed on the held-out outer fold; undefined precision is set to zero
when a class has no predicted positives. ROC-AUC and average precision are
one-vs-rest for every class, including both binary outputs, then macro averaged.
Fold summaries use sample SD; pooled OOF estimates are separate. OOF rows are
encoded using the class order in classes.json. Debug-only CSV persistence is
explicitly opt-in; full mode always requires Parquet. Partial failed runs are
marked failed and must not enter scientific analysis. No clinical data tested.

Blocks 07–09 numerical robustness: if ANOVA produces a nonfinite statistic or p-value, or a negative F from roundoff, fall back to the predefined Kruskal–Wallis test. No screening thresholds changed.

### Blocks 10–11 operational decisions

Compare signed PFI and absolute SHAP importances by ranking, not magnitude. Require at least three common original features for Spearman/Kendall; ties use average ranks and tau-b, and constant rankings are unavailable. Top-k Jaccard uses the original lists (at most k available features), breaks score ties lexicographically, and records actual list sizes. A full-list Jaccard of one need not imply agreement in order. SHAP true-class subgroups are only compared to other SHAP explanations in the same subgroup, not to PFI. Between-fold comparisons use all unordered fold pairs and are descriptive, not independent. Selection frequency includes all eligible input predictors, including never selected ones. Magnitude summaries condition on observed selection; sample SD requires at least two observed folds. No zero filling.

Numeric ALE distances use 101 equally spaced points on the intersection of curve domains, with linear interpolation and no extrapolation; ordinal distances use exact shared ranks only. At least two shared points are required. Primary RMSE compares the saved fold-centered effects, which may have different empirical reference populations between folds; complementary shape RMSE subtracts the average difference on the common grid (common uniform centering). Record support bounds, point counts and unavailable reasons. Summaries condition on joint selection and report valid comparison counts; nominal curves are ineligible. No claims about effects outside shared support.

Friedman is evaluated on paired external-fold global metrics, balanced accuracy primary and the others secondary/exploratory; require at least three models and three folds. All-tied blocks collectively produce statistic zero and p=1. Report Kendall W as descriptive effect size. If the unadjusted omnibus p is below alpha, perform two-sided Wilcoxon signed-rank tests on paired differences (zero_method=wilcox, method=auto), with Holm correction across model pairs within that metric; all-zero differences yield p=1. Report mean/median paired differences even when no post-hoc test is run. No correction across omnibus metrics is claimed; secondary results are exploratory. Small fold counts and overlapping training samples limit p-value interpretation; no confirmatory inference or equivalence claims. Analysis runs read verified completed predictive/XAI artifacts, require all three XAI methods from the same predictive manifest, and do not reload raw data or models. All results remain private. The additional synthetic agreement fixture deliberately provides multiple marginal signals for software tests, not evidence of clinical performance.

## Blocks 12–13: reporting and workflow

Report outer-fold mean and sample SD, with pooled OOF ROC/PR and confusion matrices clearly labeled separately. Average precision (not trapezoidal PR AUC) is displayed on PR plots. Global agreement heatmaps summarize valid paired folds; unavailable entries remain missing. Plot signed PFI and absolute SHAP importance conditional on selection, with fold counts available in tables. ALE article shortlist prioritizes eligible features with highest selection frequency, then average global SHAP magnitude across available model/fold summaries, then lexical name; maximum five by default. Native fold curves are plotted without extrapolation; numeric/ordinal SHAP distribution colors are relative within each feature in fold zero, nominal codes are gray. Individual waterfall example is the lowest row position in fold zero, predicted class; omitted contributions are summed. These displays are private and exploratory. The workflow references the four independent stage manifests and captures a private installed environment snapshot; no claim of cross-platform bitwise reproducibility or automatic resumption. Official full runs require Parquet and prior clinical schema approval.
