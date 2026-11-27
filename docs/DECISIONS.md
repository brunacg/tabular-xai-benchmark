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
