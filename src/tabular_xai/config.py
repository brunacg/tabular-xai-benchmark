"""Load and validate setup-level YAML configuration without accessing data."""
from pathlib import Path
from typing import Any
import yaml

class ConfigError(ValueError):
    """Invalid experiment configuration."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def load_config(path: str | Path, *, require_input: bool = True) -> dict[str, Any]:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot load configuration: {exc}") from exc
    validate_config(config, require_input=require_input)
    return config


def validate_config(config: Any, *, require_input: bool = True) -> None:
    require(isinstance(config, dict), "Configuration must be a mapping")
    sections = ("dataset", "validation", "preprocessing", "feature_selection", "models", "explainability", "analysis", "output", "runtime")
    for section in sections:
        require(isinstance(config.get(section), dict), f"Missing or invalid section: {section}")
    require(config.get("mode") in ("full", "debug"), "mode must be full or debug")
    data = config["dataset"]
    for key in ("path", "target"):
        value = data.get(key)
        require((value is None and not require_input) or (isinstance(value, str) and bool(value.strip())), f"dataset.{key} must be a nonempty string")
    if data.get("path"):
        require(Path(data["path"]).suffix.lower() in (".csv", ".parquet"), "Dataset must be CSV or Parquet")
    groups = []
    for key in ("id_columns", "exclude_columns", "categorical_columns"):
        values = data.get(key)
        require(isinstance(values, list) and all(isinstance(v, str) and v for v in values), f"dataset.{key} must be a list of column names")
        groups.extend(values)
    ordinal = data.get("ordinal_columns")
    require(isinstance(ordinal, dict), "ordinal_columns must map names to ordered levels")
    for name, levels in ordinal.items():
        require(isinstance(name, str) and isinstance(levels, list) and len(levels) >= 2 and all(isinstance(v, (str, int, float, bool)) for v in levels), "Invalid ordinal levels")
        require(len(set(levels)) == len(levels), "Duplicate ordinal levels")
    groups.extend(ordinal)
    numeric = data.get("numeric_columns")
    require(numeric == "auto" or (isinstance(numeric, list) and all(isinstance(v, str) and v for v in numeric)), "numeric_columns must be auto or a list")
    if isinstance(numeric, list):
        groups.extend(numeric)
    require(len(groups) == len(set(groups)), "Column groups overlap or contain duplicates")
    require(data.get("target") not in groups, "Target must not appear in feature or exclusion groups")
    cv = config["validation"]
    for key in ("outer_folds", "inner_folds"):
        require(type(cv.get(key)) is int and cv[key] >= 2, f"validation.{key} must be an integer >= 2")
    require(type(cv.get("seed")) is int and 0 <= cv["seed"] < 2**32, "Invalid seed")
    require(cv.get("shuffle") is True and cv.get("scoring") == "balanced_accuracy", "Protocol requires shuffled CV and balanced accuracy")
    if config["mode"] == "full":
        require(cv["outer_folds"] == cv["inner_folds"] == 10, "Full protocol requires 10 x 10 CV")
    require(set(config["models"]) == {"elastic_net", "random_forest", "xgboost"}, "Expected the three protocol models")
    for key in ("pfi", "shap", "ale"):
        require(isinstance(config["explainability"].get(key), dict), f"Missing XAI configuration: {key}")
    require(config["output"].get("overwrite") is False, "Overwriting runs is not allowed")

    fmt = config["output"].get("table_format", "parquet")
    require(fmt in ("csv", "parquet") and (fmt != "csv" or config["mode"] == "debug"), "CSV persistence is debug-only")

    fs = config["feature_selection"]
    for key in ("fdr", "eta_squared_min", "epsilon_squared_min", "cramers_v_min", "spearman_abs_max", "assumption_alpha"):
        value = fs.get(key, .05 if key == "assumption_alpha" else None)
        require(type(value) in (int, float) and 0 < value <= 1, f"Invalid feature_selection.{key}")
    draws = fs.get("categorical_permutations", 9999)
    require(type(draws) is int and draws >= 1, "Invalid categorical_permutations")
    require(fs.get("empty_policy") == "error", "Selection must fail explicitly when empty")

    xai = config["explainability"]
    for method, key, minimum in (("pfi", "repeats", 1), ("shap", "background_size", 1), ("shap", "permutation_cycles", 1), ("ale", "initial_bins", 2), ("ale", "min_bin_count", 1)):
        value = xai[method].get(key)
        require(type(value) is int and value >= minimum, f"Invalid explainability.{method}.{key}")
    require(xai["pfi"].get("global_scoring") == "balanced_accuracy" and xai["pfi"].get("class_scoring") == "recall", "Invalid PFI scoring")
    require(xai["shap"].get("link") == "identity", "SHAP requires identity link")

    analysis = config["analysis"]
    top = analysis.get("top_k")
    require(isinstance(top, list) and bool(top) and all(type(k) is int and k > 0 for k in top) and len(set(top)) == len(top), "Invalid analysis.top_k")
    alpha = analysis.get("alpha")
    require(type(alpha) in (int, float) and 0 < alpha < 1, "Invalid analysis.alpha")
    require(analysis.get("posthoc_correction") == "holm", "Analysis requires Holm correction")
