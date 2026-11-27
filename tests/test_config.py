from pathlib import Path
import pytest
from tabular_xai import __version__
from tabular_xai.config import ConfigError, load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def config():
    return load_config(ROOT / "configs/example.yaml")

@pytest.mark.parametrize("name", ["default", "debug", "example"])
def test_templates(name):
    assert load_config(ROOT / f"configs/{name}.yaml", require_input=False)

def test_version():
    assert __version__ == "0.1.0"

def test_missing_input():
    with pytest.raises(ConfigError):
        load_config(ROOT / "configs/default.yaml")

def test_full_cv(config):
    config["validation"]["inner_folds"] = 3
    with pytest.raises(ConfigError):
        validate_config(config)

def test_target_leakage(config):
    config["dataset"]["categorical_columns"] = ["target"]
    with pytest.raises(ConfigError):
        validate_config(config)

def test_overlapping_groups(config):
    config["dataset"]["categorical_columns"] = ["x"]
    config["dataset"]["exclude_columns"] = ["x"]
    with pytest.raises(ConfigError):
        validate_config(config)

def test_ordinal_levels(config):
    config["dataset"]["ordinal_columns"] = {"x": [1, 1]}
    with pytest.raises(ConfigError):
        validate_config(config)

def test_no_overwrite(config):
    config["output"]["overwrite"] = True
    with pytest.raises(ConfigError):
        validate_config(config)

def test_debug_budget():
    full = load_config(ROOT / "configs/default.yaml", require_input=False)
    debug = load_config(ROOT / "configs/debug.yaml", require_input=False)
    assert debug["mode"] == "debug"
    assert debug["validation"]["outer_folds"] < full["validation"]["outer_folds"]
    assert debug["models"]["xgboost"]["trials"] < full["models"]["xgboost"]["trials"]
