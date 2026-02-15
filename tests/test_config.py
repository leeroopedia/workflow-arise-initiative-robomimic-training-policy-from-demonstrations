"""
Tests for configuration loading and validation.
"""

import json
import os
import tempfile

import pytest


def test_json_config_is_valid():
    """Verify the example JSON config is valid JSON."""
    config_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "config",
        "experiments",
        "bc_rnn_low_dim.json",
    )
    with open(config_path, "r") as f:
        config = json.load(f)

    assert config["algo_name"] == "bc"
    assert config["train"]["batch_size"] == 100
    assert config["algo"]["rnn"]["enabled"] is True
    assert config["algo"]["rnn"]["rnn_type"] == "LSTM"


def test_yaml_config_is_valid():
    """Verify the default YAML config is valid."""
    import yaml

    config_path = os.path.join(
        os.path.dirname(__file__), "..", "config", "default.yaml"
    )
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    assert config["algo_name"] == "bc"
    assert config["train"]["batch_size"] == 100
    assert config["experiment"]["rollout"]["enabled"] is True


def test_config_has_required_fields():
    """Check the JSON config has all required top-level fields."""
    config_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "config",
        "experiments",
        "bc_rnn_low_dim.json",
    )
    with open(config_path, "r") as f:
        config = json.load(f)

    required_keys = ["algo_name", "experiment", "train", "observation", "algo"]
    for key in required_keys:
        assert key in config, f"Missing required key: {key}"
