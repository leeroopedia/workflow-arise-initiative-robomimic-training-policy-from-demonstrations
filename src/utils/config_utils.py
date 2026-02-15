"""
Configuration utilities for the training workflow.

Provides helpers for loading, validating, and modifying robomimic configs
from JSON files or YAML defaults.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import yaml

from robomimic.config import config_factory

logger = logging.getLogger(__name__)


def load_config(
    config_path: Optional[str] = None,
    algo_name: Optional[str] = None,
    dataset_path: Optional[str] = None,
    experiment_name: Optional[str] = None,
    debug: bool = False,
) -> object:
    """
    Load and configure a robomimic training config.

    Supports two modes:
    1. JSON config file: Load external JSON and merge with algorithm defaults.
    2. Algorithm name: Create a fresh default config for the given algorithm.

    Args:
        config_path: Path to a JSON config file. Takes priority over algo_name.
        algo_name: Algorithm name (e.g., "bc", "bcq"). Used only if
            config_path is not provided.
        dataset_path: If provided, override the dataset path in config.
        experiment_name: If provided, override the experiment name.
        debug: If True, configure minimal training for quick testing
            (2 epochs, 3 gradient steps, 2 short rollouts).

    Returns:
        A locked robomimic BaseConfig instance ready for training.

    Raises:
        ValueError: If neither config_path nor algo_name is provided.
    """
    if config_path is not None:
        logger.info("Loading config from: %s", config_path)
        with open(config_path, "r") as f:
            ext_cfg = json.load(f)
        config = config_factory(ext_cfg["algo_name"])
        with config.values_unlocked():
            config.update(ext_cfg)
    elif algo_name is not None:
        logger.info("Creating default config for algorithm: %s", algo_name)
        config = config_factory(algo_name)
    else:
        raise ValueError(
            "Must provide either --config (JSON path) or --algo (algorithm name)"
        )

    # Apply overrides
    if dataset_path is not None:
        with config.values_unlocked():
            config.train.data = [{"path": dataset_path}]
        logger.info("Dataset override: %s", dataset_path)

    if experiment_name is not None:
        with config.values_unlocked():
            config.experiment.name = experiment_name
        logger.info("Experiment name override: %s", experiment_name)

    # Debug mode: minimal training
    if debug:
        logger.info("Debug mode: shrinking training to minimal run")
        config.unlock()
        config.lock_keys()
        config.experiment.epoch_every_n_steps = 3
        config.experiment.validation_epoch_every_n_steps = 3
        config.train.num_epochs = 2
        config.experiment.rollout.rate = 1
        config.experiment.rollout.n = 2
        config.experiment.rollout.horizon = 10
        config.train.output_dir = "/tmp/tmp_trained_models"

    config.lock()
    return config


def load_yaml_config(yaml_path: str) -> dict:
    """
    Load a YAML configuration file.

    Args:
        yaml_path: Path to the YAML config file.

    Returns:
        Dictionary of configuration values.
    """
    with open(yaml_path, "r") as f:
        return yaml.safe_load(f)
