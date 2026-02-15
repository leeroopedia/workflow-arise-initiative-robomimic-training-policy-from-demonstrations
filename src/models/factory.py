"""
Algorithm and model instantiation via robomimic's factory pattern.

This module provides functions to create algorithm instances from configuration.
Robomimic supports multiple algorithm families:

- **BC** (Behavioral Cloning): MLP or RNN policy trained via supervised learning
- **BCQ** (Batch-Constrained Q-learning): Offline RL with action constraint
- **CQL** (Conservative Q-Learning): Offline RL with conservative value estimates
- **IQL** (Implicit Q-Learning): Offline RL avoiding OOD actions
- **TD3+BC**: TD3 with behavioral cloning regularization
- **HBC** (Hierarchical BC): Two-level planner + actor
- **IRIS**: Hierarchical with value-guided planning
- **Diffusion Policy**: Denoising diffusion for action generation
"""

import logging
from collections import OrderedDict

import torch

from robomimic.algo import algo_factory, RolloutPolicy
from robomimic.config import config_factory

logger = logging.getLogger(__name__)


def create_algorithm(
    config,
    shape_meta: dict,
    device: torch.device,
) -> object:
    """
    Instantiate a robomimic algorithm from config and dataset metadata.

    Uses robomimic's algo_factory to look up the registered algorithm class
    by name, construct neural networks based on observation shapes and action
    dimensions, initialize optimizers, and move the model to the target device.

    Args:
        config: Robomimic BaseConfig instance with algo_name and algo section.
        shape_meta: Dictionary from dataset metadata containing:
            - "all_shapes": OrderedDict mapping obs keys to shapes
            - "ac_dim": int, action space dimension
        device: Torch device (cpu or cuda).

    Returns:
        An Algo subclass instance (e.g., BC, BCQ, CQL) ready for training.

    Raises:
        Exception: If algo_name is not registered in robomimic's algorithm registry.
    """
    logger.info(
        "Creating algorithm '%s' (ac_dim=%d, device=%s)",
        config.algo_name,
        shape_meta["ac_dim"],
        device,
    )

    model = algo_factory(
        algo_name=config.algo_name,
        config=config,
        obs_key_shapes=shape_meta["all_shapes"],
        ac_dim=shape_meta["ac_dim"],
        device=device,
    )

    logger.info("Model created:\n%s", model)
    return model


def create_rollout_policy(
    model,
    obs_normalization_stats: dict = None,
    action_normalization_stats: dict = None,
) -> RolloutPolicy:
    """
    Wrap a trained algorithm as a RolloutPolicy for inference.

    The RolloutPolicy handles observation normalization, action denormalization,
    and RNN hidden state management during environment rollouts.

    Args:
        model: Trained Algo instance.
        obs_normalization_stats: Optional dict of observation normalization
            statistics (mean, std per obs key).
        action_normalization_stats: Optional dict of action normalization statistics.

    Returns:
        RolloutPolicy wrapper ready for environment interaction.
    """
    return RolloutPolicy(
        model,
        obs_normalization_stats=obs_normalization_stats,
        action_normalization_stats=action_normalization_stats,
    )


def load_config_for_algo(
    algo_name: str,
    config_path: str = None,
) -> object:
    """
    Create or load a robomimic config for a given algorithm.

    Args:
        algo_name: Algorithm name (e.g., "bc", "bcq", "cql").
        config_path: Optional path to a JSON config file. If provided,
            the JSON is loaded and merged with the algorithm's default config.

    Returns:
        A locked BaseConfig subclass instance.
    """
    import json

    if config_path is not None:
        with open(config_path, "r") as f:
            ext_cfg = json.load(f)
        config = config_factory(ext_cfg["algo_name"])
        with config.values_unlocked():
            config.update(ext_cfg)
    else:
        config = config_factory(algo_name)

    return config
