"""
Rollout evaluation utilities for trained policies.

Provides functions to evaluate a trained robomimic policy by running
rollouts in simulation environments and collecting statistics
(success rate, return, horizon).
"""

import logging
from collections import OrderedDict
from typing import Optional, Tuple

import robomimic.utils.train_utils as TrainUtils
from robomimic.algo import RolloutPolicy

logger = logging.getLogger(__name__)


def evaluate_policy(
    policy: RolloutPolicy,
    envs: OrderedDict,
    horizon: int,
    num_episodes: int = 50,
    use_goals: bool = False,
    render: bool = False,
    video_dir: Optional[str] = None,
    epoch: Optional[int] = None,
    video_skip: int = 5,
    terminate_on_success: bool = True,
) -> Tuple[OrderedDict, OrderedDict]:
    """
    Run rollout evaluation across one or more environments.

    Args:
        policy: RolloutPolicy wrapping a trained model.
        envs: OrderedDict mapping environment names to EnvBase instances.
        horizon: Maximum number of environment steps per rollout episode.
        num_episodes: Number of rollout episodes per environment.
        use_goals: Whether to use goal-conditioned rollouts.
        render: Whether to render on-screen during rollouts.
        video_dir: If provided, directory to save rollout videos.
        epoch: Current epoch number (used for video filenames).
        video_skip: Record a video frame every N environment steps.
        terminate_on_success: End rollout early when the task succeeds.

    Returns:
        Tuple of (all_rollout_logs, video_paths):
            - all_rollout_logs: OrderedDict mapping env names to dicts with
              keys "Return", "Horizon", "Success_Rate", "time".
            - video_paths: OrderedDict mapping env names to video file paths.
    """
    logger.info(
        "Running rollout evaluation: %d episodes, horizon=%d, %d env(s)",
        num_episodes,
        horizon,
        len(envs),
    )

    all_rollout_logs, video_paths = TrainUtils.rollout_with_stats(
        policy=policy,
        envs=envs,
        horizon=horizon,
        use_goals=use_goals,
        num_episodes=num_episodes,
        render=render,
        video_dir=video_dir,
        epoch=epoch,
        video_skip=video_skip,
        terminate_on_success=terminate_on_success,
    )

    for env_name, logs in all_rollout_logs.items():
        logger.info(
            "Rollout [%s]: Success=%.2f%%, Return=%.4f, Horizon=%.1f",
            env_name,
            logs.get("Success_Rate", 0.0) * 100,
            logs.get("Return", 0.0),
            logs.get("Horizon", 0.0),
        )

    return all_rollout_logs, video_paths
