#!/usr/bin/env python3
"""
Evaluate a trained policy checkpoint via environment rollouts.

Loads a trained model from a checkpoint file, reconstructs the training
environment, and runs rollout episodes to measure success rate, return,
and horizon statistics.

Usage:
    # Basic evaluation
    python scripts/evaluate.py --checkpoint /path/to/model.pth

    # Evaluate with video recording
    python scripts/evaluate.py --checkpoint /path/to/model.pth --video_dir ./eval_videos

    # Custom number of episodes and horizon
    python scripts/evaluate.py --checkpoint /path/to/model.pth --n_episodes 100 --horizon 500
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
from collections import OrderedDict

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils
from robomimic.algo import RolloutPolicy

from src.training.evaluation import evaluate_policy

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a trained model checkpoint (.pth file).",
    )
    parser.add_argument(
        "--n_episodes",
        type=int,
        default=50,
        help="Number of rollout episodes to run (default: 50).",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Max environment steps per episode. If not set, uses the value from config.",
    )
    parser.add_argument(
        "--video_dir",
        type=str,
        default=None,
        help="Directory to save rollout videos. If not set, no videos are recorded.",
    )
    parser.add_argument(
        "--video_skip",
        type=int,
        default=5,
        help="Record a video frame every N environment steps (default: 5).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (e.g., 'cuda:0' or 'cpu'). Auto-detects if not set.",
    )
    args = parser.parse_args()

    # Determine device
    if args.device is not None:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    logger.info("Using device: %s", device)

    # Load policy from checkpoint
    logger.info("Loading checkpoint: %s", args.checkpoint)
    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=args.checkpoint, device=device, verbose=True
    )

    # Reconstruct environment
    env, _ = FileUtils.env_from_checkpoint(
        ckpt_dict=ckpt_dict,
        render=False,
        render_offscreen=(args.video_dir is not None),
    )
    env_name = ckpt_dict["env_metadata"]["env_name"]

    # Set horizon
    horizon = args.horizon
    if horizon is None:
        config = json.loads(ckpt_dict["config"])
        horizon = config.get("experiment", {}).get("rollout", {}).get("horizon", 400)
    logger.info("Using horizon: %d", horizon)

    # Run evaluation
    envs = OrderedDict([(env_name, env)])
    all_logs, video_paths = evaluate_policy(
        policy=policy,
        envs=envs,
        horizon=horizon,
        num_episodes=args.n_episodes,
        video_dir=args.video_dir,
        video_skip=args.video_skip,
    )

    # Print summary
    for name, logs in all_logs.items():
        print(f"\n{'='*50}")
        print(f"Evaluation Results: {name}")
        print(f"{'='*50}")
        print(f"  Episodes:     {args.n_episodes}")
        print(f"  Success Rate: {logs.get('Success_Rate', 0.0)*100:.1f}%")
        print(f"  Avg Return:   {logs.get('Return', 0.0):.4f}")
        print(f"  Avg Horizon:  {logs.get('Horizon', 0.0):.1f}")
        print(f"  Eval Time:    {logs.get('time', 0.0):.1f}s")
        print(f"{'='*50}")


if __name__ == "__main__":
    main()
