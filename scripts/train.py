#!/usr/bin/env python3
"""
Train a robot manipulation policy from offline demonstrations.

This is the main entry point for the training workflow. It loads a robomimic
configuration (from a JSON file or algorithm defaults), sets up the dataset,
instantiates the model, and runs the full training loop with periodic
validation and rollout evaluation.

Usage:
    # Train with a JSON config file (recommended)
    python scripts/train.py --config config/experiments/bc_rnn_low_dim.json --dataset /path/to/data.hdf5

    # Train with algorithm defaults
    python scripts/train.py --algo bc --dataset /path/to/data.hdf5

    # Quick debug run (2 epochs, 3 gradient steps each)
    python scripts/train.py --config config/experiments/bc_rnn_low_dim.json --dataset /path/to/data.hdf5 --debug

    # Resume from latest checkpoint
    python scripts/train.py --config config/experiments/bc_rnn_low_dim.json --dataset /path/to/data.hdf5 --resume
"""

import argparse
import logging
import sys
import traceback

# Add project root to path
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config_utils import load_config
from src.utils.device import get_device
from src.training.trainer import Trainer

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
        "--config",
        type=str,
        default=None,
        help="Path to a JSON config file. Overrides default algorithm settings. "
        "This is the preferred way to specify training configuration.",
    )
    parser.add_argument(
        "--algo",
        type=str,
        default=None,
        help="Algorithm name (e.g., bc, bcq, cql, iql, td3_bc). "
        "Only needed if --config is not provided.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to the HDF5 demonstration dataset. Overrides the path in config.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Experiment name (overrides the name in config). Used for output directories.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Run a minimal training loop for debugging (2 epochs, 3 steps each).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint in the output directory.",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(
        config_path=args.config,
        algo_name=args.algo,
        dataset_path=args.dataset,
        experiment_name=args.name,
        debug=args.debug,
    )

    # Get compute device
    device = get_device(try_cuda=config.train.cuda)

    # Run training
    logger.info("Starting training workflow: %s", config.algo_name)
    try:
        trainer = Trainer(config=config, device=device, resume=args.resume)
        trainer.setup()
        trainer.train()
        logger.info("Training completed successfully!")
    except Exception as e:
        logger.error("Training failed: %s\n%s", e, traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
