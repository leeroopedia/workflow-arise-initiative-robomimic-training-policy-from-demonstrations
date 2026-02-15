#!/usr/bin/env python3
"""
Export a default robomimic config as a JSON file for a given algorithm.

Useful for creating a starting-point config that can be manually edited
before training.

Usage:
    # Export default BC config
    python scripts/export_config.py --algo bc --output config/experiments/my_bc_config.json

    # Export BC-RNN config (BC with RNN enabled)
    python scripts/export_config.py --algo bc --output config/experiments/my_bc_rnn.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from robomimic.config import config_factory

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
        "--algo",
        type=str,
        required=True,
        help="Algorithm name (e.g., bc, bcq, cql, iql, td3_bc, hbc, iris).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for the JSON config file.",
    )
    args = parser.parse_args()

    logger.info("Generating default config for algorithm: %s", args.algo)
    config = config_factory(args.algo)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(config, f, indent=4)

    logger.info("Config written to: %s", output_path)
    print(f"Default config for '{args.algo}' exported to: {output_path}")


if __name__ == "__main__":
    main()
