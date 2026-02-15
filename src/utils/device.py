"""
Device selection utilities.

Provides a simple helper to determine the appropriate torch device
(CPU or CUDA GPU) for training.
"""

import logging

import torch

logger = logging.getLogger(__name__)


def get_device(try_cuda: bool = True) -> torch.device:
    """
    Get the torch device for training.

    Args:
        try_cuda: If True, attempt to use CUDA GPU. Falls back to CPU
            if CUDA is not available.

    Returns:
        torch.device for training.
    """
    if try_cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
        logger.info("Using GPU: %s", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        if try_cuda:
            logger.warning("CUDA requested but not available, falling back to CPU")
        else:
            logger.info("Using CPU")

    return device
