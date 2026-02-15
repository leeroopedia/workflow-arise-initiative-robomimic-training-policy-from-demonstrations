"""
Dataset loading utilities for robomimic training.

Handles loading HDF5 demonstration datasets into PyTorch-compatible SequenceDataset
objects, configuring data loaders with appropriate caching and batching strategies.

The primary entry point is `load_training_data()`, which reads the config to determine
dataset paths, filter keys, and caching modes, then returns train/validation dataset
and DataLoader pairs.
"""

import os
import logging
from collections import OrderedDict
from typing import Optional, Tuple

import h5py
import torch
from torch.utils.data import DataLoader

import robomimic.utils.train_utils as TrainUtils
import robomimic.utils.file_utils as FileUtils
from robomimic.utils.dataset import SequenceDataset

logger = logging.getLogger(__name__)


def load_training_data(
    config,
    obs_keys: list,
) -> Tuple[SequenceDataset, Optional[SequenceDataset]]:
    """
    Load training and validation datasets from HDF5 files.

    Delegates to robomimic's TrainUtils.load_data_for_training, which handles:
    - Filter key validation (train/valid split)
    - Dataset construction with sequence batching and caching
    - Multi-dataset support via MetaDataset

    Args:
        config: Robomimic BaseConfig instance with train.data, train.hdf5_filter_key,
            and related settings configured.
        obs_keys: List of observation modality keys required for training
            (e.g., ["robot0_eef_pos", "robot0_gripper_qpos", "object"]).

    Returns:
        Tuple of (train_dataset, valid_dataset). valid_dataset is None if
        config.experiment.validate is False.

    Raises:
        FileNotFoundError: If any dataset path in config.train.data does not exist.
        AssertionError: If validation is enabled but filter keys overlap.
    """
    for dataset_cfg in config.train.data:
        dataset_path = os.path.expanduser(dataset_cfg["path"])
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(
                f"Dataset not found at: {dataset_path}. "
                "Ensure the HDF5 file exists and the path is correct."
            )

    logger.info("Loading training data...")
    train_dataset, valid_dataset = TrainUtils.load_data_for_training(
        config, obs_keys=obs_keys
    )

    logger.info("Training dataset: %d samples", len(train_dataset))
    if valid_dataset is not None:
        logger.info("Validation dataset: %d samples", len(valid_dataset))
    else:
        logger.info("No validation dataset (validation disabled)")

    return train_dataset, valid_dataset


def create_data_loaders(
    config,
    train_dataset: SequenceDataset,
    valid_dataset: Optional[SequenceDataset],
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Create PyTorch DataLoaders for training and validation.

    Args:
        config: Robomimic BaseConfig instance.
        train_dataset: Training SequenceDataset.
        valid_dataset: Validation SequenceDataset, or None.

    Returns:
        Tuple of (train_loader, valid_loader). valid_loader is None if
        valid_dataset is None.
    """
    train_sampler = train_dataset.get_dataset_sampler()
    train_loader = DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        batch_size=config.train.batch_size,
        shuffle=(train_sampler is None),
        num_workers=config.train.num_data_workers,
        drop_last=True,
    )
    logger.info(
        "Train DataLoader: batch_size=%d, num_workers=%d",
        config.train.batch_size,
        config.train.num_data_workers,
    )

    valid_loader = None
    if valid_dataset is not None and config.experiment.validate:
        num_workers = min(config.train.num_data_workers, 1)
        valid_sampler = valid_dataset.get_dataset_sampler()
        valid_loader = DataLoader(
            dataset=valid_dataset,
            sampler=valid_sampler,
            batch_size=config.train.batch_size,
            shuffle=(valid_sampler is None),
            num_workers=num_workers,
            drop_last=True,
        )
        logger.info("Valid DataLoader: batch_size=%d", config.train.batch_size)

    return train_loader, valid_loader


def get_dataset_metadata(
    config,
) -> Tuple[list, list]:
    """
    Extract environment and shape metadata from all configured datasets.

    Reads each HDF5 dataset to extract environment metadata (env name, type,
    kwargs) and shape metadata (observation shapes, action dimensions).

    Args:
        config: Robomimic BaseConfig instance with train.data configured.

    Returns:
        Tuple of (env_meta_list, shape_meta_list), each a list of dicts
        corresponding to the datasets in config.train.data.
    """
    env_meta_list = []
    shape_meta_list = []

    for dataset_cfg in config.train.data:
        dataset_path = os.path.expanduser(dataset_cfg["path"])
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path=dataset_path)
        env_meta["lang"] = dataset_cfg.get("lang", "dummy")

        from robomimic.utils.python_utils import deep_update
        deep_update(env_meta, config.experiment.env_meta_update_dict)
        env_meta_list.append(env_meta)

        shape_meta = FileUtils.get_shape_metadata_from_dataset(
            dataset_config=dataset_cfg,
            action_keys=config.train.action_keys,
            all_obs_keys=config.all_obs_keys,
            verbose=True,
        )
        shape_meta_list.append(shape_meta)

    logger.info("Loaded metadata from %d dataset(s)", len(env_meta_list))
    return env_meta_list, shape_meta_list
