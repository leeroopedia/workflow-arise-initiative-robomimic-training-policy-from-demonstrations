"""
Core training loop for robomimic policy learning.

Orchestrates the full training workflow:
1. Configuration setup
2. Observation initialization
3. Dataset loading
4. Algorithm instantiation
5. Epoch-based training with optional validation
6. Periodic rollout evaluation in simulation environments
7. Model checkpointing with best-metric tracking

This module wraps robomimic's training utilities into a clean, configurable
Trainer class.
"""

import os
import json
import time
import shutil
import logging
from collections import OrderedDict
from typing import Optional

import numpy as np
import psutil
import torch
from torch.utils.data import DataLoader

import robomimic.utils.train_utils as TrainUtils
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
from robomimic.algo import RolloutPolicy
from robomimic.utils.log_utils import DataLogger, flush_warnings

from src.data.dataset import (
    load_training_data,
    create_data_loaders,
    get_dataset_metadata,
)
from src.models.factory import create_algorithm, create_rollout_policy

logger = logging.getLogger(__name__)


class Trainer:
    """
    Manages the full training lifecycle for a robomimic policy.

    Args:
        config: Locked robomimic BaseConfig instance.
        device: Torch device for training (cpu or cuda).
        resume: If True, resume from the latest checkpoint.
    """

    def __init__(
        self,
        config,
        device: torch.device,
        resume: bool = False,
    ):
        self.config = config
        self.device = device
        self.resume = resume

        # Will be populated during setup
        self.model = None
        self.train_loader = None
        self.valid_loader = None
        self.envs = OrderedDict()
        self.data_logger = None
        self.obs_normalization_stats = None
        self.action_normalization_stats = None
        self.env_meta_list = []
        self.shape_meta_list = []

    def setup(self) -> None:
        """
        Run all setup steps before training: seed, directories, obs init,
        data loading, model creation, and environment creation.
        """
        self._set_seeds()
        self._setup_directories()
        self._initialize_observations()
        self._load_data()
        self._create_model()
        self._create_environments()
        self._setup_logging()
        logger.info("Training setup complete")

    def train(self) -> None:
        """
        Execute the main training loop across all epochs.

        For each epoch:
        - Run training epoch (forward + backward passes)
        - Optionally run validation epoch
        - Optionally run rollout evaluation
        - Save checkpoints based on configured triggers
        """
        best_valid_loss = None
        best_return = (
            {k: -np.inf for k in self.envs}
            if self.config.experiment.rollout.enabled
            else None
        )
        best_success_rate = (
            {k: -1.0 for k in self.envs}
            if self.config.experiment.rollout.enabled
            else None
        )
        last_ckpt_time = time.time()

        train_num_steps = self.config.experiment.epoch_every_n_steps
        valid_num_steps = self.config.experiment.validation_epoch_every_n_steps

        start_epoch = 1
        if self.resume:
            variable_state = self._ckpt_dict["variable_state"]
            start_epoch = variable_state["epoch"] + 1
            best_valid_loss = variable_state["best_valid_loss"]
            best_return = variable_state["best_return"]
            best_success_rate = variable_state["best_success_rate"]
            logger.info("Resuming training from epoch %d", start_epoch)

        logger.info(
            "Starting training: epochs %d-%d",
            start_epoch,
            self.config.train.num_epochs,
        )

        for epoch in range(start_epoch, self.config.train.num_epochs + 1):
            # --- Training epoch ---
            step_log = TrainUtils.run_epoch(
                model=self.model,
                data_loader=self.train_loader,
                epoch=epoch,
                num_steps=train_num_steps,
                obs_normalization_stats=self.obs_normalization_stats,
            )
            self.model.on_epoch_end(epoch)

            epoch_ckpt_name = f"model_epoch_{epoch}"

            # Check checkpoint saving conditions
            should_save_ckpt = False
            if self.config.experiment.save.enabled:
                time_check = (
                    self.config.experiment.save.every_n_seconds is not None
                    and (time.time() - last_ckpt_time > self.config.experiment.save.every_n_seconds)
                )
                epoch_check = (
                    self.config.experiment.save.every_n_epochs is not None
                    and epoch > 0
                    and epoch % self.config.experiment.save.every_n_epochs == 0
                )
                epoch_list_check = epoch in self.config.experiment.save.epochs
                should_save_ckpt = time_check or epoch_check or epoch_list_check
            ckpt_reason = "time" if should_save_ckpt else None
            if should_save_ckpt:
                last_ckpt_time = time.time()

            # Log training metrics
            logger.info("Train Epoch %d: %s", epoch, json.dumps(step_log, sort_keys=True))
            for k, v in step_log.items():
                prefix = "Timing_Stats/Train_" if k.startswith("Time_") else "Train/"
                key = k[5:] if k.startswith("Time_") else k
                self.data_logger.record(f"{prefix}{key}", v, epoch)

            # --- Validation epoch ---
            if self.config.experiment.validate:
                with torch.no_grad():
                    valid_log = TrainUtils.run_epoch(
                        model=self.model,
                        data_loader=self.valid_loader,
                        epoch=epoch,
                        validate=True,
                        num_steps=valid_num_steps,
                        obs_normalization_stats=self.obs_normalization_stats,
                    )
                for k, v in valid_log.items():
                    prefix = "Timing_Stats/Valid_" if k.startswith("Time_") else "Valid/"
                    key = k[5:] if k.startswith("Time_") else k
                    self.data_logger.record(f"{prefix}{key}", v, epoch)

                logger.info("Valid Epoch %d: %s", epoch, json.dumps(valid_log, sort_keys=True))

                valid_check = "Loss" in valid_log
                if valid_check and (best_valid_loss is None or valid_log["Loss"] <= best_valid_loss):
                    best_valid_loss = valid_log["Loss"]
                    if self.config.experiment.save.enabled and self.config.experiment.save.on_best_validation:
                        epoch_ckpt_name += f"_best_validation_{best_valid_loss}"
                        should_save_ckpt = True
                        ckpt_reason = ckpt_reason or "valid"

            # --- Rollout evaluation ---
            rollout_check = (
                epoch % self.config.experiment.rollout.rate == 0
            ) or (should_save_ckpt and ckpt_reason == "time")

            if (
                self.config.experiment.rollout.enabled
                and epoch > self.config.experiment.rollout.warmstart
                and rollout_check
            ):
                rollout_model = create_rollout_policy(
                    self.model,
                    obs_normalization_stats=self.obs_normalization_stats,
                    action_normalization_stats=self.action_normalization_stats,
                )
                all_rollout_logs, video_paths = TrainUtils.rollout_with_stats(
                    policy=rollout_model,
                    envs=self.envs,
                    horizon=self.config.experiment.rollout.horizon,
                    use_goals=self.config.use_goals,
                    num_episodes=self.config.experiment.rollout.n,
                    render=False,
                    video_dir=(
                        self.video_dir if self.config.experiment.render_video else None
                    ),
                    epoch=epoch,
                    video_skip=self.config.experiment.get("video_skip", 5),
                    terminate_on_success=self.config.experiment.rollout.terminate_on_success,
                )

                for env_name in all_rollout_logs:
                    rollout_logs = all_rollout_logs[env_name]
                    for k, v in rollout_logs.items():
                        if k.startswith("Time_"):
                            self.data_logger.record(
                                f"Timing_Stats/Rollout_{env_name}_{k[5:]}", v, epoch
                            )
                        else:
                            self.data_logger.record(
                                f"Rollout/{k}/{env_name}", v, epoch, log_stats=True
                            )
                    logger.info(
                        "Epoch %d Rollout [%s]: %s",
                        epoch,
                        env_name,
                        json.dumps(rollout_logs, sort_keys=True),
                    )

                updated_stats = TrainUtils.should_save_from_rollout_logs(
                    all_rollout_logs=all_rollout_logs,
                    best_return=best_return,
                    best_success_rate=best_success_rate,
                    epoch_ckpt_name=epoch_ckpt_name,
                    save_on_best_rollout_return=self.config.experiment.save.on_best_rollout_return,
                    save_on_best_rollout_success_rate=self.config.experiment.save.on_best_rollout_success_rate,
                )
                best_return = updated_stats["best_return"]
                best_success_rate = updated_stats["best_success_rate"]
                epoch_ckpt_name = updated_stats["epoch_ckpt_name"]
                should_save_ckpt = (
                    self.config.experiment.save.enabled and updated_stats["should_save_ckpt"]
                ) or should_save_ckpt
                if updated_stats["ckpt_reason"] is not None:
                    ckpt_reason = updated_stats["ckpt_reason"]

            # --- Checkpointing ---
            variable_state = dict(
                epoch=epoch,
                best_valid_loss=best_valid_loss,
                best_return=best_return,
                best_success_rate=best_success_rate,
            )

            if should_save_ckpt:
                self._save_checkpoint(
                    epoch_ckpt_name, variable_state
                )

            # Always save latest for resume
            self._save_latest(variable_state)

            # Log memory
            mem_mb = int(psutil.Process(os.getpid()).memory_info().rss / 1_000_000)
            self.data_logger.record("System/RAM Usage (MB)", mem_mb, epoch)
            logger.info("Epoch %d memory: %d MB", epoch, mem_mb)

        self.data_logger.close()
        logger.info("Training complete!")

    # ---- Private setup methods ----

    def _set_seeds(self) -> None:
        np.random.seed(self.config.train.seed)
        torch.manual_seed(self.config.train.seed)
        torch.set_num_threads(2)
        logger.info("Random seed: %d", self.config.train.seed)

    def _setup_directories(self) -> None:
        self.log_dir, self.ckpt_dir, self.video_dir, self.time_dir = (
            TrainUtils.get_exp_dir(self.config, resume=self.resume)
        )
        self.latest_model_path = os.path.join(self.time_dir, "last.pth")
        self.latest_model_backup_path = os.path.join(self.time_dir, "last_bak.pth")
        logger.info("Output directory: %s", self.time_dir)

    def _initialize_observations(self) -> None:
        ObsUtils.initialize_obs_utils_with_config(self.config)
        logger.info("Observation utilities initialized")

    def _load_data(self) -> None:
        # Normalize data config format
        if isinstance(self.config.train.data, str):
            with self.config.values_unlocked():
                self.config.train.data = [{"path": self.config.train.data}]

        self.env_meta_list, self.shape_meta_list = get_dataset_metadata(self.config)

        if self.config.experiment.env is not None:
            env_meta = self.env_meta_list[0].copy()
            env_meta["env_name"] = self.config.experiment.env
            self.env_meta_list = [env_meta]

        train_dataset, valid_dataset = load_training_data(
            self.config, obs_keys=self.shape_meta_list[0]["all_obs_keys"]
        )

        self.obs_normalization_stats = None
        if self.config.train.hdf5_normalize_obs:
            self.obs_normalization_stats = train_dataset.get_obs_normalization_stats()

        self.action_normalization_stats = train_dataset.get_action_normalization_stats()

        self.train_loader, self.valid_loader = create_data_loaders(
            self.config, train_dataset, valid_dataset
        )

    def _create_model(self) -> None:
        # Inject optimizer metadata
        with self.config.values_unlocked():
            train_num_steps = self.config.experiment.epoch_every_n_steps
            ds_len = len(self.train_loader.dataset)
            if "optim_params" in self.config.algo:
                for k in self.config.algo.optim_params:
                    self.config.algo.optim_params[k]["num_train_batches"] = (
                        ds_len if train_num_steps is None else train_num_steps
                    )
                    self.config.algo.optim_params[k]["num_epochs"] = self.config.train.num_epochs

        self.model = create_algorithm(
            self.config,
            shape_meta=self.shape_meta_list[0],
            device=self.device,
        )

        if self.resume:
            logger.info("Loading checkpoint for resume: %s", self.latest_model_path)
            try:
                self._ckpt_dict = FileUtils.load_dict_from_checkpoint(
                    ckpt_path=self.latest_model_path
                )
            except Exception:
                logger.warning("Failed to load %s, trying backup", self.latest_model_path)
                self._ckpt_dict = FileUtils.load_dict_from_checkpoint(
                    ckpt_path=self.latest_model_backup_path
                )
            self.model.deserialize(self._ckpt_dict["model"], load_optimizers=True)
        elif self.config.experiment.ckpt_path is not None:
            logger.info("Loading pretrained weights from: %s", self.config.experiment.ckpt_path)
            from robomimic.utils.file_utils import maybe_dict_from_checkpoint
            ckpt_dict = maybe_dict_from_checkpoint(ckpt_path=self.config.experiment.ckpt_path)
            self.model.deserialize(ckpt_dict["model"])

        # Save config
        config_path = os.path.join(self.log_dir, "..", "config.json")
        with open(config_path, "w") as f:
            json.dump(self.config, f, indent=4)

    def _create_environments(self) -> None:
        if not self.config.experiment.rollout.enabled:
            return

        for env_i in range(len(self.env_meta_list)):
            dataset_cfg = self.config.train.data[env_i]
            if not dataset_cfg.get("eval", True):
                continue

            env_meta = self.env_meta_list[env_i]
            shape_meta = self.shape_meta_list[env_i]

            env_names = [env_meta["env_name"]]
            if env_i == 0 and self.config.experiment.additional_envs is not None:
                for name in self.config.experiment.additional_envs:
                    env_names.append(name)

            for env_name in env_names:
                env = EnvUtils.create_env_from_metadata(
                    env_meta=env_meta,
                    env_name=env_name,
                    render=False,
                    render_offscreen=self.config.experiment.render_video,
                    use_image_obs=(
                        shape_meta["use_images"] or shape_meta["use_depths"]
                    ),
                )
                env = EnvUtils.wrap_env_from_config(env, config=self.config)
                env_key = (
                    os.path.splitext(os.path.basename(dataset_cfg["path"]))[0]
                    if not dataset_cfg.get("key", None)
                    else dataset_cfg["key"]
                )
                self.envs[env_key] = env
                logger.info("Created eval environment: %s (%s)", env_key, env_name)

    def _setup_logging(self) -> None:
        self.data_logger = DataLogger(
            self.log_dir,
            self.config,
            log_tb=self.config.experiment.logging.log_tb,
            log_wandb=self.config.experiment.logging.log_wandb,
        )
        flush_warnings()

    def _save_checkpoint(self, ckpt_name: str, variable_state: dict) -> None:
        ckpt_path = os.path.join(self.ckpt_dir, f"{ckpt_name}.pth")
        TrainUtils.save_model(
            model=self.model,
            config=self.config,
            env_meta=(
                self.env_meta_list[0]
                if len(self.env_meta_list) == 1
                else self.env_meta_list
            ),
            shape_meta=(
                self.shape_meta_list[0]
                if len(self.shape_meta_list) == 1
                else self.shape_meta_list
            ),
            variable_state=variable_state,
            ckpt_path=ckpt_path,
            obs_normalization_stats=self.obs_normalization_stats,
            action_normalization_stats=self.action_normalization_stats,
        )
        logger.info("Saved checkpoint: %s", ckpt_path)

    def _save_latest(self, variable_state: dict) -> None:
        TrainUtils.save_model(
            model=self.model,
            config=self.config,
            env_meta=(
                self.env_meta_list[0]
                if len(self.env_meta_list) == 1
                else self.env_meta_list
            ),
            shape_meta=(
                self.shape_meta_list[0]
                if len(self.shape_meta_list) == 1
                else self.shape_meta_list
            ),
            variable_state=variable_state,
            ckpt_path=self.latest_model_path,
            obs_normalization_stats=self.obs_normalization_stats,
            action_normalization_stats=self.action_normalization_stats,
        )
        shutil.copyfile(self.latest_model_path, self.latest_model_backup_path)
