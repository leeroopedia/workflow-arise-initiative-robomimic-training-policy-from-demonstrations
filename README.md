# Training Policy From Demonstrations (Robomimic)

> Train robot manipulation policies from offline demonstration datasets using robomimic's configurable algorithm framework.

## Overview

### What is this?

This workflow automates the end-to-end process of training a neural network policy that can control a robot to perform manipulation tasks (like picking, placing, or assembling objects). Instead of learning by trial and error in a simulator, the policy learns by studying pre-recorded demonstrations of a human or expert performing the task. The result is a trained model checkpoint that can be deployed to control a robot in simulation or the real world.

### Why use this?

Collecting robot demonstrations is expensive, and training a policy from them requires coordinating many components: data loading, observation preprocessing, model architecture selection, training loops, evaluation rollouts, and checkpointing. This workflow handles all of that orchestration, letting you focus on choosing the right algorithm and hyperparameters for your task. Without it, you would need to manually wire together dataset readers, neural network definitions, training loops, and evaluation infrastructure.

### When to use this?

Use this workflow when you have:
- An HDF5 demonstration dataset with robot observations and actions (collected via teleoperation, scripted policies, or other means)
- A need to train a policy that maps observations to actions
- A preference for one of the supported algorithm families

**Example use cases:**
- Training a BC-RNN policy on low-dimensional state observations for a pick-and-place task
- Training a vision-based policy using image observations with ResNet encoders
- Comparing multiple algorithms (BC, BCQ, CQL) on the same demonstration dataset
- Fine-tuning a pretrained policy on a new task domain

---

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch 1.12+
- A CUDA-capable GPU (recommended for image-based training; CPU works for low-dim)
- An HDF5 demonstration dataset with train/valid filter keys

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-arise-initiative-robomimic-training-policy-from-demonstrations.git
cd workflow-arise-initiative-robomimic-training-policy-from-demonstrations
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with a JSON config file
python scripts/train.py --config config/experiments/bc_rnn_low_dim.json --dataset /path/to/demo.hdf5

# Quick debug run (2 epochs, 3 steps each)
python scripts/train.py --config config/experiments/bc_rnn_low_dim.json --dataset /path/to/demo.hdf5 --debug

# Train with algorithm defaults (no config file needed)
python scripts/train.py --algo bc --dataset /path/to/demo.hdf5

# Resume training from latest checkpoint
python scripts/train.py --config config/experiments/bc_rnn_low_dim.json --dataset /path/to/demo.hdf5 --resume
```

---

## Project Structure

```
workflow-arise-initiative-robomimic-training-policy-from-demonstrations/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                    # Default hyperparameters (YAML reference)
│   └── experiments/
│       └── bc_rnn_low_dim.json         # BC-RNN experiment config (JSON)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py                  # HDF5 dataset loading and DataLoader creation
│   ├── models/
│   │   ├── __init__.py
│   │   └── factory.py                  # Algorithm instantiation via robomimic factory
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py                  # Core training loop (Trainer class)
│   │   └── evaluation.py              # Rollout evaluation utilities
│   └── utils/
│       ├── __init__.py
│       ├── config_utils.py             # Config loading and validation
│       └── device.py                   # GPU/CPU device selection
├── scripts/
│   ├── train.py                        # Main training entry point
│   ├── evaluate.py                     # Evaluate a saved checkpoint
│   └── export_config.py               # Export default config as JSON
└── tests/
    ├── __init__.py
    └── test_config.py                  # Config validation tests
```

**Why this structure?** This follows standard ML training project conventions. Configuration is separated from code to allow easy experiment management. Source code is organized by responsibility (data loading, model creation, training logic, utilities), matching how practitioners think about training pipelines. Scripts provide clear CLI entry points.

---

## Configuration

The workflow uses robomimic's JSON-based configuration system. Each algorithm has its own default config with all available parameters. You can export a default config, modify it, and pass it to the training script.

### Generating a Config

```bash
# Export default BC config as JSON
python scripts/export_config.py --algo bc --output config/experiments/my_config.json

# Available algorithms: bc, bcq, cql, iql, td3_bc, hbc, iris, diffusion_policy
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `algo_name` | Algorithm to use (bc, bcq, cql, iql, td3_bc, hbc, iris) | `bc` |
| `train.data` | Path to HDF5 dataset or list of dataset configs | `null` (required) |
| `train.batch_size` | Training batch size | `100` |
| `train.num_epochs` | Total training epochs | `2000` |
| `train.seq_length` | Sequence length for RNN training | `1` (MLP) / `10` (RNN) |
| `train.cuda` | Use GPU if available | `true` |
| `train.hdf5_cache_mode` | Dataset caching: "all", "low_dim", or null | `"all"` |
| `train.hdf5_filter_key` | HDF5 mask key for training split | `"train"` |
| `experiment.rollout.enabled` | Enable evaluation rollouts during training | `true` |
| `experiment.rollout.n` | Number of rollout episodes per evaluation | `50` |
| `experiment.rollout.horizon` | Max environment steps per rollout | `400` |
| `experiment.rollout.rate` | Run rollouts every N epochs | `50` |
| `experiment.save.on_best_rollout_success_rate` | Save checkpoint on best success rate | `true` |
| `algo.rnn.enabled` | Enable RNN policy (BC-RNN) | `false` |
| `algo.rnn.hidden_dim` | RNN hidden dimension | `400` |
| `algo.rnn.rnn_type` | RNN type: "LSTM" or "GRU" | `"LSTM"` |
| `algo.gmm.enabled` | Enable Gaussian Mixture Model output | `false` |

### Observation Modalities

Configure which observations the policy receives:

```json
{
    "observation": {
        "modalities": {
            "obs": {
                "low_dim": ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"],
                "rgb": [],
                "depth": [],
                "scan": []
            }
        }
    }
}
```

For image-based training, populate the `rgb` list with camera observation keys and set `train.num_data_workers` to 2 and `train.hdf5_cache_mode` to `"low_dim"`.

---

## Detailed Usage

### Step-by-Step Guide

The training workflow executes seven steps in sequence:

1. **Configuration Setup** - Load and validate the JSON config, merging with algorithm defaults
2. **Observation Initialization** - Register observation modalities (low_dim, rgb, depth, scan) and configure encoders
3. **Dataset Loading** - Load HDF5 demonstrations into a `SequenceDataset` with the configured caching mode and sequence length
4. **Algorithm Instantiation** - Create the neural network and optimizer via `algo_factory`
5. **Training Loop** - Run epoch-based gradient descent with optional validation
6. **Rollout Evaluation** - Periodically evaluate the policy in the simulation environment
7. **Checkpointing** - Save model checkpoints on best success rate, best validation loss, or at fixed intervals

### Evaluating a Trained Model

```bash
# Run 50 evaluation rollouts
python scripts/evaluate.py --checkpoint trained_models/my_experiment/models/best_success_rate.pth

# Record evaluation videos
python scripts/evaluate.py --checkpoint /path/to/model.pth --video_dir ./eval_videos --n_episodes 100

# Evaluate on CPU
python scripts/evaluate.py --checkpoint /path/to/model.pth --device cpu
```

### Output Directory Structure

Training creates the following output structure:

```
trained_models/<experiment_name>/<timestamp>/
├── config.json      # Saved config for reproducibility
├── logs/            # TensorBoard logs
├── models/          # Saved checkpoints (.pth files)
├── videos/          # Rollout evaluation videos
├── last.pth         # Latest checkpoint (for resume)
└── last_bak.pth     # Backup of latest checkpoint
```

### Debug Mode

Use `--debug` for quick validation that the pipeline runs end-to-end:

```bash
python scripts/train.py --config config/experiments/bc_rnn_low_dim.json --dataset /path/to/data.hdf5 --debug
```

This reduces training to 2 epochs with 3 gradient steps each and 2 short rollouts (10 steps), writing output to `/tmp/tmp_trained_models`.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on function signatures and module/function docstrings.

---

## References

- [robomimic GitHub Repository](https://github.com/ARISE-Initiative/robomimic) - Source framework
- [robomimic Documentation](https://robomimic.github.io/docs/introduction/overview.html) - Full docs
- [What Matters in Learning from Offline Human Demonstrations for Robot Manipulation](https://arxiv.org/abs/2108.03298) - Original research paper

---

## License

This project follows the license terms of the [robomimic](https://github.com/ARISE-Initiative/robomimic) framework.
