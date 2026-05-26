# mini_world_model

## Experiment Objectives

1. Implement LeWM from scratch to make sure the model architecture is understood.
2. Replace ViT with CRATE.
3. Explore, with CRATE replacing ViT, whether attention patterns can enable unsupervised video segmentation.
4. Familiarize myself with Hydra and wandb for efficient experiment tracking

## Experiment Output Structure

Each training run from `train.py` creates a timestamped run directory under:

- `outputs/train_YYYYMMDD_HHMMSS/`

The run directory is organized as:

- `outputs/train_.../checkpoints/`
  - `epoch_000.pt`, `epoch_001.pt`, ... (saved every `training_hyperparam.checkpoint_every_n_epochs`)
  - `latest.pt` (overwritten each checkpoint save with the most recent state)
- `outputs/train_.../wandb/`
  - local W&B run files, including logs and synced metadata

Checkpoint files contain:

- `epoch`
- `frame_encoder` state dict
- `action_encoder` state dict
- `predictor` state dict
- `optimizer` state dict

Experiment configuration is managed by Hydra config composition:

- base config: `configs/train/config_train.yaml`
- training hyperparameters: `configs/train/training_hyperparam/default.yaml`
- model hyperparameters: `configs/train/model_hyperparam/default.yaml`

At runtime, the resolved config is also sent to W&B via `wandb.init(config=...)`, so each run has a full config snapshot in W&B.

## Testing Scripts

This repository currently includes smoke-test training scripts:

- `scripts/test_train_smoke.sh`
- `scripts/test_train_smoke.py`

Both scripts run a short training command:

- `uv run python train.py`
- override `training_hyperparam.num_epochs=1`
- override `training_hyperparam.max_steps_per_epoch=150`
- set `training_hyperparam.dataset.cache_dir` from `DATASET_CACHE_DIR` or `STABLEWM_HOME`

Purpose of these scripts:

- verify the full training pipeline starts and runs end-to-end
- catch obvious integration/runtime failures early (data loading, forward/backward pass, optimizer step, checkpointing, W&B init)
- provide a fast sanity check before longer training runs

## What Is Tracked in W&B

When `training_hyperparam.wandb.enabled=true`, `train.py` tracks:

- **Config snapshot**
  - full resolved Hydra config from `OmegaConf.to_container(cfg, resolve=True)`
- **Step-level training metrics** (logged every `training_hyperparam.wandb.log_every_n_steps`)
  - `train/loss_pred`
  - `train/loss_sigreg`
  - `train/loss_total`
  - `train_step`
  - `epoch`
- **Epoch-level averages**
  - `epoch/avg_loss_pred`
  - `epoch/avg_loss_sigreg`
  - `epoch/avg_loss_total`
- **Gradient monitoring**
  - `run.watch([frame_encoder, action_encoder, predictor], log=..., log_freq=...)`
  - tracked-block summaries for selected ViT and predictor blocks:
    - `grad/<group>/block_<idx>/norm_mean`
    - `grad/<group>/block_<idx>/norm_max`
    - `grad/<group>/block_<idx>/hist` (histogram)

Metric definitions are set so:

- `train/*` uses `train_step` as step metric
- `epoch/*` uses `epoch` as step metric
