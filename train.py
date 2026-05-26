"""Hydra-driven training entrypoint for LeWM mode training."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import hydra
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
import wandb
from einops import rearrange
from omegaconf import DictConfig
from omegaconf import OmegaConf
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from losses import SIGReg
from losses import prediction_loss
from losses import total_lewm_loss
from model import ActionEncoder
from model import CausalTransformer
from model import CausalTransformerConfig
from model import VisionTransformer


@dataclass
class BlockSpec:
    """Descriptor for a tracked transformer block.

    Parameters
    ----------
    group_name : str
        Block group identifier.
    index : int
        Block index in its module list.
    module : nn.Module
        Block module.
    """

    group_name: str
    index: int
    module: nn.Module


def select_device(
    requested_device: str,
) -> torch.device:
    """Resolve runtime device from config.

    Parameters
    ----------
    requested_device : str
        Device string from config. Supports ``auto``.

    Returns
    -------
    torch.device
        Resolved torch device.
    """
    if requested_device != "auto":
        return torch.device(requested_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def require_dataset_cache_dir(
    cache_dir: str,
) -> str:
    """Validate dataset cache directory.

    Parameters
    ----------
    cache_dir : str
        Configured dataset cache directory.

    Returns
    -------
    str
        Valid cache directory string.
    """
    if cache_dir:
        return cache_dir
    raise ValueError(
        "training_hyperparam.dataset.cache_dir is empty. "
        "Set STABLEWM_HOME or override the config value.",
    )


def build_dataloaders(
    cfg: DictConfig,
) -> Tuple[DataLoader, DataLoader]:
    """Build train/validation dataloaders.

    Parameters
    ----------
    cfg : DictConfig
        Full Hydra config.

    Returns
    -------
    tuple[DataLoader, DataLoader]
        Train and validation dataloaders.
    """
    train_cfg = cfg.training_hyperparam
    dataset_cfg = train_cfg.dataset
    cache_dir = require_dataset_cache_dir(dataset_cfg.cache_dir)
    dataset = swm.data.HDF5Dataset(
        name=dataset_cfg.name,
        cache_dir=cache_dir,
        num_steps=train_cfg.history_size + train_cfg.num_preds,
        frameskip=dataset_cfg.frameskip,
        keys_to_load=list(dataset_cfg.keys_to_load),
        keys_to_cache=list(dataset_cfg.keys_to_cache),
        transform=None,
    )
    random_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset,
        lengths=[train_cfg.train_split, 1 - train_cfg.train_split],
        generator=random_gen,
    )
    loader_cfg = train_cfg.dataloader
    train_loader = DataLoader(
        train_set,
        batch_size=loader_cfg.batch_size,
        num_workers=loader_cfg.num_workers,
        pin_memory=loader_cfg.pin_memory,
        shuffle=loader_cfg.shuffle,
        drop_last=loader_cfg.drop_last,
        generator=random_gen,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=loader_cfg.batch_size,
        num_workers=loader_cfg.num_workers,
        pin_memory=loader_cfg.pin_memory,
        shuffle=False,
        drop_last=False,
    )
    return train_loader, val_loader


def build_image_transform(
    cfg: DictConfig,
) -> transforms.Compose:
    """Build image preprocessing transform.

    Parameters
    ----------
    cfg : DictConfig
        Full Hydra config.

    Returns
    -------
    transforms.Compose
        Image transform callable.
    """
    preprocess_cfg = cfg.training_hyperparam.preprocess
    return transforms.Compose(
        [
            transforms.Resize(tuple(preprocess_cfg.resize_hw)),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize(
                mean=list(preprocess_cfg.mean),
                std=list(preprocess_cfg.std),
            ),
        ],
    )


def build_models(
    cfg: DictConfig,
    device: torch.device,
) -> Tuple[VisionTransformer, ActionEncoder, CausalTransformer]:
    """Instantiate trainable model modules.

    Parameters
    ----------
    cfg : DictConfig
        Full Hydra config.
    device : torch.device
        Runtime device.

    Returns
    -------
    tuple[VisionTransformer, ActionEncoder, CausalTransformer]
        Instantiated frame encoder, action encoder, and predictor.
    """
    model_cfg = cfg.model_hyperparam
    frame_encoder = VisionTransformer(
        patch_size=model_cfg.frame_encoder.patch_size,
        embed_dim=model_cfg.frame_encoder.embed_dim,
        depth=model_cfg.frame_encoder.depth,
        num_heads=model_cfg.frame_encoder.num_heads,
        mlp_ratio=model_cfg.frame_encoder.mlp_ratio,
        qkv_bias=model_cfg.frame_encoder.qkv_bias,
        norm_layer=partial(nn.LayerNorm, eps=model_cfg.frame_encoder.layer_norm_eps),
        img_size=model_cfg.frame_encoder.img_size,
        num_classes=model_cfg.frame_encoder.num_classes,
        global_pool=model_cfg.frame_encoder.global_pool,
    ).to(device)
    action_encoder = ActionEncoder(
        input_dim=model_cfg.action_encoder.input_dim,
        smoothed_dim=model_cfg.action_encoder.smoothed_dim,
        emb_dim=model_cfg.action_encoder.emb_dim,
        mlp_scale=model_cfg.action_encoder.mlp_scale,
    ).to(device)
    predictor_cfg = CausalTransformerConfig(
        num_frames=model_cfg.predictor.num_frames,
        observation_dim=model_cfg.predictor.observation_dim,
        cond_dim=model_cfg.predictor.cond_dim,
        embed_dim=model_cfg.predictor.embed_dim,
        causal_depth=model_cfg.predictor.causal_depth,
        num_heads=model_cfg.predictor.num_heads,
        dim_head=model_cfg.predictor.dim_head,
        mlp_dim=model_cfg.predictor.mlp_dim,
        layer_norm_eps=model_cfg.predictor.layer_norm_eps,
        dropout=model_cfg.predictor.dropout,
        attn_dropout=model_cfg.predictor.attn_dropout,
        mlp_dropout=model_cfg.predictor.mlp_dropout,
        output_dim=model_cfg.predictor.output_dim,
    )
    predictor = CausalTransformer(
        config=predictor_cfg,
    ).to(device)
    return frame_encoder, action_encoder, predictor


def build_optimizer(
    cfg: DictConfig,
    frame_encoder: nn.Module,
    action_encoder: nn.Module,
    predictor: nn.Module,
) -> torch.optim.Optimizer:
    """Build optimizer from config."""
    optim_cfg = cfg.training_hyperparam.optimizer
    return torch.optim.AdamW(
        list(frame_encoder.parameters())
        + list(action_encoder.parameters())
        + list(predictor.parameters()),
        lr=optim_cfg.lr,
        weight_decay=optim_cfg.weight_decay,
    )


def compute_block_indices(
    num_blocks: int,
) -> List[int]:
    """Return first/middle/late block indices."""
    if num_blocks <= 0:
        return []
    if num_blocks == 1:
        return [0]
    first = 0
    middle = num_blocks // 2
    late = num_blocks - 1
    indices = sorted({first, middle, late})
    return indices


def get_tracked_block_specs(
    frame_encoder: VisionTransformer,
    predictor: CausalTransformer,
) -> List[BlockSpec]:
    """Collect block specs for gradient tracking."""
    block_specs: List[BlockSpec] = []
    vit_indices = compute_block_indices(len(frame_encoder.blocks))
    for index in vit_indices:
        block_specs.append(
            BlockSpec(
                group_name="vit",
                index=index,
                module=frame_encoder.blocks[index],
            ),
        )
    predictor_indices = compute_block_indices(len(predictor.causal_encoder_layers))
    for index in predictor_indices:
        block_specs.append(
            BlockSpec(
                group_name="predictor",
                index=index,
                module=predictor.causal_encoder_layers[index],
            ),
        )
    return block_specs


def flatten_gradients(
    module: nn.Module,
) -> Optional[torch.Tensor]:
    """Concatenate gradients from a module into a flat tensor."""
    grads: List[torch.Tensor] = []
    for parameter in module.parameters():
        if parameter.grad is None:
            continue
        grads.append(parameter.grad.detach().reshape(-1))
    if not grads:
        return None
    return torch.cat(grads, dim=0)


def gradient_stats_from_flat(
    flat_grads: torch.Tensor,
) -> Dict[str, float]:
    """Compute scalar gradient statistics from flattened gradients."""
    abs_grad = flat_grads.abs()
    return {
        "norm_mean": abs_grad.mean().item(),
        "norm_max": abs_grad.max().item(),
    }


def maybe_log_gradient_blocks(
    run: Optional[wandb.sdk.wandb_run.Run],
    block_specs: Sequence[BlockSpec],
    train_step: int,
    epoch: int,
) -> None:
    """Log gradient histograms and summary statistics for tracked blocks."""
    if run is None:
        return
    log_payload: Dict[str, Any] = {
        "train_step": train_step,
        "epoch": epoch,
    }
    for block in block_specs:
        flat_grads = flatten_gradients(block.module)
        if flat_grads is None:
            continue
        stats = gradient_stats_from_flat(flat_grads)
        key_prefix = f"grad/{block.group_name}/block_{block.index}"
        log_payload[f"{key_prefix}/norm_mean"] = stats["norm_mean"]
        log_payload[f"{key_prefix}/norm_max"] = stats["norm_max"]
        log_payload[f"{key_prefix}/hist"] = wandb.Histogram(
            flat_grads.detach().float().cpu().numpy(),
        )
    run.log(log_payload)


def create_run_dirs(
    cfg: DictConfig,
    root_dir: Path,
) -> Tuple[Path, Path]:
    """Create output directories for checkpoints and W&B logs."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_cfg = cfg.training_hyperparam.output
    run_root = root_dir / output_cfg.root_dir / f"train_{timestamp}"
    checkpoint_dir = run_root / output_cfg.checkpoint_dirname
    wandb_dir = run_root / output_cfg.wandb_dirname
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    wandb_dir.mkdir(parents=True, exist_ok=True)
    return checkpoint_dir, wandb_dir


def save_checkpoint(
    checkpoint_dir: Path,
    epoch: int,
    frame_encoder: VisionTransformer,
    action_encoder: ActionEncoder,
    predictor: CausalTransformer,
    optimizer: torch.optim.Optimizer,
) -> None:
    """Save model and optimizer states."""
    ckpt_path = checkpoint_dir / f"epoch_{epoch:03d}.pt"
    torch.save(
        {
            "epoch": epoch,
            "frame_encoder": frame_encoder.state_dict(),
            "action_encoder": action_encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        ckpt_path,
    )
    latest_path = checkpoint_dir / "latest.pt"
    torch.save(
        {
            "epoch": epoch,
            "frame_encoder": frame_encoder.state_dict(),
            "action_encoder": action_encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        latest_path,
    )


def build_wandb_run(
    cfg: DictConfig,
    wandb_dir: Path,
) -> Optional[wandb.sdk.wandb_run.Run]:
    """Initialize W&B run if enabled."""
    wandb_cfg = cfg.training_hyperparam.wandb
    if not wandb_cfg.enabled:
        return None
    run = wandb.init(
        project=wandb_cfg.project,
        entity=wandb_cfg.entity,
        mode=wandb_cfg.mode,
        config=OmegaConf.to_container(cfg, resolve=True),
        dir=str(wandb_dir),
    )
    run.define_metric("train_step")
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="train_step")
    run.define_metric("epoch/*", step_metric="epoch")
    return run


def preprocess_pixels(
    pixels: torch.Tensor,
    image_transform: transforms.Compose,
    device: torch.device,
) -> torch.Tensor:
    """Preprocess pixel observations to model input format."""
    pixels = image_transform(pixels).to(
        device=device,
        dtype=torch.float32,
    )
    pixels = rearrange(
        pixels,
        "b t c h w -> (b t) c h w",
    )
    return pixels


def run_training(
    cfg: DictConfig,
) -> None:
    """Run model training loop."""
    torch.manual_seed(cfg.seed)
    device = select_device(cfg.device)
    train_loader, _ = build_dataloaders(cfg)
    image_transform = build_image_transform(cfg)
    frame_encoder, action_encoder, predictor = build_models(cfg, device)
    optimizer = build_optimizer(
        cfg=cfg,
        frame_encoder=frame_encoder,
        action_encoder=action_encoder,
        predictor=predictor,
    )
    sigreg_cfg = cfg.training_hyperparam.sigreg
    sigreg = SIGReg(
        knots=sigreg_cfg.knots,
        num_proj=sigreg_cfg.num_proj,
        max_t=sigreg_cfg.max_t,
    ).to(device)
    root_dir = Path(hydra.utils.get_original_cwd())
    checkpoint_dir, wandb_dir = create_run_dirs(
        cfg=cfg,
        root_dir=root_dir,
    )
    run = build_wandb_run(
        cfg=cfg,
        wandb_dir=wandb_dir,
    )
    if run is not None:
        run.watch(
            [frame_encoder, action_encoder, predictor],
            log=cfg.training_hyperparam.wandb.watch_log,
            log_freq=cfg.training_hyperparam.wandb.watch_log_freq,
        )
    block_specs = get_tracked_block_specs(
        frame_encoder=frame_encoder,
        predictor=predictor,
    )
    train_cfg = cfg.training_hyperparam
    history_size = train_cfg.history_size
    num_preds = train_cfg.num_preds
    global_train_step = 0
    for epoch in range(train_cfg.num_epochs):
        frame_encoder.train()
        action_encoder.train()
        predictor.train()
        epoch_loss_total = 0.0
        epoch_loss_pred = 0.0
        epoch_loss_sigreg = 0.0
        steps_ran = 0
        for step, batch in enumerate(train_loader):
            if train_cfg.max_steps_per_epoch is not None and step >= train_cfg.max_steps_per_epoch:
                break
            optimizer.zero_grad(set_to_none=True)
            o_t = batch["pixels"].to(device)
            a_t = batch["action"].to(device)
            a_t = torch.nan_to_num(
                a_t,
                nan=0.0,
            )
            o_t_preprocessed = preprocess_pixels(
                pixels=o_t,
                image_transform=image_transform,
                device=device,
            )
            o_t_enc = frame_encoder.forward_features(o_t_preprocessed)
            o_t_enc = o_t_enc.reshape(o_t.shape[0], o_t.shape[1], -1)
            a_t_enc = action_encoder(a_t)
            context_o_t_enc = o_t_enc[:, :history_size]
            context_a_t_enc = a_t_enc[:, :history_size]
            tgt_o_t_enc = o_t_enc[:, num_preds:]
            pred_o_t_enc = predictor(
                x=context_o_t_enc,
                c=context_a_t_enc,
            )
            loss_pred = prediction_loss(
                z_hat=pred_o_t_enc,
                z=tgt_o_t_enc,
            )
            loss_sigreg = sigreg(o_t_enc.transpose(0, 1))
            loss_total = total_lewm_loss(
                pred_loss=loss_pred,
                sigreg_value=loss_sigreg,
                sigreg_coeff=sigreg_cfg.coeff,
            )
            loss_total.backward()
            optimizer.step()

            global_train_step += 1
            steps_ran += 1
            epoch_loss_total += loss_total.item()
            epoch_loss_pred += loss_pred.item()
            epoch_loss_sigreg += loss_sigreg.item()

            if global_train_step % train_cfg.wandb.log_every_n_steps == 0:
                if run is not None:
                    run.log(
                        {
                            "train_step": global_train_step,
                            "epoch": epoch,
                            "train/loss_pred": loss_pred.item(),
                            "train/loss_sigreg": loss_sigreg.item(),
                            "train/loss_total": loss_total.item(),
                        },
                    )
                    maybe_log_gradient_blocks(
                        run=run,
                        block_specs=block_specs,
                        train_step=global_train_step,
                        epoch=epoch,
                    )
                print(
                    f"epoch {epoch}/{train_cfg.num_epochs - 1} step {step} | "
                    f"loss_pred: {loss_pred.item():.6f}, "
                    f"loss_sigreg: {loss_sigreg.item():.6f}, "
                    f"loss_total: {loss_total.item():.6f}",
                )
        avg_loss_total = epoch_loss_total / max(steps_ran, 1)
        avg_loss_pred = epoch_loss_pred / max(steps_ran, 1)
        avg_loss_sigreg = epoch_loss_sigreg / max(steps_ran, 1)
        if run is not None:
            run.log(
                {
                    "epoch": epoch,
                    "epoch/avg_loss_pred": avg_loss_pred,
                    "epoch/avg_loss_sigreg": avg_loss_sigreg,
                    "epoch/avg_loss_total": avg_loss_total,
                },
            )
        print(
            f"epoch {epoch}/{train_cfg.num_epochs - 1} done | "
            f"avg_loss_pred: {avg_loss_pred:.6f}, "
            f"avg_loss_sigreg: {avg_loss_sigreg:.6f}, "
            f"avg_loss_total: {avg_loss_total:.6f}",
        )
        if (epoch + 1) % train_cfg.checkpoint_every_n_epochs == 0:
            save_checkpoint(
                checkpoint_dir=checkpoint_dir,
                epoch=epoch,
                frame_encoder=frame_encoder,
                action_encoder=action_encoder,
                predictor=predictor,
                optimizer=optimizer,
            )
    if run is not None:
        run.finish()
    print(f"Checkpoints saved under: {checkpoint_dir}")


@hydra.main(
    version_base=None,
    config_path="configs/train",
    config_name="config_train",
)
def main(
    cfg: DictConfig,
) -> None:
    """Hydra entrypoint for training."""
    run_training(cfg)


if __name__ == "__main__":
    main()
