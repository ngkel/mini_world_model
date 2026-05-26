"""Causal predictor modules for latent world modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Type

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


@dataclass
class CausalTransformerConfig:
    """Configuration for the causal latent predictor.

    Parameters
    ----------
    num_frames : int
        Number of frames processed by the predictor.
    observation_dim : int
        Input latent observation dimensionality.
    cond_dim : int
        Conditioning embedding dimensionality.
    embed_dim : int, default=192
        Internal transformer embedding size.
    causal_depth : int, default=6
        Number of transformer blocks.
    num_heads : int, default=3
        Number of attention heads.
    dim_head : Optional[int], default=None
        Per-head dimension. If ``None``, inferred from ``embed_dim // num_heads``.
    mlp_dim : int, default=2048
        Hidden size of the MLP inside each block.
    layer_norm_eps : float, default=1e-6
        Epsilon for layer normalization.
    mlp_activation : Type[nn.Module], default=nn.GELU
        Activation class for MLP layers.
    mlp_bias : bool, default=True
        Whether MLP linear layers use bias.
    dropout : float, default=0.0
        Shared dropout used when specific values are not provided.
    attn_dropout : Optional[float], default=None
        Attention dropout override.
    mlp_dropout : Optional[float], default=None
        MLP dropout override.
    output_dim : Optional[int], default=None
        Optional output projection size.
    """

    num_frames: int
    observation_dim: int
    cond_dim: int
    embed_dim: int = 192
    causal_depth: int = 6
    num_heads: int = 3
    dim_head: Optional[int] = None
    mlp_dim: int = 2048
    layer_norm_eps: float = 1e-6
    mlp_activation: Type[nn.Module] = nn.GELU
    mlp_bias: bool = True
    dropout: float = 0.0
    attn_dropout: Optional[float] = None
    mlp_dropout: Optional[float] = None
    output_dim: Optional[int] = None

    def _default_or_value(
        self,
        key: str,
        fallback: float,
    ) -> float:
        """Return the configured value for ``key`` or a fallback."""
        value = getattr(self, key)
        return fallback if value is None else value

    def effective_attn_dropout(
        self,
    ) -> float:
        """Get effective attention dropout."""
        return self._default_or_value(
            key="attn_dropout",
            fallback=self.dropout,
        )

    def effective_mlp_dropout(
        self,
    ) -> float:
        """Get effective MLP dropout."""
        return self._default_or_value(
            key="mlp_dropout",
            fallback=self.dropout,
        )

    def token_dropout(
        self,
    ) -> float:
        """Get token dropout."""
        return self.dropout

    @property
    def head_dim(
        self,
    ) -> int:
        """Infer or validate per-head attention dimensionality."""
        if self.dim_head is not None:
            if self.num_heads * self.dim_head != self.embed_dim:
                raise ValueError("num_heads * dim_head must equal embed_dim.")
            return self.dim_head
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                "embed_dim must be divisible by num_heads when dim_head is None.",
            )
        return self.embed_dim // self.num_heads


def modulate(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
) -> torch.Tensor:
    """Apply AdaLN-Zero modulation."""
    return x * (1 + scale) + shift


class CausalMLP(nn.Module):
    """Feed-forward network used in each causal block."""

    def __init__(
        self,
        config: CausalTransformerConfig,
    ) -> None:
        super().__init__()
        hidden_dim = int(config.mlp_dim)
        self.net = nn.Sequential(
            nn.Linear(
                in_features=config.embed_dim,
                out_features=hidden_dim,
                bias=config.mlp_bias,
            ),
            config.mlp_activation(),
            nn.Dropout(
                p=config.effective_mlp_dropout(),
            ),
            nn.Linear(
                in_features=hidden_dim,
                out_features=config.embed_dim,
                bias=config.mlp_bias,
            ),
            nn.Dropout(
                p=config.effective_mlp_dropout(),
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Run the MLP block."""
        return self.net(x)


class CausalAttention(nn.Module):
    """Scaled dot-product attention with optional causal masking."""

    def __init__(
        self,
        config: CausalTransformerConfig,
    ) -> None:
        super().__init__()
        dim = config.embed_dim
        heads = config.num_heads
        dim_head = config.head_dim
        dropout = config.effective_attn_dropout()

        inner_dim = dim_head * heads
        if inner_dim != dim:
            raise ValueError("inner_dim must equal embed_dim.")
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(
            normalized_shape=dim,
            eps=config.layer_norm_eps,
        )
        self.to_qkv = nn.Linear(
            in_features=dim,
            out_features=inner_dim * 3,
            bias=False,
        )
        if project_out:
            self.to_out = nn.Sequential(
                nn.Linear(
                    in_features=inner_dim,
                    out_features=dim,
                ),
                nn.Dropout(
                    p=dropout,
                ),
            )
        else:
            self.to_out = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        causal: bool = True,
    ) -> torch.Tensor:
        """Apply attention over ``x``.

        Parameters
        ----------
        x : torch.Tensor
            Input sequence with shape ``(batch, time, embed_dim)``.
        causal : bool, default=True
            Whether to apply causal masking.

        Returns
        -------
        torch.Tensor
            Attention output with shape ``(batch, time, embed_dim)``.
        """
        x = self.norm(x)
        dropout = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (
            rearrange(
                tensor,
                "b t (h d) -> b h t d",
                h=self.heads,
            )
            for tensor in qkv
        )
        out = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            dropout_p=dropout,
            is_causal=causal,
        )
        out = rearrange(
            out,
            "b h t d -> b t (h d)",
        )
        return self.to_out(out)


class CausalBlock(nn.Module):
    """Causal transformer block with AdaLN-Zero conditioning."""

    def __init__(
        self,
        config: CausalTransformerConfig,
    ) -> None:
        super().__init__()
        embed_dim = config.embed_dim
        self.norm1 = nn.LayerNorm(
            normalized_shape=embed_dim,
            eps=config.layer_norm_eps,
        )
        self.attn = CausalAttention(
            config=config,
        )
        self.norm2 = nn.LayerNorm(
            normalized_shape=embed_dim,
            eps=config.layer_norm_eps,
        )
        self.mlp = CausalMLP(
            config=config,
        )
        self.ada_ln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(
                in_features=embed_dim,
                out_features=6 * embed_dim,
                bias=True,
            ),
        )
        nn.init.constant_(self.ada_ln_modulation[-1].weight, 0)
        nn.init.constant_(self.ada_ln_modulation[-1].bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
    ) -> torch.Tensor:
        """Apply conditioned causal block."""
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.ada_ln_modulation(c).chunk(
            chunks=6,
            dim=-1,
        )
        x = x + gate_msa * self.attn(
            modulate(
                x=self.norm1(x),
                shift=shift_msa,
                scale=scale_msa,
            ),
        )
        x = x + gate_mlp * self.mlp(
            modulate(
                x=self.norm2(x),
                shift=shift_mlp,
                scale=scale_mlp,
            ),
        )
        return x


class CausalTransformer(nn.Module):
    """Causal transformer predictor over latent observation tokens."""

    def __init__(
        self,
        config: CausalTransformerConfig,
    ) -> None:
        super().__init__()
        self.config = config
        embed_dim = config.embed_dim

        if config.observation_dim != embed_dim:
            self.input_proj = nn.Linear(
                in_features=config.observation_dim,
                out_features=embed_dim,
            )
        else:
            self.input_proj = nn.Identity()

        if config.cond_dim != embed_dim:
            self.cond_proj = nn.Linear(
                in_features=config.cond_dim,
                out_features=embed_dim,
            )
        else:
            self.cond_proj = nn.Identity()

        output_dim = config.output_dim if config.output_dim is not None else embed_dim
        if output_dim != embed_dim:
            self.output_proj = nn.Linear(
                in_features=embed_dim,
                out_features=output_dim,
            )
        else:
            self.output_proj = nn.Identity()

        self.pos_embed = nn.Parameter(
            torch.randn(
                1,
                config.num_frames,
                embed_dim,
            ),
        )
        self.dropout = nn.Dropout(
            p=config.token_dropout(),
        )
        self.causal_encoder_layers = nn.ModuleList(
            [
                CausalBlock(
                    config=config,
                )
                for _ in range(config.causal_depth)
            ],
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
    ) -> torch.Tensor:
        """Predict next latent sequence.

        Parameters
        ----------
        x : torch.Tensor
            Observation tokens with shape ``(batch, time, observation_dim)``.
        c : torch.Tensor
            Conditioning tokens with shape ``(batch, time, cond_dim)``.

        Returns
        -------
        torch.Tensor
            Predicted latent sequence with shape ``(batch, time, output_dim)``.
        """
        if x.shape[1] != self.config.num_frames:
            raise ValueError(
                f"Expected x time dimension {self.config.num_frames}, got {x.shape[1]}.",
            )
        if c.shape[1] != self.config.num_frames:
            raise ValueError(
                f"Expected c time dimension {self.config.num_frames}, got {c.shape[1]}.",
            )
        x = self.input_proj(x)
        c = self.cond_proj(c)
        x = x + self.pos_embed.to(device=x.device)
        x = self.dropout(x)
        for layer in self.causal_encoder_layers:
            x = layer(
                x=x,
                c=c,
            )
        return self.output_proj(x)
