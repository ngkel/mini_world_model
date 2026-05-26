"""Action encoder module for latent world modeling."""

from __future__ import annotations

import torch
from torch import nn


class ActionEncoder(nn.Module):
    """Encode action sequences into latent embeddings.

    Parameters
    ----------
    input_dim : int, default=10
        Input action dimensionality.
    smoothed_dim : int, default=10
        Intermediate channel count used by the 1x1 temporal convolution.
    emb_dim : int, default=192
        Output embedding dimensionality.
    mlp_scale : int, default=4
        Expansion ratio for the MLP hidden dimension.
    """

    def __init__(
        self,
        input_dim: int = 10,
        smoothed_dim: int = 10,
        emb_dim: int = 192,
        mlp_scale: int = 4,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Conv1d(
            in_channels=input_dim,
            out_channels=smoothed_dim,
            kernel_size=1,
            stride=1,
        )
        self.embed = nn.Sequential(
            nn.Linear(
                in_features=smoothed_dim,
                out_features=mlp_scale * emb_dim,
            ),
            nn.SiLU(),
            nn.Linear(
                in_features=mlp_scale * emb_dim,
                out_features=emb_dim,
            ),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Encode actions.

        Parameters
        ----------
        x : torch.Tensor
            Action sequence tensor with shape ``(batch, time, input_dim)``.

        Returns
        -------
        torch.Tensor
            Encoded action tensor with shape ``(batch, time, emb_dim)``.
        """
        x = x.float()
        x = x.permute(0, 2, 1)
        x = self.patch_embed(x)
        x = x.permute(0, 2, 1)
        x = self.embed(x)
        return x
