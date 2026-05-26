"""Losses for LeWM training."""

from __future__ import annotations

import torch
from torch import nn


def prediction_loss(
    z_hat: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """Compute latent prediction loss.

    Parameters
    ----------
    z_hat : torch.Tensor
        Predicted latent tensor.
    z : torch.Tensor
        Target latent tensor.

    Returns
    -------
    torch.Tensor
        Mean squared error over all tensor elements.
    """
    return (z_hat - z).pow(2).mean()


class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian regularization loss.

    Parameters
    ----------
    knots : int, default=17
        Number of quadrature knots.
    num_proj : int, default=1024
        Number of random projections sampled per forward pass.
    max_t : float, default=3.0
        Maximum frequency scale used by the Epps-Pulley statistic.
    """

    def __init__(
        self,
        knots: int = 17,
        num_proj: int = 1024,
        max_t: float = 3.0,
    ) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(
            0,
            max_t,
            knots,
            dtype=torch.float32,
        )
        dt = max_t / (knots - 1)
        weights = torch.full(
            (knots,),
            2 * dt,
            dtype=torch.float32,
        )
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(
        self,
        proj: torch.Tensor,
    ) -> torch.Tensor:
        """Compute SIGReg.

        Parameters
        ----------
        proj : torch.Tensor
            Latent tensor with shape ``(time, batch, feature_dim)``.

        Returns
        -------
        torch.Tensor
            Scalar SIGReg value.
        """
        projection_matrix = torch.randn(
            proj.size(-1),
            self.num_proj,
            device=proj.device,
            dtype=proj.dtype,
        )
        projection_matrix = projection_matrix.div_(
            projection_matrix.norm(
                p=2,
                dim=0,
            ).clamp_min(1e-12),
        )
        x_t = (proj @ projection_matrix).unsqueeze(-1) * self.t.to(
            device=proj.device,
            dtype=proj.dtype,
        )
        err = (
            (x_t.cos().mean(-3) - self.phi.to(device=proj.device, dtype=proj.dtype)).square()
            + x_t.sin().mean(-3).square()
        )
        statistic = (err @ self.weights.to(device=proj.device, dtype=proj.dtype)) * proj.size(-2)
        return statistic.mean()


def total_lewm_loss(
    pred_loss: torch.Tensor,
    sigreg_value: torch.Tensor,
    sigreg_coeff: float,
) -> torch.Tensor:
    """Compute total LeWM loss.

    Parameters
    ----------
    pred_loss : torch.Tensor
        Prediction loss value.
    sigreg_value : torch.Tensor
        SIGReg loss value.
    sigreg_coeff : float
        Coefficient applied to SIGReg.

    Returns
    -------
    torch.Tensor
        Total training objective.
    """
    return pred_loss + sigreg_coeff * sigreg_value
