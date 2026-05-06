"""Baseline value network for REINFORCE variance reduction.

Mean-pools the per-instruction embeddings and predicts a scalar expected
reward. Trained with MSE against the realized reward, not used as a
bootstrapped value function.
"""

import torch
import torch.nn as nn


class BaselineNetwork(nn.Module):
    """Predicts expected reward from a block embedding (variance reduction for REINFORCE)."""

    def __init__(self, d_model: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, instruction_embeds: torch.Tensor) -> torch.Tensor:
        """Predict reward from (n, d_model) instruction embeddings."""
        # mean pool over instructions to get one (d_model) vector for the block
        block_embed = instruction_embeds.mean(dim=0)
        return self.mlp(block_embed).squeeze(-1)
