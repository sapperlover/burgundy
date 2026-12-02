"""Small shared-encoder policy/value network for Burgundy candidates."""

from __future__ import annotations

import torch
from torch import nn

from .encoding import ACTION_FEATURE_SIZE, STATE_SIZE


class PolicyValueNet(nn.Module):
    """State-shared actor and value heads with candidate-wise action scoring."""

    def __init__(self, width: int = 128):
        super().__init__()
        if width <= 0:
            raise ValueError("width must be positive")
        self.width = int(width)

        self.state_encoder = nn.Sequential(
            nn.Linear(STATE_SIZE, self.width),
            nn.ReLU(),
            nn.Linear(self.width, self.width),
            nn.ReLU(),
        )
        self.candidate_encoder = nn.Sequential(
            nn.Linear(ACTION_FEATURE_SIZE, self.width),
            nn.ReLU(),
        )
        self.candidate_scorer = nn.Sequential(
            nn.Linear(2 * self.width, self.width),
            nn.ReLU(),
            nn.Linear(self.width, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(self.width, self.width),
            nn.ReLU(),
            nn.Linear(self.width, 1),
            nn.Tanh(),
        )

    def forward(
        self,
        states: torch.Tensor,
        candidates: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if states.ndim != 2 or states.shape[1] != STATE_SIZE:
            raise ValueError(f"states must have shape [B,{STATE_SIZE}]")
        if candidates.ndim != 3 or candidates.shape[2] != ACTION_FEATURE_SIZE:
            raise ValueError(f"candidates must have shape [B,N,{ACTION_FEATURE_SIZE}]")
        if candidates.shape[0] != states.shape[0]:
            raise ValueError("states and candidates must share the batch dimension")
        if valid_mask.shape != candidates.shape[:2]:
            raise ValueError("valid_mask must have shape [B,N]")

        state_embedding = self.state_encoder(states)
        candidate_embedding = self.candidate_encoder(candidates)
        batch_size, candidate_count, _ = candidate_embedding.shape
        state_context = state_embedding.unsqueeze(1).expand(batch_size, candidate_count, -1)
        joint = torch.cat((state_context, candidate_embedding), dim=-1)
        logits = self.candidate_scorer(joint).squeeze(-1)
        mask = valid_mask.to(dtype=torch.bool)
        logits = logits.masked_fill(~mask, float("-inf"))
        values = self.value_head(state_embedding).squeeze(-1)
        return logits, values


__all__ = ["PolicyValueNet"]
