"""Entity/graph-attention policy and value network for Burgundy candidates."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..catalog import BOARDS
from .encoding import (
    ACTION_FEATURE_SIZE,
    BOARD_ID_SLICE,
    BOARD_IDS,
    DEPOT_STATE_SLICE,
    DEPOT_TOKEN_SIZE,
    DEPOT_TOKEN_SLICE,
    DEPOTS,
    GLOBAL_FEATURE_SIZE,
    GLOBAL_STATE_SLICE,
    MAX_BLACK_TILES,
    MAX_SPACES,
    MAX_STORAGE,
    PLAYER_FEATURE_SIZE,
    PLAYER_STATE_SLICE,
    SPACE_STATE_SLICE,
    SPACE_TOKEN_SIZE,
    SPACE_TOKEN_SLICE,
    STATE_SIZE,
    TILE_SLOT_SIZE,
    TILE_SLOT_STATE_SLICE,
    TOKEN_COUNT,
)


_ROLE_GLOBAL = 0
_ROLE_SELF_PLAYER = 1
_ROLE_OPPONENT_PLAYER = 2
_ROLE_SPACE = 3
_ROLE_DEPOT_START = 4
_ROLE_BLACK_DEPOT_START = _ROLE_DEPOT_START + len(DEPOTS)
_ROLE_SELF_STORAGE_START = _ROLE_BLACK_DEPOT_START + MAX_BLACK_TILES
_ROLE_OPPONENT_STORAGE_START = _ROLE_SELF_STORAGE_START + MAX_STORAGE
_ROLE_COUNT = _ROLE_OPPONENT_STORAGE_START + MAX_STORAGE

_TOKEN_ROLES = (
    (_ROLE_GLOBAL, _ROLE_SELF_PLAYER, _ROLE_OPPONENT_PLAYER)
    + (_ROLE_SPACE,) * MAX_SPACES
    + tuple(range(_ROLE_DEPOT_START, _ROLE_BLACK_DEPOT_START))
    + tuple(range(_ROLE_BLACK_DEPOT_START, _ROLE_SELF_STORAGE_START))
    + tuple(range(_ROLE_SELF_STORAGE_START, _ROLE_OPPONENT_STORAGE_START))
    + tuple(range(_ROLE_OPPONENT_STORAGE_START, _ROLE_COUNT))
)

if len(_TOKEN_ROLES) != TOKEN_COUNT:
    raise RuntimeError("token role layout does not match TOKEN_COUNT")


def _build_relation_table() -> torch.Tensor:
    """Build [board,56,56] static graph relations from catalog boards."""

    table = torch.full(
        (len(BOARD_IDS), TOKEN_COUNT, TOKEN_COUNT), 5, dtype=torch.int64,
    )
    space_start = SPACE_TOKEN_SLICE.start
    for board_index, board_id in enumerate(BOARD_IDS):
        board = BOARDS[board_id]
        if len(board.spaces) > MAX_SPACES:
            raise ValueError(f"board {board_id} has too many spaces for the token layout")
        spaces = board.spaces
        neighbor_sets = tuple(set(space.neighbors) for space in spaces)
        for first_index, first in enumerate(spaces):
            row = space_start + first_index
            for second_index, second in enumerate(spaces):
                column = space_start + second_index
                if first_index == second_index:
                    relation = 4
                else:
                    adjacent = second_index in neighbor_sets[first_index]
                    same_region = first.region == second.region
                    relation = (1 if adjacent else 0) + (2 if same_region else 0)
                table[board_index, row, column] = relation
    return table


def _split_heads(tensor: torch.Tensor, heads: int) -> torch.Tensor:
    batch, length, width = tensor.shape
    return tensor.reshape(batch, length, heads, width // heads).transpose(1, 2)


def _merge_heads(tensor: torch.Tensor) -> torch.Tensor:
    batch, heads, length, head_dim = tensor.shape
    return tensor.transpose(1, 2).reshape(batch, length, heads * head_dim)


class _EncoderLayer(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.relation_bias = nn.Embedding(6, heads)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(
        self, tokens: torch.Tensor, relations: torch.Tensor,
    ) -> torch.Tensor:
        normalized = self.norm1(tokens)
        qkv = self.qkv(normalized)
        query, key, value = qkv.chunk(3, dim=-1)
        query = _split_heads(query, self.heads)
        key = _split_heads(key, self.heads)
        value = _split_heads(value, self.heads)
        bias = self.relation_bias(relations).permute(0, 3, 1, 2).to(dtype=query.dtype)
        context = F.scaled_dot_product_attention(query, key, value, attn_mask=bias)
        tokens = tokens + self.out_proj(_merge_heads(context))
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens


class PolicyValueNet(nn.Module):
    """Shared entity encoder with multi-entity value and candidate cross-attention."""

    def __init__(self, width: int = 128, *, layers: int = 2, heads: int = 4):
        super().__init__()
        if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
            raise ValueError("width must be a positive integer")
        if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
            raise ValueError("layers must be a positive integer")
        if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
            raise ValueError("heads must be a positive integer")
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")

        self.width = width
        self.layers = layers
        self.heads = heads

        self.global_proj = nn.Linear(GLOBAL_FEATURE_SIZE, width)
        self.player_proj = nn.Linear(PLAYER_FEATURE_SIZE, width)
        self.space_proj = nn.Linear(SPACE_TOKEN_SIZE, width)
        self.depot_proj = nn.Linear(DEPOT_TOKEN_SIZE, width)
        self.tile_slot_proj = nn.Linear(TILE_SLOT_SIZE, width)
        self.role_embedding = nn.Embedding(_ROLE_COUNT, width)

        self.register_buffer(
            "token_roles", torch.tensor(_TOKEN_ROLES, dtype=torch.long), persistent=False,
        )
        self.register_buffer("relation_table", _build_relation_table(), persistent=False)
        self.encoder_layers = nn.ModuleList([
            _EncoderLayer(width, heads) for _ in range(layers)
        ])
        self.memory_norm = nn.LayerNorm(width)

        self.value_head = nn.Sequential(
            nn.Linear(5 * width, width),
            nn.GELU(),
            nn.Linear(width, 1),
            nn.Tanh(),
        )

        self.candidate_encoder = nn.Sequential(
            nn.Linear(ACTION_FEATURE_SIZE, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.candidate_norm = nn.LayerNorm(width)
        self.memory_kv = nn.Linear(width, 2 * width)
        self.candidate_scorer = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

    def _encode_memory(self, states: torch.Tensor) -> torch.Tensor:
        batch_size = states.shape[0]
        tokens = torch.cat((
            self.global_proj(states[:, GLOBAL_STATE_SLICE]).unsqueeze(1),
            self.player_proj(
                states[:, PLAYER_STATE_SLICE].reshape(batch_size, 2, PLAYER_FEATURE_SIZE)
            ),
            self.space_proj(
                states[:, SPACE_STATE_SLICE].reshape(batch_size, MAX_SPACES, SPACE_TOKEN_SIZE)
            ),
            self.depot_proj(
                states[:, DEPOT_STATE_SLICE].reshape(batch_size, len(DEPOTS), DEPOT_TOKEN_SIZE)
            ),
            self.tile_slot_proj(
                states[:, TILE_SLOT_STATE_SLICE].reshape(
                    batch_size, MAX_BLACK_TILES + 2 * MAX_STORAGE, TILE_SLOT_SIZE,
                )
            ),
        ), dim=1)
        roles = self.role_embedding(self.token_roles).to(dtype=tokens.dtype)
        tokens = tokens + roles.unsqueeze(0)

        board_index = states[:, BOARD_ID_SLICE].argmax(dim=-1)
        relations = self.relation_table[board_index]
        for layer in self.encoder_layers:
            tokens = layer(tokens, relations)
        return self.memory_norm(tokens)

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

        memory = self._encode_memory(states)
        value_features = torch.cat((
            memory[:, 0],
            memory[:, 1],
            memory[:, 2],
            memory[:, SPACE_TOKEN_SLICE].mean(dim=1),
            memory[:, DEPOT_TOKEN_SLICE].mean(dim=1),
        ), dim=-1)
        values = self.value_head(value_features).squeeze(-1)

        if candidates.shape[1] == 0:
            empty_logits = torch.empty(
                (states.shape[0], 0), dtype=values.dtype, device=values.device,
            )
            return empty_logits, values

        candidate_embed = self.candidate_encoder(candidates)
        query = _split_heads(self.candidate_norm(candidate_embed), self.heads)
        key_value = self.memory_kv(memory)
        key, value = key_value.chunk(2, dim=-1)
        key = _split_heads(key, self.heads)
        value = _split_heads(value, self.heads)
        context = _merge_heads(F.scaled_dot_product_attention(query, key, value))
        joint = torch.cat((candidate_embed, context), dim=-1)
        logits = self.candidate_scorer(joint).squeeze(-1)
        mask = valid_mask.to(dtype=torch.bool)
        logits = logits.masked_fill(~mask, float("-inf"))
        return logits, values


__all__ = ["PolicyValueNet"]
