"""Detached public snapshots; neither future bags nor RNG cross this boundary."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from typing import Any

from .identity import RULESET_ID
from .model import GameState


# Explicit public-field allowlist makes newly added private state opt-in.
_PUBLIC_FIELDS = (
    "phase", "round", "current_player", "round_order", "turn_pos", "dice", "dice_used",
    "bought", "white_die", "depots", "black_depot", "goods_depots", "round_goods",
    "discarded_tiles", "ship_positions", "ship_levels", "shipping_order", "bonus_claims",
    "game_over",
)


def observe(state: GameState, player: int | None = None) -> dict[str, Any]:
    viewer = state.current_player if player is None else player
    if viewer not in (0, 1):
        raise ValueError("player must be 0 or 1")
    observation = {name: deepcopy(getattr(state, name)) for name in _PUBLIC_FIELDS}
    observation.update({
        "ruleset": RULESET_ID,
        "viewer": viewer,
        "players": [asdict(value) for value in state.players],
        "pending": [asdict(value) for value in state.pending],
        "supply_counts": {**{kind: len(bag) for kind, bag in state.tile_bags.items()},
                          "black": len(state.black_bag), "goods": len(state.goods_bag)},
        "result": asdict(state.result) if state.result is not None else None,
    })
    return observation
