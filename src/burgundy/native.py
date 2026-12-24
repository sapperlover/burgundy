"""Python wrapper and catalog bootstrap for the pure C++ ``_native`` extension."""

from __future__ import annotations

from collections import namedtuple
from typing import Any, Sequence

try:
    from . import _native
except ImportError as error:  # pragma: no cover - exercised only before build
    raise ImportError(
        "burgundy._native is not built. Build it with: "
        "python setup.py build_ext --inplace"
    ) from error

import numpy as np

from . import catalog as _catalog
from .ai import encoding as _encoding
from .engine import _DEPOT_KIND as _DEPOT_KIND
from .model import Action, Event, GameResult, GameState, Pending, PlayerState
from .rng import SplitMix64


STATE_SIZE = _native.STATE_SIZE
ACTION_FEATURE_SIZE = _native.ACTION_FEATURE_SIZE
PUBLIC_POSITION_SIZE = _native.PUBLIC_POSITION_SIZE


def _install_catalog() -> None:
    depot_kinds = [
        [_DEPOT_KIND[color] for color in _catalog.DEPOT_KINDS[depot]]
        for depot in sorted(_catalog.DEPOT_KINDS)
    ]
    payload = {
        "tiles": [
            (tile.id, tile.kind, tile.subtype, tile.count, tile.black)
            for tile in _catalog.TILES
        ],
        "boards": [
            (
                board_id,
                [
                    (space.id, space.kind, space.number, space.region, tuple(space.neighbors))
                    for space in board.spaces
                ],
            )
            for board_id, board in sorted(_catalog.BOARDS.items())
        ],
        "space_coords": _catalog._SPACE_COORDS,
        "depot_kinds": depot_kinds,
        "knowledge_buildings": {
            int(number): building
            for number, building in _catalog.KNOWLEDGE_BUILDINGS.items()
        },
        "black_draw_count": _catalog.BLACK_DRAW_COUNT,
        "tile_kinds": _encoding.TILE_KINDS,
        "building_subtypes": _encoding.BUILDING_SUBTYPES,
        "animal_subtypes": _encoding.ANIMAL_SUBTYPES,
        "knowledge_subtypes": _encoding.KNOWLEDGE_SUBTYPES,
        "tile_subtypes": _encoding.TILE_SUBTYPES,
        "action_kinds": _encoding.ACTION_KINDS,
        "pending_kinds": _encoding.PENDING_KINDS,
        "board_ids": _encoding.BOARD_IDS,
    }
    _native._configure(payload)


_install_catalog()


NativeState = _native.NativeState
new_game = _native.new_game
from_python_state = _native.from_python_state


def _as_buffer(value: Any, *, writable: bool = False) -> Any:
    """Return a buffer-protocol object sharing a CPU tensor's storage."""
    if hasattr(value, "detach") and hasattr(value, "numpy"):
        if writable and getattr(getattr(value, "device", None), "type", None) != "cpu":
            raise ValueError("output tensor must be on CPU")
        return value.detach().cpu().numpy()
    return value


def encode_state_and_actions(
    state: GameState | NativeState,
    viewer: int,
    state_out: Any,
    actions_out: Any,
    current_player: int | None = None,
) -> int:
    return _native.encode_state_and_actions(
        state,
        viewer,
        _as_buffer(state_out, writable=True),
        _as_buffer(actions_out, writable=True),
        current_player,
    )


def encode_state(
    state: GameState | NativeState,
    viewer: int,
    out: Any,
    current_player: int | None = None,
) -> None:
    return _native.encode_state(
        state, viewer, _as_buffer(out, writable=True), current_player,
    )


def pack_public_position(
    state: GameState | NativeState,
    out_u8: Any | None = None,
) -> bytes | None:
    out = None if out_u8 is None else _as_buffer(out_u8, writable=True)
    return _native.pack_public_position(state, out)


def public_positions_max_actions(positions_u8: Any) -> int:
    return _native.public_positions_max_actions(_as_buffer(positions_u8))


def encode_public_positions_batch(
    positions_u8: Any,
    states_out_f32: Any,
    actions_out_f32: Any,
    mask_out_bool: Any,
) -> tuple[int, int]:
    return _native.encode_public_positions_batch(
        _as_buffer(positions_u8),
        _as_buffer(states_out_f32, writable=True),
        _as_buffer(actions_out_f32, writable=True),
        _as_buffer(mask_out_bool, writable=True),
    )


def replay_archive_to_public_positions(
    seed: int,
    board: int,
    first_player: int,
    action_indices: Any,
    positions_out_u8: Any,
    candidate_counts_out_u16: Any,
    players_out_u8: Any,
) -> tuple[tuple[int, int], tuple[int, int], int, tuple[float, float]]:
    return _native.replay_archive_to_public_positions(
        seed,
        board,
        first_player,
        _as_buffer(action_indices),
        _as_buffer(positions_out_u8, writable=True),
        _as_buffer(candidate_counts_out_u16, writable=True),
        _as_buffer(players_out_u8, writable=True),
    )


SearchResult = namedtuple(
    "SearchResult", ("policy", "root_value_sum", "root_visits", "simulations")
)


def _prediction_buffer(value: Any) -> np.ndarray:
    array = _as_buffer(value)
    array = np.asarray(array, dtype=np.float32)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array, dtype=np.float32)
    return array


class NativeMctsBatch:
    """C++ wave-batched MCTS with a small buffer-friendly Python façade."""

    def __init__(
        self,
        states: Sequence[GameState | NativeState],
        seeds: Sequence[int],
        simulations: int = 1,
        *,
        explore: bool = False,
        cpuct: float = 1.0,
        fpu_reduction: float | None = 0.3,
        max_round_crossings: int = 1,
        cpw_k: float = 1.0,
        cpw_alpha: float = 0.5,
        search_config: Any | None = None,
    ) -> None:
        self._impl = _native.NativeMctsBatch(
            states,
            seeds,
            simulations,
            explore,
            search_config=search_config,
            cpuct=cpuct,
            fpu_reduction=fpu_reduction,
            max_round_crossings=max_round_crossings,
            cpw_k=cpw_k,
            cpw_alpha=cpw_alpha,
        )

    def prepare_wave(self) -> tuple[int, int]:
        return self._impl.prepare_wave()

    def wave_shape(self) -> tuple[int, int]:
        return self._impl.wave_shape()

    def encode_wave(self, states_out: Any, actions_out: Any, mask_out: Any) -> tuple[int, int]:
        return self._impl.encode_wave(
            _as_buffer(states_out, writable=True),
            _as_buffer(actions_out, writable=True),
            _as_buffer(mask_out, writable=True),
        )

    def step_wave(self, states_out: Any = None, actions_out: Any = None, mask_out: Any = None):
        if states_out is None and actions_out is None and mask_out is None:
            self._impl.prepare_wave()
            rows, max_actions = self._impl.wave_shape()
            states = np.empty((rows, STATE_SIZE), dtype=np.float32)
            actions = np.zeros((rows, max_actions, ACTION_FEATURE_SIZE), dtype=np.float32)
            mask = np.zeros((rows, max_actions), dtype=np.bool_)
            if rows:
                self._impl.encode_wave(states, actions, mask)
            return states, actions, mask
        if states_out is None or actions_out is None or mask_out is None:
            raise TypeError("step_wave expects either no buffers or all three buffers")
        return self._impl.step_wave(
            _as_buffer(states_out, writable=True),
            _as_buffer(actions_out, writable=True),
            _as_buffer(mask_out, writable=True),
        )

    def feed_predictions(self, probs: Any, values: Any) -> None:
        return self._impl.feed_predictions(_prediction_buffer(probs), _prediction_buffer(values))

    def all_done(self) -> bool:
        return self._impl.all_done()

    def results(self) -> list[SearchResult]:
        return [SearchResult(*result) for result in self._impl.results()]


def to_game_state(state: GameState | NativeState) -> GameState:
    if isinstance(state, GameState):
        return state
    if not isinstance(state, NativeState):
        state = from_python_state(state)
    data = state.to_state_dict()
    players = [
        PlayerState(
            board_id=player["board_id"],
            estate=dict(player["estate"]),
            storage=list(player["storage"]),
            goods=dict(player["goods"]),
            sold_goods=dict(player["sold_goods"]),
            workers=player["workers"],
            silver=player["silver"],
            points=player["points"],
            bonus_tiles=dict(player["bonus_tiles"]),
        )
        for player in data["players"]
    ]
    pending = [Pending(kind=entry["kind"], data=dict(entry.get("data", {}))) for entry in data["pending"]]
    result_data = data["result"]
    result = None
    if result_data is not None:
        result = GameResult(
            scores=tuple(result_data["scores"]),
            occupied=tuple(result_data["occupied"]),
            winner=result_data["winner"],
            payoffs=tuple(result_data["payoffs"]),
        )
    return GameState(
        phase=data["phase"],
        round=data["round"],
        current_player=data["current_player"],
        round_order=tuple(data["round_order"]),
        turn_pos=data["turn_pos"],
        dice=[list(pair) for pair in data["dice"]],
        dice_used=[[bool(value) for value in pair] for pair in data["dice_used"]],
        bought=[bool(value) for value in data["bought"]],
        white_die=data["white_die"],
        pending=pending,
        depots={int(key): list(value) for key, value in data["depots"].items()},
        black_depot=list(data["black_depot"]),
        goods_depots={int(key): list(value) for key, value in data["goods_depots"].items()},
        round_goods=list(data["round_goods"]),
        goods_bag=list(data["goods_bag"]),
        tile_bags={key: list(value) for key, value in data["tile_bags"].items()},
        black_bag=list(data["black_bag"]),
        discarded_tiles=list(data["discarded_tiles"]),
        players=players,
        ship_positions=list(data["ship_positions"]),
        ship_levels=list(data["ship_levels"]),
        shipping_order=tuple(data["shipping_order"]),
        bonus_claims={key: list(value) for key, value in data["bonus_claims"].items()},
        rng=SplitMix64(state=data["rng"]["state"]),
        result=result,
        game_over=data["game_over"],
        last_events=(),
        starting_castles=(None if data["starting_castles"] is None else list(data["starting_castles"])),
    )


__all__ = [
    "ACTION_FEATURE_SIZE",
    "NativeMctsBatch",
    "NativeState",
    "PUBLIC_POSITION_SIZE",
    "STATE_SIZE",
    "SearchResult",
    "encode_state",
    "encode_public_positions_batch",
    "encode_state_and_actions",
    "from_python_state",
    "new_game",
    "pack_public_position",
    "public_positions_max_actions",
    "replay_archive_to_public_positions",
    "to_game_state",
]
