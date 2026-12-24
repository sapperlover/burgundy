"""Deterministic public-information entity encoding for Burgundy decisions.

The state is a compact, fixed sequence of 56 entity tokens assembled only from
documented public observation fields.  Candidate actions are encoded from their
semantic fields and current public state; the row index is never used as an
identity.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
import math
from typing import Any

import torch

from .. import rules
from ..catalog import BLACK_DRAW_COUNT, BOARDS, TILES, Board, _SPACE_COORDS
from ..model import Action
from . import ENCODING_VERSION


TILE_KINDS = ("building", "animal", "knowledge", "castle", "mine", "ship")
SPACE_KINDS = TILE_KINDS
BUILDING_SUBTYPES = (
    "warehouse", "carpenter", "church", "market",
    "boardinghouse", "bank", "cityhall", "watchtower",
)
ANIMAL_SUBTYPES = ("chicken", "cow", "pig", "sheep")
KNOWLEDGE_SUBTYPES = tuple(str(number) for number in range(1, 27))
TILE_SUBTYPES = BUILDING_SUBTYPES + ANIMAL_SUBTYPES + KNOWLEDGE_SUBTYPES
GOODS = tuple(range(1, 7))
DEPOTS = tuple(range(1, 7))
REGION_IDS = tuple(range(21))
BOARD_IDS = tuple(range(1, 11))
ACTION_KINDS = (
    "choose_starting_castle", "take", "place", "sell", "workers",
    "buy", "collect", "skip", "end_turn",
)
PENDING_KINDS = (
    "castle", "warehouse", "carpenter", "church", "market",
    "cityhall", "ship_collect",
)

# Limits come from the current 2011 two-player game.  Values above a limit are
# rejected rather than silently truncated.
MAX_SPACES = 37
MAX_DEPOT_TILES = 2
MAX_BLACK_TILES = BLACK_DRAW_COUNT
MAX_ROUND_GOODS = 5
MAX_STORAGE = 3
MAX_PENDING = 8

_KIND_INDEX = {kind: index for index, kind in enumerate(TILE_KINDS)}
_SUBTYPE_INDEX = {subtype: index for index, subtype in enumerate(TILE_SUBTYPES)}
_TILE_SIGNATURE_KEYS = tuple(sorted(
    {(tile.kind, tile.subtype, tile.count, tile.black) for tile in TILES},
    key=lambda value: (
        _KIND_INDEX[value[0]], _SUBTYPE_INDEX.get(value[1], len(_SUBTYPE_INDEX)),
        value[2], value[3],
    ),
))
_TILE_SIGNATURE_INDEX = {
    signature: index for index, signature in enumerate(_TILE_SIGNATURE_KEYS)
}
TILE_SIGNATURE_COUNT = len(_TILE_SIGNATURE_KEYS)

TILE_SEMANTIC_SIZE = len(TILE_KINDS) + len(TILE_SUBTYPES) + 2
PENDING_FEATURE_SIZE = len(PENDING_KINDS)

# 56-token entity layout:
#   0       global
#   1..2    viewer player, opponent player
#   3..39   37 estate spaces (shared across boards 1..10)
#   40..45  numbered depots 1..6
#   46..49  black depot slots 0..3
#   50..55  self storage slots 0..2, opponent storage slots 0..2
GLOBAL_TOKEN_INDEX = 0
SELF_PLAYER_TOKEN_INDEX = 1
OPPONENT_PLAYER_TOKEN_INDEX = 2
SPACE_TOKEN_START = 3
SPACE_TOKEN_SLICE = slice(SPACE_TOKEN_START, SPACE_TOKEN_START + MAX_SPACES)
DEPOT_TOKEN_START = SPACE_TOKEN_SLICE.stop
DEPOT_TOKEN_SLICE = slice(DEPOT_TOKEN_START, DEPOT_TOKEN_START + len(DEPOTS))
BLACK_DEPOT_TOKEN_START = DEPOT_TOKEN_SLICE.stop
BLACK_DEPOT_TOKEN_SLICE = slice(BLACK_DEPOT_TOKEN_START, BLACK_DEPOT_TOKEN_START + MAX_BLACK_TILES)
SELF_STORAGE_TOKEN_START = BLACK_DEPOT_TOKEN_SLICE.stop
SELF_STORAGE_TOKEN_SLICE = slice(SELF_STORAGE_TOKEN_START, SELF_STORAGE_TOKEN_START + MAX_STORAGE)
OPPONENT_STORAGE_TOKEN_START = SELF_STORAGE_TOKEN_SLICE.stop
OPPONENT_STORAGE_TOKEN_SLICE = slice(
    OPPONENT_STORAGE_TOKEN_START, OPPONENT_STORAGE_TOKEN_START + MAX_STORAGE,
)
TILE_SLOT_TOKEN_SLICE = slice(BLACK_DEPOT_TOKEN_START, OPPONENT_STORAGE_TOKEN_SLICE.stop)
TOKEN_COUNT = OPPONENT_STORAGE_TOKEN_SLICE.stop

GLOBAL_FEATURE_SIZE = (
    len(BOARD_IDS)  # board id one-hot
    + (6 + 1)  # phase
    + (6 + 1)  # round
    + 2  # current player, relative
    + 4  # round order, relative
    + (2 + 1)  # turn position
    + (7 + 1)  # white die, including absence
    + 4  # shipping order, relative
    + MAX_ROUND_GOODS * (len(GOODS) + 1) + 1  # ordered phase goods
    + (len(TILE_KINDS) + 2)  # supply counts
    + len(TILE_KINDS) * 6  # ordered bonus claims: none/self/opponent
    + MAX_PENDING * PENDING_FEATURE_SIZE  # ordered pending stack
    + TILE_SIGNATURE_COUNT  # discarded tile signature counts
)

PLAYER_FEATURE_SIZE = (
    4  # workers, silver, points, relative score difference
    + 5  # occupied, storage count, ship position, ship level, bought
    + 2 * (7 + 1 + 1)  # two dice: face, scale, used
    + (len(GOODS) + 1 + 1)  # goods counts, total, occupied types
    + (len(GOODS) + 1 + 1)  # sold goods counts, total, sold types
    + len(TILE_KINDS) * 3  # bonus tiles
    + len(KNOWLEDGE_SUBTYPES)  # placed knowledge 1..26
    + len(BUILDING_SUBTYPES)  # placed building counts
    + len(ANIMAL_SUBTYPES)  # placed animal presence
    + 1  # placed mines
)

STATIC_SPACE_FEATURE_SIZE = (
    len(SPACE_KINDS) + 6 + 1 + 1 + 1 + 2  # kind, number, region, neighbors, coords
)
SPACE_PLAYER_FEATURE_SIZE = 1 + TILE_SEMANTIC_SIZE + 5  # occupancy, tile, 5 relations
SPACE_TOKEN_SIZE = STATIC_SPACE_FEATURE_SIZE + 2 * SPACE_PLAYER_FEATURE_SIZE

DEPOT_FIXED_SIZE = len(DEPOTS) + 1  # depot one-hot and scale
DEPOT_TILE_SLOT_SIZE = 1 + TILE_SEMANTIC_SIZE
DEPOT_GOODS_SIZE = len(GOODS) + 1 + 2  # counts, total, self/opp loadable summary
DEPOT_TAKE_RELATION_SIZE = 2 * 2  # self/opp: can_afford, min worker cost
DEPOT_SELL_RELATION_SIZE = 2 * 4  # self/opp: afford, cost, holds, held count
DEPOT_ADJACENT_SIZE = 2  # self/opp: legal adjacent spaces with number d
DEPOT_TOKEN_SIZE = (
    DEPOT_FIXED_SIZE
    + MAX_DEPOT_TILES * DEPOT_TILE_SLOT_SIZE
    + DEPOT_GOODS_SIZE
    + DEPOT_TAKE_RELATION_SIZE
    + DEPOT_SELL_RELATION_SIZE
    + DEPOT_ADJACENT_SIZE
)

TILE_SLOT_SIZE = 1 + TILE_SEMANTIC_SIZE + 3 + 4

STATE_SIZE = (
    GLOBAL_FEATURE_SIZE
    + 2 * PLAYER_FEATURE_SIZE
    + MAX_SPACES * SPACE_TOKEN_SIZE
    + len(DEPOTS) * DEPOT_TOKEN_SIZE
    + (MAX_BLACK_TILES + 2 * MAX_STORAGE) * TILE_SLOT_SIZE
)

BOARD_ID_SLICE = slice(0, len(BOARD_IDS))
GLOBAL_STATE_SLICE = slice(0, GLOBAL_FEATURE_SIZE)
PLAYER_STATE_START = GLOBAL_STATE_SLICE.stop
PLAYER_STATE_SLICE = slice(
    PLAYER_STATE_START, PLAYER_STATE_START + 2 * PLAYER_FEATURE_SIZE,
)
SPACE_STATE_START = PLAYER_STATE_SLICE.stop
SPACE_STATE_SLICE = slice(
    SPACE_STATE_START, SPACE_STATE_START + MAX_SPACES * SPACE_TOKEN_SIZE,
)
DEPOT_STATE_START = SPACE_STATE_SLICE.stop
DEPOT_STATE_SLICE = slice(
    DEPOT_STATE_START, DEPOT_STATE_START + len(DEPOTS) * DEPOT_TOKEN_SIZE,
)
BLACK_DEPOT_STATE_START = DEPOT_STATE_SLICE.stop
BLACK_DEPOT_STATE_SLICE = slice(
    BLACK_DEPOT_STATE_START,
    BLACK_DEPOT_STATE_START + MAX_BLACK_TILES * TILE_SLOT_SIZE,
)
SELF_STORAGE_STATE_START = BLACK_DEPOT_STATE_SLICE.stop
SELF_STORAGE_STATE_SLICE = slice(
    SELF_STORAGE_STATE_START,
    SELF_STORAGE_STATE_START + MAX_STORAGE * TILE_SLOT_SIZE,
)
OPPONENT_STORAGE_STATE_START = SELF_STORAGE_STATE_SLICE.stop
OPPONENT_STORAGE_STATE_SLICE = slice(
    OPPONENT_STORAGE_STATE_START,
    OPPONENT_STORAGE_STATE_START + MAX_STORAGE * TILE_SLOT_SIZE,
)
TILE_SLOT_STATE_SLICE = slice(BLACK_DEPOT_STATE_START, STATE_SIZE)

DIE_FEATURE_SIZE = 3 + 7 + 1 + 1 + 1 + 1
ACTION_TILE_FEATURE_SIZE = 1 + TILE_SEMANTIC_SIZE + 7 + 1 + 4
ACTION_SPACE_FEATURE_SIZE = 1 + STATIC_SPACE_FEATURE_SIZE + 2 + 2 + 1 + 1
ACTION_DISCARD_FEATURE_SIZE = 1 + TILE_SEMANTIC_SIZE + 2

ACTION_FEATURE_SIZE = (
    len(ACTION_KINDS)
    + DIE_FEATURE_SIZE
    + ACTION_TILE_FEATURE_SIZE
    + ACTION_SPACE_FEATURE_SIZE
    + ACTION_DISCARD_FEATURE_SIZE
    + (len(GOODS) + 1)
    + (len(DEPOTS) + 1)
    + 7  # legacy depot field, including unused
)


@dataclass(frozen=True)
class EncodedDecision:
    """One detached decision: state ``[S]`` and candidates ``[N,A]``."""

    state: torch.Tensor
    actions: torch.Tensor


def _one_hot(value: int | str, choices: Sequence[int | str]) -> list[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def _finite_number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite: {value!r}")
    return number


def _int_value(value: Any, name: str) -> int:
    number = _finite_number(value, name)
    if not number.is_integer():
        raise ValueError(f"{name} must be an integer: {value!r}")
    return int(number)


def _nonnegative_number(value: Any, name: str) -> float:
    number = _finite_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative: {value!r}")
    return number


def _signed_log1p(value: Any) -> float:
    number = _finite_number(value, "value")
    return math.copysign(math.log1p(abs(number)), number) if number else 0.0


def _as_tuple(value: Any, name: str) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple")
    return tuple(value)


def _int_map(value: Any, name: str) -> dict[int, Any]:
    if not value:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    result: dict[int, Any] = {}
    for key, item in value.items():
        result[_int_value(key, f"{name} key")] = item
    return result


def _tile(tile_id: int):
    normalized = _int_value(tile_id, "tile id")
    if not 0 <= normalized < len(TILES):
        raise ValueError(f"tile id outside catalog: {tile_id}")
    return TILES[normalized]


def _validate_tile(tile) -> None:
    if tile.kind not in TILE_KINDS:
        raise ValueError(f"unknown tile kind: {tile.kind!r}")
    if tile.kind in {"building", "animal", "knowledge"} and tile.subtype not in _SUBTYPE_INDEX:
        raise ValueError(f"unknown {tile.kind} subtype: {tile.subtype!r}")


def _tile_sort_key(tile_id: int) -> tuple[int, int, int, bool]:
    tile = _tile(tile_id)
    _validate_tile(tile)
    return (
        _KIND_INDEX[tile.kind],
        _SUBTYPE_INDEX.get(tile.subtype, len(_SUBTYPE_INDEX)),
        tile.count,
        tile.black,
    )


def _sorted_tile_ids(tile_ids: Sequence[Any], name: str) -> tuple[int, ...]:
    normalized = []
    for value in tile_ids:
        tile = _tile(_int_value(value, name))
        _validate_tile(tile)
        normalized.append(tile.id)
    return tuple(sorted(normalized, key=_tile_sort_key))


@cache
def _tile_semantics_cached(tile_id: int) -> tuple[float, ...]:
    if tile_id < 0:
        return (0.0,) * TILE_SEMANTIC_SIZE
    tile = _tile(tile_id)
    _validate_tile(tile)
    result = _one_hot(tile.kind, TILE_KINDS)
    result.extend(_one_hot(tile.subtype, TILE_SUBTYPES))
    result.append(tile.count / 4.0)
    result.append(1.0 if tile.black else 0.0)
    return tuple(result)


def _tile_semantics(tile_id: int | None) -> tuple[float, ...]:
    if tile_id is None:
        return (0.0,) * TILE_SEMANTIC_SIZE
    normalized = _int_value(tile_id, "tile id")
    return _tile_semantics_cached(normalized)


def _append_tile_signature_counts(
    result: list[float], tile_ids: Sequence[Any], name: str = "tile",
) -> None:
    counts = [0] * TILE_SIGNATURE_COUNT
    for value in tile_ids:
        tile = _tile(_int_value(value, name))
        _validate_tile(tile)
        signature = (tile.kind, tile.subtype, tile.count, tile.black)
        counts[_TILE_SIGNATURE_INDEX[signature]] += 1
    result.extend(math.log1p(count) for count in counts)


@dataclass(frozen=True)
class _BoardLayout:
    board: Board
    coords: tuple[tuple[int, int], ...]
    region_members: tuple[tuple[int, ...], ...]
    kind_members: tuple[tuple[int, ...], ...]


@cache
def _board_layout(board_id: int) -> _BoardLayout:
    board = BOARDS.get(board_id)
    if board is None:
        raise ValueError(f"unknown board id: {board_id}")
    if len(board.spaces) > MAX_SPACES:
        raise ValueError(
            f"board {board_id} has {len(board.spaces)} spaces; encoding supports {MAX_SPACES}"
        )
    if len(_SPACE_COORDS) < len(board.spaces):
        raise ValueError(f"board {board_id} is missing canonical space coordinates")

    by_region: dict[int, list[int]] = {}
    by_kind: dict[str, list[int]] = {kind: [] for kind in SPACE_KINDS}
    for space in board.spaces:
        by_region.setdefault(space.region, []).append(space.id)
        by_kind.setdefault(space.kind, []).append(space.id)
    coords = tuple(
        (int(_SPACE_COORDS[index][0]), int(_SPACE_COORDS[index][1]))
        for index in range(len(board.spaces))
    )
    return _BoardLayout(
        board=board,
        coords=coords,
        region_members=tuple(tuple(by_region[space.region]) for space in board.spaces),
        kind_members=tuple(tuple(by_kind.get(space.kind, ())) for space in board.spaces),
    )


@cache
def _space_static_features(board_id: int, space_id: int) -> tuple[float, ...]:
    layout = _board_layout(board_id)
    if not 0 <= space_id < len(layout.board.spaces):
        return (0.0,) * STATIC_SPACE_FEATURE_SIZE
    space = layout.board.spaces[space_id]
    if space.kind not in SPACE_KINDS:
        raise ValueError(f"unknown space kind: {space.kind!r}")
    if space.number not in range(1, 7):
        raise ValueError(f"space number outside 1..6: {space.number}")
    if space.region not in REGION_IDS:
        raise ValueError(f"space region outside encoding range: {space.region}")
    if not 0 <= space.id < MAX_SPACES:
        raise ValueError(f"space id outside 0..{MAX_SPACES - 1}: {space.id}")
    x, y = layout.coords[space_id]
    result = _one_hot(space.kind, SPACE_KINDS)
    result.extend(_one_hot(space.number, range(1, 7)))
    result.append(space.number / 6.0)
    result.append(len(layout.region_members[space_id]) / 8.0)
    result.append(len(space.neighbors) / 6.0)
    result.append(x / 6.0)
    result.append(y / 6.0)
    return tuple(result)


def _relative(player: int, viewer: int) -> int:
    return 0 if int(player) == viewer else 1


def _order_values(value: Any, name: str) -> tuple[int, int]:
    raw = _as_tuple(value, name)
    if len(raw) != 2:
        raise ValueError(f"{name} must contain both player seats")
    values = tuple(_int_value(player, name) for player in raw)
    if set(values) != {0, 1}:
        raise ValueError(f"{name} must contain both player seats")
    return values  # type: ignore[return-value]


def _append_relative_order(
    result: list[float], order: Sequence[int], viewer: int, *, name: str,
) -> None:
    values = tuple(_int_value(player, name) for player in order)
    if len(values) != 2 or set(values) != {0, 1}:
        raise ValueError(f"{name} must contain both player seats")
    for player in values:
        result.extend(_one_hot(_relative(player, viewer), (0, 1)))


@dataclass(frozen=True)
class _PlayerInfo:
    board_id: int
    estate: dict[int, int]
    storage: tuple[int, ...]
    goods: dict[int, float]
    sold_goods: dict[int, float]
    bonus_tiles: dict[str, str | None]
    workers: float
    silver: float
    points: float
    knowledge: frozenset[int]


def _parse_goods_map(value: Any, name: str) -> dict[int, float]:
    raw = _int_map(value, name)
    if not set(raw) <= set(GOODS):
        raise ValueError(
            f"{name} contains unknown goods types: {sorted(set(raw) - set(GOODS))}"
        )
    return {
        color: _nonnegative_number(count, f"{name}[{color}]")
        for color, count in raw.items()
    }


def _parse_player(raw: Any) -> _PlayerInfo:
    if not isinstance(raw, Mapping):
        raise ValueError("observation players must be mappings")
    board_id = _int_value(raw.get("board_id", 0), "player board_id")
    if board_id not in BOARD_IDS:
        raise ValueError(f"board id outside encoding range: {board_id}")

    estate_raw = _int_map(raw.get("estate", {}), "estate")
    estate: dict[int, int] = {}
    for space_id, tile_value in estate_raw.items():
        if not 0 <= space_id < MAX_SPACES:
            raise ValueError(f"estate contains spaces outside 0..{MAX_SPACES - 1}")
        tile = _tile(_int_value(tile_value, "estate tile"))
        _validate_tile(tile)
        estate[space_id] = tile.id

    storage_raw = _as_tuple(raw.get("storage", ()), "player storage")
    if len(storage_raw) > MAX_STORAGE:
        raise ValueError(
            f"player storage has {len(storage_raw)} tiles; current game limit is {MAX_STORAGE}"
        )
    storage = _sorted_tile_ids(storage_raw, "player storage tile")

    goods = _parse_goods_map(raw.get("goods", {}), "goods")
    sold_goods = _parse_goods_map(raw.get("sold_goods", {}), "sold_goods")

    bonus_raw = raw.get("bonus_tiles", {})
    if bonus_raw is None:
        bonus_raw = {}
    if not isinstance(bonus_raw, Mapping):
        raise ValueError("bonus_tiles must be a mapping")
    bonus_tiles: dict[str, str | None] = {}
    for kind in TILE_KINDS:
        size = bonus_raw.get(kind) if bonus_raw else None
        if size not in (None, "small", "large"):
            raise ValueError(f"unknown bonus tile size for {kind}: {size!r}")
        bonus_tiles[kind] = size

    knowledge = frozenset(
        int(TILES[tile_id].subtype)
        for tile_id in estate.values()
        if TILES[tile_id].kind == "knowledge"
    )
    return _PlayerInfo(
        board_id=board_id,
        estate=estate,
        storage=storage,
        goods=goods,
        sold_goods=sold_goods,
        bonus_tiles=bonus_tiles,
        workers=_nonnegative_number(raw.get("workers", 0), "workers"),
        silver=_nonnegative_number(raw.get("silver", 0), "silver"),
        points=_nonnegative_number(raw.get("points", 0), "points"),
        knowledge=knowledge,
    )


def _nonnegative_pair(value: Any, name: str) -> tuple[float, float]:
    raw = _as_tuple(value, name)
    if len(raw) != 2:
        raise ValueError(f"{name} must contain two players")
    return (
        _nonnegative_number(raw[0], name),
        _nonnegative_number(raw[1], name),
    )


@dataclass(frozen=True)
class _Context:
    viewer: int
    current_player: int
    phase: int
    round_number: int
    board_id: int
    layout: _BoardLayout
    players: tuple[_PlayerInfo, _PlayerInfo]
    round_order: tuple[int, int]
    turn_pos: int
    dice: tuple[tuple[int, int], tuple[int, int]]
    dice_used: tuple[tuple[bool, bool], tuple[bool, bool]]
    bought: tuple[bool, bool]
    white_die: int | None
    shipping_order: tuple[int, int]
    round_goods: tuple[int, ...]
    supply_counts: dict[str, float]
    bonus_claims: dict[str, tuple[int, ...]]
    pending: tuple[str, ...]
    depots: dict[int, tuple[int, ...]]
    black_depot: tuple[int, ...]
    goods_depots: dict[int, dict[int, float]]
    discarded_tiles: tuple[int, ...]
    ship_positions: tuple[float, float]
    ship_levels: tuple[float, float]
    adjacent_empty: tuple[tuple[int, ...], tuple[int, ...]]


def _parse_context(observation: Mapping[str, Any]) -> _Context:
    if not isinstance(observation, Mapping):
        raise ValueError("observation must be a mapping")
    viewer = _int_value(
        observation.get("viewer", observation.get("current_player", 0)), "viewer",
    )
    if viewer not in (0, 1):
        raise ValueError(f"viewer must be 0 or 1: {viewer}")
    players_raw = observation.get("players")
    if not isinstance(players_raw, (list, tuple)) or len(players_raw) != 2:
        raise ValueError("observation must contain exactly two players")
    players = (_parse_player(players_raw[0]), _parse_player(players_raw[1]))

    board_id = players[viewer].board_id
    if board_id not in BOARDS:
        raise ValueError(f"unknown board id: {board_id}")
    layout = _board_layout(board_id)

    phase = _int_value(observation.get("phase", 0), "phase")
    round_number = _int_value(observation.get("round", 0), "round")
    if not 0 <= phase <= 5:
        raise ValueError(f"phase outside current game range: {phase}")
    if not 0 <= round_number <= 5:
        raise ValueError(f"round outside current game range: {round_number}")

    current_player = _int_value(observation.get("current_player", viewer), "current_player")
    if current_player not in (0, 1):
        raise ValueError(f"current_player must be 0 or 1: {current_player}")
    round_order = _order_values(observation.get("round_order", ()), "round_order")

    turn_pos = _int_value(observation.get("turn_pos", 0), "turn_pos")
    if not 0 <= turn_pos <= 1:
        raise ValueError(f"turn_pos outside current game range: {turn_pos}")

    dice_raw = observation.get("dice", [[0, 0], [0, 0]])
    dice_rows = _as_tuple(dice_raw, "dice")
    if len(dice_rows) != 2:
        raise ValueError("dice and dice_used must contain two players")
    dice: list[tuple[int, int]] = []
    for row_raw in dice_rows:
        row = _as_tuple(row_raw, "each player dice")
        if len(row) != 2:
            raise ValueError("each player must have exactly two dice slots")
        faces = tuple(_int_value(value, "die face") for value in row)
        if any(not 0 <= face <= 6 for face in faces):
            raise ValueError(f"die face outside 0..6: {faces}")
        dice.append(faces)  # type: ignore[arg-type]

    dice_used_raw = observation.get("dice_used", [[False, False], [False, False]])
    used_rows = _as_tuple(dice_used_raw, "dice_used")
    if len(used_rows) != 2:
        raise ValueError("dice and dice_used must contain two players")
    dice_used: list[tuple[bool, bool]] = []
    for row_raw in used_rows:
        row = _as_tuple(row_raw, "each player dice_used")
        if len(row) != 2:
            raise ValueError("each player must have exactly two dice slots")
        dice_used.append((bool(row[0]), bool(row[1])))

    bought_raw = _as_tuple(observation.get("bought", [False, False]), "bought")
    if len(bought_raw) != 2:
        raise ValueError("bought flags must contain two players")
    bought = (bool(bought_raw[0]), bool(bought_raw[1]))

    white_raw = observation.get("white_die")
    if white_raw is None:
        white_die = None
    else:
        white_die = _int_value(white_raw, "white_die")
        if not 0 <= white_die <= 6:
            raise ValueError(f"white die outside 0..6: {white_die}")
    shipping_order = _order_values(
        observation.get("shipping_order", ()), "shipping_order",
    )

    round_goods_raw = _as_tuple(observation.get("round_goods", ()), "round_goods")
    if len(round_goods_raw) > MAX_ROUND_GOODS:
        raise ValueError(
            f"round_goods has {len(round_goods_raw)} entries; current game limit is {MAX_ROUND_GOODS}"
        )
    round_goods = tuple(_int_value(value, "round_goods") for value in round_goods_raw)
    if any(goods not in (0, *GOODS) for goods in round_goods):
        raise ValueError(f"round goods outside 1..6: {round_goods}")

    supply_raw = observation.get("supply_counts", {})
    if not isinstance(supply_raw, Mapping):
        raise ValueError("supply_counts must be a mapping")
    supply_counts = {
        key: _finite_number(supply_raw.get(key, 0), f"supply_counts[{key}]")
        for key in (*TILE_KINDS, "black", "goods")
    }

    bonus_raw = observation.get("bonus_claims", {})
    if bonus_raw is None:
        bonus_raw = {}
    if not isinstance(bonus_raw, Mapping):
        raise ValueError("bonus_claims must be a mapping")
    bonus_claims: dict[str, tuple[int, ...]] = {}
    for kind in TILE_KINDS:
        owners_raw = _as_tuple(bonus_raw.get(kind, ()), f"bonus_claims[{kind!r}]")
        owners = tuple(_int_value(owner, "bonus claim owner") for owner in owners_raw)
        if len(owners) > 2 or any(owner not in (0, 1) for owner in owners):
            raise ValueError(f"bonus claim contains invalid player: {owners!r}")
        bonus_claims[kind] = owners

    pending_raw = _as_tuple(observation.get("pending", ()), "pending")
    if len(pending_raw) > MAX_PENDING:
        raise ValueError(
            f"pending stack has {len(pending_raw)} entries; encoding supports {MAX_PENDING}"
        )
    pending: list[str] = []
    for entry_raw in pending_raw:
        if not isinstance(entry_raw, Mapping):
            raise ValueError("pending entries must be mappings")
        kind = entry_raw.get("kind")
        if kind not in PENDING_KINDS:
            raise ValueError(f"unknown pending kind: {kind!r}")
        if entry_raw.get("data"):
            raise ValueError(f"unexpected pending payload for {kind!r}")
        pending.append(kind)

    depots_raw = _int_map(observation.get("depots", {}), "depots")
    if not set(depots_raw) <= set(DEPOTS):
        raise ValueError(
            f"depots contain unknown depot numbers: {sorted(set(depots_raw) - set(DEPOTS))}"
        )
    depots: dict[int, tuple[int, ...]] = {}
    for depot in DEPOTS:
        raw = _as_tuple(depots_raw.get(depot, ()), f"depot {depot}")
        if len(raw) > MAX_DEPOT_TILES:
            raise ValueError(
                f"depot {depot} has {len(raw)} tiles; current game limit is {MAX_DEPOT_TILES}"
            )
        depots[depot] = _sorted_tile_ids(raw, f"depot {depot} tile")

    black_raw = _as_tuple(observation.get("black_depot", ()), "black_depot")
    if len(black_raw) > MAX_BLACK_TILES:
        raise ValueError(
            f"black depot has {len(black_raw)} tiles; current game limit is {MAX_BLACK_TILES}"
        )
    black_depot = _sorted_tile_ids(black_raw, "black depot tile")

    goods_depots_raw = _int_map(observation.get("goods_depots", {}), "goods_depots")
    if not set(goods_depots_raw) <= set(DEPOTS):
        raise ValueError(
            "goods_depots contain unknown depot numbers: "
            f"{sorted(set(goods_depots_raw) - set(DEPOTS))}"
        )
    goods_depots: dict[int, dict[int, float]] = {}
    for depot in DEPOTS:
        counts: dict[int, float] = {}
        for value in _as_tuple(goods_depots_raw.get(depot, ()), f"goods depot {depot}"):
            color = _int_value(value, "goods depot color")
            if color not in GOODS:
                raise ValueError(f"goods depot contains invalid goods type: {color}")
            counts[color] = counts.get(color, 0.0) + 1.0
        goods_depots[depot] = counts

    discarded: list[int] = []
    for value in _as_tuple(observation.get("discarded_tiles", ()), "discarded_tiles"):
        tile = _tile(_int_value(value, "discarded tile"))
        _validate_tile(tile)
        discarded.append(tile.id)

    ship_positions = _nonnegative_pair(
        observation.get("ship_positions", [0, 0]), "ship_positions",
    )
    ship_levels = _nonnegative_pair(
        observation.get("ship_levels", [0, 0]), "ship_levels",
    )

    adjacent_empty = tuple(
        tuple(
            space.id
            for space in layout.board.spaces
            if space.id not in player.estate
            and any(neighbor in player.estate for neighbor in space.neighbors)
        )
        for player in players
    )

    return _Context(
        viewer=viewer,
        current_player=current_player,
        phase=phase,
        round_number=round_number,
        board_id=board_id,
        layout=layout,
        players=players,
        round_order=round_order,
        turn_pos=turn_pos,
        dice=(dice[0], dice[1]),
        dice_used=(dice_used[0], dice_used[1]),
        bought=bought,
        white_die=white_die,
        shipping_order=shipping_order,
        round_goods=round_goods,
        supply_counts=supply_counts,
        bonus_claims=bonus_claims,
        pending=tuple(pending),
        depots=depots,
        black_depot=black_depot,
        goods_depots=goods_depots,
        discarded_tiles=tuple(discarded),
        ship_positions=ship_positions,
        ship_levels=ship_levels,
        adjacent_empty=(adjacent_empty[0], adjacent_empty[1]),
    )


def _unused_dice(context: _Context, player_index: int) -> tuple[int, ...]:
    if context.phase == 0:
        return ()
    faces = []
    for slot, face in enumerate(context.dice[player_index]):
        if not context.dice_used[player_index][slot] and 1 <= face <= 6:
            faces.append(face)
    return tuple(faces)


def _die_affordability(
    context: _Context,
    player_index: int,
    target: int,
    *,
    free_step: bool,
) -> tuple[float, float | None]:
    faces = _unused_dice(context, player_index)
    if not faces:
        return 0.0, None
    player = context.players[player_index]
    step = rules.worker_adjustment_step(player.knowledge)
    costs = [
        rules.minimum_workers(face, target, free_step=free_step, per_worker=step)
        for face in faces
    ]
    min_cost = min(costs)
    return (1.0 if min_cost <= player.workers else 0.0), float(min_cost)


def _space_placement_capacity(
    context: _Context,
    player_index: int,
    space,
    occupied: bool,
) -> tuple[float, float]:
    if context.phase == 0 or occupied:
        return 0.0, 0.0
    faces = _unused_dice(context, player_index)
    if not faces:
        return 0.0, 0.0
    player = context.players[player_index]
    free_step = rules.placement_free_step(space.kind, player.knowledge)
    step = rules.worker_adjustment_step(player.knowledge)
    min_cost = min(
        rules.minimum_workers(
            face, space.number, free_step=free_step, per_worker=step,
        )
        for face in faces
    )
    return (1.0 if min_cost <= player.workers else 0.0), float(min_cost)


def _collectable_goods_count(
    goods: Mapping[int, float], present: Mapping[int, float],
) -> float:
    existing = rules.goods_types(goods)
    free_slots = max(0, MAX_STORAGE - len(existing))
    forced = sum(count for color, count in present.items() if color in existing)
    new_counts = sorted(
        (count for color, count in present.items() if color not in existing),
        reverse=True,
    )
    return float(forced + sum(new_counts[:free_slots]))


def _append_global_state(result: list[float], context: _Context) -> None:
    viewer = context.viewer
    result.extend(_one_hot(context.board_id, BOARD_IDS))

    result.extend(_one_hot(context.phase, range(6)))
    result.append(context.phase / 5.0)
    result.extend(_one_hot(context.round_number, range(6)))
    result.append(context.round_number / 5.0)

    result.extend(_one_hot(_relative(context.current_player, viewer), (0, 1)))
    _append_relative_order(result, context.round_order, viewer, name="round_order")
    result.extend(_one_hot(context.turn_pos, (0, 1)))
    result.append(context.turn_pos / 1.0)

    white_value = 0 if context.white_die is None else context.white_die
    result.extend(_one_hot(white_value, range(7)))
    result.append(0.0 if context.white_die is None else 1.0)

    _append_relative_order(
        result, context.shipping_order, viewer, name="shipping_order",
    )

    for index in range(MAX_ROUND_GOODS):
        goods = context.round_goods[index] if index < len(context.round_goods) else 0
        result.extend(_one_hot(goods, range(7)))
    result.append(len(context.round_goods) / MAX_ROUND_GOODS)

    for key in (*TILE_KINDS, "black", "goods"):
        result.append(_signed_log1p(context.supply_counts[key]))

    for kind in TILE_KINDS:
        owners = context.bonus_claims[kind]
        ranks = [1 + _relative(owner, viewer) for owner in owners]
        for owner in (ranks + [0, 0])[:2]:
            result.extend(_one_hot(owner, (0, 1, 2)))

    for index in range(MAX_PENDING):
        if index < len(context.pending):
            result.extend(_one_hot(context.pending[index], PENDING_KINDS))
        else:
            result.extend([0.0] * PENDING_FEATURE_SIZE)

    _append_tile_signature_counts(result, context.discarded_tiles, "discarded tile")


def _append_player_state(
    result: list[float], context: _Context, player_index: int,
) -> None:
    player = context.players[player_index]
    other = context.players[1 - player_index]

    result.append(math.log1p(player.workers))
    result.append(math.log1p(player.silver))
    result.append(math.log1p(player.points))
    result.append((player.points - other.points) / 100.0)
    result.append(len(player.estate) / MAX_SPACES)
    result.append(len(player.storage) / MAX_STORAGE)
    result.append(math.log1p(context.ship_positions[player_index]))
    result.append(math.log1p(context.ship_levels[player_index]))
    result.append(1.0 if context.bought[player_index] else 0.0)

    for slot in (0, 1):
        face = context.dice[player_index][slot]
        result.extend(_one_hot(face, range(7)))
        result.append(face / 6.0)
        result.append(1.0 if context.dice_used[player_index][slot] else 0.0)

    for color in GOODS:
        result.append(math.log1p(player.goods.get(color, 0.0)))
    result.append(math.log1p(sum(player.goods.values())))
    result.append(len(rules.goods_types(player.goods)) / 3.0)

    for color in GOODS:
        result.append(math.log1p(player.sold_goods.get(color, 0.0)))
    result.append(math.log1p(sum(player.sold_goods.values())))
    result.append(len(rules.goods_types(player.sold_goods)) / 6.0)

    for kind in TILE_KINDS:
        size = player.bonus_tiles.get(kind)
        result.extend((float(size is None), float(size == "small"), float(size == "large")))

    for subtype in range(1, 27):
        result.append(1.0 if subtype in player.knowledge else 0.0)

    building_counts: Counter[str] = Counter()
    animal_types: set[str] = set()
    mine_count = 0
    for tile_id in player.estate.values():
        tile = TILES[tile_id]
        if tile.kind == "building":
            building_counts[tile.subtype] += 1
        elif tile.kind == "animal":
            animal_types.add(tile.subtype)
        elif tile.kind == "mine":
            mine_count += 1
    for subtype in BUILDING_SUBTYPES:
        result.append(building_counts.get(subtype, 0) / 4.0)
    for subtype in ANIMAL_SUBTYPES:
        result.append(1.0 if subtype in animal_types else 0.0)
    result.append(mine_count / 4.0)


def _append_space_state(result: list[float], context: _Context, space_id: int) -> None:
    layout = context.layout
    result.extend(_space_static_features(context.board_id, space_id))
    if space_id >= len(layout.board.spaces):
        result.extend([0.0] * (2 * SPACE_PLAYER_FEATURE_SIZE))
        return

    space = layout.board.spaces[space_id]
    region_ids = layout.region_members[space_id]
    region_size = len(region_ids)
    for player_index in (context.viewer, 1 - context.viewer):
        player = context.players[player_index]
        estate = player.estate
        tile_id = estate.get(space_id)
        occupied = tile_id is not None
        result.append(1.0 if occupied else 0.0)
        result.extend(_tile_semantics(tile_id))
        result.append(
            1.0 if (not occupied and any(neighbor in estate for neighbor in space.neighbors)) else 0.0
        )
        remaining = sum(1 for member in region_ids if member not in estate)
        result.append(remaining / region_size if region_size else 0.0)
        result.append(1.0 if remaining == 0 else 0.0)
        can_place, min_cost = _space_placement_capacity(
            context, player_index, space, occupied,
        )
        result.append(can_place)
        result.append(min_cost / 3.0)


def _append_depot_state(result: list[float], context: _Context, depot: int) -> None:
    result.extend(_one_hot(depot, DEPOTS))
    result.append(depot / 6.0)

    tile_ids = context.depots.get(depot, ())
    for slot in range(MAX_DEPOT_TILES):
        if slot < len(tile_ids):
            result.append(1.0)
            result.extend(_tile_semantics(tile_ids[slot]))
        else:
            result.append(0.0)
            result.extend([0.0] * TILE_SEMANTIC_SIZE)

    present_counts = context.goods_depots.get(depot, {})
    for color in GOODS:
        result.append(math.log1p(present_counts.get(color, 0.0)))
    result.append(math.log1p(sum(present_counts.values())))
    for player_index in (context.viewer, 1 - context.viewer):
        result.append(_collectable_goods_count(
            context.players[player_index].goods, present_counts,
        ))

    has_tiles = bool(tile_ids)
    for player_index in (context.viewer, 1 - context.viewer):
        player = context.players[player_index]
        can_afford, min_cost = _die_affordability(
            context, player_index, depot,
            free_step=rules.take_free_step(player.knowledge),
        )
        result.append(can_afford if has_tiles else 0.0)
        result.append(0.0 if min_cost is None else min_cost / 3.0)

    for player_index in (context.viewer, 1 - context.viewer):
        player = context.players[player_index]
        can_afford, min_cost = _die_affordability(
            context, player_index, depot, free_step=False,
        )
        held = player.goods.get(depot, 0.0)
        result.append(can_afford)
        result.append(0.0 if min_cost is None else min_cost / 3.0)
        result.append(1.0 if held > 0 else 0.0)
        result.append(math.log1p(held))

    for player_index in (context.viewer, 1 - context.viewer):
        adjacent = context.adjacent_empty[player_index]
        count = sum(
            1 for space_id in adjacent
            if context.layout.board.spaces[space_id].number == depot
        )
        result.append(count / 6.0)


def _can_buy(context: _Context, player_index: int, present: bool) -> float:
    if not present or context.phase == 0:
        return 0.0
    player = context.players[player_index]
    return 1.0 if (not context.bought[player_index] and player.silver >= 2.0) else 0.0


def _append_tile_slot(
    result: list[float],
    tile_id: int | None,
    *,
    is_black: bool,
    is_self_storage: bool,
    is_opp_storage: bool,
    relation: Sequence[float],
) -> None:
    result.append(1.0 if tile_id is not None else 0.0)
    result.extend(_tile_semantics(tile_id))
    result.extend((
        1.0 if is_black else 0.0,
        1.0 if is_self_storage else 0.0,
        1.0 if is_opp_storage else 0.0,
    ))
    result.extend(relation)


def _append_black_depot_state(result: list[float], context: _Context) -> None:
    tiles = context.black_depot
    for slot in range(MAX_BLACK_TILES):
        tile_id = tiles[slot] if slot < len(tiles) else None
        if tile_id is None:
            relation = [0.0, 0.0, 0.0, 0.0]
        else:
            tile = TILES[tile_id]
            self_adjacent = sum(
                1 for space_id in context.adjacent_empty[context.viewer]
                if context.layout.board.spaces[space_id].kind == tile.kind
            ) / 6.0
            opponent_index = 1 - context.viewer
            opponent_adjacent = sum(
                1 for space_id in context.adjacent_empty[opponent_index]
                if context.layout.board.spaces[space_id].kind == tile.kind
            ) / 6.0
            relation = [
                _can_buy(context, context.viewer, True),
                _can_buy(context, opponent_index, True),
                self_adjacent,
                opponent_adjacent,
            ]
        _append_tile_slot(
            result,
            tile_id,
            is_black=True,
            is_self_storage=False,
            is_opp_storage=False,
            relation=relation,
        )


def _storage_place_capacity(
    context: _Context, owner: int, tile_id: int,
) -> tuple[float, float | None]:
    if context.phase == 0:
        return 0.0, None
    faces = _unused_dice(context, owner)
    if not faces:
        return 0.0, None
    player = context.players[owner]
    tile = TILES[tile_id]
    free_step = rules.placement_free_step(tile.kind, player.knowledge)
    step = rules.worker_adjustment_step(player.knowledge)
    best_cost: int | None = None
    can_place = False
    for space_id in context.adjacent_empty[owner]:
        space = context.layout.board.spaces[space_id]
        if space.kind != tile.kind:
            continue
        if tile.kind == "building" and 1 not in player.knowledge:
            duplicate = any(
                other_space_id < len(context.layout.board.spaces)
                and context.layout.board.spaces[other_space_id].region == space.region
                and TILES[other_tile_id].kind == "building"
                and TILES[other_tile_id].subtype == tile.subtype
                for other_space_id, other_tile_id in player.estate.items()
            )
            if duplicate:
                continue
        space_cost = min(
            rules.minimum_workers(
                face, space.number, free_step=free_step, per_worker=step,
            )
            for face in faces
        )
        best_cost = space_cost if best_cost is None else min(best_cost, space_cost)
        if space_cost <= player.workers:
            can_place = True
    return (1.0 if can_place else 0.0), (None if best_cost is None else float(best_cost))


def _append_storage_state(result: list[float], context: _Context) -> None:
    for owner in (context.viewer, 1 - context.viewer):
        tiles = context.players[owner].storage
        for slot in range(MAX_STORAGE):
            tile_id = tiles[slot] if slot < len(tiles) else None
            if tile_id is None:
                relation = [0.0, 0.0, 0.0, 0.0]
            else:
                tile = TILES[tile_id]
                matching = sum(
                    1 for space_id in context.adjacent_empty[owner]
                    if context.layout.board.spaces[space_id].kind == tile.kind
                ) / 6.0
                can_place, min_cost = _storage_place_capacity(context, owner, tile_id)
                relation = [
                    can_place,
                    0.0 if min_cost is None else min_cost / 3.0,
                    matching,
                    0.0,
                ]
            _append_tile_slot(
                result,
                tile_id,
                is_black=False,
                is_self_storage=(owner == context.viewer),
                is_opp_storage=(owner != context.viewer),
                relation=relation,
            )


def _encode_state_from_context(context: _Context) -> torch.Tensor:
    result: list[float] = []
    _append_global_state(result, context)
    _append_player_state(result, context, context.viewer)
    _append_player_state(result, context, 1 - context.viewer)
    for space_id in range(MAX_SPACES):
        _append_space_state(result, context, space_id)
    for depot in DEPOTS:
        _append_depot_state(result, context, depot)
    _append_black_depot_state(result, context)
    _append_storage_state(result, context)

    if len(result) != STATE_SIZE:
        raise RuntimeError(f"state encoder produced {len(result)} features, expected {STATE_SIZE}")
    return torch.tensor(result, dtype=torch.float32)


def _numbered_depot(context: _Context, tile_id: int) -> int:
    for depot in DEPOTS:
        if tile_id in context.depots.get(depot, ()):
            return depot
    return 0


def _tile_locations(
    context: _Context, tile_id: int,
) -> tuple[int, bool, bool, bool, bool, bool]:
    numbered_depot = _numbered_depot(context, tile_id)
    black = tile_id in context.black_depot
    viewer = context.viewer
    in_self_storage = tile_id in context.players[viewer].storage
    in_opp_storage = tile_id in context.players[1 - viewer].storage
    in_self_estate = tile_id in context.players[viewer].estate.values()
    in_opp_estate = tile_id in context.players[1 - viewer].estate.values()
    return (
        numbered_depot, black, in_self_storage, in_opp_storage,
        in_self_estate, in_opp_estate,
    )


def _action_worker_cost(
    context: _Context, action: Action, face: int, action_layout: _BoardLayout,
) -> float:
    if action.die < 0 or action.kind not in {"take", "place", "sell"}:
        return 0.0
    player = context.players[context.current_player]
    knowledge = player.knowledge
    step = rules.worker_adjustment_step(knowledge)
    if action.kind == "take":
        tile_id = _int_value(action.tile, "action tile")
        depot = _numbered_depot(context, tile_id)
        if depot == 0:
            return 0.0
        free_step = rules.take_free_step(knowledge)
        return float(rules.minimum_workers(
            face, depot, free_step=free_step, per_worker=step,
        ))
    if action.kind == "place":
        tile_id = _int_value(action.tile, "action tile")
        if tile_id < 0:
            return 0.0
        tile = _tile(tile_id)
        _validate_tile(tile)
        space_id = _int_value(action.space, "action space")
        if not 0 <= space_id < len(action_layout.board.spaces):
            return 0.0
        target = action_layout.board.spaces[space_id].number
        free_step = rules.placement_free_step(tile.kind, knowledge)
        return float(rules.minimum_workers(
            face, target, free_step=free_step, per_worker=step,
        ))
    if not action.goods:
        return 0.0
    color = _int_value(action.goods[0], "action goods")
    if color not in GOODS:
        return 0.0
    return float(rules.minimum_workers(face, color, free_step=False, per_worker=step))


def _encode_action_from_context(context: _Context, action: Action) -> list[float]:
    if action.kind not in ACTION_KINDS:
        raise ValueError(f"unknown action kind: {action.kind!r}")

    die_slot = _int_value(action.die, "action die")
    if die_slot not in (-1, 0, 1):
        raise ValueError(f"action die slot outside -1, 0, 1: {action.die}")
    tile_id = _int_value(action.tile, "action tile")
    if tile_id < -1:
        raise ValueError(f"action tile outside -1 and catalog: {action.tile}")
    space_id = _int_value(action.space, "action space")
    if space_id < -1:
        raise ValueError(f"action space outside -1 and board: {action.space}")
    discard_id = _int_value(action.discard, "action discard")
    if discard_id < -1:
        raise ValueError(f"action discard outside -1 and catalog: {action.discard}")
    action_depot = _int_value(action.depot, "action depot")
    if action_depot not in (-1, *DEPOTS):
        raise ValueError(f"action depot outside -1 and 1..6: {action.depot}")

    viewer = context.viewer
    current_player = context.current_player
    action_layout = _board_layout(context.players[current_player].board_id)
    result = _one_hot(action.kind, ACTION_KINDS)

    result.extend(_one_hot(die_slot, (-1, 0, 1)))
    if die_slot >= 0:
        face = context.dice[current_player][die_slot]
        used = context.dice_used[current_player][die_slot]
    else:
        face = 0
        used = False
    if not 0 <= face <= 6:
        raise ValueError(f"die face outside 0..6: {face}")
    result.extend(_one_hot(face, range(7)))
    result.append(face / 6.0)
    result.append(1.0 if used else 0.0)
    result.append(1.0 if die_slot < 0 else (0.0 if used else 1.0))
    worker_cost = _action_worker_cost(context, action, face, action_layout)
    result.append(worker_cost / 3.0)

    result.append(1.0 if tile_id >= 0 else 0.0)
    result.extend(_tile_semantics(tile_id if tile_id >= 0 else None))
    if tile_id >= 0:
        (
            numbered_depot, black, in_self_storage, in_opp_storage,
            in_self_estate, in_opp_estate,
        ) = _tile_locations(context, tile_id)
    else:
        numbered_depot, black = 0, False
        in_self_storage = in_opp_storage = in_self_estate = in_opp_estate = False
    result.extend(_one_hot(numbered_depot, range(7)))
    result.append(1.0 if black else 0.0)
    result.append(1.0 if in_self_storage else 0.0)
    result.append(1.0 if in_opp_storage else 0.0)
    result.append(1.0 if in_self_estate else 0.0)
    result.append(1.0 if in_opp_estate else 0.0)

    result.append(1.0 if space_id >= 0 else 0.0)
    if space_id >= 0:
        if space_id >= len(action_layout.board.spaces):
            raise ValueError(f"space outside board: {space_id}")
        space = action_layout.board.spaces[space_id]
        result.extend(_space_static_features(action_layout.board.id, space_id))

        self_estate = context.players[viewer].estate
        opponent_estate = context.players[1 - viewer].estate
        occupied = space_id in self_estate
        result.append(1.0 if occupied else 0.0)
        result.append(1.0 if space_id in opponent_estate else 0.0)
        result.append(
            sum(1 for neighbor in space.neighbors if neighbor in self_estate) / 6.0
        )
        result.append(
            sum(1 for neighbor in space.neighbors if neighbor in opponent_estate) / 6.0
        )
        region_ids = action_layout.region_members[space_id]
        result.append(
            1.0 if (
                action.kind == "place"
                and not occupied
                and all(member == space_id or member in self_estate for member in region_ids)
            ) else 0.0
        )
        kind_ids = action_layout.kind_members[space_id]
        claims = context.bonus_claims.get(space.kind, ())
        result.append(
            1.0 if (
                action.kind == "place"
                and not occupied
                and viewer not in claims
                and len(claims) < 2
                and all(member == space_id or member in self_estate for member in kind_ids)
            ) else 0.0
        )
    else:
        result.extend([0.0] * (ACTION_SPACE_FEATURE_SIZE - 1))

    result.append(1.0 if discard_id >= 0 else 0.0)
    result.extend(_tile_semantics(discard_id if discard_id >= 0 else None))
    if discard_id >= 0:
        result.append(1.0 if discard_id in context.players[viewer].storage else 0.0)
        result.append(1.0 if discard_id in context.players[1 - viewer].storage else 0.0)
    else:
        result.extend((0.0, 0.0))

    goods = tuple(
        _int_value(color, "action goods")
        for color in _as_tuple(action.goods, "action goods")
    )
    if any(color not in GOODS for color in goods):
        raise ValueError(f"action goods outside 1..6: {goods!r}")
    result.extend(1.0 if color in goods else 0.0 for color in GOODS)
    result.append(len(goods) / 3.0)

    depots = tuple(
        _int_value(depot, "action depots")
        for depot in _as_tuple(action.depots, "action depots")
    )
    if any(depot not in DEPOTS for depot in depots):
        raise ValueError(f"action depots outside 1..6: {depots!r}")
    result.extend(1.0 if depot in depots else 0.0 for depot in DEPOTS)
    result.append(len(depots) / 6.0)

    result.extend(_one_hot(action_depot, (-1, *DEPOTS)))

    if len(result) != ACTION_FEATURE_SIZE:
        raise RuntimeError(
            f"action encoder produced {len(result)} features, expected {ACTION_FEATURE_SIZE}"
        )
    return result


def encode(observation: dict[str, Any], actions: tuple[Action, ...]) -> EncodedDecision:
    """Encode one public observation and its ordered legal candidates.

    The returned tensors are detached CPU ``float32`` values.  Candidate order is
    preserved but never used as an action identity.
    """

    context = _parse_context(observation)
    state = _encode_state_from_context(context)
    action_rows = [_encode_action_from_context(context, action) for action in actions]
    if action_rows:
        action_tensor = torch.tensor(action_rows, dtype=torch.float32)
    else:
        action_tensor = torch.empty((0, ACTION_FEATURE_SIZE), dtype=torch.float32)
    return EncodedDecision(state=state, actions=action_tensor)


def batch_decisions(
    decisions: Sequence[EncodedDecision], device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch decisions, right-padding candidates and returning a validity mask."""

    target_device = torch.device(device)
    if not decisions:
        return (
            torch.empty((0, STATE_SIZE), dtype=torch.float32, device=target_device),
            torch.empty((0, 0, ACTION_FEATURE_SIZE), dtype=torch.float32, device=target_device),
            torch.empty((0, 0), dtype=torch.bool, device=target_device),
        )

    reference_state = decisions[0].state.shape
    reference_action = decisions[0].actions.shape[-1] if decisions[0].actions.ndim == 2 else None
    for decision in decisions:
        if decision.state.shape != reference_state:
            raise ValueError("all decisions must use the same state shape")
        if decision.actions.ndim != 2:
            raise ValueError("actions must be a rank-2 tensor")
        if decision.actions.shape[-1] != reference_action:
            raise ValueError("all decisions must use the same action feature size")

    rows = len(decisions)
    max_actions = max(decision.actions.shape[0] for decision in decisions)
    state_shape = (rows, *reference_state)
    action_shape = (rows, max_actions, reference_action)
    mask_shape = (rows, max_actions)
    packed = None
    if target_device.type == "cuda":
        state_end = rows * decisions[0].state.numel()
        actions_end = state_end + rows * max_actions * reference_action
        packed = torch.zeros(actions_end + rows * max_actions, dtype=torch.float32, pin_memory=True)
        states = packed[:state_end].view(state_shape)
        candidates = packed[state_end:actions_end].view(action_shape)
        valid_mask = packed[actions_end:].view(mask_shape)
    else:
        states = torch.empty(state_shape, dtype=torch.float32)
        candidates = torch.zeros(action_shape, dtype=torch.float32)
        valid_mask = torch.zeros(mask_shape, dtype=torch.bool)
    for row, decision in enumerate(decisions):
        states[row].copy_(decision.state.detach())
        count = decision.actions.shape[0]
        candidates[row, :count].copy_(decision.actions.detach())
        valid_mask[row, :count] = True
    if packed is not None:
        device_batch = packed.to(target_device, non_blocking=True)
        return (
            device_batch[:state_end].view(state_shape),
            device_batch[state_end:actions_end].view(action_shape),
            device_batch[actions_end:].view(mask_shape).bool(),
        )
    return states.to(target_device), candidates.to(target_device), valid_mask.to(target_device)


__all__ = [
    "ACTION_FEATURE_SIZE",
    "BLACK_DEPOT_STATE_SLICE",
    "BLACK_DEPOT_TOKEN_SLICE",
    "BOARD_ID_SLICE",
    "BOARD_IDS",
    "DEPOT_STATE_SLICE",
    "DEPOT_TOKEN_SIZE",
    "DEPOT_TOKEN_SLICE",
    "ENCODING_VERSION",
    "EncodedDecision",
    "GLOBAL_FEATURE_SIZE",
    "GLOBAL_STATE_SLICE",
    "OPPONENT_STORAGE_STATE_SLICE",
    "OPPONENT_STORAGE_TOKEN_SLICE",
    "PLAYER_FEATURE_SIZE",
    "PLAYER_STATE_SLICE",
    "SELF_STORAGE_STATE_SLICE",
    "SELF_STORAGE_TOKEN_SLICE",
    "SPACE_STATE_SLICE",
    "SPACE_TOKEN_SIZE",
    "SPACE_TOKEN_SLICE",
    "STATE_SIZE",
    "TILE_SLOT_SIZE",
    "TILE_SLOT_STATE_SLICE",
    "TILE_SLOT_TOKEN_SLICE",
    "TOKEN_COUNT",
    "batch_decisions",
    "encode",
]
