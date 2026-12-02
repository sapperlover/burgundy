"""Deterministic public-information encoding for Burgundy decisions.

The state vector is a viewer-relative, fixed-width snapshot assembled only from
documented public observation fields.  Candidate actions are encoded from their
semantic fields and current public state; the row index is never used as an
identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import math
from typing import Any, Sequence

import torch

from ..catalog import BLACK_DRAW_COUNT, BOARDS, TILES
from ..model import Action


ENCODING_VERSION = "burgundy-public-v1"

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
SPACE_FEATURE_SIZE = (
    len(SPACE_KINDS) + 6 + len(REGION_IDS) + 1 + 1 + 1 + 1
    + MAX_SPACES + MAX_SPACES
)
BOARD_FEATURE_SIZE = len(BOARD_IDS) + MAX_SPACES * SPACE_FEATURE_SIZE

PENDING_FEATURE_SIZE = len(PENDING_KINDS)

GLOBAL_FEATURE_SIZE = (
    len(range(6)) + 1  # phase
    + len(range(6)) + 1  # round
    + 2  # current player, relative
    + 4  # round order: two relative slots
    + 2 + 1  # turn position
    + 4 * (7 + 1 + 1)  # both players, two dice slots: face, scale, used
    + 2  # bought, relative
    + 7 + 1  # white die, including absence, plus presence
    + 4  # shipping order: two relative slots
    + 4  # both players' ship position and level
    + MAX_ROUND_GOODS * (len(GOODS) + 1) + 1  # ordered phase goods
    + len(DEPOTS) * TILE_SIGNATURE_COUNT
    + TILE_SIGNATURE_COUNT  # black depot
    + TILE_SIGNATURE_COUNT  # discarded tiles
    + len(DEPOTS) * len(GOODS)  # goods depot counts
    + (len(TILE_KINDS) + 2)  # tile and goods supply counts
    + len(TILE_KINDS) * 6  # bonus claims: ordered slots, each none/self/opponent
    + MAX_PENDING * PENDING_FEATURE_SIZE
)

PLAYER_FEATURE_SIZE = (
    len(BOARD_IDS)
    + MAX_SPACES * (1 + TILE_SEMANTIC_SIZE)
    + TILE_SIGNATURE_COUNT + 1
    + len(GOODS) + len(GOODS)
    + len(TILE_KINDS) * 3
    + 6  # workers, silver, points, estate count, goods count, sold count
)

STATE_SIZE = GLOBAL_FEATURE_SIZE + BOARD_FEATURE_SIZE + 2 * PLAYER_FEATURE_SIZE

ACTION_FEATURE_SIZE = (
    len(ACTION_KINDS)
    + 3 + 7 + 1 + 1 + 1  # die slot, face, scale, used, available
    + 1 + TILE_SEMANTIC_SIZE + 1 + 7 + 5  # tile and public locations
    + 1 + SPACE_FEATURE_SIZE + 4  # target space and both players' occupancy
    + 1 + TILE_SEMANTIC_SIZE + 2  # discard tile and storage locations
    + len(GOODS) + 1
    + len(DEPOTS) + 1
    + 7  # legacy depot field, including unused
)


@dataclass(frozen=True)
class EncodedDecision:
    """One detached decision: state ``[S]`` and candidates ``[N,A]``."""

    state: torch.Tensor
    actions: torch.Tensor


def _one_hot(value: int | str, choices: Sequence[int | str]) -> list[float]:
    return [1.0 if value == choice else 0.0 for choice in choices]


def _signed_log1p(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return math.copysign(math.log1p(abs(number)), number) if number else 0.0


def _int_map(value: Any) -> dict[int, Any]:
    if not value:
        return {}
    return {int(key): item for key, item in dict(value).items()}


def _tile(tile_id: int):
    if not 0 <= tile_id < len(TILES):
        raise ValueError(f"tile id outside catalog: {tile_id}")
    return TILES[tile_id]


def _tile_semantics(tile_id: int | None) -> list[float]:
    result: list[float] = []
    if tile_id is None or tile_id < 0:
        return [0.0] * TILE_SEMANTIC_SIZE
    tile = _tile(int(tile_id))
    if tile.kind not in TILE_KINDS:
        raise ValueError(f"unknown tile kind: {tile.kind!r}")
    if tile.kind in {"building", "animal", "knowledge"} and tile.subtype not in _SUBTYPE_INDEX:
        raise ValueError(f"unknown {tile.kind} subtype: {tile.subtype!r}")
    result.extend(_one_hot(tile.kind, TILE_KINDS))
    result.extend(_one_hot(tile.subtype, TILE_SUBTYPES))
    result.append(tile.count / 4.0)
    result.append(1.0 if tile.black else 0.0)
    return result


def _append_tile_signature_counts(result: list[float], tile_ids: Sequence[int]) -> None:
    counts = [0] * TILE_SIGNATURE_COUNT
    for tile_id in tile_ids:
        tile = _tile(int(tile_id))
        signature = (tile.kind, tile.subtype, tile.count, tile.black)
        counts[_TILE_SIGNATURE_INDEX[signature]] += 1
    result.extend(math.log1p(count) for count in counts)


@cache
def _space_feature(board_id: int, space_id: int) -> tuple[float, ...]:
    board = BOARDS[board_id]
    space = board.spaces[space_id]
    if space.kind not in SPACE_KINDS:
        raise ValueError(f"unknown space kind: {space.kind!r}")
    if space.number not in range(1, 7):
        raise ValueError(f"space number outside 1..6: {space.number}")
    if space.region not in REGION_IDS:
        raise ValueError(f"space region outside encoding range: {space.region}")
    if not 0 <= space.id < MAX_SPACES:
        raise ValueError(f"space id outside 0..{MAX_SPACES - 1}: {space.id}")
    region_members = {
        other.id for other in board.spaces if other.region == space.region
    }
    neighbors = set(space.neighbors)
    result = _one_hot(space.kind, SPACE_KINDS)
    result.extend(_one_hot(space.number, range(1, 7)))
    result.extend(_one_hot(space.region, REGION_IDS))
    result.append(space.number / 6.0)
    result.append(len(region_members) / 7.0)
    result.append(len(neighbors) / 6.0)
    result.append(space.id / (MAX_SPACES - 1))
    result.extend(1.0 if index in neighbors else 0.0 for index in range(MAX_SPACES))
    result.extend(1.0 if index in region_members else 0.0 for index in range(MAX_SPACES))
    return tuple(result)


@cache
def _board_feature(board_id: int) -> tuple[float, ...]:
    if board_id not in BOARDS:
        raise ValueError(f"unknown board id: {board_id}")
    board = BOARDS[board_id]
    if len(board.spaces) > MAX_SPACES:
        raise ValueError(
            f"board {board_id} has {len(board.spaces)} spaces; encoding supports {MAX_SPACES}"
        )
    result = _one_hot(board_id, BOARD_IDS)
    for space_id in range(MAX_SPACES):
        if space_id < len(board.spaces):
            result.extend(_space_feature(board_id, space_id))
        else:
            result.extend([0.0] * SPACE_FEATURE_SIZE)
    return tuple(result)


def _relative(player: int, viewer: int) -> int:
    return 0 if int(player) == viewer else 1


def _append_relative_order(
    result: list[float], order: Sequence[int], viewer: int, *, name: str,
) -> None:
    values = tuple(int(player) for player in order)
    if len(values) != 2 or set(values) != {0, 1}:
        raise ValueError(f"{name} must contain both player seats")
    for player in values:
        result.extend(_one_hot(_relative(player, viewer), (0, 1)))


def _append_global_state(result: list[float], observation: dict[str, Any], viewer: int) -> None:
    phase = int(observation.get("phase", 0))
    round_number = int(observation.get("round", 0))
    if not 0 <= phase <= 5:
        raise ValueError(f"phase outside current game range: {phase}")
    if not 0 <= round_number <= 5:
        raise ValueError(f"round outside current game range: {round_number}")
    result.extend(_one_hot(phase, range(6)))
    result.append(phase / 5.0)
    result.extend(_one_hot(round_number, range(6)))
    result.append(round_number / 5.0)

    current_player = int(observation.get("current_player", viewer))
    result.extend(_one_hot(_relative(current_player, viewer), (0, 1)))

    _append_relative_order(result, observation.get("round_order", ()), viewer, name="round_order")
    turn_pos = int(observation.get("turn_pos", 0))
    if not 0 <= turn_pos <= 1:
        raise ValueError(f"turn_pos outside current game range: {turn_pos}")
    result.extend(_one_hot(turn_pos, (0, 1)))
    result.append(turn_pos / 1.0)

    dice = observation.get("dice", [[0, 0], [0, 0]])
    dice_used = observation.get("dice_used", [[False, False], [False, False]])
    if len(dice) != 2 or len(dice_used) != 2:
        raise ValueError("dice and dice_used must contain two players")
    bought = observation.get("bought", [False, False])
    if len(bought) != 2:
        raise ValueError("bought flags must contain two players")
    for player in (viewer, 1 - viewer):
        player_dice = dice[player]
        player_used = dice_used[player]
        if len(player_dice) != 2 or len(player_used) != 2:
            raise ValueError("each player must have exactly two dice slots")
        for slot in (0, 1):
            face = int(player_dice[slot])
            if not 0 <= face <= 6:
                raise ValueError(f"die face outside 0..6: {face}")
            result.extend(_one_hot(face, range(7)))
            result.append(face / 6.0)
            result.append(1.0 if player_used[slot] else 0.0)
        result.append(1.0 if bought[player] else 0.0)

    white_die = observation.get("white_die")
    white_value = 0 if white_die is None else int(white_die)
    if not 0 <= white_value <= 6:
        raise ValueError(f"white die outside 0..6: {white_value}")
    result.extend(_one_hot(white_value, range(7)))
    result.append(0.0 if white_die is None else 1.0)

    _append_relative_order(
        result, observation.get("shipping_order", ()), viewer, name="shipping_order",
    )
    ship_positions = observation.get("ship_positions", [0, 0])
    ship_levels = observation.get("ship_levels", [0, 0])
    if len(ship_positions) != 2 or len(ship_levels) != 2:
        raise ValueError("ship positions and levels must contain two players")
    for player in (viewer, 1 - viewer):
        result.append(_signed_log1p(ship_positions[player]))
        result.append(_signed_log1p(ship_levels[player]))

    round_goods = tuple(int(goods) for goods in observation.get("round_goods", ()))
    if len(round_goods) > MAX_ROUND_GOODS:
        raise ValueError(
            f"round_goods has {len(round_goods)} entries; current game limit is {MAX_ROUND_GOODS}"
        )
    for index in range(MAX_ROUND_GOODS):
        goods = round_goods[index] if index < len(round_goods) else 0
        if goods not in (0, *GOODS):
            raise ValueError(f"round goods outside 1..6: {goods}")
        result.extend(_one_hot(goods, range(7)))
    result.append(len(round_goods) / MAX_ROUND_GOODS)

    depots = _int_map(observation.get("depots", {}))
    if not set(depots) <= set(DEPOTS):
        raise ValueError(f"depots contain unknown depot numbers: {sorted(set(depots) - set(DEPOTS))}")
    for depot in DEPOTS:
        tile_ids = tuple(int(tile_id) for tile_id in depots.get(depot, ()))
        if len(tile_ids) > MAX_DEPOT_TILES:
            raise ValueError(
                f"depot {depot} has {len(tile_ids)} tiles; current game limit is {MAX_DEPOT_TILES}"
            )
        _append_tile_signature_counts(result, tile_ids)

    black_depot = tuple(int(tile_id) for tile_id in observation.get("black_depot", ()))
    if len(black_depot) > MAX_BLACK_TILES:
        raise ValueError(
            f"black depot has {len(black_depot)} tiles; current game limit is {MAX_BLACK_TILES}"
        )
    _append_tile_signature_counts(result, black_depot)
    _append_tile_signature_counts(
        result, tuple(int(tile_id) for tile_id in observation.get("discarded_tiles", ())),
    )

    goods_depots = _int_map(observation.get("goods_depots", {}))
    if not set(goods_depots) <= set(DEPOTS):
        raise ValueError(
            f"goods_depots contain unknown depot numbers: {sorted(set(goods_depots) - set(DEPOTS))}"
        )
    for depot in DEPOTS:
        counts = [0] * len(GOODS)
        for goods in goods_depots.get(depot, ()):
            goods = int(goods)
            if goods not in GOODS:
                raise ValueError(f"goods depot contains invalid goods type: {goods}")
            counts[goods - 1] += 1
        result.extend(math.log1p(count) for count in counts)

    supply_counts = observation.get("supply_counts", {})
    for kind in TILE_KINDS:
        result.append(_signed_log1p(supply_counts.get(kind, 0)))
    result.append(_signed_log1p(supply_counts.get("black", 0)))
    result.append(_signed_log1p(supply_counts.get("goods", 0)))

    bonus_claims = observation.get("bonus_claims", {})
    for kind in TILE_KINDS:
        owners = [int(owner) for owner in bonus_claims.get(kind, ())]
        if len(owners) > 2 or any(owner not in (0, 1) for owner in owners):
            raise ValueError(f"bonus claim contains invalid player: {owners!r}")
        ranks = [1 + _relative(owner, viewer) for owner in owners]
        for owner in (ranks + [0, 0])[:2]:
            result.extend(_one_hot(owner, (0, 1, 2)))

    pending = tuple(observation.get("pending", ()))
    if len(pending) > MAX_PENDING:
        raise ValueError(
            f"pending stack has {len(pending)} entries; encoding supports {MAX_PENDING}"
        )
    for index in range(MAX_PENDING):
        if index >= len(pending):
            result.extend([0.0] * PENDING_FEATURE_SIZE)
            continue
        entry = dict(pending[index])
        kind = entry.get("kind")
        if kind not in PENDING_KINDS:
            raise ValueError(f"unknown pending kind: {kind!r}")
        if entry.get("data"):
            raise ValueError(f"unexpected pending payload for {kind!r}")
        result.extend(_one_hot(kind, PENDING_KINDS))


def _append_player_state(result: list[float], player: dict[str, Any]) -> None:
    board_id = int(player["board_id"])
    if board_id not in BOARD_IDS:
        raise ValueError(f"board id outside encoding range: {board_id}")
    result.extend(_one_hot(board_id, BOARD_IDS))

    estate = _int_map(player.get("estate", {}))
    occupied_count = len(estate)
    for space_id in range(MAX_SPACES):
        tile_id = estate.pop(space_id, None)
        result.append(1.0 if tile_id is not None else 0.0)
        result.extend(_tile_semantics(tile_id))
    if estate:
        raise ValueError(f"estate contains spaces outside 0..{MAX_SPACES - 1}")

    storage = tuple(int(tile_id) for tile_id in player.get("storage", ()))
    if len(storage) > MAX_STORAGE:
        raise ValueError(
            f"player storage has {len(storage)} tiles; current game limit is {MAX_STORAGE}"
        )
    _append_tile_signature_counts(result, storage)
    result.append(len(storage) / MAX_STORAGE)

    goods = _int_map(player.get("goods", {}))
    sold = _int_map(player.get("sold_goods", {}))
    for color in GOODS:
        result.append(math.log1p(max(0, int(goods.get(color, 0)))))
    for color in GOODS:
        result.append(math.log1p(max(0, int(sold.get(color, 0)))))

    bonus_tiles = player.get("bonus_tiles", {})
    for kind in TILE_KINDS:
        size = bonus_tiles.get(kind) if bonus_tiles else None
        if size not in (None, "small", "large"):
            raise ValueError(f"unknown bonus tile size for {kind}: {size!r}")
        result.extend((float(size is None), float(size == "small"), float(size == "large")))

    result.append(_signed_log1p(player.get("workers", 0)))
    result.append(_signed_log1p(player.get("silver", 0)))
    result.append(_signed_log1p(player.get("points", 0)))
    result.append(occupied_count / MAX_SPACES)
    result.append(math.log1p(sum(max(0, int(value)) for value in goods.values())))
    result.append(math.log1p(sum(max(0, int(value)) for value in sold.values())))


def _encode_state(observation: dict[str, Any]) -> torch.Tensor:
    viewer = int(observation.get("viewer", observation.get("current_player", 0)))
    if viewer not in (0, 1):
        raise ValueError(f"viewer must be 0 or 1: {viewer}")
    players = observation.get("players")
    if not isinstance(players, (list, tuple)) or len(players) != 2:
        raise ValueError("observation must contain exactly two players")

    board_id = int(players[viewer].get("board_id", 0))
    if board_id not in BOARDS:
        raise ValueError(f"unknown board id: {board_id}")
    result: list[float] = []
    _append_global_state(result, observation, viewer)
    result.extend(_board_feature(board_id))
    for player_index in (viewer, 1 - viewer):
        _append_player_state(result, players[player_index])

    if len(result) != STATE_SIZE:
        raise RuntimeError(f"state encoder produced {len(result)} features, expected {STATE_SIZE}")
    return torch.tensor(result, dtype=torch.float32)


def _tile_locations(
    observation: dict[str, Any], tile_id: int, viewer: int,
) -> tuple[int, bool, bool, bool, bool, bool]:
    depots = _int_map(observation.get("depots", {}))
    numbered_depot = 0
    for depot, tile_ids in depots.items():
        if tile_id in tile_ids:
            numbered_depot = depot
            break
    black = tile_id in tuple(int(value) for value in observation.get("black_depot", ()))
    players = observation["players"]
    in_self_storage = tile_id in tuple(int(value) for value in players[viewer].get("storage", ()))
    in_opp_storage = tile_id in tuple(int(value) for value in players[1 - viewer].get("storage", ()))
    in_self_estate = tile_id in _int_map(players[viewer].get("estate", {})).values()
    in_opp_estate = tile_id in _int_map(players[1 - viewer].get("estate", {})).values()
    return (
        numbered_depot, black, in_self_storage, in_opp_storage,
        in_self_estate, in_opp_estate,
    )


def _encode_action(observation: dict[str, Any], action: Action) -> list[float]:
    if action.kind not in ACTION_KINDS:
        raise ValueError(f"unknown action kind: {action.kind!r}")
    viewer = int(observation.get("viewer", observation.get("current_player", 0)))
    current_player = int(observation.get("current_player", viewer))
    players = observation["players"]
    board_id = int(players[current_player].get("board_id", 0))
    if board_id not in BOARDS:
        raise ValueError(f"unknown board id: {board_id}")
    board = BOARDS[board_id]

    result = _one_hot(action.kind, ACTION_KINDS)

    if action.die not in (-1, 0, 1):
        raise ValueError(f"action die slot outside -1, 0, 1: {action.die}")
    result.extend(_one_hot(action.die, (-1, 0, 1)))
    if action.die >= 0:
        dice = observation.get("dice", [[0, 0], [0, 0]])
        dice_used = observation.get("dice_used", [[False, False], [False, False]])
        face = int(dice[current_player][action.die])
        used = bool(dice_used[current_player][action.die])
    else:
        face, used = 0, False
    if not 0 <= face <= 6:
        raise ValueError(f"die face outside 0..6: {face}")
    result.extend(_one_hot(face, range(7)))
    result.append(face / 6.0)
    result.append(1.0 if used else 0.0)
    result.append(1.0 if action.die < 0 else (0.0 if used else 1.0))

    result.append(1.0 if action.tile >= 0 else 0.0)
    result.extend(_tile_semantics(action.tile))
    result.append(action.tile / (len(TILES) - 1) if action.tile >= 0 else 0.0)
    if action.tile >= 0:
        (
            numbered_depot, black, in_self_storage, in_opp_storage,
            in_self_estate, in_opp_estate,
        ) = _tile_locations(observation, action.tile, viewer)
    else:
        numbered_depot, black = 0, False
        in_self_storage = in_opp_storage = in_self_estate = in_opp_estate = False
    result.extend(_one_hot(numbered_depot, range(7)))
    result.append(1.0 if black else 0.0)
    result.append(1.0 if in_self_storage else 0.0)
    result.append(1.0 if in_opp_storage else 0.0)
    result.append(1.0 if in_self_estate else 0.0)
    result.append(1.0 if in_opp_estate else 0.0)

    result.append(1.0 if action.space >= 0 else 0.0)
    if action.space >= 0:
        if action.space >= len(board.spaces):
            raise ValueError(f"space outside board: {action.space}")
        result.extend(_space_feature(board_id, action.space))
        self_estate = _int_map(players[viewer].get("estate", {}))
        opponent_estate = _int_map(players[1 - viewer].get("estate", {}))
        result.append(1.0 if action.space in self_estate else 0.0)
        result.append(1.0 if action.space in opponent_estate else 0.0)
        result.append(sum(1 for neighbor in board.spaces[action.space].neighbors
                          if neighbor in self_estate) / 6.0)
        result.append(sum(1 for neighbor in board.spaces[action.space].neighbors
                          if neighbor in opponent_estate) / 6.0)
    else:
        result.extend([0.0] * (SPACE_FEATURE_SIZE + 4))

    result.append(1.0 if action.discard >= 0 else 0.0)
    result.extend(_tile_semantics(action.discard))
    if action.discard >= 0:
        self_storage = tuple(int(value) for value in players[viewer].get("storage", ()))
        opponent_storage = tuple(int(value) for value in players[1 - viewer].get("storage", ()))
        result.append(1.0 if action.discard in self_storage else 0.0)
        result.append(1.0 if action.discard in opponent_storage else 0.0)
    else:
        result.extend((0.0, 0.0))

    goods = tuple(int(color) for color in action.goods)
    if any(color not in GOODS for color in goods):
        raise ValueError(f"action goods outside 1..6: {goods!r}")
    result.extend(1.0 if color in goods else 0.0 for color in GOODS)
    result.append(len(goods) / 3.0)

    depots = tuple(int(depot) for depot in action.depots)
    if any(depot not in DEPOTS for depot in depots):
        raise ValueError(f"action depots outside 1..6: {depots!r}")
    result.extend(1.0 if depot in depots else 0.0 for depot in DEPOTS)
    result.append(len(depots) / 6.0)

    if action.depot not in (-1, *DEPOTS):
        raise ValueError(f"action depot outside -1 and 1..6: {action.depot}")
    result.extend(_one_hot(action.depot, (-1, *DEPOTS)))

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

    state = _encode_state(observation)
    action_rows = [_encode_action(observation, action) for action in actions]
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

    max_actions = max(decision.actions.shape[0] for decision in decisions)
    states = torch.stack([
        decision.state.detach().to(device=target_device, dtype=torch.float32)
        for decision in decisions
    ])
    candidates = torch.zeros(
        (len(decisions), max_actions, reference_action),
        dtype=torch.float32,
        device=target_device,
    )
    valid_mask = torch.zeros(
        (len(decisions), max_actions), dtype=torch.bool, device=target_device,
    )
    for row, decision in enumerate(decisions):
        count = decision.actions.shape[0]
        candidates[row, :count] = decision.actions.detach().to(
            device=target_device, dtype=torch.float32,
        )
        valid_mask[row, :count] = True
    return states, candidates, valid_mask


__all__ = [
    "ACTION_FEATURE_SIZE", "ENCODING_VERSION", "EncodedDecision", "STATE_SIZE",
    "batch_decisions", "encode",
]
