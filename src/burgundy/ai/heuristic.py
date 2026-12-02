"""Deterministic heuristic policy over detached decision requests."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .. import rules
from ..catalog import BOARDS, KNOWLEDGE_BUILDINGS, TILES, Board, Space, Tile
from ..env import DecisionRequest
from ..model import Action


_KIND_WEIGHT = {
    "mine": 2.4,
    "building": 1.5,
    "animal": 1.2,
    "knowledge": 1.2,
    "ship": 1.0,
    "castle": 0.6,
}

_BUILDING_EFFECT = {
    "warehouse": 5.0,
    "carpenter": 5.0,
    "church": 5.0,
    "market": 4.5,
    "cityhall": 4.5,
    "boardinghouse": 4.0,
    "bank": 2.0,
    "watchtower": 4.0,
}

_KNOWLEDGE_EFFECT = {
    1: 3.8,
    2: 3.5,
    3: 3.0,
    4: 3.0,
    5: 3.0,
    6: 4.0,
    8: 4.5,
    9: 3.2,
    10: 3.2,
    11: 3.2,
    12: 2.8,
    13: 2.4,
    14: 3.8,
}


def _as_int_dict(values: dict[Any, Any]) -> dict[int, int]:
    return {int(key): int(value) for key, value in values.items()}


def _tile(tile_id: int) -> Tile | None:
    if 0 <= tile_id < len(TILES):
        return TILES[tile_id]
    return None


def _action_key(action: Action) -> tuple:
    return (
        action.kind,
        action.die,
        action.tile,
        action.space,
        action.depot,
        action.discard,
        action.goods,
        action.depots,
    )


class _View:
    def __init__(self, request: DecisionRequest):
        observation = request.observation
        players = observation["players"]
        self.me = request.player
        self.observation = observation
        self.player = players[self.me]
        self.opponent = players[1 - self.me]
        self.board: Board = BOARDS[int(self.player["board_id"])]
        self.spaces = self.board.spaces
        self.estate = _as_int_dict(self.player["estate"])
        self.storage = tuple(int(tile_id) for tile_id in self.player["storage"])
        self.goods = _as_int_dict(self.player["goods"])
        self.sold_goods = _as_int_dict(self.player["sold_goods"])
        self.bonus_tiles = dict(self.player["bonus_tiles"])
        self.bonus_claims = {
            str(kind): tuple(int(player) for player in owners)
            for kind, owners in observation.get("bonus_claims", {}).items()
        }
        self.dice = tuple(tuple(int(value) for value in row) for row in observation["dice"])
        self.depots = {
            int(depot): tuple(int(tile_id) for tile_id in tiles)
            for depot, tiles in observation.get("depots", {}).items()
        }
        self.goods_depots = {
            int(depot): tuple(int(color) for color in colors)
            for depot, colors in observation.get("goods_depots", {}).items()
        }
        pending = observation.get("pending", ())
        last_pending = pending[-1] if pending else None
        self.pending_kind = (
            last_pending.get("kind") if isinstance(last_pending, dict) else getattr(last_pending, "kind", None)
        )
        self.phase = max(1, min(5, int(observation.get("phase", 1) or 1)))
        self.round = max(1, int(observation.get("round", 1) or 1))
        self.knowledge = frozenset(
            int(tile.subtype)
            for tile_id in self.estate.values()
            if (tile := _tile(tile_id)) is not None and tile.kind == "knowledge"
        )
        self.region_spaces: dict[int, tuple[Space, ...]] = {
            region: tuple(space for space in self.spaces if space.region == region)
            for region in {space.region for space in self.spaces}
        }
        self.kind_spaces: dict[str, tuple[Space, ...]] = {
            kind: tuple(space for space in self.spaces if space.kind == kind)
            for kind in {space.kind for space in self.spaces}
        }
        self.animal_types = {
            tile.subtype
            for tile_id in self.estate.values()
            if (tile := _tile(tile_id)) is not None and tile.kind == "animal"
        }

    @property
    def worker_value(self) -> float:
        return 1.15

    @property
    def silver_value(self) -> float:
        return 1.0

    def _bonus_for_kind(self, kind: str) -> float:
        claims = self.bonus_claims.get(kind, ())
        if self.me in claims or len(claims) >= 2:
            return 0.0
        return 5.0 if not claims else 2.0

    def _region_points(self, region: int) -> float:
        return float(rules.region_value(len(self.region_spaces[region])) + rules.phase_region_bonus(self.phase))

    def _tile_value(self, tile: Tile) -> float:
        if tile.kind == "mine":
            phases_left = 6 - self.phase
            worker_bonus = 0.35 * phases_left if 2 in self.knowledge else 0.0
            return 3.5 + 1.15 * phases_left + worker_bonus
        if tile.kind == "castle":
            return 8.0
        if tile.kind == "ship":
            return 5.5
        if tile.kind == "animal":
            diversity = 0.9 if tile.subtype not in self.animal_types else 0.0
            return 4.0 + 0.45 * tile.count + diversity
        if tile.kind == "building":
            return 2.2 + _BUILDING_EFFECT.get(tile.subtype, 3.0)
        if tile.kind == "knowledge":
            subtype = int(tile.subtype)
            value = 3.2 + _KNOWLEDGE_EFFECT.get(subtype, 2.5)
            if subtype == 15:
                value += 0.8 * len(self.sold_goods)
            elif 16 <= subtype <= 23:
                building = KNOWLEDGE_BUILDINGS[subtype]
                count = sum(
                    _tile(tile_id) is not None
                    and _tile(tile_id).kind == "building"
                    and _tile(tile_id).subtype == building
                    for tile_id in self.estate.values()
                )
                value += 0.7 * count
            elif subtype == 24:
                value += 0.7 * len(self.animal_types)
            elif subtype == 25:
                value += 0.15 * sum(self.sold_goods.values())
            elif subtype == 26:
                value += 0.6 * len(self.bonus_tiles)
            return value
        return 2.0

    def _placement_spaces(self, tile_id: int, occupied: dict[int, int] | None = None) -> tuple[Space, ...]:
        tile = _tile(tile_id)
        if tile is None:
            return ()
        occupied = self.estate if occupied is None else occupied
        result = []
        for space in self.spaces:
            if space.id in occupied or space.kind != tile.kind:
                continue
            if not any(neighbor in occupied for neighbor in space.neighbors):
                continue
            if tile.kind == "building" and 1 not in self.knowledge:
                duplicate = False
                for other_space_id, other_tile_id in occupied.items():
                    other = _tile(other_tile_id)
                    if (
                        self.spaces[other_space_id].region == space.region
                        and other is not None
                        and other.kind == "building"
                        and other.subtype == tile.subtype
                    ):
                        duplicate = True
                        break
                if duplicate:
                    continue
            result.append(space)
        return tuple(result)

    def _placement_delta(self, tile: Tile, space: Space) -> float:
        value = 0.15 * sum(neighbor in self.estate for neighbor in space.neighbors)

        region = self.region_spaces[space.region]
        region_remaining = len(region) - sum(item.id in self.estate for item in region) - 1
        region_points = self._region_points(space.region)
        if region_remaining == 0:
            value += region_points
        elif region_remaining == 1:
            value += 0.45 * region_points
        elif region_remaining == 2:
            value += 0.18 * region_points
        elif region_remaining == 3:
            value += 0.04 * region_points

        kind_spaces = self.kind_spaces[space.kind]
        kind_remaining = len(kind_spaces) - sum(item.id in self.estate for item in kind_spaces) - 1
        bonus = self._bonus_for_kind(space.kind)
        if kind_remaining == 0:
            value += bonus
        elif kind_remaining == 1:
            value += 0.50 * bonus
        elif kind_remaining == 2:
            value += 0.15 * bonus

        if tile.kind == "animal":
            matching = [
                _tile(tile_id)
                for other_space_id, tile_id in self.estate.items()
                if self.spaces[other_space_id].region == space.region
                and (other := _tile(tile_id)) is not None
                and other.kind == "animal"
                and other.subtype == tile.subtype
            ]
            immediate = sum(other.count for other in matching if other is not None)
            if 7 in self.knowledge:
                immediate += len(matching)
            value += immediate + 0.35 * tile.count
        elif tile.kind == "building":
            if tile.subtype == "bank":
                value += 2.0 * self.silver_value
            elif tile.subtype == "boardinghouse":
                value += 4.0 * self.worker_value
            elif tile.subtype == "watchtower":
                value += 4.0
            else:
                value += 0.9
        elif tile.kind == "castle":
            value += 0.9
        elif tile.kind == "ship":
            value += 1.2
            if self._has_storable_goods():
                value += 1.5

        frontier = sum(
            neighbor not in self.estate and neighbor != space.id
            for neighbor in space.neighbors
        )
        value += 0.08 * frontier
        return value

    def _best_placement_delta(self, tile_id: int) -> tuple[float, bool]:
        tile = _tile(tile_id)
        if tile is None:
            return 0.0, False
        deltas = [self._placement_delta(tile, space) for space in self._placement_spaces(tile_id)]
        if not deltas:
            return 0.0, False
        return max(deltas), True

    def _has_storable_goods(self) -> bool:
        existing = rules.goods_types(self.goods)
        full = len(existing) >= 3
        return any(
            color in existing or not full
            for colors in self.goods_depots.values()
            for color in colors
        )

    def _place_worker_cost(self, action: Action, tile: Tile) -> float:
        if action.die < 0:
            return 0.0
        if not 0 <= action.die < 2 or not 0 <= action.space < len(self.spaces):
            return 0.0
        die = self.dice[self.me][action.die]
        target = self.spaces[action.space].number
        free_step = rules.placement_free_step(tile.kind, self.knowledge)
        per_worker = rules.worker_adjustment_step(self.knowledge)
        return float(rules.minimum_workers(die, target, free_step=free_step, per_worker=per_worker))

    def _take_worker_cost(self, action: Action) -> float:
        if action.die < 0 or not 0 <= action.die < 2:
            return 0.0
        depot = next((depot for depot, tiles in self.depots.items() if action.tile in tiles), None)
        if depot is None:
            return 0.0
        die = self.dice[self.me][action.die]
        free_step = rules.take_free_step(self.knowledge)
        per_worker = rules.worker_adjustment_step(self.knowledge)
        return float(rules.minimum_workers(die, depot, free_step=free_step, per_worker=per_worker))

    def _sell_worker_cost(self, action: Action) -> float:
        if action.die < 0 or not 0 <= action.die < 2 or not action.goods:
            return 0.0
        die = self.dice[self.me][action.die]
        per_worker = rules.worker_adjustment_step(self.knowledge)
        return float(rules.minimum_workers(die, action.goods[0], per_worker=per_worker))

    def _discard_penalty(self, discard: int) -> float:
        tile = _tile(discard)
        if tile is None:
            return 0.0
        best_delta, placeable = self._best_placement_delta(discard)
        return 0.55 * self._tile_value(tile) + (0.20 * best_delta if placeable else 0.0)

    def _starting_castle_score(self, space: Space) -> float:
        neighbors = [self.spaces[space_id] for space_id in space.neighbors]
        weighted = sum(_KIND_WEIGHT.get(item.kind, 0.8) for item in neighbors)
        score = 0.45 * len(neighbors) + 0.60 * weighted
        score += 0.85 * len({item.kind for item in neighbors})
        score += 0.35 * len({item.region for item in neighbors})

        two_step = {
            neighbor
            for item in neighbors
            for neighbor in item.neighbors
            if neighbor != space.id
        }
        score += 0.06 * sum(
            _KIND_WEIGHT.get(self.spaces[space_id].kind, 0.8) for space_id in two_step
        )
        score += 0.08 * rules.region_value(len(self.region_spaces[space.region]))
        return score

    def _take_score(self, action: Action) -> float:
        tile = _tile(action.tile)
        if tile is None:
            return -1.0
        static = self._tile_value(tile)
        best_delta, placeable = self._best_placement_delta(action.tile)
        score = 0.55 * static - self._take_worker_cost(action) * self.worker_value
        score += 0.40 * best_delta + (0.8 if placeable else -1.2)
        score += 1.5 if action.die < 0 else 0.0
        score += 0.3 if len(self.storage) < 3 else 0.0
        if action.discard >= 0:
            score -= self._discard_penalty(action.discard)
        return score

    def _place_score(self, action: Action) -> float:
        tile = _tile(action.tile)
        if tile is None or not 0 <= action.space < len(self.spaces):
            return -1.0
        space = self.spaces[action.space]
        score = 0.55 * self._tile_value(tile) + self._placement_delta(tile, space)
        score -= self._place_worker_cost(action, tile) * self.worker_value
        score += 1.2 if action.die < 0 else 0.0
        score += 0.4 if len(self.storage) >= 3 else 0.0
        return score

    def _sell_score(self, action: Action) -> float:
        if not action.goods:
            return -1.0
        color = action.goods[0]
        count = self.goods.get(color, 0)
        if count <= 0:
            return -1.0
        score = rules.sale_points(count) + rules.sale_silver(self.knowledge) * self.silver_value
        score += rules.sale_worker_bonus(self.knowledge) * self.worker_value
        score -= 1.0 * count
        if 15 in self.knowledge and color not in self.sold_goods:
            score += 3.0
        if len(rules.goods_types(self.goods)) >= 3:
            score += 0.35
        score -= self._sell_worker_cost(action) * self.worker_value
        score += 1.0 if action.die < 0 else 0.0
        return score

    def _workers_score(self, action: Action) -> float:
        count = rules.workers_from_action(self.knowledge)
        silver = 1 if 13 in self.knowledge else 0
        score = count * self.worker_value + silver * self.silver_value
        score += 0.5 if action.die < 0 else 0.0
        return score

    def _buy_score(self, action: Action) -> float:
        tile = _tile(action.tile)
        if tile is None:
            return -1.0
        best_delta, placeable = self._best_placement_delta(action.tile)
        score = 0.50 * self._tile_value(tile) + 0.35 * best_delta
        score += 0.7 if placeable else -1.0
        score -= 2.0 * self.silver_value
        score += 1.4
        score += 0.3 if len(self.storage) < 3 else 0.0
        if action.discard >= 0:
            score -= self._discard_penalty(action.discard)
        return score

    def _collect_score(self, action: Action) -> float:
        selected = set(action.goods)
        counts: Counter[int] = Counter()
        for depot in action.depots:
            counts.update(color for color in self.goods_depots.get(depot, ()) if color in selected)
        count = sum(counts.values())
        if count == 0:
            return -0.2
        existing = rules.goods_types(self.goods)
        new_types = selected - existing
        score = 1.15 * count + 0.35 * len(new_types)
        if 15 in self.knowledge:
            score += 0.6 * len(new_types - set(self.sold_goods))
        if 25 in self.knowledge:
            score += 0.08 * count
        return score

    def score(self, action: Action) -> float:
        if action.kind == "choose_starting_castle":
            if not 0 <= action.space < len(self.spaces):
                return -1.0
            return self._starting_castle_score(self.spaces[action.space])
        if action.kind == "take":
            return self._take_score(action)
        if action.kind == "place":
            return self._place_score(action)
        if action.kind == "sell":
            return self._sell_score(action)
        if action.kind == "workers":
            return self._workers_score(action)
        if action.kind == "buy":
            return self._buy_score(action)
        if action.kind == "collect":
            return self._collect_score(action)
        if action.kind in ("skip", "end_turn"):
            return 0.0
        return 0.0


def heuristic_scores(request: DecisionRequest) -> tuple[float, ...]:
    """Return one deterministic value per candidate; larger values are better."""
    view = _View(request)
    return tuple(float(view.score(action)) for action in request.legal_actions)


def heuristic_action(request: DecisionRequest) -> Action:
    """Choose the highest-scoring candidate with a stable semantic tie-break."""
    actions = request.legal_actions
    if not actions:
        raise ValueError("decision request has no legal actions")
    scores = heuristic_scores(request)
    best_index = 0
    best_score = round(scores[0], 9)
    for index in range(1, len(actions)):
        score = round(scores[index], 9)
        if score > best_score or (
            score == best_score and _action_key(actions[index]) < _action_key(actions[best_index])
        ):
            best_index = index
            best_score = score
    return actions[best_index]


__all__ = ["heuristic_action", "heuristic_scores"]
