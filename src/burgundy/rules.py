from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import combinations


PHASE_REGION_BONUS = {1: 10, 2: 8, 3: 6, 4: 4, 5: 2}


def region_value(size: int) -> int:
    return size * (size + 1) // 2


def phase_region_bonus(phase: int) -> int:
    return PHASE_REGION_BONUS[phase]


def circular_distance(die: int, target: int) -> int:
    raw = abs(die - target)
    return min(raw, 6 - raw)


def minimum_workers(
    die: int,
    target: int,
    *,
    free_step: bool = False,
    per_worker: int = 1,
) -> int:
    distance = circular_distance(die, target)
    if free_step:
        distance = max(0, distance - 1)
    return (distance + per_worker - 1) // per_worker


def take_free_step(knowledge_subtypes: Iterable[int]) -> bool:
    return 12 in knowledge_subtypes


def placement_free_step(tile_kind: str, knowledge_subtypes: Iterable[int]) -> bool:
    subtypes = set(knowledge_subtypes)
    if tile_kind == "building":
        return 9 in subtypes
    if tile_kind in ("ship", "animal"):
        return 10 in subtypes
    if tile_kind in ("castle", "mine", "knowledge"):
        return 11 in subtypes
    return False


def worker_adjustment_step(knowledge_subtypes: Iterable[int]) -> int:
    return 2 if 8 in knowledge_subtypes else 1


def workers_from_action(knowledge_subtypes: Iterable[int]) -> int:
    return 4 if 14 in knowledge_subtypes else 2


def sale_silver(knowledge_subtypes: Iterable[int]) -> int:
    return 2 if 3 in knowledge_subtypes else 1


def sale_worker_bonus(knowledge_subtypes: Iterable[int]) -> int:
    return 1 if 4 in knowledge_subtypes else 0


def sale_points(goods_count: int) -> int:
    return 2 * goods_count


def goods_types(counts: Mapping[int, int]) -> set[int]:
    return {kind for kind, count in counts.items() if count > 0}


def select_new_goods_types(available: Iterable[int], free_slots: int) -> tuple[tuple[int, ...], ...]:
    colors = tuple(sorted(set(available)))
    if len(colors) <= free_slots:
        return (colors,)
    return tuple(combinations(colors, free_slots))


def knowledge_score(
    subtypes: Iterable[int],
    sold_goods: Mapping[int, int],
    building_counts: Mapping[str, int],
    animal_types: set[str],
    bonus_tiles: int,
    knowledge_buildings: Mapping[int, str],
) -> tuple[int, dict[str, int]]:
    sold_types = len(goods_types(sold_goods))
    sold_tiles = sum(sold_goods.values())
    breakdown: dict[str, int] = {}
    total = 0
    for subtype in subtypes:
        points = 0
        if subtype == 15:
            points = 3 * sold_types
        elif 16 <= subtype <= 23:
            building = knowledge_buildings[subtype]
            points = 4 * building_counts.get(building, 0)
        elif subtype == 24:
            points = 4 * len(animal_types)
        elif subtype == 25:
            points = sold_tiles
        elif subtype == 26:
            points = 2 * bonus_tiles
        if points:
            breakdown[str(subtype)] = points
            total += points
    return total, breakdown


def determine_winner(
    scores: tuple[int, int],
    occupied: tuple[int, int],
    shipping_order: tuple[int, ...],
) -> tuple[int, tuple[int, int]]:
    rank = {player: index for index, player in enumerate(shipping_order)}
    winner = max((0, 1), key=lambda player: (scores[player], -occupied[player], rank[player]))
    return winner, (1, -1) if winner == 0 else (-1, 1)
