from __future__ import annotations

import copy
from collections import Counter
from itertools import combinations

from . import rules
from .model import Action, Event, GameResult, GameState, Pending, PlayerState
from .rng import SplitMix64

from . import catalog


_DEPOT_KIND = {
    "beige": "building",
    "blue": "ship",
    "yellow": "knowledge",
    "dgreen": "castle",
    "lgreen": "animal",
    "grey": "mine",
}
_BOARD_SEED_SALT = 0x424F415244


def _tiles_by_id():
    return catalog.TILES


def _tile(tile_id: int):
    return catalog.TILES[tile_id]


def _board_spaces(board_id: int):
    return catalog.BOARDS[board_id].spaces


def _space(state: GameState, player: int, space_id: int):
    return _board_spaces(state.players[player].board_id)[space_id]


def _knowledge_subtypes(state: GameState, player: int) -> tuple[int, ...]:
    tiles = _tiles_by_id()
    result = []
    for tile_id in state.players[player].estate.values():
        tile = tiles[tile_id]
        if tile.kind == "knowledge":
            result.append(int(tile.subtype))
    return tuple(result)


def _has_knowledge(state: GameState, player: int, subtype: int) -> bool:
    return subtype in _knowledge_subtypes(state, player)


def _normalise_board_ids(board_ids, seed: int) -> tuple[int, int]:
    if board_ids is None:
        # Board selection has its own stream so fixing the selected board gives the same opening.
        board_rng = SplitMix64.from_seed(int(seed) ^ _BOARD_SEED_SALT)
        board_ids = board_rng.choice(sorted(catalog.BOARDS))
    values = (board_ids, board_ids) if isinstance(board_ids, int) else tuple(
        int(value) for value in board_ids
    )
    if len(values) != 2:
        raise ValueError("board_ids must contain two board numbers")
    if values[0] != values[1]:
        raise ValueError("both players must use the same board")
    if values[0] not in catalog.BOARDS:
        raise ValueError(f"unknown board id: {values[0]}")
    return values


def _normalise_starting_castles(starting_castles):
    if starting_castles is None:
        return (None, None)
    if isinstance(starting_castles, int):
        return (starting_castles, starting_castles)
    values = tuple(starting_castles)
    if len(values) != 2:
        raise ValueError("starting_castles must contain two space ids")
    return values


def _default_castle_space(board) -> int:
    castles = [space for space in board.spaces if space.kind == "castle"]
    if not castles:
        raise ValueError(f"board {board.id} has no castle spaces")
    return min(
        castles,
        key=lambda space: (0 if space.number == 6 else 1, abs(space.id - 18), space.id),
    ).id


def _validate_starting_castle(board: catalog.Board, space_id: int) -> None:
    if not 0 <= space_id < len(board.spaces):
        raise ValueError("starting castle space id must be between 0 and 36")
    if board.spaces[space_id].kind != "castle":
        raise ValueError("starting castle must be on a castle space")


def _draw(bag: list[int], rng: SplitMix64) -> int:
    return bag.pop(rng.randbelow(len(bag)))


def _draw_many(bag: list[int], count: int, rng: SplitMix64) -> list[int]:
    return [_draw(bag, rng) for _ in range(count)]


def _setup_phase(state: GameState, events: list[Event]) -> None:
    data = catalog
    if state.phase > 1:
        for tiles in state.depots.values():
            state.discarded_tiles.extend(tiles)
        state.discarded_tiles.extend(state.black_depot)
    state.depots = {depot: [] for depot in range(1, 7)}
    for depot in sorted(data.DEPOT_KINDS):
        for color in data.DEPOT_KINDS[depot]:
            kind = _DEPOT_KIND[color]
            state.depots[depot].append(_draw(state.tile_bags[kind], state.rng))
    state.black_depot = _draw_many(state.black_bag, data.BLACK_DRAW_COUNT, state.rng)
    state.round_goods = _draw_many(state.goods_bag, 5, state.rng)
    events.append(
        Event(
            "phase_setup",
            {
                "phase": state.phase,
                "depots": {key: tuple(value) for key, value in state.depots.items()},
                "black_depot": tuple(state.black_depot),
                "round_goods": tuple(state.round_goods),
            },
        )
    )


def _roll_dice(state: GameState) -> tuple[tuple[int, int], tuple[int, int]]:
    dice = []
    for _player in state.players:
        dice.append([state.rng.randint(1, 6), state.rng.randint(1, 6)])
    state.dice = dice
    state.dice_used = [[False, False] for _player in state.players]
    state.bought = [False for _player in state.players]
    return tuple(dice[0]), tuple(dice[1])


def _start_round(state: GameState, events: list[Event]) -> None:
    state.round_order = state.shipping_order
    state.turn_pos = 0
    state.current_player = state.round_order[0]
    rolled = _roll_dice(state)
    state.white_die = state.rng.randint(1, 6)
    goods = state.round_goods[state.round - 1]
    state.goods_depots.setdefault(state.white_die, []).append(goods)
    events.append(
        Event(
            "round",
            {
                "phase": state.phase,
                "round": state.round,
                "order": state.round_order,
                "dice": rolled,
                "white_die": state.white_die,
            },
        )
    )
    events.append(Event("goods_moved", {"depot": state.white_die, "goods": goods}))


def _start_game(state: GameState, castle_spaces, events: list[Event]) -> None:
    board_id = state.players[0].board_id
    board = catalog.BOARDS[board_id]
    spaces = tuple(
        _default_castle_space(board) if space is None else int(space)
        for space in castle_spaces
    )
    for space_id in spaces:
        _validate_starting_castle(board, space_id)
    for player, space_id in zip(state.players, spaces, strict=True):
        player.estate[space_id] = _draw(state.tile_bags["castle"], state.rng)
    state.starting_castles = None
    state.phase = state.round = 1
    events.append(Event("setup", {
        "board_ids": (board_id, board_id),
        "first_player": state.round_order[0],
        "starting_castles": spaces,
        "workers": tuple(player.workers for player in state.players),
        "goods": tuple(dict(player.goods) for player in state.players),
    }))
    _setup_phase(state, events)
    _start_round(state, events)


def new_game(
    seed: int = 0,
    board_ids=(1, 1),
    first_player: int = 0,
    starting_castles=None,
    *,
    choose_starting_castles: bool = False,
) -> GameState:
    data = catalog
    if first_player not in (0, 1):
        raise ValueError("first_player must be 0 or 1")
    if choose_starting_castles and starting_castles is not None:
        raise ValueError("cannot set starting_castles when players choose their own")
    board_ids = _normalise_board_ids(board_ids, seed)
    rng = SplitMix64.from_seed(seed)
    players = [PlayerState(board_id=board_ids[index], silver=1) for index in range(2)]
    tile_bags: dict[str, list[int]] = {}
    black_bag: list[int] = []
    for tile in data.TILES:
        if tile.black:
            black_bag.append(tile.id)
        else:
            tile_bags.setdefault(tile.kind, []).append(tile.id)
    goods_bag = [kind for kind in range(1, 7) for _ in range(7)]
    for player in players:
        for _ in range(3):
            kind = _draw(goods_bag, rng)
            player.goods[kind] = player.goods.get(kind, 0) + 1
    order = (first_player, 1 - first_player)
    for rank, player_index in enumerate(order):
        players[player_index].workers = rank + 1
    ship_positions = [0, 0]
    ship_levels = [0, 0]
    for rank, player_index in enumerate(order):
        ship_levels[player_index] = 2 - rank
    state = GameState(
        phase=0,
        round=0,
        current_player=order[0],
        round_order=order,
        turn_pos=0,
        dice=[[0, 0], [0, 0]],
        dice_used=[[False, False], [False, False]],
        bought=[False, False],
        white_die=None,
        pending=[],
        depots={},
        black_depot=[],
        goods_depots={depot: [] for depot in range(1, 7)},
        round_goods=[],
        goods_bag=goods_bag,
        tile_bags=tile_bags,
        black_bag=black_bag,
        discarded_tiles=[],
        players=players,
        ship_positions=ship_positions,
        ship_levels=ship_levels,
        shipping_order=order,
        bonus_claims={},
        rng=rng,
    )
    if choose_starting_castles:
        state.starting_castles = [None, None]
    else:
        events: list[Event] = []
        _start_game(state, _normalise_starting_castles(starting_castles), events)
        state.last_events = tuple(events)
    return state


def _action_key(action: Action):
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


def _sorted_actions(actions) -> tuple[Action, ...]:
    return tuple(sorted(set(actions), key=_action_key))


def _discard_choices(player: PlayerState) -> tuple[int, ...]:
    if len(player.storage) >= 3:
        return tuple(player.storage[:3])
    return (-1,)


def _numbered_tiles(state: GameState) -> list[tuple[int, int]]:
    return [
        (depot, tile_id)
        for depot in sorted(state.depots)
        for tile_id in state.depots[depot]
    ]


def _primary_workers(state: GameState, player: int, die: int, target: int, free_step: bool) -> int:
    knowledge = _knowledge_subtypes(state, player)
    step = rules.worker_adjustment_step(knowledge)
    return rules.minimum_workers(die, target, free_step=free_step, per_worker=step)


def _valid_placements(
    state: GameState,
    player_index: int,
    tile_id: int,
    *,
    die: int | None = None,
):
    player = state.players[player_index]
    tile = _tile(tile_id)
    knowledge_subtypes = _knowledge_subtypes(state, player_index)
    spaces = _board_spaces(player.board_id)
    tiles = _tiles_by_id()
    occupied = player.estate
    results = []
    for space in spaces:
        if space.id in occupied:
            continue
        if not any(neighbor in occupied for neighbor in space.neighbors):
            continue
        if tile.kind != space.kind:
            continue
        if tile.kind == "building" and 1 not in knowledge_subtypes:
            duplicate = False
            for other_space_id, other_tile_id in occupied.items():
                if spaces[other_space_id].region != space.region:
                    continue
                other = tiles[other_tile_id]
                if other.kind == "building" and other.subtype == tile.subtype:
                    duplicate = True
                    break
            if duplicate:
                continue
        cost = 0
        if die is not None:
            free_step = rules.placement_free_step(tile.kind, knowledge_subtypes)
            cost = _primary_workers(state, player_index, die, space.number, free_step)
            if cost > player.workers:
                continue
        results.append((space, cost))
    return results


def _take_actions_for_tile(state: GameState, player_index: int, die_slot: int, depot: int, tile_id: int):
    player = state.players[player_index]
    free_step = rules.take_free_step(_knowledge_subtypes(state, player_index))
    cost = _primary_workers(state, player_index, state.dice[player_index][die_slot], depot, free_step)
    if cost > player.workers:
        return []
    return [
        Action("take", die=die_slot, tile=tile_id, discard=discard)
        for discard in _discard_choices(player)
    ]


def _die_actions(state: GameState, die_slot: int) -> list[Action]:
    player_index = state.current_player
    player = state.players[player_index]
    die = state.dice[player_index][die_slot]
    actions = [Action("workers", die=die_slot)]
    for depot, tile_id in _numbered_tiles(state):
        actions.extend(_take_actions_for_tile(state, player_index, die_slot, depot, tile_id))
    for color, count in player.goods.items():
        if count <= 0:
            continue
        cost = _primary_workers(state, player_index, die, color, False)
        if cost <= player.workers:
            actions.append(Action("sell", die=die_slot, goods=(color,)))
    for tile_id in player.storage:
        for space, _cost in _valid_placements(state, player_index, tile_id, die=die):
            actions.append(Action("place", die=die_slot, tile=tile_id, space=space.id))
    return actions


def _buy_actions(state: GameState) -> list[Action]:
    player_index = state.current_player
    player = state.players[player_index]
    if state.bought[player_index] or player.silver < 2:
        return []
    candidates = list(state.black_depot)
    if _has_knowledge(state, player_index, 6):
        candidates.extend(tile_id for _depot, tile_id in _numbered_tiles(state))
    return [
        Action("buy", tile=tile_id, discard=discard)
        for tile_id in candidates
        for discard in _discard_choices(player)
    ]


def _free_take_actions(state: GameState, kinds: set[str] | None) -> list[Action]:
    player = state.players[state.current_player]
    actions = []
    for _depot, tile_id in _numbered_tiles(state):
        if kinds is not None and _tile(tile_id).kind not in kinds:
            continue
        for discard in _discard_choices(player):
            actions.append(Action("take", tile=tile_id, discard=discard))
    return actions


def _free_place_actions(state: GameState) -> list[Action]:
    player_index = state.current_player
    player = state.players[player_index]
    actions = []
    for tile_id in player.storage:
        for space, _cost in _valid_placements(
            state,
            player_index,
            tile_id,
            die=None,
        ):
            actions.append(Action("place", tile=tile_id, space=space.id))
    return actions


def _free_sell_actions(state: GameState) -> list[Action]:
    player = state.players[state.current_player]
    return [
        Action("sell", goods=(color,))
        for color, count in player.goods.items()
        if count > 0
    ]


def _depot_selections(state: GameState) -> list[tuple[int, ...]]:
    depots = sorted(state.depots)
    selections = [(depot,) for depot in depots]
    if _has_knowledge(state, state.current_player, 5):
        for left, right in combinations(depots, 2):
            if abs(left - right) == 1 or {left, right} == {1, 6}:
                selections.append((left, right))
    return selections


def _collect_actions(state: GameState) -> list[Action]:
    player = state.players[state.current_player]
    existing = rules.goods_types(player.goods)
    free_slots = max(0, 3 - len(existing))
    actions = []
    for depots in _depot_selections(state):
        present: list[int] = []
        for depot in depots:
            present.extend(state.goods_depots[depot])
        available = set(present)
        forced = existing & available
        new_colors = available - existing
        if len(new_colors) <= free_slots:
            new_choices = (tuple(sorted(new_colors)),)
        else:
            new_choices = tuple(combinations(sorted(new_colors), free_slots))
        for chosen_new in new_choices:
            actual = tuple(sorted(forced | set(chosen_new)))
            actions.append(Action("collect", depots=tuple(depots), goods=actual))
    return actions


def _has_storable_goods(state: GameState, player_index: int) -> bool:
    existing = rules.goods_types(state.players[player_index].goods)
    full = len(existing) >= 3
    return any(
        color in existing or not full
        for tiles in state.goods_depots.values()
        for color in tiles
    )


def _pending_actions(state: GameState) -> list[Action]:
    pending = state.pending[-1].kind
    player_index = state.current_player
    if pending == "castle":
        actions = [Action("workers")]
        actions.extend(_free_take_actions(state, None))
        actions.extend(_free_sell_actions(state))
        actions.extend(_free_place_actions(state))
        return actions
    if pending == "warehouse":
        return _free_sell_actions(state) + [Action("skip")]
    if pending == "carpenter":
        return _free_take_actions(state, {"building"}) + [Action("skip")]
    if pending == "church":
        return _free_take_actions(state, {"mine", "knowledge", "castle"}) + [Action("skip")]
    if pending == "market":
        return _free_take_actions(state, {"ship", "animal"}) + [Action("skip")]
    if pending == "cityhall":
        return _free_place_actions(state) + [Action("skip")]
    if pending == "ship_collect":
        return _collect_actions(state)
    raise RuntimeError(f"unknown pending effect: {pending}")


def legal_actions(state: GameState) -> tuple[Action, ...]:
    if state.game_over:
        return ()
    if state.phase == 0:
        return tuple(
            Action("choose_starting_castle", space=space.id)
            for space in _board_spaces(state.players[state.current_player].board_id)
            if space.kind == "castle"
        )
    if state.pending:
        return _sorted_actions(_pending_actions(state))
    player_index = state.current_player
    actions = []
    for die_slot in (0, 1):
        if not state.dice_used[player_index][die_slot]:
            actions.extend(_die_actions(state, die_slot))
    actions.extend(_buy_actions(state))
    if all(state.dice_used[player_index]):
        actions.append(Action("end_turn"))
    return _sorted_actions(actions)


def _take_tile_from_board(state: GameState, tile_id: int) -> int:
    for depot in sorted(state.depots):
        tiles = state.depots[depot]
        if tile_id in tiles:
            tiles.remove(tile_id)
            return depot
    state.black_depot.remove(tile_id)
    return 0


def _store_tile(state: GameState, player_index: int, tile_id: int, discard: int) -> None:
    player = state.players[player_index]
    if len(player.storage) >= 3 and discard in player.storage:
        player.storage.remove(discard)
        state.discarded_tiles.append(discard)
    player.storage.append(tile_id)


def _apply_take(state: GameState, action: Action, events: list[Event]) -> None:
    player_index = state.current_player
    player = state.players[player_index]
    free = action.die < 0
    if not free:
        state.dice_used[player_index][action.die] = True
        depot = next(
            depot for depot, tiles in state.depots.items() if action.tile in tiles
        )
        free_step = rules.take_free_step(_knowledge_subtypes(state, player_index))
        cost = _primary_workers(
            state,
            player_index,
            state.dice[player_index][action.die],
            depot,
            free_step,
        )
        player.workers -= cost
    else:
        state.pending.pop()
        depot = next(
            depot for depot, tiles in state.depots.items() if action.tile in tiles
        )
        cost = 0
    _take_tile_from_board(state, action.tile)
    _store_tile(state, player_index, action.tile, action.discard)
    events.append(
        Event(
            "take",
            {
                "player": player_index,
                "tile": action.tile,
                "depot": depot,
                "discard": action.discard,
                "workers": cost,
            },
        )
    )


def _move_ship(state: GameState, player_index: int, events: list[Event]) -> None:
    old_position = state.ship_positions[player_index]
    old_level = state.ship_levels[player_index]
    new_position = old_position + 1
    for other in range(2):
        if other != player_index and state.ship_positions[other] == old_position:
            if state.ship_levels[other] > old_level:
                state.ship_levels[other] -= 1
    occupied_levels = [
        state.ship_levels[other]
        for other in range(2)
        if other != player_index and state.ship_positions[other] == new_position
    ]
    state.ship_positions[player_index] = new_position
    state.ship_levels[player_index] = max(occupied_levels, default=0) + 1
    state.shipping_order = tuple(
        sorted(
            range(2),
            key=lambda player: (state.ship_positions[player], state.ship_levels[player]),
            reverse=True,
        )
    )
    events.append(
        Event(
            "ship_order",
            {
                "player": player_index,
                "position": new_position,
                "level": state.ship_levels[player_index],
                "order": state.shipping_order,
            },
        )
    )


def _score_animals(state: GameState, player_index: int, space_id: int, tile_id: int) -> int:
    player = state.players[player_index]
    tile = _tile(tile_id)
    if tile.kind != "animal":
        return 0
    region = _space(state, player_index, space_id).region
    spaces = _board_spaces(player.board_id)
    tiles = _tiles_by_id()
    scored_tiles = 0
    points = 0
    for other_space_id, other_tile_id in player.estate.items():
        if spaces[other_space_id].region != region:
            continue
        other = tiles[other_tile_id]
        if other.kind == "animal" and other.subtype == tile.subtype:
            scored_tiles += 1
            points += other.count
    if _has_knowledge(state, player_index, 7):
        points += scored_tiles
    return points


def _score_region_and_color(
    state: GameState,
    player_index: int,
    space_id: int,
    events: list[Event],
) -> None:
    player = state.players[player_index]
    spaces = _board_spaces(player.board_id)
    placed_space = spaces[space_id]
    region_spaces = [space for space in spaces if space.region == placed_space.region]
    if all(space.id in player.estate for space in region_spaces):
        points = rules.region_value(len(region_spaces)) + rules.phase_region_bonus(state.phase)
        player.points += points
        events.append(
            Event(
                "region_complete",
                {
                    "player": player_index,
                    "region": placed_space.region,
                    "size": len(region_spaces),
                    "points": points,
                },
            )
        )
    kind_spaces = [space for space in spaces if space.kind == placed_space.kind]
    if not all(space.id in player.estate for space in kind_spaces):
        return
    claims = state.bonus_claims.setdefault(placed_space.kind, [])
    if len(claims) >= 2 or player_index in claims:
        return
    size = "large" if not claims else "small"
    points = 5 if size == "large" else 2
    claims.append(player_index)
    player.bonus_tiles[placed_space.kind] = size
    player.points += points
    events.append(
        Event(
            "bonus",
            {
                "player": player_index,
                "kind": placed_space.kind,
                "size": size,
                "points": points,
            },
        )
    )


def _apply_placed_tile_effect(
    state: GameState,
    player_index: int,
    space_id: int,
    tile_id: int,
    events: list[Event],
) -> None:
    tile = _tile(tile_id)
    player = state.players[player_index]
    if tile.kind == "knowledge":
        events.append(Event("knowledge", {"player": player_index, "subtype": tile.subtype}))
    elif tile.kind == "castle":
        state.pending.append(Pending("castle"))
        events.append(Event("pending", {"player": player_index, "kind": "castle"}))
    elif tile.kind == "ship":
        _move_ship(state, player_index, events)
        if _has_storable_goods(state, player_index):
            state.pending.append(Pending("ship_collect"))
            events.append(Event("pending", {"player": player_index, "kind": "ship_collect"}))
        else:
            events.append(Event("collect", {"player": player_index, "depots": (), "goods": ()}))
    elif tile.kind == "building":
        subtype = tile.subtype
        if subtype == "warehouse":
            state.pending.append(Pending("warehouse"))
            events.append(Event("pending", {"player": player_index, "kind": "warehouse"}))
        elif subtype == "carpenter":
            state.pending.append(Pending("carpenter"))
            events.append(Event("pending", {"player": player_index, "kind": "carpenter"}))
        elif subtype == "church":
            state.pending.append(Pending("church"))
            events.append(Event("pending", {"player": player_index, "kind": "church"}))
        elif subtype == "market":
            state.pending.append(Pending("market"))
            events.append(Event("pending", {"player": player_index, "kind": "market"}))
        elif subtype == "boardinghouse":
            player.workers += 4
            events.append(Event("workers", {"player": player_index, "count": 4, "silver": 0}))
        elif subtype == "bank":
            player.silver += 2
            events.append(Event("silver", {"player": player_index, "count": 2}))
        elif subtype == "cityhall":
            state.pending.append(Pending("cityhall"))
            events.append(Event("pending", {"player": player_index, "kind": "cityhall"}))
        elif subtype == "watchtower":
            player.points += 4
            events.append(Event("points", {"player": player_index, "points": 4, "reason": "watchtower"}))


def _apply_place(state: GameState, action: Action, events: list[Event]) -> None:
    player_index = state.current_player
    player = state.players[player_index]
    free = action.die < 0
    if free:
        state.pending.pop()
        cost = 0
    else:
        state.dice_used[player_index][action.die] = True
        knowledge = _knowledge_subtypes(state, player_index)
        tile = _tile(action.tile)
        free_step = rules.placement_free_step(tile.kind, knowledge)
        target = _space(state, player_index, action.space).number
        cost = _primary_workers(
            state,
            player_index,
            state.dice[player_index][action.die],
            target,
            free_step,
        )
        player.workers -= cost
    player.storage.remove(action.tile)
    player.estate[action.space] = action.tile
    events.append(
        Event(
            "place",
            {
                "player": player_index,
                "tile": action.tile,
                "space": action.space,
                "workers": cost,
            },
        )
    )
    animal_points = _score_animals(state, player_index, action.space, action.tile)
    if animal_points:
        player.points += animal_points
        events.append(
            Event(
                "points",
                {
                    "player": player_index,
                    "points": animal_points,
                    "reason": "animals",
                },
            )
        )
    _score_region_and_color(state, player_index, action.space, events)
    _apply_placed_tile_effect(state, player_index, action.space, action.tile, events)


def _apply_sell(state: GameState, action: Action, events: list[Event]) -> None:
    player_index = state.current_player
    player = state.players[player_index]
    free = action.die < 0
    color = action.goods[0]
    if free:
        state.pending.pop()
        cost = 0
    else:
        state.dice_used[player_index][action.die] = True
        cost = _primary_workers(
            state,
            player_index,
            state.dice[player_index][action.die],
            color,
            False,
        )
        player.workers -= cost
    count = player.goods.pop(color)
    player.sold_goods[color] = player.sold_goods.get(color, 0) + count
    knowledge = _knowledge_subtypes(state, player_index)
    silver = rules.sale_silver(knowledge)
    points = rules.sale_points(count)
    worker_bonus = rules.sale_worker_bonus(knowledge)
    player.silver += silver
    player.points += points
    player.workers += worker_bonus
    events.append(
        Event(
            "sell",
            {
                "player": player_index,
                "goods": color,
                "count": count,
                "silver": silver,
                "points": points,
                "workers": worker_bonus,
                "adjust_workers": cost,
            },
        )
    )


def _apply_workers(state: GameState, action: Action, events: list[Event]) -> None:
    player_index = state.current_player
    player = state.players[player_index]
    if action.die >= 0:
        state.dice_used[player_index][action.die] = True
    else:
        state.pending.pop()
    knowledge = _knowledge_subtypes(state, player_index)
    count = rules.workers_from_action(knowledge)
    silver = 1 if 13 in knowledge else 0
    player.workers += count
    player.silver += silver
    events.append(Event("workers", {"player": player_index, "count": count, "silver": silver}))


def _apply_buy(state: GameState, action: Action, events: list[Event]) -> None:
    player_index = state.current_player
    player = state.players[player_index]
    player.silver -= 2
    state.bought[player_index] = True
    depot = _take_tile_from_board(state, action.tile)
    _store_tile(state, player_index, action.tile, action.discard)
    events.append(
        Event(
            "buy",
            {
                "player": player_index,
                "tile": action.tile,
                "depot": depot,
                "discard": action.discard,
            },
        )
    )


def _apply_collect(state: GameState, action: Action, events: list[Event]) -> None:
    player_index = state.current_player
    player = state.players[player_index]
    state.pending.pop()
    selected = set(action.goods)
    taken = Counter()
    for depot in action.depots:
        remaining = []
        for color in state.goods_depots[depot]:
            if color in selected:
                taken[color] += 1
            else:
                remaining.append(color)
        state.goods_depots[depot] = remaining
    for color, count in taken.items():
        player.goods[color] = player.goods.get(color, 0) + count
    events.append(
        Event(
            "collect",
            {
                "player": player_index,
                "depots": action.depots,
                "goods": tuple(sorted(taken)),
                "counts": dict(sorted(taken.items())),
            },
        )
    )


def _mine_income(state: GameState, events: list[Event]) -> None:
    tiles = _tiles_by_id()
    for player_index, player in enumerate(state.players):
        mines = sum(1 for tile_id in player.estate.values() if tiles[tile_id].kind == "mine")
        if not mines:
            continue
        workers = mines if _has_knowledge(state, player_index, 2) else 0
        player.silver += mines
        player.workers += workers
        events.append(
            Event(
                "mine_income",
                {"player": player_index, "mines": mines, "silver": mines, "workers": workers},
            )
        )


def _final_score(state: GameState, events: list[Event]) -> None:
    data = catalog
    tiles = _tiles_by_id()
    for player_index, player in enumerate(state.players):
        knowledge = _knowledge_subtypes(state, player_index)
        building_counts = Counter(
            tiles[tile_id].subtype
            for tile_id in player.estate.values()
            if tiles[tile_id].kind == "building"
        )
        animal_types = {
            tiles[tile_id].subtype
            for tile_id in player.estate.values()
            if tiles[tile_id].kind == "animal"
        }
        knowledge_points, breakdown = rules.knowledge_score(
            knowledge,
            player.sold_goods,
            building_counts,
            animal_types,
            len(player.bonus_tiles),
            data.KNOWLEDGE_BUILDINGS,
        )
        unsold_goods = sum(player.goods.values())
        worker_points = player.workers // 2
        player.points += knowledge_points + unsold_goods + player.silver + worker_points
        events.append(
            Event(
                "final_score",
                {
                    "player": player_index,
                    "knowledge": knowledge_points,
                    "knowledge_breakdown": breakdown,
                    "unsold_goods": unsold_goods,
                    "silver": player.silver,
                    "workers": worker_points,
                    "total": player.points,
                },
            )
        )
    scores = (state.players[0].points, state.players[1].points)
    occupied = (len(state.players[0].estate), len(state.players[1].estate))
    winner, payoff = rules.determine_winner(scores, occupied, state.shipping_order)
    state.result = GameResult(scores=scores, occupied=occupied, winner=winner, payoffs=payoff)
    state.game_over = True
    events.append(
        Event(
            "game_end",
            {
                "scores": scores,
                "occupied": occupied,
                "shipping_order": state.shipping_order,
                "winner": winner,
                "payoff": payoff,
            },
        )
    )


def _end_phase(state: GameState, events: list[Event]) -> None:
    _mine_income(state, events)
    events.append(Event("phase_end", {"phase": state.phase, "round": state.round}))
    if state.phase == 5:
        _final_score(state, events)
        return
    state.phase += 1
    state.round = 1
    _setup_phase(state, events)
    _start_round(state, events)


def _finish_turn(state: GameState, events: list[Event]) -> None:
    player_index = state.current_player
    events.append(Event("turn_end", {"player": player_index}))
    if state.turn_pos + 1 < len(state.round_order):
        state.turn_pos += 1
        state.current_player = state.round_order[state.turn_pos]
        events.append(Event("turn", {"player": state.current_player}))
        return
    if state.round < 5:
        state.round += 1
        _start_round(state, events)
        return
    _end_phase(state, events)


def _choose_starting_castle(state: GameState, action: Action, events: list[Event]) -> None:
    player = state.current_player
    _validate_starting_castle(catalog.BOARDS[state.players[player].board_id], action.space)
    choices = state.starting_castles
    assert choices is not None
    choices[player] = action.space
    if choices[1 - player] is None:
        state.current_player = 1 - player
    else:
        _start_game(state, choices, events)


def step(state: GameState, action: Action, *, check_legal: bool = False) -> tuple[Event, ...]:
    if check_legal and action not in legal_actions(state):
        raise ValueError(f"illegal action: {action!r}")
    events: list[Event] = []
    if state.phase == 0:
        if action.kind != "choose_starting_castle":
            raise ValueError("players must choose starting castles before the first round")
        _choose_starting_castle(state, action, events)
    elif action.kind == "take":
        _apply_take(state, action, events)
    elif action.kind == "place":
        _apply_place(state, action, events)
    elif action.kind == "sell":
        _apply_sell(state, action, events)
    elif action.kind == "workers":
        _apply_workers(state, action, events)
    elif action.kind == "buy":
        _apply_buy(state, action, events)
    elif action.kind == "collect":
        _apply_collect(state, action, events)
    elif action.kind == "skip":
        pending = state.pending.pop()
        events.append(Event("skip", {"player": state.current_player, "kind": pending.kind}))
    elif action.kind == "end_turn":
        _finish_turn(state, events)
    else:
        raise ValueError(f"unknown action kind: {action.kind}")
    state.last_events = tuple(events)
    return tuple(events)


def clone(state: GameState) -> GameState:
    return copy.deepcopy(state)


def resample_future(state: GameState, seed: int) -> GameState:
    result = clone(state)
    result.rng = SplitMix64.from_seed(seed)
    return result
