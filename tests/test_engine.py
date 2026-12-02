from __future__ import annotations

import pytest

from burgundy import Action, legal_actions, new_game, step
from burgundy.catalog import BOARDS, KNOWLEDGE_BUILDINGS, TILES
from burgundy.model import Pending


def _tile_id(kind: str, subtype: str | None = None, *, black: bool | None = None) -> int:
    for tile in TILES:
        if tile.kind != kind:
            continue
        if subtype is not None and tile.subtype != subtype:
            continue
        if black is not None and tile.black != black:
            continue
        return tile.id
    raise AssertionError((kind, subtype, black))


def _knowledge_id(number: int) -> int:
    return _tile_id("knowledge", str(number))


def _clear_scoring_resources(state) -> None:
    for player in state.players:
        player.storage = []
        player.goods = {}
        player.sold_goods = {}
        player.workers = 0
        player.silver = 0
        player.points = 0
        player.bonus_tiles = {}


def _finish_game(state, *, round_order=(0, 1), shipping_order=None):
    if shipping_order is not None:
        state.shipping_order = shipping_order
    state.phase = 5
    state.round = 5
    state.round_order = tuple(round_order)
    state.turn_pos = len(state.round_order) - 1
    state.current_player = state.round_order[-1]
    state.pending = []
    state.dice_used = [[True, True], [True, True]]
    state.bought = [True, True]
    events = step(state, Action("end_turn"), check_legal=True)
    assert state.game_over
    return events


def _place_building_isolated(state, subtype: str):
    player_index = state.current_player
    player = state.players[player_index]
    player.estate.setdefault(24, _tile_id("mine", black=False))
    tile = _tile_id("building", subtype, black=False)
    player.storage = [tile]
    state.dice[player_index] = [5, 6]
    state.dice_used[player_index] = [False, False]
    action = Action("place", die=0, tile=tile, space=23)
    assert action in legal_actions(state)
    return tile, step(state, action, check_legal=True)


def _placement_cost(
    *,
    kind: str,
    space: int,
    die: int,
    extra_knowledge: int | None = None,
    neighbor: tuple[int, str] | None = None,
) -> int:
    state = new_game(seed=101)
    player = state.players[0]
    player.estate[30] = _knowledge_id(8)
    if extra_knowledge is not None:
        player.estate[3] = _knowledge_id(extra_knowledge)
    if neighbor is not None:
        neighbor_space, neighbor_kind = neighbor
        player.estate[neighbor_space] = _tile_id(neighbor_kind, black=False)
    tile = _tile_id(kind, black=False)
    player.storage = [tile]
    player.workers = 10
    state.dice[0] = [die, 6]
    state.dice_used[0] = [False, False]
    action = Action("place", die=0, tile=tile, space=space)
    assert action in legal_actions(state)
    step(state, action, check_legal=True)
    return 10 - player.workers


def _take_cost(*, with_knowledge_12: bool) -> int:
    state = new_game(seed=102)
    player = state.players[0]
    player.workers = 5
    player.estate[30] = _knowledge_id(8)
    if with_knowledge_12:
        player.estate[3] = _knowledge_id(12)
    state.dice[0] = [6, 3]
    state.dice_used[0] = [False, False]
    tile = state.depots[1][0]
    action = Action("take", die=0, tile=tile)
    assert action in legal_actions(state)
    step(state, action, check_legal=True)
    return 5 - player.workers


def test_setup_enters_first_round_with_two_plain_starting_castles():
    state = new_game(seed=42, board_ids=(1, 1), first_player=1)

    assert (state.phase, state.round, state.current_player, state.turn_pos) == (1, 1, 1, 0)
    assert state.round_order == (1, 0)
    assert [player.workers for player in state.players] == [2, 1]
    assert [player.silver for player in state.players] == [1, 1]
    for player in state.players:
        assert set(player.estate) == {18}
        castle = TILES[next(iter(player.estate.values()))]
        assert castle.kind == "castle"
        assert not castle.black
        assert player.points == 0
        assert player.storage == []
        assert sum(player.goods.values()) == 3
    assert next(iter(state.players[0].estate.values())) != next(iter(state.players[1].estate.values()))

    assert sorted(state.depots) == list(range(1, 7))
    assert all(len(tiles) == 2 for tiles in state.depots.values())
    assert len(state.black_depot) == 4
    assert len(state.round_goods) == 5
    assert sum(len(tiles) for tiles in state.goods_depots.values()) == 1
    assert state.last_events[0].kind == "setup"
    assert legal_actions(state)


@pytest.mark.parametrize(("die", "depot", "cost"), [(1, 6, 1), (6, 4, 2), (4, 2, 2)])
def test_take_uses_minimum_circular_die_adjustment(die, depot, cost):
    state = new_game(seed=43)
    player_index = state.current_player
    player = state.players[player_index]
    player.workers = 5
    state.dice[player_index] = [die, 3]
    state.dice_used[player_index] = [False, False]
    tile = state.depots[depot][0]

    action = Action("take", die=0, tile=tile)
    assert action in legal_actions(state)
    step(state, action, check_legal=True)

    assert player.workers == 5 - cost
    assert tile in player.storage
    assert tile not in state.depots[depot]
    assert state.dice_used[player_index][0]


def test_place_sell_and_workers_main_actions_consume_one_die_each():
    place_state = new_game(seed=44)
    place_player = place_state.players[place_state.current_player]
    knowledge = _knowledge_id(1)
    place_player.storage = [knowledge]
    place_state.dice[place_state.current_player] = [1, 6]
    place_state.dice_used[place_state.current_player] = [False, False]
    place_action = Action("place", die=0, tile=knowledge, space=12)
    assert place_action in legal_actions(place_state)
    step(place_state, place_action, check_legal=True)
    assert place_player.storage == []
    assert place_player.estate[12] == knowledge
    assert place_state.dice_used[place_state.current_player] == [True, False]

    sell_state = new_game(seed=45)
    sell_player = sell_state.players[sell_state.current_player]
    sell_player.goods = {2: 3}
    sell_player.silver = 0
    sell_player.workers = 0
    sell_player.points = 0
    sell_state.dice[sell_state.current_player] = [2, 6]
    sell_state.dice_used[sell_state.current_player] = [False, False]
    sell_action = Action("sell", die=0, goods=(2,))
    assert sell_action in legal_actions(sell_state)
    step(sell_state, sell_action, check_legal=True)
    assert sell_player.goods == {}
    assert sell_player.sold_goods == {2: 3}
    assert (sell_player.silver, sell_player.workers, sell_player.points) == (1, 0, 6)
    assert sell_state.dice_used[sell_state.current_player] == [True, False]

    worker_state = new_game(seed=46)
    worker_player = worker_state.players[worker_state.current_player]
    worker_player.workers = 0
    worker_player.silver = 0
    worker_state.dice[worker_state.current_player] = [4, 6]
    worker_state.dice_used[worker_state.current_player] = [False, False]
    worker_action = Action("workers", die=0)
    assert worker_action in legal_actions(worker_state)
    step(worker_state, worker_action, check_legal=True)
    assert worker_player.workers == 2
    assert worker_player.silver == 0
    assert worker_state.dice_used[worker_state.current_player] == [True, False]


def test_knowledge_1_allows_duplicate_building_in_one_city():
    state = new_game(seed=47)
    player = state.players[state.current_player]
    banks = [tile.id for tile in TILES if tile.kind == "building" and tile.subtype == "bank" and not tile.black]
    player.estate[8] = banks[0]
    player.storage = [banks[1]]
    player.workers = 10
    state.dice[state.current_player] = [2, 3]
    state.dice_used[state.current_player] = [False, False]

    assert not any(action.kind == "place" and action.space in (13, 14) for action in legal_actions(state))

    player.estate[3] = _knowledge_id(1)
    action = Action("place", die=0, tile=banks[1], space=13)
    assert action in legal_actions(state)
    step(state, action, check_legal=True)
    assert player.estate[13] == banks[1]


def test_knowledge_2_adds_mine_workers_at_last_phase_income():
    state = new_game(seed=48)
    _clear_scoring_resources(state)
    player = state.players[0]
    player.estate[3] = _knowledge_id(2)
    player.estate[24] = _tile_id("mine", black=False)
    player.estate[29] = next(tile.id for tile in TILES if tile.kind == "mine" and not tile.black and tile.id != player.estate[24])

    events = _finish_game(state, round_order=(1, 0))

    mine_event = next(event for event in events if event.kind == "mine_income" and event.data["player"] == 0)
    assert mine_event.data["mines"] == 2
    assert mine_event.data["silver"] == 2
    assert mine_event.data["workers"] == 2
    assert state.result.scores == (3, 0)
    assert state.result.payoffs == (1, -1)


def test_knowledge_3_and_4_boost_sale():
    state = new_game(seed=49)
    player = state.players[state.current_player]
    player.goods = {2: 3}
    player.estate[3] = _knowledge_id(3)
    player.estate[7] = _knowledge_id(4)
    player.silver = 0
    player.workers = 0
    player.points = 0
    state.dice[state.current_player] = [2, 6]
    state.dice_used[state.current_player] = [False, False]

    action = Action("sell", die=0, goods=(2,))
    assert action in legal_actions(state)
    step(state, action, check_legal=True)

    assert player.goods == {}
    assert player.sold_goods == {2: 3}
    assert (player.silver, player.workers, player.points) == (2, 1, 6)


def test_knowledge_5_joins_depots_6_and_1_and_takes_every_storable_type():
    state = new_game(seed=50)
    player = state.players[state.current_player]
    player.goods = {}
    state.goods_depots = {depot: [] for depot in range(1, 7)}
    state.goods_depots[1] = [1, 2]
    state.goods_depots[6] = [3]
    state.pending = [Pending("ship_collect")]

    assert not any(action.kind == "collect" and action.depots == (1, 6) for action in legal_actions(state))

    player.estate[3] = _knowledge_id(5)
    actions = [action for action in legal_actions(state) if action.kind == "collect" and action.depots == (1, 6)]
    assert actions == [Action("collect", depots=(1, 6), goods=(1, 2, 3))]
    assert Action("collect", depots=(1, 6), goods=(1, 2)) not in legal_actions(state)

    step(state, actions[0], check_legal=True)
    assert player.goods == {1: 1, 2: 1, 3: 1}
    assert all(tiles == [] for tiles in state.goods_depots.values())
    assert state.pending == []


@pytest.mark.parametrize(("existing", "expected_choices"), [({}, 20), ({1: 1}, 10), ({1: 1, 2: 1}, 4), ({1: 1, 2: 1, 3: 1}, 1)])
def test_knowledge_5_ship_capacity_forces_existing_and_fills_free_slots(existing, expected_choices):
    state = new_game(seed=51)
    player = state.players[state.current_player]
    player.goods = dict(existing)
    player.estate[3] = _knowledge_id(5)
    state.goods_depots = {depot: [] for depot in range(1, 7)}
    state.goods_depots[1] = [1, 2, 3, 4]
    state.goods_depots[6] = [5, 6]
    state.pending = [Pending("ship_collect")]

    actions = [action for action in legal_actions(state) if action.kind == "collect" and action.depots == (1, 6)]
    assert len(actions) == expected_choices
    for action in actions:
        assert len(action.goods) == 3
        assert set(existing) <= set(action.goods)
        assert len(set(action.goods) - set(existing)) == 3 - len(existing)
    assert len({action.goods for action in actions}) == expected_choices


def test_knowledge_6_buys_numbered_depot_but_still_costs_two_and_only_once():
    state = new_game(seed=52)
    player_index = state.current_player
    player = state.players[player_index]
    player.silver = 2
    player.storage = []
    numbered = state.depots[1][0]

    assert not any(action.kind == "buy" and action.tile == numbered for action in legal_actions(state))

    player.estate[3] = _knowledge_id(6)
    action = next(action for action in legal_actions(state) if action.kind == "buy" and action.tile == numbered)
    step(state, action, check_legal=True)

    assert player.silver == 0
    assert numbered in player.storage
    assert state.bought[player_index]
    assert state.dice_used[player_index] == [False, False]
    assert not any(candidate.kind == "buy" for candidate in legal_actions(state))


def test_no_buy_during_a_pending_chain():
    state = new_game(seed=53)
    player = state.players[state.current_player]
    player.silver = 10
    state.pending = [Pending("cityhall")]

    actions = legal_actions(state)
    assert Action("skip") in actions
    assert not any(action.kind == "buy" for action in actions)


@pytest.mark.parametrize(("with_knowledge", "expected"), [(False, 5), (True, 7)])
def test_knowledge_7_scores_one_extra_per_animal_tile_in_the_pasture(with_knowledge, expected):
    state = new_game(seed=54)
    player = state.players[state.current_player]
    player.estate[0] = _tile_id("animal", "chicken", black=False)
    if with_knowledge:
        player.estate[3] = _knowledge_id(7)
    player.storage = [
        next(
            tile.id
            for tile in TILES
            if tile.kind == "animal" and tile.subtype == "chicken" and not tile.black and tile.count == 3
        )
    ]
    player.points = 0
    player.workers = 10
    state.dice[state.current_player] = [2, 6]
    state.dice_used[state.current_player] = [False, False]

    action = Action("place", die=0, tile=player.storage[0], space=4)
    assert action in legal_actions(state)
    step(state, action, check_legal=True)
    assert player.points == expected


@pytest.mark.parametrize(
    ("kind", "space", "die", "knowledge", "neighbor", "base_cost", "reduced_cost"),
    [
        ("building", 11, 6, 9, None, 2, 1),
        ("ship", 17, 5, 10, None, 2, 1),
        ("animal", 0, 1, 10, (1, "castle"), 1, 0),
        ("castle", 6, 1, 11, (11, "building"), 1, 0),
        ("mine", 24, 1, 11, None, 2, 1),
        ("knowledge", 12, 4, 11, None, 2, 1),
    ],
)
def test_knowledge_8_combines_with_9_to_11_for_matching_tile_kinds(
    kind, space, die, knowledge, neighbor, base_cost, reduced_cost
):
    assert _placement_cost(kind=kind, space=space, die=die, neighbor=neighbor) == base_cost
    assert (
        _placement_cost(
            kind=kind,
            space=space,
            die=die,
            extra_knowledge=knowledge,
            neighbor=neighbor,
        )
        == reduced_cost
    )


@pytest.mark.parametrize(
    ("kind", "space", "die", "knowledge", "neighbor"),
    [("ship", 17, 5, 9, None), ("building", 11, 6, 10, None), ("animal", 0, 1, 11, (1, "castle"))],
)
def test_knowledge_9_to_11_do_not_help_other_tile_kinds(kind, space, die, knowledge, neighbor):
    base_cost = _placement_cost(kind=kind, space=space, die=die, neighbor=neighbor)
    assert (
        _placement_cost(
            kind=kind,
            space=space,
            die=die,
            extra_knowledge=knowledge,
            neighbor=neighbor,
        )
        == base_cost
    )


def test_knowledge_8_combines_with_12_when_taking_tiles():
    assert _take_cost(with_knowledge_12=False) == 1
    assert _take_cost(with_knowledge_12=True) == 0


@pytest.mark.parametrize(("knowledge", "workers", "silver"), [(13, 2, 1), (14, 4, 0)])
def test_knowledge_13_and_14_change_only_the_worker_action(knowledge, workers, silver):
    state = new_game(seed=55)
    player = state.players[state.current_player]
    player.estate[3] = _knowledge_id(knowledge)
    player.workers = 0
    player.silver = 0
    state.dice[state.current_player] = [1, 6]
    state.dice_used[state.current_player] = [False, False]

    action = Action("workers", die=0)
    assert action in legal_actions(state)
    step(state, action, check_legal=True)
    assert (player.workers, player.silver) == (workers, silver)


def test_knowledge_13_does_not_add_silver_to_a_boarding_house():
    state = new_game(seed=56)
    player = state.players[state.current_player]
    player.estate[3] = _knowledge_id(13)
    player.workers = 0
    player.silver = 0
    _place_building_isolated(state, "boardinghouse")
    assert (player.workers, player.silver) == (4, 0)


def test_warehouse_may_sell_or_skip_without_a_die():
    state = new_game(seed=57)
    player = state.players[state.current_player]
    player.goods = {1: 2}
    _place_building_isolated(state, "warehouse")
    assert state.pending[-1].kind == "warehouse"

    actions = legal_actions(state)
    assert Action("sell", goods=(1,)) in actions
    assert Action("skip") in actions
    step(state, Action("skip"), check_legal=True)
    assert player.goods == {1: 2}
    assert state.pending == []


@pytest.mark.parametrize(
    ("subtype", "allowed"),
    [
        ("carpenter", {"building"}),
        ("church", {"mine", "knowledge", "castle"}),
        ("market", {"ship", "animal"}),
    ],
)
def test_optional_take_buildings_skip_and_only_offer_matching_numbered_tiles(subtype, allowed):
    state = new_game(seed=58)
    _place_building_isolated(state, subtype)
    assert state.pending[-1].kind == subtype
    state.black_depot = [next(tile.id for tile in TILES if tile.black and tile.kind in allowed)]

    actions = legal_actions(state)
    assert Action("skip") in actions
    takes = [action for action in actions if action.kind == "take"]
    numbered = {tile_id for tiles in state.depots.values() for tile_id in tiles}
    assert takes
    assert {TILES[action.tile].kind for action in takes} == allowed
    assert all(action.tile in numbered for action in takes)
    assert all(action.tile not in state.black_depot for action in takes)
    assert all(action.die == -1 for action in takes)

    step(state, Action("skip"), check_legal=True)
    assert state.pending == []


@pytest.mark.parametrize(
    ("subtype", "expected"),
    [("boardinghouse", (4, 0, 0)), ("bank", (0, 2, 0)), ("watchtower", (0, 0, 4))],
)
def test_building_immediate_resource_effects(subtype, expected):
    state = new_game(seed=59)
    player = state.players[state.current_player]
    player.workers = 0
    player.silver = 0
    player.points = 0
    _place_building_isolated(state, subtype)
    assert (player.workers, player.silver, player.points) == expected
    assert state.pending == []


def test_cityhall_at_11_places_castle_at_6_and_triggers_nested_castle_action():
    state = new_game(seed=60)
    player = state.players[state.current_player]
    cityhall = _tile_id("building", "cityhall", black=False)
    castle = _tile_id("castle", black=False)
    player.storage = [cityhall, castle]
    player.workers = 0
    state.dice[state.current_player] = [3, 6]
    state.dice_used[state.current_player] = [False, False]

    cityhall_action = Action("place", die=0, tile=cityhall, space=11)
    assert cityhall_action in legal_actions(state)
    step(state, cityhall_action, check_legal=True)
    assert player.points == 11
    assert player.storage == [castle]
    assert state.pending[-1].kind == "cityhall"
    assert state.dice_used[state.current_player] == [True, False]

    actions = legal_actions(state)
    castle_action = Action("place", tile=castle, space=6)
    assert castle_action in actions
    assert castle_action.die == -1
    assert Action("place", tile=castle, space=25) not in actions
    assert Action("skip") in actions
    assert all(TILES[action.tile].kind == BOARDS[1].spaces[action.space].kind for action in actions if action.kind == "place")

    step(state, castle_action, check_legal=True)
    assert player.estate[6] == castle
    assert state.pending[-1].kind == "castle"
    assert state.dice_used[state.current_player] == [True, False]

    castle_actions = legal_actions(state)
    assert Action("skip") not in castle_actions
    assert Action("workers") in castle_actions
    step(state, Action("workers"), check_legal=True)
    assert state.pending == []
    assert player.workers == 2


def test_ship_new_arrival_is_on_top_but_this_round_order_stays_frozen():
    state = new_game(seed=61)
    player = state.players[0]
    player.storage = [_tile_id("ship", black=False)]
    player.workers = 0
    state.ship_positions = [0, 1]
    state.ship_levels = [2, 1]
    state.shipping_order = (1, 0)
    state.round_order = (1, 0)
    state.turn_pos = 1
    state.current_player = 0
    state.goods_depots = {depot: [] for depot in range(1, 7)}
    state.dice[0] = [2, 6]
    state.dice_used[0] = [False, False]

    action = Action("place", die=0, tile=player.storage[0], space=17)
    assert action in legal_actions(state)
    step(state, action, check_legal=True)

    assert state.ship_positions == [1, 1]
    assert state.ship_levels == [2, 1]
    assert state.shipping_order == (0, 1)
    assert state.round_order == (1, 0)
    assert state.pending == []


def test_full_storage_discards_an_old_tile_never_the_new_tile():
    state = new_game(seed=62)
    player_index = state.current_player
    player = state.players[player_index]
    old = [124, 136, 158]
    player.storage = old.copy()
    player.workers = 10
    target = state.depots[1][0]
    state.dice[player_index] = [1, 6]
    state.dice_used[player_index] = [False, False]

    actions = legal_actions(state)
    take_actions = [action for action in actions if action.kind == "take" and action.die == 0 and action.tile == target]
    assert {action.discard for action in take_actions} == set(old)
    assert Action("take", die=0, tile=target, discard=target) not in actions

    step(state, take_actions[0], check_legal=True)
    assert old[0] in state.discarded_tiles
    assert target not in state.discarded_tiles
    assert player.storage == [old[1], old[2], target]


def test_board_1_single_space_city_scores_eleven():
    state = new_game(seed=63)
    player = state.players[state.current_player]
    bank = _tile_id("building", "bank", black=False)
    player.storage = [bank]
    player.workers = 0
    player.points = 0
    state.dice[state.current_player] = [3, 6]
    state.dice_used[state.current_player] = [False, False]

    action = Action("place", die=0, tile=bank, space=11)
    assert action in legal_actions(state)
    events = step(state, action, check_legal=True)
    assert player.points == 11
    region_event = next(event for event in events if event.kind == "region_complete")
    assert region_event.data == {"player": state.current_player, "region": 4, "size": 1, "points": 11}


@pytest.mark.parametrize(("knowledge", "building"), sorted(KNOWLEDGE_BUILDINGS.items()))
def test_final_scoring_maps_knowledge_16_to_23_to_their_buildings(knowledge, building):
    state = new_game(seed=64)
    _clear_scoring_resources(state)
    player = state.players[0]
    player.estate[3] = _knowledge_id(knowledge)
    player.estate[11] = _tile_id("building", building, black=False)

    events = _finish_game(state)

    assert state.result.scores == (4, 0)
    assert state.result.payoffs == (1, -1)
    assert state.result.payoff(0) == 1.0
    assert state.result.payoff(1) == -1.0
    final = next(event.data for event in events if event.kind == "final_score" and event.data["player"] == 0)
    assert final["knowledge"] == 4
    assert final["knowledge_breakdown"] == {str(knowledge): 4}


def test_final_scoring_for_knowledge_15_and_24_to_26():
    state = new_game(seed=65)
    _clear_scoring_resources(state)
    player = state.players[0]
    for space, knowledge in ((3, 15), (7, 24), (12, 25), (30, 26)):
        player.estate[space] = _knowledge_id(knowledge)
    for space, animal in zip((0, 4, 5, 9), ("chicken", "cow", "pig", "sheep")):
        player.estate[space] = _tile_id("animal", animal, black=False)
    player.sold_goods = {1: 2, 2: 1, 3: 1}
    player.goods = {4: 2}
    player.silver = 3
    player.workers = 5
    player.bonus_tiles = {"animal": "large", "building": "small", "ship": "large"}

    events = _finish_game(state)

    assert state.result.scores == (42, 0)
    final = next(event.data for event in events if event.kind == "final_score" and event.data["player"] == 0)
    assert final["knowledge"] == 35
    assert final["knowledge_breakdown"] == {"15": 9, "24": 16, "25": 4, "26": 6}
    assert final["unsold_goods"] == 2
    assert final["silver"] == 3
    assert final["workers"] == 2
    assert final["total"] == 42


def test_final_ties_use_empty_estate_spaces_then_later_shipping_order_and_absolute_payoffs():
    occupied_state = new_game(seed=66)
    _clear_scoring_resources(occupied_state)
    occupied_state.players[0].points = 10
    occupied_state.players[1].points = 10
    occupied_state.players[0].estate[3] = _knowledge_id(1)
    _finish_game(occupied_state, shipping_order=(0, 1))
    assert occupied_state.result.scores == (10, 10)
    assert occupied_state.result.occupied == (2, 1)
    assert occupied_state.result.winner == 1
    assert occupied_state.result.payoffs == (-1, 1)

    order_state = new_game(seed=67)
    _clear_scoring_resources(order_state)
    order_state.players[0].points = 10
    order_state.players[1].points = 10
    _finish_game(order_state, shipping_order=(0, 1))
    assert order_state.result.scores == (10, 10)
    assert order_state.result.occupied == (1, 1)
    assert order_state.result.winner == 1
    assert order_state.result.payoffs == (-1, 1)
    assert order_state.result.payoff(1) == 1.0
