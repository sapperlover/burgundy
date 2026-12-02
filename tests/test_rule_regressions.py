"""Semantic regressions found during integration review, using canonical board 1."""

import pytest

from burgundy import Action, legal_actions, new_game, step
from burgundy.catalog import BOARDS, TILES
from burgundy.model import Pending
from burgundy.rules import determine_winner


def test_winner_payoff_uses_absolute_player_seats():
    assert determine_winner((10, 3), (1, 1), (0, 1)) == (0, (1, -1))
    assert determine_winner((3, 10), (1, 1), (0, 1)) == (1, (-1, 1))
    assert determine_winner((10, 10), (2, 1), (0, 1)) == (1, (-1, 1))
    assert determine_winner((10, 10), (1, 2), (0, 1)) == (0, (1, -1))
    assert determine_winner((10, 10), (1, 1), (0, 1)) == (1, (-1, 1))


def test_cityhall_ignores_number_but_requires_matching_color():
    state = new_game(seed=1)
    player = state.players[state.current_player]
    bank = next(tile.id for tile in TILES if tile.kind == "building" and tile.subtype == "bank")
    player.storage = [bank]
    state.pending = [Pending("cityhall")]
    placements = [action for action in legal_actions(state) if action.kind == "place"]
    assert {action.space for action in placements} == {11, 25}
    assert all(BOARDS[1].spaces[action.space].kind == "building" for action in placements)
    with pytest.raises(ValueError, match="illegal action"):
        step(state, Action("place", tile=bank, space=17), check_legal=True)
    step(state, placements[0], check_legal=True)
    assert player.silver == 3


def test_ship_may_choose_empty_depot_but_cannot_decline_storable_goods():
    state = new_game(seed=1)
    player = state.players[state.current_player]
    player.goods = {}
    state.goods_depots = {depot: [] for depot in range(1, 7)}
    state.goods_depots[1] = [1, 1, 2]
    state.pending = [Pending("ship_collect")]
    actions = legal_actions(state)
    assert Action("collect", depots=(2,)) in actions
    assert Action("collect", depots=(1,), goods=(1, 2)) in actions
    assert Action("collect", depots=(1,), goods=(1,)) not in actions
    assert Action("collect", depots=(1,)) not in actions


def test_placing_ship_without_storable_goods_settles_collection_directly():
    state = new_game(seed=1)
    player = state.players[state.current_player]
    ship = next(tile.id for tile in TILES if tile.kind == "ship" and not tile.black)
    player.storage = [ship]
    player.goods = {1: 1, 2: 1, 3: 1}
    state.goods_depots = {depot: [] for depot in range(1, 7)}
    state.goods_depots[1] = [4, 5]
    state.dice[state.current_player] = [2, 6]
    state.dice_used[state.current_player] = [False, False]

    action = Action("place", die=0, tile=ship, space=17)
    assert action in legal_actions(state)
    events = step(state, action, check_legal=True)

    assert state.pending == []
    assert state.ship_positions[state.current_player] == 1
    assert player.goods == {1: 1, 2: 1, 3: 1}
    assert state.goods_depots[1] == [4, 5]
    assert next(event.data for event in events if event.kind == "collect") == {
        "player": state.current_player,
        "depots": (),
        "goods": (),
    }


@pytest.mark.parametrize("space", [-1, 37])
def test_new_game_rejects_out_of_range_starting_castle_space(space):
    with pytest.raises(ValueError, match="starting castle space id must be between 0 and 36"):
        new_game(seed=1, board_ids=(2, 2), starting_castles=(space, 36))


def test_new_game_accepts_last_castle_space_on_board_2():
    state = new_game(seed=1, board_ids=(2, 2), starting_castles=(36, 36))
    assert [set(player.estate) for player in state.players] == [{36}, {36}]


def test_resampling_preserves_unordered_bag_contents_and_public_facts():
    from burgundy import observe, resample_future
    state = new_game(seed=1)
    world = resample_future(state, 999)
    assert world.tile_bags == state.tile_bags
    assert world.black_bag == state.black_bag
    assert world.goods_bag == state.goods_bag
    assert observe(world) == observe(state)
    assert world.rng.state != state.rng.state


def test_first_and_second_color_completion_award_five_and_two_points():
    state = new_game(seed=1)
    mines = [tile.id for tile in TILES if tile.kind == "mine" and not tile.black][:6]
    for index, player in enumerate(state.players):
        owned = mines[index * 3:index * 3 + 3]
        for tile in owned:
            if tile in state.tile_bags["mine"]:
                state.tile_bags["mine"].remove(tile)
            for depot in state.depots.values():
                if tile in depot:
                    depot.remove(tile)
        player.estate.update({24: owned[0], 29: owned[1]})
        player.storage = [owned[2]]
        player.points = 0
        state.dice[index][0] = 3
        state.current_player = index
        state.turn_pos = index
        events = step(state, Action("place", die=0, tile=owned[2], space=33), check_legal=True)
        assert next(event.data["points"] for event in events if event.kind == "bonus") == (5, 2)[index]
    assert state.bonus_claims["mine"] == [0, 1]
    assert [player.bonus_tiles["mine"] for player in state.players] == ["large", "small"]
    assert [player.points for player in state.players] == [21, 18]
