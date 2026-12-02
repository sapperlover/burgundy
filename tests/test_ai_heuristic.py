"""Targeted checks for the deterministic heuristic baseline."""

import math
import random

import pytest

from burgundy import BurgundyEnv, DecisionRequest, legal_actions, new_game, observe
from burgundy.ai.heuristic import heuristic_action, heuristic_scores
from burgundy.catalog import TILES
from burgundy.model import Pending


def _request(state, player=None):
    player = state.current_player if player is None else player
    return DecisionRequest(player, observe(state, player), legal_actions(state))


def _score_by_action(request):
    return dict(zip(request.legal_actions, heuristic_scores(request), strict=True))


def test_scores_are_one_to_one_and_choice_is_stable():
    env = BurgundyEnv()
    request = env.reset(seed=3, board_ids=None, choose_starting_castles=True).request
    scores = heuristic_scores(request)

    assert len(scores) == len(request.legal_actions)
    assert all(math.isfinite(score) for score in scores)
    chosen = heuristic_action(request)
    assert chosen in request.legal_actions
    assert heuristic_action(request) == chosen

    reversed_request = DecisionRequest(
        request.player,
        request.observation,
        tuple(reversed(request.legal_actions)),
    )
    assert heuristic_action(reversed_request) == chosen

    empty = DecisionRequest(request.player, request.observation, ())
    assert heuristic_scores(empty) == ()
    with pytest.raises(ValueError, match="no legal actions"):
        heuristic_action(empty)


def test_board_one_opens_on_the_central_castle_not_candidate_order():
    env = BurgundyEnv()
    request = env.reset(seed=3, board_ids=1, choose_starting_castles=True).request

    assert request.legal_actions[0].space != 18
    assert heuristic_action(request).space == 18


def test_region_completion_beats_partial_region_progress():
    state = new_game(seed=1, board_ids=1)
    player_index = state.current_player
    bank = next(tile.id for tile in TILES if tile.kind == "building" and tile.subtype == "bank")
    state.players[player_index].storage = [bank]
    state.dice[player_index] = [3, 3]

    request = _request(state)
    scored = _score_by_action(request)
    completions = {
        action.space: score
        for action, score in scored.items()
        if action.kind == "place" and action.tile == bank
    }

    assert 11 in completions
    assert 25 in completions
    assert completions[11] > completions[25]


def test_matching_animal_in_the_same_region_is_preferred():
    state = new_game(seed=1, board_ids=1)
    player_index = state.current_player
    player = state.players[player_index]
    chickens = [tile.id for tile in TILES if tile.kind == "animal" and tile.subtype == "chicken"]
    cow = next(tile.id for tile in TILES if tile.kind == "animal" and tile.subtype == "cow")
    player.estate[5] = chickens[0]
    player.storage = [chickens[1], cow]
    state.dice[player_index] = [6, 6]

    request = _request(state)
    scored = {
        action.tile: score
        for action, score in _score_by_action(request).items()
        if action.kind == "place" and action.space == 0
    }

    assert chickens[1] in scored and cow in scored
    assert scored[chickens[1]] > scored[cow]


def test_taking_into_a_full_store_prefers_the_least_valuable_discard():
    state = new_game(seed=1, board_ids=1)
    player_index = state.current_player
    bank = next(tile.id for tile in TILES if tile.kind == "building" and tile.subtype == "bank")
    mine = next(tile.id for tile in TILES if tile.kind == "mine")
    animal = next(tile.id for tile in TILES if tile.kind == "animal" and tile.count == 2)
    state.players[player_index].storage = [animal, bank, mine]
    state.dice[player_index] = [1, 1]

    request = _request(state)
    take_actions = [action for action in request.legal_actions if action.kind == "take"]
    action = take_actions[0]
    discard_scores = {
        candidate.discard: score
        for candidate, score in _score_by_action(request).items()
        if candidate.kind == "take"
        and candidate.tile == action.tile
        and candidate.die == action.die
    }

    assert set(discard_scores) == {animal, bank, mine}
    assert discard_scores[animal] > discard_scores[bank]
    assert discard_scores[bank] > discard_scores[mine]


def test_selling_goods_outweighs_worker_generation():
    state = new_game(seed=1, board_ids=1)
    player_index = state.current_player
    state.players[player_index].goods = {1: 3}
    state.dice[player_index] = [1, 1]

    request = _request(state)
    scored = _score_by_action(request)
    sell = next(score for action, score in scored.items() if action.kind == "sell" and action.die == 0)
    workers = next(score for action, score in scored.items() if action.kind == "workers" and action.die == 0)

    assert sell > workers


def test_buy_and_collect_choose_their_useful_candidates():
    buy_state = new_game(seed=1, board_ids=1)
    player_index = buy_state.current_player
    black_mine = next(tile.id for tile in TILES if tile.kind == "mine" and tile.black)
    buy_state.players[player_index].silver = 2
    buy_state.black_depot = [black_mine]
    buy_state.dice_used[player_index] = [True, True]

    buy_request = _request(buy_state)
    buy_actions = tuple(action for action in buy_request.legal_actions if action.kind == "buy")
    assert buy_actions
    assert heuristic_action(buy_request) in buy_actions

    collect_state = new_game(seed=1, board_ids=1)
    collect_state.players[collect_state.current_player].goods = {}
    collect_state.goods_depots = {depot: [] for depot in range(1, 7)}
    collect_state.goods_depots[1] = [1, 1, 2]
    collect_state.pending = [Pending("ship_collect")]
    collect_request = _request(collect_state)
    scored = _score_by_action(collect_request)
    goods_action = next(
        action for action in collect_request.legal_actions
        if action.kind == "collect" and action.depots == (1,)
    )
    empty_action = next(
        action for action in collect_request.legal_actions
        if action.kind == "collect" and action.depots == (2,)
    )
    assert scored[goods_action] > scored[empty_action]


def test_six_fixed_seed_pairs_finish_against_random_with_swapped_seats():
    wins = 0
    score_margin = 0
    games = 0
    for seed in range(6):
        for heuristic_seat in (0, 1):
            env = BurgundyEnv()
            time_step = env.reset(
                seed=seed,
                board_ids=None,
                first_player=0,
                choose_starting_castles=True,
            )
            policy_rng = random.Random(seed * 2 + heuristic_seat)
            decisions = 0
            while not time_step.terminated:
                request = time_step.request
                action = (
                    heuristic_action(request)
                    if request.player == heuristic_seat
                    else policy_rng.choice(request.legal_actions)
                )
                time_step = env.step(action)
                decisions += 1
                assert decisions < 2500

            result = env.state.result
            assert result is not None
            assert result.payoff(heuristic_seat) in (-1.0, 1.0)
            wins += result.winner == heuristic_seat
            score_margin += result.scores[heuristic_seat] - result.scores[1 - heuristic_seat]
            games += 1

    assert games == 12
    assert wins >= 10
    assert score_margin > 0
