from __future__ import annotations

from copy import deepcopy
import random
from time import perf_counter

import numpy as np
import pytest
import torch

from burgundy import (
    Action,
    legal_actions,
    new_game,
    observe,
    resample_future,
    state_to_dict,
    step,
)
from burgundy.ai.encoding import ACTION_FEATURE_SIZE, STATE_SIZE, encode
from burgundy.ai.heuristic import heuristic_action
from burgundy.ai.search import SearchConfig, _apply_round_roll, mcts_search_batch
from burgundy.catalog import TILES
from burgundy.env import DecisionRequest
from burgundy.model import Pending
from burgundy.native import (
    PUBLIC_POSITION_SIZE,
    NativeMctsBatch,
    NativeState,
    encode_public_positions_batch,
    encode_state_and_actions,
    encode_state,
    from_python_state,
    new_game as native_new_game,
    pack_public_position,
    public_positions_max_actions,
    replay_archive_to_public_positions,
    to_game_state,
)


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


def _normalise(value):
    if isinstance(value, dict):
        return {
            str(key): _normalise(item)
            for key, item in value.items()
            if key != "algorithm"
        }
    if isinstance(value, (list, tuple)):
        return [_normalise(item) for item in value]
    return value


def _canonical_python_state(state) -> dict:
    payload = dict(state_to_dict(state)["state"])
    payload.pop("last_events", None)
    return _normalise(payload)


def _canonical_native_state(state: NativeState) -> dict:
    payload = dict(state.to_state_dict())
    payload.pop("last_events", None)
    return _normalise(payload)


def _assert_engine_equal(py_state, native_state: NativeState) -> None:
    assert _canonical_python_state(py_state) == _canonical_native_state(native_state)
    native_payload = native_state.to_state_dict()
    assert len(native_payload["goods_bag"]) == len(py_state.goods_bag)
    assert len(native_payload["black_bag"]) == len(py_state.black_bag)
    assert {
        kind: len(tiles) for kind, tiles in native_payload["tile_bags"].items()
    } == {
        kind: len(tiles) for kind, tiles in py_state.tile_bags.items()
    }
    if py_state.result is not None:
        result = native_payload["result"]
        assert tuple(result["scores"]) == py_state.result.scores
        assert tuple(result["occupied"]) == py_state.result.occupied
        assert result["winner"] == py_state.result.winner
        assert tuple(result["payoffs"]) == py_state.result.payoffs


def _sync_and_step_both(py_state, action: Action) -> NativeState:
    native_state = from_python_state(py_state)
    assert legal_actions(py_state) == native_state.legal_actions()
    step(py_state, action, check_legal=True)
    native_state.step(action)
    _assert_engine_equal(py_state, native_state)
    return native_state


def _clear_scoring_resources(state) -> None:
    for player in state.players:
        player.storage = []
        player.goods = {}
        player.sold_goods = {}
        player.workers = 0
        player.silver = 0
        player.points = 0
        player.bonus_tiles = {}


def _set_final_turn(state, *, round_order=(0, 1), shipping_order=None) -> None:
    state.phase = 5
    state.round = 5
    state.round_order = tuple(round_order)
    state.turn_pos = len(state.round_order) - 1
    state.current_player = state.round_order[-1]
    state.pending = []
    state.dice_used = [[True, True], [True, True]]
    state.bought = [True, True]
    if shipping_order is not None:
        state.shipping_order = tuple(shipping_order)


def _play_to_round(state, target_round: int) -> None:
    rng = random.Random(1234 + target_round)
    for _ in range(1000):
        if state.phase == 1 and state.round >= target_round:
            return
        step(state, rng.choice(legal_actions(state)))
    raise AssertionError("did not reach target round")


def _last_turn_state(round_number: int) -> object:
    state = new_game(seed=77, board_ids=(1, 1))
    state.phase = 1
    state.round = round_number
    state.round_order = (0, 1)
    state.turn_pos = 1
    state.current_player = 1
    state.dice_used[1] = [True, True]
    state.bought[1] = False
    state.players[1].silver = 10
    state.pending = []
    return state


def _encode_game_state(state, viewer: int, *, use_native: bool = False):
    actions = legal_actions(state)
    reference = encode(observe(state), actions)
    state_buffer = np.empty(STATE_SIZE, dtype=np.float32)
    action_buffer = np.empty((len(actions), ACTION_FEATURE_SIZE), dtype=np.float32)
    count = encode_state_and_actions(
        from_python_state(state) if use_native else state,
        viewer,
        state_buffer,
        action_buffer,
    )
    assert count == len(actions)
    state_error = float(np.max(np.abs(state_buffer - reference.state.numpy())))
    action_error = (
        float(np.max(np.abs(action_buffer - reference.actions.numpy())))
        if actions
        else 0.0
    )
    return reference, state_buffer, action_buffer, state_error, action_error


def test_engine_differential_across_all_boards_and_policies():
    cases = [
        (2000 + index, (index % 10) + 1, index % 3 != 0, index % 2 == 0, index % 2)
        for index in range(30)
    ]
    boards_seen = set()
    steps_taken = 0
    choose_seen = set()
    policy_seen = set()

    for seed, board_id, use_heuristic, choose_castles, first_player in cases:
        kwargs = {
            "seed": seed,
            "board_ids": board_id,
            "first_player": first_player,
            "choose_starting_castles": choose_castles,
        }
        py_state = new_game(**kwargs)
        native_state = native_new_game(**kwargs)
        boards_seen.add(board_id)
        choose_seen.add(choose_castles)
        policy_seen.add(use_heuristic)
        policy_rng = random.Random(seed + 8191)
        _assert_engine_equal(py_state, native_state)

        for step_number in range(1000):
            py_actions = legal_actions(py_state)
            native_actions = native_state.legal_actions()
            assert native_actions == py_actions, (seed, step_number)
            if use_heuristic:
                action = heuristic_action(
                    DecisionRequest(py_state.current_player, observe(py_state), py_actions)
                )
            else:
                action = policy_rng.choice(py_actions)

            step(py_state, action, check_legal=True)
            if step_number % 5 == 0:
                native_state.step_index(py_actions.index(action))
            else:
                native_state.step(action)
            steps_taken += 1
            _assert_engine_equal(py_state, native_state)
            if py_state.game_over:
                assert native_state.game_over
                break
        assert py_state.game_over, (seed, board_id)
        _assert_engine_equal(py_state, native_state)

    assert boards_seen == set(range(1, 11))
    assert choose_seen == {False, True}
    assert policy_seen == {False, True}
    assert steps_taken > 4500


def test_native_state_roundtrip_clone_resample_and_round_roll():
    opening = new_game(seed=41, board_ids=(1, 1), choose_starting_castles=True)
    first_choice = legal_actions(opening)[0]
    opening_native = from_python_state(opening)
    assert opening_native.legal_actions() == legal_actions(opening)
    step(opening, first_choice, check_legal=True)
    opening_native.step(first_choice)
    _assert_engine_equal(opening, opening_native)
    assert isinstance(NativeState.from_python_state(opening), NativeState)

    state = new_game(seed=42, board_ids=(7, 7), choose_starting_castles=False)
    _play_to_round(state, 2)
    native_state = from_python_state(state)
    _assert_engine_equal(state, native_state)
    assert _canonical_python_state(to_game_state(native_state)) == _canonical_python_state(state)

    py_clone = deepcopy(state)
    native_clone = native_state.clone()
    _assert_engine_equal(py_clone, native_clone)
    action = legal_actions(state)[0]
    step(py_clone, action, check_legal=True)
    native_clone.step(action)
    _assert_engine_equal(py_clone, native_clone)
    _assert_engine_equal(state, native_state)

    resampled_py = resample_future(state, seed=987654321)
    resampled_native = native_state.resample_future(987654321)
    _assert_engine_equal(resampled_py, resampled_native)
    assert resampled_native.to_state_dict()["rng"]["state"] == resampled_py.rng.state

    rolled_py = deepcopy(state)
    rolled_native = native_state.clone()
    old_white = rolled_py.white_die
    assert old_white is not None
    new_white = old_white % 6 + 1
    _apply_round_roll(rolled_py, (1, 6), (2, 2), new_white)
    rolled_native.apply_round_roll((1, 6), (2, 2), new_white)
    _assert_engine_equal(rolled_py, rolled_native)


def test_knowledge_1_duplicate_building_and_knowledge_5_double_depots():
    duplicate_state = new_game(seed=47, board_ids=(1, 1))
    player = duplicate_state.players[duplicate_state.current_player]
    banks = [
        tile.id
        for tile in TILES
        if tile.kind == "building" and tile.subtype == "bank" and not tile.black
    ]
    player.estate[8] = banks[0]
    player.storage = [banks[1]]
    player.workers = 10
    duplicate_state.dice[duplicate_state.current_player] = [2, 3]
    duplicate_state.dice_used[duplicate_state.current_player] = [False, False]

    native_duplicate = from_python_state(duplicate_state)
    assert native_duplicate.legal_actions() == legal_actions(duplicate_state)
    assert not any(
        action.kind == "place" and action.space in (13, 14)
        for action in legal_actions(duplicate_state)
    )

    player.estate[3] = _knowledge_id(1)
    native_duplicate = from_python_state(duplicate_state)
    action = Action("place", die=0, tile=banks[1], space=13)
    assert action in legal_actions(duplicate_state)
    native_duplicate.step(action)
    step(duplicate_state, action, check_legal=True)
    _assert_engine_equal(duplicate_state, native_duplicate)
    assert player.estate[13] == banks[1]

    double_state = new_game(seed=50, board_ids=(1, 1))
    player = double_state.players[double_state.current_player]
    player.goods = {}
    double_state.goods_depots = {depot: [] for depot in range(1, 7)}
    double_state.goods_depots[1] = [1, 2]
    double_state.goods_depots[6] = [3]
    double_state.pending = [Pending("ship_collect")]

    native_double = from_python_state(double_state)
    assert native_double.legal_actions() == legal_actions(double_state)
    assert not any(
        action.kind == "collect" and action.depots == (1, 6)
        for action in legal_actions(double_state)
    )

    player.estate[3] = _knowledge_id(5)
    native_double = from_python_state(double_state)
    actions = legal_actions(double_state)
    assert native_double.legal_actions() == actions
    pair_actions = [
        action
        for action in actions
        if action.kind == "collect" and action.depots == (1, 6)
    ]
    assert pair_actions == [Action("collect", depots=(1, 6), goods=(1, 2, 3))]
    native_double.step(pair_actions[0])
    step(double_state, pair_actions[0], check_legal=True)
    _assert_engine_equal(double_state, native_double)
    assert player.goods == {1: 1, 2: 1, 3: 1}
    assert all(tiles == [] for tiles in double_state.goods_depots.values())

    empty_state = new_game(seed=51, board_ids=(1, 1))
    player = empty_state.players[empty_state.current_player]
    player.goods = {}
    empty_state.goods_depots = {depot: [] for depot in range(1, 7)}
    empty_state.goods_depots[1] = [1, 1, 2]
    empty_state.pending = [Pending("ship_collect")]
    native_empty = from_python_state(empty_state)
    actions = legal_actions(empty_state)
    assert native_empty.legal_actions() == actions
    assert Action("collect", depots=(2,)) in actions
    assert Action("collect", depots=(1,), goods=(1, 2)) in actions
    assert Action("collect", depots=(1,), goods=(1,)) not in actions
    assert Action("collect", depots=(1,)) not in actions
    empty_action = Action("collect", depots=(2,))
    native_empty.step(empty_action)
    step(empty_state, empty_action, check_legal=True)
    _assert_engine_equal(empty_state, native_empty)
    assert player.goods == {}
    assert empty_state.goods_depots[1] == [1, 1, 2]


@pytest.mark.parametrize(
    ("kind", "space", "die", "extra_knowledge", "neighbor", "base_cost", "reduced_cost"),
    [
        ("building", 11, 6, 9, None, 2, 1),
        ("ship", 17, 5, 10, None, 2, 1),
        ("animal", 0, 1, 10, (1, "castle"), 1, 0),
        ("castle", 6, 1, 11, (11, "building"), 1, 0),
        ("mine", 24, 1, 11, None, 2, 1),
        ("knowledge", 12, 4, 11, None, 2, 1),
    ],
)
def test_knowledge_8_stacks_with_9_to_11(
    kind, space, die, extra_knowledge, neighbor, base_cost, reduced_cost
):
    for add_extra, expected_cost in ((False, base_cost), (True, reduced_cost)):
        state = new_game(seed=101, board_ids=(1, 1))
        player = state.players[state.current_player]
        player.estate[30] = _knowledge_id(8)
        if add_extra:
            player.estate[3] = _knowledge_id(extra_knowledge)
        if neighbor is not None:
            neighbor_space, neighbor_kind = neighbor
            player.estate[neighbor_space] = _tile_id(neighbor_kind, black=False)
        tile = _tile_id(kind, black=False)
        player.storage = [tile]
        player.workers = 10
        state.dice[state.current_player] = [die, 6]
        state.dice_used[state.current_player] = [False, False]
        action = Action("place", die=0, tile=tile, space=space)
        native_state = from_python_state(state)
        assert native_state.legal_actions() == legal_actions(state)
        assert action in legal_actions(state)
        native_state.step(action)
        step(state, action, check_legal=True)
        _assert_engine_equal(state, native_state)
        assert 10 - player.workers == expected_cost


def test_native_state_step_index_and_resample_future():
    state = new_game(seed=87, board_ids=(2, 2), first_player=1)
    native_state = from_python_state(state)
    actions = legal_actions(state)
    chosen_index = len(actions) - 1
    step(state, actions[chosen_index], check_legal=True)
    native_state.step_index(chosen_index)
    _assert_engine_equal(state, native_state)


def test_rule_castle_and_cityhall_pending_chains_and_skips():
    state = new_game(seed=60, board_ids=(1, 1))
    player = state.players[state.current_player]
    cityhall = _tile_id("building", "cityhall", black=False)
    castle = _tile_id("castle", black=False)
    player.storage = [cityhall, castle]
    player.workers = 0
    state.dice[state.current_player] = [3, 6]
    state.dice_used[state.current_player] = [False, False]
    native_state = from_python_state(state)
    cityhall_action = Action("place", die=0, tile=cityhall, space=11)
    assert cityhall_action in legal_actions(state)
    native_state.step(cityhall_action)
    step(state, cityhall_action, check_legal=True)
    _assert_engine_equal(state, native_state)
    assert player.points == 11
    assert state.pending[-1].kind == "cityhall"

    actions = legal_actions(state)
    assert actions == native_state.legal_actions()
    castle_action = Action("place", tile=castle, space=6)
    assert castle_action in actions
    assert castle_action.die == -1
    assert Action("skip") in actions
    assert not any(action.kind == "buy" for action in actions)
    native_state.step(castle_action)
    step(state, castle_action, check_legal=True)
    _assert_engine_equal(state, native_state)
    assert state.pending[-1].kind == "castle"

    castle_actions = legal_actions(state)
    assert castle_actions == native_state.legal_actions()
    assert Action("skip") not in castle_actions
    assert Action("workers") in castle_actions
    assert not any(action.kind == "buy" for action in castle_actions)
    native_state.step(Action("workers"))
    step(state, Action("workers"), check_legal=True)
    _assert_engine_equal(state, native_state)
    assert state.pending == []

    for pending_kind in ("warehouse", "carpenter", "church", "market", "cityhall"):
        pending_state = new_game(seed=61, board_ids=(1, 1))
        pending_state.pending = [Pending(pending_kind)]
        pending_state.players[pending_state.current_player].goods = {}
        pending_state.players[pending_state.current_player].storage = []
        pending_native = from_python_state(pending_state)
        pending_actions = legal_actions(pending_state)
        assert pending_native.legal_actions() == pending_actions
        assert Action("skip") in pending_actions
        assert not any(action.kind == "buy" for action in pending_actions)


def test_full_storage_discards_an_old_tile_never_the_new_tile():
    state = new_game(seed=62, board_ids=(1, 1))
    player = state.players[state.current_player]
    old = [124, 136, 158]
    player.storage = old.copy()
    player.workers = 10
    target = state.depots[1][0]
    state.dice[state.current_player] = [1, 6]
    state.dice_used[state.current_player] = [False, False]

    native_state = from_python_state(state)
    actions = legal_actions(state)
    assert native_state.legal_actions() == actions
    take_actions = [
        action
        for action in actions
        if action.kind == "take" and action.die == 0 and action.tile == target
    ]
    assert {action.discard for action in take_actions} == set(old)
    assert Action("take", die=0, tile=target, discard=target) not in actions

    native_state.step(take_actions[0])
    step(state, take_actions[0], check_legal=True)
    _assert_engine_equal(state, native_state)
    assert old[0] in state.discarded_tiles
    assert target not in state.discarded_tiles
    assert player.storage == [old[1], old[2], target]


def test_phase_five_mine_income_then_final_scoring():
    state = new_game(seed=48, board_ids=(1, 1))
    _clear_scoring_resources(state)
    player = state.players[0]
    player.estate[3] = _knowledge_id(2)
    mines = [tile.id for tile in TILES if tile.kind == "mine" and not tile.black][:2]
    player.estate[24] = mines[0]
    player.estate[29] = mines[1]
    _set_final_turn(state, round_order=(1, 0), shipping_order=(0, 1))
    assert legal_actions(state) == (Action("end_turn"),)

    native_state = from_python_state(state)
    events = step(state, Action("end_turn"), check_legal=True)
    native_state.step(Action("end_turn"))
    _assert_engine_equal(state, native_state)
    assert state.game_over and native_state.game_over
    assert state.players[0].silver == 2
    assert state.players[0].workers == 2
    assert state.result is not None
    assert state.result.scores == (3, 0)
    assert tuple(native_state.to_state_dict()["result"]["scores"]) == (3, 0)
    kinds = [event.kind for event in events]
    assert kinds.index("mine_income") < kinds.index("final_score")


def test_all_knowledge_scoring_and_final_tiebreaks():
    state = new_game(seed=64, board_ids=(1, 1))
    _clear_scoring_resources(state)
    player = state.players[0]
    for index, knowledge in enumerate(range(15, 27)):
        player.estate[index] = _knowledge_id(knowledge)
    building_subtypes = (
        "warehouse",
        "carpenter",
        "church",
        "market",
        "boardinghouse",
        "bank",
        "cityhall",
        "watchtower",
    )
    for offset, subtype in enumerate(building_subtypes):
        player.estate[12 + offset] = _tile_id("building", subtype, black=False)
    for offset, subtype in enumerate(("chicken", "cow", "pig", "sheep")):
        player.estate[20 + offset] = _tile_id("animal", subtype, black=False)
    player.sold_goods = {1: 2, 2: 1, 3: 1}
    player.goods = {4: 2}
    player.silver = 3
    player.workers = 5
    player.bonus_tiles = {"animal": "large", "building": "large", "ship": "large"}
    state.bonus_claims = {"animal": [0], "building": [0], "ship": [0]}
    _set_final_turn(state, round_order=(1, 0), shipping_order=(0, 1))

    native_state = from_python_state(state)
    events = step(state, Action("end_turn"), check_legal=True)
    native_state.step(Action("end_turn"))
    _assert_engine_equal(state, native_state)
    assert state.result is not None
    assert state.result.scores == (74, 0)
    final = next(
        event.data
        for event in events
        if event.kind == "final_score" and event.data["player"] == 0
    )
    assert final["knowledge"] == 67
    assert final["knowledge_breakdown"] == {
        "15": 9,
        "16": 4,
        "17": 4,
        "18": 4,
        "19": 4,
        "20": 4,
        "21": 4,
        "22": 4,
        "23": 4,
        "24": 16,
        "25": 4,
        "26": 6,
    }

    occupied_state = new_game(seed=66, board_ids=(1, 1))
    _clear_scoring_resources(occupied_state)
    occupied_state.players[0].points = 10
    occupied_state.players[1].points = 10
    occupied_state.players[0].estate[3] = _knowledge_id(1)
    _set_final_turn(occupied_state, shipping_order=(0, 1))
    occupied_native = from_python_state(occupied_state)
    step(occupied_state, Action("end_turn"), check_legal=True)
    occupied_native.step(Action("end_turn"))
    _assert_engine_equal(occupied_state, occupied_native)
    assert occupied_state.result is not None
    assert occupied_state.result.scores == (10, 10)
    assert occupied_state.result.occupied == (2, 1)
    assert occupied_state.result.winner == 1
    assert occupied_state.result.payoffs == (-1, 1)

    order_state = new_game(seed=67, board_ids=(1, 1))
    _clear_scoring_resources(order_state)
    order_state.players[0].points = 10
    order_state.players[1].points = 10
    _set_final_turn(order_state, shipping_order=(0, 1))
    order_native = from_python_state(order_state)
    step(order_state, Action("end_turn"), check_legal=True)
    order_native.step(Action("end_turn"))
    _assert_engine_equal(order_state, order_native)
    assert order_state.result is not None
    assert order_state.result.scores == (10, 10)
    assert order_state.result.occupied == (1, 1)
    assert order_state.result.winner == 1
    assert order_state.result.payoffs == (-1, 1)


def test_native_encoder_matches_python_every_step_across_boards():
    cases = [
        (3001, 1, True, False),
        (3002, 5, False, True),
        (3003, 8, True, True),
        (3004, 10, False, False),
    ]
    maximum_state_error = 0.0
    maximum_action_error = 0.0
    saw_phase_zero = False
    saw_pending = False
    saw_preterminal = False

    for seed, board_id, choose_castles, use_heuristic in cases:
        py_state = new_game(
            seed=seed,
            board_ids=(board_id, board_id),
            choose_starting_castles=choose_castles,
        )
        native_state = from_python_state(py_state)
        policy_rng = random.Random(seed + 77)
        for _ in range(1000):
            if py_state.game_over:
                break
            actions = legal_actions(py_state)
            assert native_state.legal_actions() == actions
            reference = encode(observe(py_state), actions)
            state_out = np.empty(STATE_SIZE, dtype=np.float32)
            action_out = np.empty((len(actions), ACTION_FEATURE_SIZE), dtype=np.float32)
            encoder_state = native_state if board_id in (1, 8) else py_state
            count = encode_state_and_actions(
                encoder_state, py_state.current_player, state_out, action_out
            )
            assert count == len(actions)
            state_error = float(np.max(np.abs(state_out - reference.state.numpy())))
            action_error = (
                float(np.max(np.abs(action_out - reference.actions.numpy())))
                if actions
                else 0.0
            )
            maximum_state_error = max(maximum_state_error, state_error)
            maximum_action_error = max(maximum_action_error, action_error)
            assert state_error < 1e-6, (seed, board_id, state_error)
            assert action_error < 1e-6, (seed, board_id, action_error)
            saw_phase_zero = saw_phase_zero or py_state.phase == 0
            saw_pending = saw_pending or bool(py_state.pending)
            saw_preterminal = saw_preterminal or (
                py_state.phase == 5 and not py_state.game_over
            )
            if use_heuristic:
                action = heuristic_action(
                    DecisionRequest(py_state.current_player, observe(py_state), actions)
                )
            else:
                action = policy_rng.choice(actions)
            step(py_state, action, check_legal=True)
            native_state.step(action)
            _assert_engine_equal(py_state, native_state)

    assert saw_phase_zero
    assert saw_pending
    assert saw_preterminal
    assert maximum_state_error < 1e-6
    assert maximum_action_error < 1e-6


def test_native_encoder_buffer_protocols_full_storage_and_private_opening():
    state = new_game(seed=70, board_ids=(1, 1))
    player = state.players[state.current_player]
    player.storage = [124, 136, 158]
    player.workers = 10
    state.dice[state.current_player] = [1, 6]
    state.dice_used[state.current_player] = [False, False]
    actions = legal_actions(state)
    reference = encode(observe(state), actions)
    vendor_actions = len(actions)

    state_bytes = bytes(STATE_SIZE * 4)
    action_bytes = bytes(vendor_actions * ACTION_FEATURE_SIZE * 4)
    variants = [
        (
            np.empty(STATE_SIZE, dtype=np.float32),
            np.empty((vendor_actions, ACTION_FEATURE_SIZE), dtype=np.float32),
            state,
        ),
        (
            bytearray(state_bytes),
            bytearray(action_bytes),
            from_python_state(state),
        ),
        (
            memoryview(bytearray(state_bytes)).cast("f"),
            memoryview(bytearray(action_bytes)).cast("f"),
            state,
        ),
        (
            torch.empty(STATE_SIZE, dtype=torch.float32),
            torch.empty((vendor_actions, ACTION_FEATURE_SIZE), dtype=torch.float32),
            from_python_state(state),
        ),
    ]
    for state_out, action_out, encoder_input in variants:
        count = encode_state_and_actions(
            encoder_input, state.current_player, state_out, action_out
        )
        assert count == vendor_actions
        if isinstance(state_out, bytearray):
            state_values = np.frombuffer(state_out, dtype=np.float32, count=STATE_SIZE)
            action_values = np.frombuffer(
                action_out,
                dtype=np.float32,
                count=vendor_actions * ACTION_FEATURE_SIZE,
            ).reshape(vendor_actions, ACTION_FEATURE_SIZE)
        elif isinstance(state_out, memoryview):
            state_values = np.frombuffer(state_out, dtype=np.float32, count=STATE_SIZE)
            action_values = np.frombuffer(
                action_out,
                dtype=np.float32,
                count=vendor_actions * ACTION_FEATURE_SIZE,
            ).reshape(vendor_actions, ACTION_FEATURE_SIZE)
        elif isinstance(state_out, torch.Tensor):
            state_values = state_out.numpy()
            action_values = action_out.numpy()
        else:
            state_values = state_out
            action_values = action_out
        assert float(np.max(np.abs(state_values - reference.state.numpy()))) < 1e-6
        assert float(np.max(np.abs(action_values - reference.actions.numpy()))) < 1e-6

    state_only = np.empty(STATE_SIZE, dtype=np.float32)
    encode_state(state, state.current_player, state_only)
    assert float(np.max(np.abs(state_only - reference.state.numpy()))) < 1e-6

    opening = new_game(seed=8, board_ids=(1, 1), choose_starting_castles=True)
    step(opening, legal_actions(opening)[0], check_legal=True)
    assert opening.phase == 0
    altered = deepcopy(opening)
    castles = legal_actions(opening)
    altered.starting_castles[0] = castles[1].space
    altered.rng.state = (altered.rng.state + 123) & ((1 << 64) - 1)
    altered.tile_bags = {
        kind: list(reversed(tiles)) for kind, tiles in altered.tile_bags.items()
    }
    altered.black_bag.reverse()
    altered.goods_bag.reverse()
    opening_actions = legal_actions(opening)
    reference_opening = encode(observe(opening), opening_actions)
    first_state = np.empty(STATE_SIZE, dtype=np.float32)
    first_actions = np.empty(
        (len(opening_actions), ACTION_FEATURE_SIZE), dtype=np.float32
    )
    second_state = np.empty(STATE_SIZE, dtype=np.float32)
    second_actions = np.empty(
        (len(opening_actions), ACTION_FEATURE_SIZE), dtype=np.float32
    )
    assert encode_state_and_actions(
        opening, opening.current_player, first_state, first_actions
    ) == len(opening_actions)
    assert encode_state_and_actions(
        altered, altered.current_player, second_state, second_actions
    ) == len(opening_actions)
    assert np.array_equal(first_state, second_state)
    assert np.array_equal(first_actions, second_actions)
    assert float(np.max(np.abs(first_state - reference_opening.state.numpy()))) < 1e-6


def _coverage_action(state, actions, rng):
    if state.phase == 0:
        return rng.choice(actions)
    if any(pending.kind == "ship_collect" for pending in state.pending):
        collects = [action for action in actions if action.kind == "collect"]
        if collects:
            return max(collects, key=lambda action: (len(action.goods), len(action.depots)))
    player = state.players[state.current_player]
    if len(player.storage) == 3:
        discards = [
            action
            for action in actions
            if action.discard >= 0 and action.kind in ("take", "buy")
        ]
        if discards:
            return rng.choice(discards)
    ship_places = [
        action
        for action in actions
        if action.kind == "place" and TILES[action.tile].kind == "ship"
    ]
    if ship_places:
        return rng.choice(ship_places)
    if len(player.storage) < 3:
        takes = [
            action
            for action in actions
            if action.kind == "take" and action.discard < 0
        ]
        if not any(TILES[tile].kind == "ship" for tile in player.storage):
            ship_takes = [action for action in takes if TILES[action.tile].kind == "ship"]
            if ship_takes:
                return rng.choice(ship_takes)
        if takes:
            places = [action for action in actions if action.kind == "place"]
            if places and rng.random() < 0.45:
                return rng.choice(places)
            return rng.choice(takes)
    return heuristic_action(
        DecisionRequest(state.current_player, observe(state), actions)
    )


def _policy_action(policy, state, actions, rng):
    if policy == "random":
        return rng.choice(actions)
    if policy == "heuristic":
        return heuristic_action(
            DecisionRequest(state.current_player, observe(state), actions)
        )
    if policy == "coverage":
        return _coverage_action(state, actions, rng)
    raise AssertionError(policy)


def test_public_position_pack_buffers_and_range_validation():
    assert 320 <= PUBLIC_POSITION_SIZE <= 360
    state = new_game(seed=71, board_ids=(3, 3))
    rng = random.Random(7101)
    for _ in range(20):
        actions = legal_actions(state)
        step(state, rng.choice(actions), check_legal=True)
    native_state = from_python_state(state)

    packed = pack_public_position(state)
    assert isinstance(packed, bytes)
    assert len(packed) == PUBLIC_POSITION_SIZE
    assert pack_public_position(native_state) == packed

    byte_buffer = bytearray([0xAA]) * PUBLIC_POSITION_SIZE
    assert pack_public_position(state, byte_buffer) is None
    assert bytes(byte_buffer) == packed

    memory_buffer = memoryview(bytearray([0x55]) * PUBLIC_POSITION_SIZE)
    pack_public_position(native_state, memory_buffer)
    assert memory_buffer.tobytes() == packed

    numpy_buffer = np.full(PUBLIC_POSITION_SIZE, 0x7F, dtype=np.uint8)
    pack_public_position(state, numpy_buffer)
    assert numpy_buffer.tobytes() == packed

    torch_buffer = torch.full((PUBLIC_POSITION_SIZE,), 0x3C, dtype=torch.uint8)
    pack_public_position(native_state, torch_buffer)
    assert torch_buffer.numpy().tobytes() == packed

    with pytest.raises(ValueError):
        pack_public_position(state, bytearray(PUBLIC_POSITION_SIZE - 1))

    invalid_workers = deepcopy(state)
    invalid_workers.players[0].workers = 32768
    with pytest.raises(ValueError):
        pack_public_position(invalid_workers)

    invalid_silver = deepcopy(state)
    invalid_silver.players[1].silver = -32769
    with pytest.raises(ValueError):
        pack_public_position(invalid_silver)

    invalid_goods = deepcopy(state)
    invalid_goods.players[0].goods = {1: 256}
    with pytest.raises(ValueError):
        pack_public_position(invalid_goods)

    invalid_storage = deepcopy(state)
    invalid_storage.players[0].storage = [999]
    with pytest.raises(ValueError):
        pack_public_position(invalid_storage)

    invalid_discarded = deepcopy(state)
    invalid_discarded.discarded_tiles = [999]
    with pytest.raises(ValueError):
        pack_public_position(invalid_discarded)

    discarded_overflow = deepcopy(state)
    discarded_overflow.discarded_tiles = [TILES[0].id] * 256
    with pytest.raises(ValueError):
        pack_public_position(discarded_overflow)

    invalid_pending = deepcopy(state)
    invalid_pending.pending = [Pending("skip")] * 9
    with pytest.raises(ValueError):
        pack_public_position(invalid_pending)


def test_public_position_phase_zero_privacy():
    opening = new_game(
        seed=72,
        board_ids=(2, 2),
        first_player=1,
        choose_starting_castles=True,
    )
    step(opening, legal_actions(opening)[0], check_legal=True)
    assert opening.phase == 0
    baseline = pack_public_position(opening)

    altered = deepcopy(opening)
    castles = legal_actions(altered)
    altered.starting_castles[0] = castles[0].space
    altered.starting_castles[1] = castles[-1].space
    altered.rng.state = (altered.rng.state + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
    altered.tile_bags = {
        kind: list(reversed(tiles)) for kind, tiles in altered.tile_bags.items()
    }
    altered.black_bag.reverse()
    altered.goods_bag.reverse()
    altered.players[0].estate = {1: TILES[0].id}
    altered.players[1].estate = {2: TILES[1].id}

    assert pack_public_position(altered) == baseline
    assert pack_public_position(from_python_state(opening)) == baseline
    assert pack_public_position(from_python_state(altered)) == baseline


def test_public_positions_batch_encoding_exact_across_all_boards():
    public_rows = []
    reference_states = []
    reference_actions = []
    reference_counts = []
    coverage = {
        "games": 0,
        "phase_zero": False,
        "pending": False,
        "ship_collect": False,
        "full_storage": False,
        "discard_action": False,
        "preterminal": False,
    }

    for board_id in range(1, 11):
        for game_index in range(2):
            seed = 7300 + board_id * 10 + game_index
            state = new_game(
                seed=seed,
                board_ids=(board_id, board_id),
                first_player=(board_id + game_index) % 2,
                choose_starting_castles=(game_index == 0),
            )
            rng = random.Random(seed + 99)
            while not state.game_over:
                actions = legal_actions(state)
                reference = encode(observe(state), actions)
                public_rows.append(pack_public_position(state))
                reference_states.append(reference.state.numpy().copy())
                reference_actions.append(reference.actions.numpy().copy())
                reference_counts.append(len(actions))

                coverage["phase_zero"] |= state.phase == 0
                coverage["pending"] |= bool(state.pending)
                coverage["ship_collect"] |= any(
                    pending.kind == "ship_collect" for pending in state.pending
                )
                coverage["full_storage"] |= (
                    len(state.players[state.current_player].storage) == 3
                )
                coverage["preterminal"] |= state.phase == 5

                action = _coverage_action(state, actions, rng)
                coverage["discard_action"] |= action.discard >= 0
                step(state, action, check_legal=True)
            coverage["games"] += 1

    assert coverage["games"] == 20
    assert all(value for key, value in coverage.items() if key != "games")

    positions = np.stack(
        [np.frombuffer(row, dtype=np.uint8) for row in public_rows], axis=0
    )
    expected_states = np.stack(reference_states, axis=0)
    row_count = positions.shape[0]
    actual_max = public_positions_max_actions(positions)
    assert actual_max == max(reference_counts)
    capacity = actual_max + 3

    states_out = np.full_like(expected_states, np.nan)
    actions_out = np.full(
        (row_count, capacity, ACTION_FEATURE_SIZE), 123.456, dtype=np.float32
    )
    mask_out = np.ones((row_count, capacity), dtype=np.bool_)
    assert encode_public_positions_batch(
        positions, states_out, actions_out, mask_out
    ) == (row_count, actual_max)

    state_error = float(np.max(np.abs(states_out - expected_states)))
    action_error = 0.0
    padding_error = 0.0
    for row, count in enumerate(reference_counts):
        if count:
            action_error = max(
                action_error,
                float(
                    np.max(
                        np.abs(actions_out[row, :count] - reference_actions[row])
                    )
                ),
            )
            assert np.all(mask_out[row, :count])
        if count < capacity:
            padding_error = max(
                padding_error,
                float(np.max(np.abs(actions_out[row, count:]))),
            )
            assert not np.any(mask_out[row, count:])

    assert state_error == 0.0
    assert action_error == 0.0
    assert padding_error == 0.0
    print(
        f"\n[public-batch] games={coverage['games']} rows={row_count} "
        f"max_actions={actual_max} state_abs={state_error:.1f} "
        f"action_abs={action_error:.1f} padding_abs={padding_error:.1f}"
    )


def test_public_positions_batch_contracts_and_empty_batch():
    empty_positions = np.empty((0, PUBLIC_POSITION_SIZE), dtype=np.uint8)
    assert public_positions_max_actions(empty_positions) == 0
    assert encode_public_positions_batch(
        empty_positions,
        np.empty((0, STATE_SIZE), dtype=np.float32),
        np.empty((0, 0, ACTION_FEATURE_SIZE), dtype=np.float32),
        np.empty((0, 0), dtype=np.bool_),
    ) == (0, 0)
    assert encode_public_positions_batch(
        b"",
        np.empty((0, STATE_SIZE), dtype=np.float32),
        np.empty((0, 0, ACTION_FEATURE_SIZE), dtype=np.float32),
        np.empty((0, 0), dtype=np.bool_),
    ) == (0, 0)

    state = new_game(seed=74, board_ids=(4, 4))
    rng = random.Random(7401)
    rows = []
    counts = []
    for _ in range(8):
        actions = legal_actions(state)
        rows.append(pack_public_position(state))
        counts.append(len(actions))
        step(state, _coverage_action(state, actions, rng), check_legal=True)

    positions = np.stack([np.frombuffer(row, dtype=np.uint8) for row in rows], axis=0)
    flat_positions = positions.reshape(-1)
    max_actions = public_positions_max_actions(flat_positions)
    assert max_actions == max(counts)

    states_out = np.empty((len(rows), STATE_SIZE), dtype=np.float32)
    actions_out = np.empty(
        (len(rows), max_actions, ACTION_FEATURE_SIZE), dtype=np.float32
    )
    mask_out = np.full((len(rows), max_actions), 7, dtype=np.uint8)
    assert encode_public_positions_batch(
        flat_positions, states_out, actions_out, mask_out
    ) == (len(rows), max_actions)
    assert set(np.unique(mask_out)).issubset({0, 1})
    for row, count in enumerate(counts):
        assert np.count_nonzero(mask_out[row]) == count
        assert not np.any(actions_out[row, count:])

    with pytest.raises(ValueError):
        encode_public_positions_batch(
            positions,
            np.empty((len(rows), STATE_SIZE), dtype=np.float32),
            np.empty(
                (len(rows), max_actions - 1, ACTION_FEATURE_SIZE),
                dtype=np.float32,
            ),
            np.empty((len(rows), max_actions - 1), dtype=np.bool_),
        )


def test_replay_archive_to_public_positions_matches_frame_by_frame():
    cases = [
        (8101, 1, 0, "random"),
        (8102, 2, 1, "heuristic"),
        (8103, 4, 0, "coverage"),
        (8104, 6, 1, "random"),
        (8105, 8, 0, "heuristic"),
        (8106, 10, 1, "coverage"),
    ]
    for case_index, (seed, board, first_player, policy) in enumerate(cases):
        state = new_game(
            seed=seed,
            board_ids=(board, board),
            first_player=first_player,
            choose_starting_castles=True,
        )
        rng = random.Random(seed + 321)
        expected_positions = []
        expected_counts = []
        expected_players = []
        action_indices = []
        while not state.game_over:
            actions = legal_actions(state)
            expected_positions.append(pack_public_position(state))
            expected_counts.append(len(actions))
            expected_players.append(state.current_player)
            action = _policy_action(policy, state, actions, rng)
            action_indices.append(actions.index(action))
            step(state, action, check_legal=True)

        assert state.game_over and state.result is not None
        expected_result = (
            state.result.scores,
            state.result.occupied,
            state.result.winner,
            state.result.payoffs,
        )
        step_count = len(action_indices)
        assert step_count == len(expected_positions)

        index_variant = case_index % 3
        if index_variant == 0:
            indices_input = np.asarray(action_indices, dtype=np.uint16)
        elif index_variant == 1:
            indices_input = np.asarray(action_indices, dtype=np.int32)
        else:
            indices_input = list(action_indices)

        if index_variant == 1:
            positions_buffer = bytearray(step_count * PUBLIC_POSITION_SIZE)
        elif index_variant == 2:
            positions_buffer = torch.empty(
                (step_count, PUBLIC_POSITION_SIZE), dtype=torch.uint8
            )
        else:
            positions_buffer = np.empty(
                (step_count, PUBLIC_POSITION_SIZE), dtype=np.uint8
            )
        counts_buffer = np.empty(step_count, dtype=np.uint16)
        players_buffer = np.empty(step_count, dtype=np.uint8)

        result = replay_archive_to_public_positions(
            seed,
            board,
            first_player,
            indices_input,
            positions_buffer,
            counts_buffer,
            players_buffer,
        )
        assert result == expected_result

        if isinstance(positions_buffer, torch.Tensor):
            actual_positions = positions_buffer.numpy()
        elif isinstance(positions_buffer, bytearray):
            actual_positions = np.frombuffer(
                positions_buffer, dtype=np.uint8
            ).reshape(step_count, PUBLIC_POSITION_SIZE)
        else:
            actual_positions = positions_buffer
        expected_positions_matrix = np.frombuffer(
            b"".join(expected_positions), dtype=np.uint8
        ).reshape(step_count, PUBLIC_POSITION_SIZE)
        assert np.array_equal(actual_positions, expected_positions_matrix)
        assert np.array_equal(
            counts_buffer, np.asarray(expected_counts, dtype=np.uint16)
        )
        assert np.array_equal(
            players_buffer, np.asarray(expected_players, dtype=np.uint8)
        )


def test_replay_archive_rejects_invalid_or_incomplete_sequences():
    seed, board, first_player = 8201, 1, 0
    state = new_game(
        seed=seed,
        board_ids=(board, board),
        first_player=first_player,
        choose_starting_castles=True,
    )
    rng = random.Random(seed + 5)
    action_indices = []
    while not state.game_over:
        actions = legal_actions(state)
        action = rng.choice(actions)
        action_indices.append(actions.index(action))
        step(state, action, check_legal=True)
    steps = len(action_indices)

    first_count = len(
        legal_actions(
            new_game(
                seed=seed,
                board_ids=(board, board),
                first_player=first_player,
                choose_starting_castles=True,
            )
        )
    )
    with pytest.raises(IndexError):
        replay_archive_to_public_positions(
            seed,
            board,
            first_player,
            np.asarray([first_count], dtype=np.uint16),
            np.empty((1, PUBLIC_POSITION_SIZE), dtype=np.uint8),
            np.empty(1, dtype=np.uint16),
            np.empty(1, dtype=np.uint8),
        )
    with pytest.raises(IndexError):
        replay_archive_to_public_positions(
            seed,
            board,
            first_player,
            np.asarray([-1], dtype=np.int32),
            np.empty((1, PUBLIC_POSITION_SIZE), dtype=np.uint8),
            np.empty(1, dtype=np.uint16),
            np.empty(1, dtype=np.uint8),
        )
    with pytest.raises(ValueError):
        replay_archive_to_public_positions(
            seed,
            board,
            first_player,
            np.asarray(action_indices[:-1], dtype=np.uint16),
            np.empty((steps - 1, PUBLIC_POSITION_SIZE), dtype=np.uint8),
            np.empty(steps - 1, dtype=np.uint16),
            np.empty(steps - 1, dtype=np.uint8),
        )
    with pytest.raises(ValueError):
        replay_archive_to_public_positions(
            seed,
            board,
            first_player,
            np.asarray(action_indices + [0], dtype=np.uint16),
            np.empty((steps + 1, PUBLIC_POSITION_SIZE), dtype=np.uint8),
            np.empty(steps + 1, dtype=np.uint16),
            np.empty(steps + 1, dtype=np.uint8),
        )
    with pytest.raises(ValueError):
        replay_archive_to_public_positions(
            seed,
            board,
            first_player,
            np.asarray(action_indices, dtype=np.uint16),
            np.empty((steps, PUBLIC_POSITION_SIZE), dtype=np.uint8),
            np.empty(steps, dtype=np.uint8),
            np.empty(steps, dtype=np.uint8),
        )


def test_public_position_batch_and_replay_benchmark():
    pool_rows = []
    for board_id in range(1, 5):
        state = new_game(
            seed=8300 + board_id,
            board_ids=(board_id, board_id),
            first_player=board_id % 2,
        )
        rng = random.Random(8300 + board_id)
        while not state.game_over:
            actions = legal_actions(state)
            pool_rows.append(pack_public_position(state))
            step(state, _coverage_action(state, actions, rng), check_legal=True)
    pool = np.stack(
        [np.frombuffer(row, dtype=np.uint8) for row in pool_rows], axis=0
    )
    select_rng = np.random.default_rng(20260424)
    selected = select_rng.choice(pool.shape[0], size=256, replace=False)
    batch_positions = np.ascontiguousarray(pool[selected])
    batch_max_actions = public_positions_max_actions(batch_positions)
    batch_states = np.empty((256, STATE_SIZE), dtype=np.float32)
    batch_actions = np.empty(
        (256, batch_max_actions, ACTION_FEATURE_SIZE), dtype=np.float32
    )
    batch_mask = np.empty((256, batch_max_actions), dtype=np.bool_)
    for _ in range(3):
        assert encode_public_positions_batch(
            batch_positions, batch_states, batch_actions, batch_mask
        ) == (256, batch_max_actions)

    iterations = 30
    started = perf_counter()
    for _ in range(iterations):
        encode_public_positions_batch(
            batch_positions, batch_states, batch_actions, batch_mask
        )
    batch_ms = (perf_counter() - started) * 1000.0 / iterations

    replay_cases = []
    for index in range(50):
        case_seed = 9000 + index
        case_board = (index % 10) + 1
        case_first = index % 2
        native_state = native_new_game(
            seed=case_seed,
            board_ids=case_board,
            first_player=case_first,
            choose_starting_castles=True,
        )
        policy_rng = random.Random(case_seed + 17)
        indices = []
        while not native_state.game_over:
            count = len(native_state.legal_actions())
            choice = policy_rng.randrange(count)
            indices.append(choice)
            native_state.step_index(choice)
        action_array = np.asarray(indices, dtype=np.uint16)
        buffers = (
            np.empty((len(indices), PUBLIC_POSITION_SIZE), dtype=np.uint8),
            np.empty(len(indices), dtype=np.uint16),
            np.empty(len(indices), dtype=np.uint8),
        )
        replay_cases.append(
            (case_seed, case_board, case_first, action_array, buffers)
        )

    started = perf_counter()
    for case_seed, case_board, case_first, action_array, buffers in replay_cases:
        result = replay_archive_to_public_positions(
            case_seed,
            case_board,
            case_first,
            action_array,
            buffers[0],
            buffers[1],
            buffers[2],
        )
        assert len(result) == 4
    replay_seconds = perf_counter() - started
    replay_ms = replay_seconds * 1000.0
    print(
        f"\n[public-speed] batch B=256: {batch_ms:.3f} ms/batch "
        f"(max_actions={batch_max_actions}); "
        f"50-game C++ replay+pack: {replay_ms:.2f} ms total, "
        f"{replay_ms / 50.0:.3f} ms/game"
    )


class _DeterministicModel:
    def __init__(self, kind_weights=None, *, value_bias: float = 0.0):
        self.kind_weights = torch.tensor(
            kind_weights or [0.0] * 9, dtype=torch.float32
        )
        self.value_bias = float(value_bias)

    def __call__(self, states, candidates, mask):
        focus = (
            states[:, 10:60] * torch.arange(1, 51, dtype=torch.float32)
        ).sum(dim=1, keepdim=True)
        logits = (candidates[:, :, :9] * self.kind_weights).sum(dim=-1)
        logits = logits + torch.sin(focus * 0.00037) * 0.25
        logits = logits.masked_fill(~mask, float("-inf"))
        values = torch.tanh(
            torch.cos(focus * 0.00071) + self.value_bias
        ).squeeze(1)
        return logits, values


def _run_python_search(states, seeds, model, **kwargs):
    requests = []
    roots = []
    for state in states:
        observation = observe(state)
        actions = legal_actions(state)
        requests.append(DecisionRequest(state.current_player, observation, actions))
        roots.append(encode(observation, actions))
    return mcts_search_batch(
        states,
        requests,
        roots,
        model,
        torch.device("cpu"),
        [random.Random(seed) for seed in seeds],
        **kwargs,
    )


def _run_native_search(states, seeds, model, *, preallocated: bool = False, **kwargs):
    batch = NativeMctsBatch(states, seeds, **kwargs)
    telemetry = {"waves": 0, "rows": 0, "max_rows": 0, "max_actions": 0}
    while not batch.all_done():
        if preallocated:
            rows, max_actions = batch.prepare_wave()
            if rows == 0:
                break
            wave_states = np.empty((rows, STATE_SIZE), dtype=np.float32)
            wave_actions = np.empty(
                (rows, max_actions, ACTION_FEATURE_SIZE), dtype=np.float32
            )
            wave_mask = np.empty((rows, max_actions), dtype=np.bool_)
            observed_rows, observed_actions = batch.step_wave(
                wave_states, wave_actions, wave_mask
            )
            assert (observed_rows, observed_actions) == (rows, max_actions)
        else:
            wave_states, wave_actions, wave_mask = batch.step_wave()
            if wave_states.shape[0] == 0:
                break
        rows, max_actions = wave_states.shape[0], wave_actions.shape[1]
        assert wave_states.shape == (rows, STATE_SIZE)
        assert wave_actions.shape == (rows, max_actions, ACTION_FEATURE_SIZE)
        assert wave_mask.shape == (rows, max_actions)
        valid = wave_mask.astype(bool)
        for row in range(rows):
            count = int(valid[row].sum())
            if count:
                assert valid[row, :count].all()
                assert not valid[row, count:].any()
            assert np.count_nonzero(wave_actions[row][~valid[row]]) == 0
        telemetry["waves"] += 1
        telemetry["rows"] += rows
        telemetry["max_rows"] = max(telemetry["max_rows"], rows)
        telemetry["max_actions"] = max(telemetry["max_actions"], max_actions)
        states_tensor = torch.from_numpy(wave_states)
        actions_tensor = torch.from_numpy(wave_actions)
        mask_tensor = torch.from_numpy(wave_mask)
        logits, values = model(states_tensor, actions_tensor, mask_tensor)
        batch.feed_predictions(logits.softmax(dim=-1).numpy(), values.numpy())
    return batch.results(), telemetry


def _result_tuple(result, *, native: bool = False):
    policy = list(result.policy) if native else result.policy.tolist()
    return (
        policy,
        result.root_value_sum,
        result.root_visits,
        result.simulations,
    )


def _assert_search_results_equal(py_result, native_result):
    assert _result_tuple(native_result, native=True) == _result_tuple(py_result)


def test_native_mcts_batch_matches_python_across_roots_and_configs():
    states = []
    for index in range(8):
        state = new_game(
            seed=500 + index,
            board_ids=((index % 10) + 1, (index % 10) + 1),
            first_player=index % 2,
            choose_starting_castles=index % 4 == 0,
        )
        if state.phase != 0:
            policy_rng = random.Random(index + 7)
            for _ in range(index + 2):
                step(state, policy_rng.choice(legal_actions(state)))
        states.append(state)
    seeds = [100 + index for index in range(8)]
    model = _DeterministicModel([0.3, 0.1, -0.2, 0.5, 0.8, -0.4, 0.6, 0.0, 0.9])

    configurations = [
        {
            "simulations": 5,
            "explore": False,
            "fpu_reduction": None,
            "max_round_crossings": 0,
            "cpw_k": 1.0,
            "cpw_alpha": 0.5,
        },
        {
            "simulations": 5,
            "explore": False,
            "fpu_reduction": 0.3,
            "max_round_crossings": 1,
            "cpw_k": 1.0,
            "cpw_alpha": 0.5,
        },
        {
            "simulations": 5,
            "explore": True,
            "fpu_reduction": None,
            "max_round_crossings": 1,
            "cpw_k": 2.5,
            "cpw_alpha": 0.5,
        },
        {
            "simulations": 5,
            "explore": True,
            "fpu_reduction": 0.3,
            "max_round_crossings": 1,
            "cpw_k": 1.0,
            "cpw_alpha": 0.0,
        },
    ]
    for index, config in enumerate(configurations):
        py_results = _run_python_search(states, seeds, model, **config)
        native_results, telemetry = _run_native_search(
            states, seeds, model, preallocated=index % 2 == 1, **config
        )
        assert len(native_results) == len(py_results) == 8
        for py_result, native_result in zip(py_results, native_results, strict=True):
            _assert_search_results_equal(py_result, native_result)
        assert telemetry["waves"] > 1
        assert telemetry["max_rows"] > 1

    search_config = SearchConfig(
        cpuct=2.0,
        fpu_reduction=None,
        max_round_crossings=0,
        cpw_k=2.0,
        cpw_alpha=0.25,
    )
    py_configured = _run_python_search(
        states, seeds, model, simulations=3, search_config=search_config
    )
    native_configured, _ = _run_native_search(
        states, seeds, model, simulations=3, search_config=search_config
    )
    for py_result, native_result in zip(py_configured, native_configured, strict=True):
        _assert_search_results_equal(py_result, native_result)


def test_native_mcts_phase_boundary_round_crossings_fpu_and_cpw():
    biased_model = _DeterministicModel([0.0] * 8 + [20.0], value_bias=3.0)

    boundary_state = _last_turn_state(5)
    boundary_config = {
        "simulations": 3,
        "fpu_reduction": 0.3,
        "max_round_crossings": 1,
    }
    py_boundary = _run_python_search(
        [boundary_state], [101], biased_model, **boundary_config
    )[0]
    native_boundary, boundary_telemetry = _run_native_search(
        [boundary_state], [101], biased_model, **boundary_config
    )
    _assert_search_results_equal(py_boundary, native_boundary[0])
    assert boundary_telemetry["rows"] == 4
    assert boundary_telemetry["waves"] == 4

    crossing_state = _last_turn_state(1)
    kwargs_base = {
        "simulations": 6,
        "fpu_reduction": 0.3,
        "cpw_k": 2.5,
        "cpw_alpha": 0.5,
    }
    py_no_cross = _run_python_search(
        [crossing_state], [202], biased_model,
        max_round_crossings=0, **kwargs_base,
    )[0]
    native_no_cross, no_cross_telemetry = _run_native_search(
        [crossing_state], [202], biased_model,
        max_round_crossings=0, **kwargs_base,
    )
    py_one_cross = _run_python_search(
        [crossing_state], [202], biased_model,
        max_round_crossings=1, **kwargs_base,
    )[0]
    native_one_cross, one_cross_telemetry = _run_native_search(
        [crossing_state], [202], biased_model,
        max_round_crossings=1, **kwargs_base,
    )
    _assert_search_results_equal(py_no_cross, native_no_cross[0])
    _assert_search_results_equal(py_one_cross, native_one_cross[0])
    assert no_cross_telemetry["rows"] == 7
    assert one_cross_telemetry["rows"] == 7
    assert native_no_cross[0].root_value_sum != native_one_cross[0].root_value_sum

    cpw_kwargs = {
        "simulations": 8,
        "fpu_reduction": 0.3,
        "max_round_crossings": 1,
        "cpw_k": 1.0,
        "cpw_alpha": 0.0,
    }
    py_cpw = _run_python_search([crossing_state], [203], biased_model, **cpw_kwargs)[0]
    native_cpw, _ = _run_native_search(
        [crossing_state], [203], biased_model, **cpw_kwargs
    )
    _assert_search_results_equal(py_cpw, native_cpw[0])

    fpu_state = new_game(seed=5, board_ids=(1, 1))
    policy_rng = random.Random(5)
    for _ in range(4):
        step(fpu_state, policy_rng.choice(legal_actions(fpu_state)))
    fpu_model = _DeterministicModel(
        [0.3, 0.1, -0.2, 0.5, 0.8, -0.4, 0.6, 0.0, 0.9], value_bias=1.5
    )
    py_none = _run_python_search(
        [fpu_state], [303], fpu_model, simulations=6,
        fpu_reduction=None, max_round_crossings=1,
    )[0]
    native_none, _ = _run_native_search(
        [fpu_state], [303], fpu_model, simulations=6,
        fpu_reduction=None, max_round_crossings=1,
    )
    py_zero_point_three = _run_python_search(
        [fpu_state], [303], fpu_model, simulations=6,
        fpu_reduction=0.3, max_round_crossings=1,
    )[0]
    native_zero_point_three, _ = _run_native_search(
        [fpu_state], [303], fpu_model, simulations=6,
        fpu_reduction=0.3, max_round_crossings=1,
    )
    _assert_search_results_equal(py_none, native_none[0])
    _assert_search_results_equal(py_zero_point_three, native_zero_point_three[0])
    assert _result_tuple(native_none[0], native=True) != _result_tuple(
        native_zero_point_three[0], native=True
    )


def test_native_mcts_opening_privacy_and_forced_single_candidate():
    opening = new_game(seed=8, board_ids=(1, 1), choose_starting_castles=True)
    step(opening, legal_actions(opening)[0], check_legal=True)
    assert opening.phase == 0 and opening.starting_castles[1] is None
    castles = legal_actions(opening)
    assert len(castles) >= 2
    altered = deepcopy(opening)
    altered.starting_castles[0] = castles[1].space
    model = _DeterministicModel([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    for explore in (False, True):
        kwargs = {
            "simulations": 4,
            "explore": explore,
            "fpu_reduction": 0.3,
            "max_round_crossings": 1,
        }
        py_opening = _run_python_search([opening], [404], model, **kwargs)[0]
        py_altered = _run_python_search([altered], [404], model, **kwargs)[0]
        native_opening, _ = _run_native_search([opening], [404], model, **kwargs)
        native_altered, _ = _run_native_search([altered], [404], model, **kwargs)
        _assert_search_results_equal(py_opening, native_opening[0])
        _assert_search_results_equal(py_altered, native_altered[0])
        assert _result_tuple(native_opening[0], native=True) == _result_tuple(
            native_altered[0], native=True
        )

    forced_state = new_game(seed=9, board_ids=(1, 1))
    forced_state.pending = [Pending("warehouse")]
    forced_state.players[forced_state.current_player].goods = {}
    forced_state.players[forced_state.current_player].storage = []
    assert legal_actions(forced_state) == (Action("skip"),)

    class FailingModel:
        def __call__(self, *_args):
            raise AssertionError("forced single candidate roots must not run inference")

    py_forced = _run_python_search(
        [forced_state], [909], FailingModel(), simulations=9
    )[0]
    assert py_forced.policy.tolist() == [1.0]
    assert py_forced.root_value_sum == 0.0
    assert py_forced.root_visits == 0
    assert py_forced.simulations == 0

    native_batch = NativeMctsBatch([forced_state], [909], simulations=9)
    assert native_batch.all_done()
    empty_states, empty_actions, empty_mask = native_batch.step_wave()
    assert empty_states.shape == (0, STATE_SIZE)
    assert empty_actions.shape == (0, 0, ACTION_FEATURE_SIZE)
    assert empty_mask.shape == (0, 0)
    native_results = native_batch.results()
    assert len(native_results) == 1
    _assert_search_results_equal(py_forced, native_results[0])


def test_python_vs_native_engine_and_encoder_benchmark():
    seeds = list(range(4000, 4020))

    def run_python_engine():
        results = []
        total_steps = 0
        for seed in seeds:
            board_id = (seed % 10) + 1
            state = new_game(seed=seed, board_ids=(board_id, board_id))
            policy_rng = random.Random(seed + 33)
            for _ in range(1000):
                actions = legal_actions(state)
                step(state, actions[policy_rng.randrange(len(actions))], check_legal=True)
                total_steps += 1
                if state.game_over:
                    break
            assert state.result is not None
            results.append(
                (
                    state.result.scores,
                    state.result.occupied,
                    state.result.winner,
                    state.result.payoffs,
                )
            )
        return total_steps, results

    def run_native_engine():
        results = []
        total_steps = 0
        for seed in seeds:
            board_id = (seed % 10) + 1
            state = native_new_game(seed=seed, board_ids=board_id)
            policy_rng = random.Random(seed + 33)
            for _ in range(1000):
                actions = state.legal_actions()
                state.step_index(policy_rng.randrange(len(actions)))
                total_steps += 1
                if state.game_over:
                    break
            assert state.game_over
            result = state.to_state_dict()["result"]
            results.append(
                (
                    tuple(result["scores"]),
                    tuple(result["occupied"]),
                    result["winner"],
                    tuple(result["payoffs"]),
                )
            )
        return total_steps, results

    started = perf_counter()
    python_steps, python_results = run_python_engine()
    python_engine_seconds = perf_counter() - started

    started = perf_counter()
    native_steps, native_results = run_native_engine()
    native_engine_seconds = perf_counter() - started
    assert native_steps == python_steps
    assert native_results == python_results

    state = new_game(seed=77, board_ids=(7, 7))
    policy_rng = random.Random(77)
    for _ in range(12):
        step(state, policy_rng.choice(legal_actions(state)), check_legal=True)
    native_state = from_python_state(state)
    actions = legal_actions(state)
    state_out = np.empty(STATE_SIZE, dtype=np.float32)
    action_out = np.empty((len(actions), ACTION_FEATURE_SIZE), dtype=np.float32)
    reference = encode(observe(state), actions)

    started = perf_counter()
    for _ in range(100):
        encode(observe(state), actions)
    python_encode_seconds = perf_counter() - started

    started = perf_counter()
    for _ in range(100):
        encode_state_and_actions(state, state.current_player, state_out, action_out)
    native_encode_seconds = perf_counter() - started
    assert float(np.max(np.abs(state_out - reference.state.numpy()))) < 1e-6
    assert float(np.max(np.abs(action_out - reference.actions.numpy()))) < 1e-6
    assert native_state.legal_actions() == actions

    print(
        "\n[benchmark] "
        f"20-game engine: Python {python_engine_seconds:.4f}s, "
        f"C++ {native_engine_seconds:.4f}s, "
        f"speedup {python_engine_seconds / native_engine_seconds:.2f}x; "
        "100x encoder: "
        f"Python {python_encode_seconds:.4f}s, "
        f"C++ {native_encode_seconds:.4f}s, "
        f"speedup {python_encode_seconds / native_encode_seconds:.2f}x; "
        f"steps={native_steps}"
    )


def test_mcts_search_batch_native_backend_matches_python_and_tracks_timings():
    states = []
    for index in range(4):
        state = new_game(
            seed=501 + index,
            board_ids=((index % 10) + 1, (index % 10) + 1),
            first_player=index % 2,
            choose_starting_castles=index % 2 == 0,
        )
        if state.phase != 0:
            policy_rng = random.Random(index + 9)
            for _ in range(index + 1):
                step(state, policy_rng.choice(legal_actions(state)))
        states.append(state)

    requests = []
    roots = []
    for state in states:
        observation = observe(state)
        actions = legal_actions(state)
        requests.append(DecisionRequest(state.current_player, observation, actions))
        roots.append(encode(observation, actions))

    model = _DeterministicModel([0.3, 0.1, -0.2, 0.5, 0.8, -0.4, 0.6, 0.0, 0.9])
    config = SearchConfig(
        cpuct=2.0,
        fpu_reduction=None,
        max_round_crossings=0,
        cpw_k=2.0,
        cpw_alpha=0.25,
    )
    base_seeds = [777 + index for index in range(len(states))]
    python_rngs = [
        random.Random(random.Random(seed).getrandbits(64)) for seed in base_seeds
    ]
    native_rngs = [random.Random(seed) for seed in base_seeds]
    python_timings = {}
    native_timings = {}

    python_results = mcts_search_batch(
        states,
        requests,
        roots,
        model,
        torch.device("cpu"),
        python_rngs,
        simulations=4,
        search_backend="python",
        search_config=config,
        timings=python_timings,
    )
    native_results = mcts_search_batch(
        states,
        requests,
        roots,
        model,
        torch.device("cpu"),
        native_rngs,
        simulations=4,
        search_backend="native",
        search_config=config,
        timings=native_timings,
    )

    for python_result, native_result in zip(
        python_results, native_results, strict=True,
    ):
        assert native_result.policy.tolist() == python_result.policy.tolist()
        assert native_result.root_value_sum == python_result.root_value_sum
        assert native_result.root_visits == python_result.root_visits
        assert native_result.simulations == python_result.simulations
    assert native_timings["inference_batches"] == python_timings["inference_batches"] > 0
    assert native_timings["inference_positions"] == python_timings["inference_positions"] > 0
    assert native_timings["inference_seconds"] >= 0.0


def test_mcts_search_batch_native_backend_empty_states():
    assert mcts_search_batch(
        [],
        [],
        [],
        _DeterministicModel(),
        torch.device("cpu"),
        [],
        simulations=1,
        search_backend="native",
    ) == []


@pytest.mark.parametrize("bad_output", ["logits", "value"])
def test_mcts_search_batch_native_backend_rejects_nonfinite_predictions(bad_output):
    state = new_game(seed=5, board_ids=(1, 1), choose_starting_castles=True)
    observation = observe(state)
    actions = legal_actions(state)
    request = DecisionRequest(state.current_player, observation, actions)
    root = encode(observation, actions)

    class BadModel:
        def __call__(self, states, candidates, mask):
            logits = torch.zeros(candidates.shape[:2], dtype=torch.float32)
            values = torch.zeros(states.shape[0], dtype=torch.float32)
            if bad_output == "logits":
                logits = logits.fill_(float("nan"))
            else:
                values = values.fill_(float("nan"))
            return logits.masked_fill(~mask, float("-inf")), values

    with pytest.raises(FloatingPointError, match="nonfinite policy or value"):
        mcts_search_batch(
            [state],
            [request],
            [root],
            BadModel(),
            torch.device("cpu"),
            [random.Random(17)],
            simulations=2,
            search_backend="native",
        )


def test_native_output_buffers_reject_non_cpu_tensors():
    state = new_game(seed=5, board_ids=(1, 1), choose_starting_castles=True)
    actions = legal_actions(state)
    assert len(actions) > 1
    meta_states = torch.empty(STATE_SIZE, dtype=torch.float32, device="meta")
    meta_actions = torch.empty(
        (len(actions), ACTION_FEATURE_SIZE), dtype=torch.float32, device="meta",
    )

    with pytest.raises(ValueError, match="CPU"):
        encode_state(state, state.current_player, meta_states)
    with pytest.raises(ValueError, match="CPU"):
        encode_state_and_actions(
            state, state.current_player, meta_states, meta_actions,
        )

    batch = NativeMctsBatch([state], [7], simulations=1)
    rows, max_actions = batch.prepare_wave()
    assert rows == 1 and max_actions == len(actions)
    wave_states = torch.empty((rows, STATE_SIZE), dtype=torch.float32, device="meta")
    wave_actions = torch.empty(
        (rows, max_actions, ACTION_FEATURE_SIZE), dtype=torch.float32, device="meta",
    )
    wave_mask = torch.empty((rows, max_actions), dtype=torch.bool, device="meta")
    with pytest.raises(ValueError, match="CPU"):
        batch.encode_wave(wave_states, wave_actions, wave_mask)
    with pytest.raises(ValueError, match="CPU"):
        batch.step_wave(wave_states, wave_actions, wave_mask)
