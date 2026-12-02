"""Boundary tests: observations, snapshots, independent futures and research traces."""

import copy
import json
import random

import pytest

from burgundy import Action, BurgundyEnv, clone, legal_actions, new_game, observe, resample_future, step
from burgundy.catalog import BOARDS
from burgundy.replay import ReplayRecorder, load_replay, replay, save_replay
from burgundy.serialization import state_from_dict, state_to_dict


def test_fixed_board_requires_the_same_known_board_for_both_players():
    assert tuple(player.board_id for player in new_game().players) == (1, 1)
    assert new_game(board_ids=2) == new_game(board_ids=(2, 2))
    with pytest.raises(ValueError, match="same board"):
        new_game(board_ids=(1, 2))
    with pytest.raises(ValueError, match="unknown board id"):
        new_game(board_ids=max(BOARDS) + 1)


def test_random_board_draw_is_shared_seeded_and_uses_the_full_catalog():
    selected = set()
    for seed in range(64):
        state = new_game(seed=seed, board_ids=None)
        board_id = state.players[0].board_id
        assert state.players[1].board_id == board_id
        assert state == new_game(seed=seed, board_ids=None)
        assert state == new_game(seed=seed, board_ids=board_id)
        selected.add(board_id)
    assert selected == set(BOARDS)


def test_env_records_the_resolved_board_and_rejects_mixed_boards():
    env = BurgundyEnv(record=True)
    request = env.reset(seed=5, board_ids=None).request
    board_id = request.observation["players"][0]["board_id"]
    trace = env.replay_trace()
    assert trace["metadata"]["board_ids"] == [board_id, board_id]
    assert trace["initial_state"]["state"]["last_events"][0]["data"]["board_ids"] == [board_id, board_id]
    assert replay(trace) == env.state
    with pytest.raises(ValueError, match="same board"):
        env.reset(board_ids=(1, 2))


def test_snapshot_rejects_mixed_boards():
    snapshot = state_to_dict(new_game())
    snapshot["state"]["players"][1]["board_id"] = 2
    with pytest.raises(ValueError, match="same board"):
        state_from_dict(snapshot)


def test_policies_choose_starting_castles_without_seeing_the_other_choice():
    seed = 12
    env = BurgundyEnv(record=True)
    opening = env.reset(seed=seed, board_ids=None, first_player=1, choose_starting_castles=True)
    request = opening.request
    board_id = request.observation["players"][1]["board_id"]
    assert request.player == 1
    assert request.observation["phase"] == request.observation["round"] == 0
    assert request.observation["depots"] == {}
    assert request.observation["dice"] == [[0, 0], [0, 0]]
    assert request.legal_actions == tuple(
        Action("choose_starting_castle", space=space.id)
        for space in BOARDS[board_id].spaces
        if space.kind == "castle"
    )
    with pytest.raises(ValueError, match="starting castle space id"):
        env.step(Action("choose_starting_castle", space=37))

    first, second = request.legal_actions[0], request.legal_actions[-1]
    alternative = clone(env.state)
    assert step(alternative, second) == ()
    time_step = env.step(first)
    request = time_step.request
    assert time_step.events == ()
    assert request.player == 0
    assert request.observation == observe(alternative)
    assert all(not player["estate"] for player in request.observation["players"])
    assert "starting_castles" not in request.observation

    prefix = env.replay_trace()
    restored = replay(json.loads(json.dumps(prefix)))
    assert legal_actions(restored) == request.legal_actions
    started = env.step(second)
    assert started.request.player == 1
    assert started.events[0].data["starting_castles"] == (second.space, first.space)
    assert started.request.observation["phase"] == started.request.observation["round"] == 1
    assert step(restored, second) == started.events
    assert restored == env.state == new_game(
        seed=seed, first_player=1, board_ids=board_id, starting_castles=(second.space, first.space),
    )
    assert replay(env.replay_trace()) == env.state


def test_observation_is_detached_and_has_no_future_source():
    state = new_game(seed=3)
    before = state_to_dict(state)
    observation = observe(state, state.current_player)
    assert observation == observe(resample_future(state, 999), state.current_player)
    observation["players"][0]["workers"] = 9999
    assert state_to_dict(state) == before
    encoded = json.dumps(observe(state, state.current_player))
    for private_name in ("rng", "tile_bags", "goods_bag"):
        assert f'"{private_name}"' not in encoded


@pytest.mark.parametrize("seed", [0, 17])
def test_complete_episode_trace_and_pending_snapshot(seed, tmp_path):
    env = BurgundyEnv(record=True)
    time_step = env.reset(seed=seed)
    policy_rng = random.Random(seed + 100)
    dice_actions = 0
    saw_pending_snapshot = False
    for _ in range(600):
        if time_step.terminated:
            break
        action = policy_rng.choice(time_step.request.legal_actions)
        dice_actions += action.die >= 0
        if env.state.pending and not saw_pending_snapshot:
            document = json.loads(json.dumps(state_to_dict(env.state)))
            restored = state_from_dict(document)
            original = clone(env.state)
            assert state_to_dict(restored) == state_to_dict(original)
            assert legal_actions(restored) == legal_actions(original)
            assert step(restored, action) == step(original, action)
            assert state_to_dict(restored) == state_to_dict(original)
            saw_pending_snapshot = True
        time_step = env.step(action)
    assert time_step.terminated
    assert dice_actions == 100
    assert saw_pending_snapshot
    assert time_step.request is None
    assert sorted(time_step.rewards) == [-1.0, 1.0]
    assert time_step.rewards[env.state.result.winner] == 1.0
    path = tmp_path / "episode.json"
    save_replay(env.replay_trace(), path)
    restored = replay(load_replay(path))
    assert state_to_dict(restored) == state_to_dict(env.state)


def test_snapshot_and_trace_identity_are_checked():
    state = new_game(seed=2)
    snapshot = state_to_dict(state)
    snapshot["data_fingerprint"] = "different-data"
    with pytest.raises(ValueError):
        state_from_dict(snapshot)
    snapshot = state_to_dict(state)
    snapshot["ruleset"] = "burgundy-2011-base-2p-v3"
    with pytest.raises(ValueError, match="snapshot identity"):
        state_from_dict(snapshot)
    recorder = ReplayRecorder(state)
    trace = recorder.finish(state)
    trace["ruleset"] = "burgundy-2011-base-2p-v3"
    with pytest.raises(ValueError, match="replay identity"):
        replay(trace)


def test_replay_detects_changed_events_and_clone_is_independent():
    state = new_game(seed=1)
    initial = state_to_dict(state)
    branch = clone(state)
    recorder = ReplayRecorder(branch)
    action = legal_actions(branch)[0]
    events = step(branch, action)
    recorder.append(action, events)
    trace = recorder.finish(branch)
    assert state_to_dict(state) == initial
    assert state_to_dict(replay(trace)) == state_to_dict(branch)
    tampered = copy.deepcopy(trace)
    tampered["steps"][0]["events"][0]["kind"] = "changed"
    with pytest.raises(ValueError, match="event mismatch"):
        replay(tampered)


def test_replay_trace_exports_are_independent_snapshots():
    env = BurgundyEnv(record=True)
    env.reset(seed=4)
    prefix = env.replay_trace()
    prefix_state = copy.deepcopy(prefix)

    env.step(legal_actions(env.state)[0])

    assert prefix == prefix_state
    assert prefix["steps"] == []
    assert state_to_dict(replay(prefix)) == state_to_dict(new_game(seed=4))

    trace = env.replay_trace()
    assert len(trace["steps"]) == 1
    assert state_to_dict(replay(trace)) == state_to_dict(env.state)


def test_snapshot_restores_initial_event_types():
    state = new_game(seed=5)
    document = state_to_dict(state)
    restored = state_from_dict(copy.deepcopy(document))

    assert state_to_dict(restored) == document
    setup = restored.last_events[0]
    assert setup.kind == "setup"
    assert isinstance(setup.data["board_ids"], tuple)
    assert isinstance(setup.data["starting_castles"], tuple)
    assert isinstance(setup.data["workers"], tuple)
    assert isinstance(setup.data["goods"], tuple)
    assert all(isinstance(goods, dict) for goods in setup.data["goods"])
    assert all(isinstance(key, int) for goods in setup.data["goods"] for key in goods)

    phase_setup = next(event for event in restored.last_events if event.kind == "phase_setup")
    assert all(isinstance(key, int) for key in phase_setup.data["depots"])
    assert all(isinstance(tiles, tuple) for tiles in phase_setup.data["depots"].values())
    assert isinstance(phase_setup.data["black_depot"], tuple)
    assert isinstance(phase_setup.data["round_goods"], tuple)

    round_event = next(event for event in restored.last_events if event.kind == "round")
    assert isinstance(round_event.data["order"], tuple)
    assert all(isinstance(dice, tuple) for dice in round_event.data["dice"])


def test_snapshot_restores_non_opening_event_types():
    state = new_game(seed=6)
    while True:
        actions = legal_actions(state)
        action = next(
            (action for action in actions if action.kind == "end_turn"),
            actions[0],
        )
        events = step(state, action)
        if any(event.kind == "round" for event in events):
            break

    document = state_to_dict(state)
    restored = state_from_dict(copy.deepcopy(document))

    assert state_to_dict(restored) == document
    round_event = next(event for event in restored.last_events if event.kind == "round")
    assert isinstance(round_event.data["order"], tuple)
    assert all(isinstance(dice, tuple) for dice in round_event.data["dice"])
