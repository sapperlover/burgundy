"""Tests for batched policy inference and independent MCTS roots."""

from __future__ import annotations

from random import Random

import pytest

torch = pytest.importorskip("torch")

from burgundy import Action, BurgundyEnv, DecisionRequest, new_game, observe, state_to_dict
from burgundy.ai.encoding import encode
from burgundy.ai.network import PolicyValueNet
from burgundy.ai.search import mcts_policy, mcts_policies, predict, predict_batch


@pytest.fixture
def cpu_model():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield PolicyValueNet(16).eval()
    torch.set_num_threads(old_threads)


class RecordingModel:
    def __init__(self, model):
        self.model = model
        self.batch_sizes = []

    def __call__(self, states, candidates, mask):
        self.batch_sizes.append(states.shape[0])
        return self.model(states, candidates, mask)


def _opening_roots(seeds=(19, 23, 29, 31)):
    items = []
    for index, seed in enumerate(seeds):
        env = BurgundyEnv()
        opening = env.reset(seed=seed, board_ids=1, choose_starting_castles=True)
        first = opening.request.legal_actions[index % len(opening.request.legal_actions)]
        request = env.step(first).request
        items.append((env.state, request, encode(request.observation, request.legal_actions)))
    return items


def test_predict_batch_matches_single_and_accumulates_timings(cpu_model):
    env = BurgundyEnv()
    timestep = env.reset(seed=7, choose_starting_castles=True)
    decisions = []
    for _ in range(3):
        request = timestep.request
        decisions.append(encode(request.observation, request.legal_actions))
        timestep = env.step(request.legal_actions[0])

    device = torch.device("cpu")
    expected = [predict(cpu_model, decision, device) for decision in decisions]
    recorded = RecordingModel(cpu_model)
    timings = {"inference_seconds": 0.25, "inference_batches": 2.0, "inference_positions": 5.0}

    assert predict_batch(recorded, [], device, timings=timings) == []
    actual = predict_batch(recorded, decisions, device, timings=timings)

    assert recorded.batch_sizes == [len(decisions)]
    assert timings["inference_batches"] == 3.0
    assert timings["inference_positions"] == 8.0
    assert timings["inference_seconds"] >= 0.25
    for (probabilities, value), (expected_probabilities, expected_value), decision in zip(
        actual, expected, decisions, strict=True,
    ):
        assert probabilities.shape == (decision.actions.shape[0],)
        torch.testing.assert_close(probabilities, expected_probabilities)
        assert value == pytest.approx(expected_value)
        assert float(probabilities.sum()) == pytest.approx(1.0)


@pytest.mark.parametrize("explore", [False, True])
def test_mcts_policies_match_single_roots_with_independent_rngs(cpu_model, explore):
    items = _opening_roots()
    seeds = (101, 202, 303, 404)
    batch_rngs = [Random(seed) for seed in seeds]
    single_rngs = [Random(seed) for seed in seeds]
    before = [state_to_dict(state) for state, _, _ in items]
    timings = {}

    batched = mcts_policies(
        [state for state, _, _ in items],
        [request for _, request, _ in items],
        [root for _, _, root in items],
        cpu_model,
        torch.device("cpu"),
        batch_rngs,
        simulations=5,
        explore=explore,
        timings=timings,
    )
    singles = [
        mcts_policy(
            state, request, root, cpu_model, torch.device("cpu"), single_rng,
            simulations=5, explore=explore,
        )
        for (state, request, root), single_rng in zip(items, single_rngs, strict=True)
    ]

    for actual, expected in zip(batched, singles, strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert float(actual.sum()) == pytest.approx(1.0)
    assert [rng.getstate() for rng in batch_rngs] == [rng.getstate() for rng in single_rngs]
    assert [state_to_dict(state) for state, _, _ in items] == before
    assert timings["inference_batches"] > 0
    assert timings["inference_positions"] >= len(items)


def test_batch_search_isolates_hidden_starting_castles(cpu_model):
    items = []
    for choice in (0, -1):
        env = BurgundyEnv()
        opening = env.reset(seed=19, board_ids=1, choose_starting_castles=True)
        request = env.step(opening.request.legal_actions[choice]).request
        items.append((env.state, request, encode(request.observation, request.legal_actions)))

    torch.testing.assert_close(items[0][2].state, items[1][2].state)
    results = mcts_policies(
        [state for state, _, _ in items],
        [request for _, request, _ in items],
        [root for _, _, root in items],
        cpu_model,
        torch.device("cpu"),
        [Random(17), Random(17)],
        simulations=12,
    )

    torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)


def test_single_candidate_shortcut_skips_model_and_keeps_independent_results(cpu_model):
    state = new_game(seed=5)
    observation = observe(state)
    request = DecisionRequest(0, observation, (Action("skip"),))
    root = encode(observation, request.legal_actions)

    class FailingModel:
        def __call__(self, *_args):
            raise AssertionError("single-candidate roots must not run inference")

    results = mcts_policies(
        [state, state], [request, request], [root, root],
        FailingModel(), torch.device("cpu"), [Random(1), Random(2)], simulations=9,
    )

    assert len(results) == 2
    assert all(torch.equal(result, torch.ones(1)) for result in results)


def test_shortcut_root_does_not_widen_the_next_wave(cpu_model):
    state = new_game(seed=5)
    observation = observe(state)
    shortcut_request = DecisionRequest(0, observation, (Action("skip"),))
    shortcut_root = encode(observation, shortcut_request.legal_actions)
    search_state, search_request, search_root = _opening_roots((19,))[0]
    recorded = RecordingModel(cpu_model)

    results = mcts_policies(
        [state, search_state],
        [shortcut_request, search_request],
        [shortcut_root, search_root],
        recorded,
        torch.device("cpu"),
        [Random(1), Random(17)],
        simulations=5,
    )
    expected = mcts_policy(
        search_state, search_request, search_root, cpu_model, torch.device("cpu"),
        Random(17), simulations=5,
    )

    assert torch.equal(results[0], torch.ones(1))
    torch.testing.assert_close(results[1], expected, atol=0, rtol=0)
    assert recorded.batch_sizes
    assert set(recorded.batch_sizes) == {1}
