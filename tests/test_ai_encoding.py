"""Tests for the public decision encoder and PyTorch policy/value model."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import random

import pytest

torch = pytest.importorskip("torch")

from burgundy import BurgundyEnv, legal_actions, new_game, observe
from burgundy.ai.encoding import (
    ACTION_FEATURE_SIZE,
    ENCODING_VERSION,
    STATE_SIZE,
    batch_decisions,
    encode,
)
from burgundy.ai.network import PolicyValueNet


def _opening_decision(seed: int = 12):
    env = BurgundyEnv()
    request = env.reset(
        seed=seed, board_ids=None, first_player=1, choose_starting_castles=True,
    ).request
    return env, request, encode(request.observation, request.legal_actions)


def test_encoding_contract_and_opening_has_no_private_leakage():
    assert isinstance(ENCODING_VERSION, str) and ENCODING_VERSION
    env, request, decision = _opening_decision()

    assert request.observation["phase"] == request.observation["round"] == 0
    assert decision.state.shape == (STATE_SIZE,)
    assert decision.actions.shape == (len(request.legal_actions), ACTION_FEATURE_SIZE)
    assert decision.state.dtype == torch.float32
    assert decision.actions.dtype == torch.float32
    assert decision.state.device.type == "cpu"
    assert decision.actions.device.type == "cpu"
    assert torch.isfinite(decision.state).all()
    assert torch.isfinite(decision.actions).all()

    # Fields outside the observation's public allowlist must not influence the state.
    leaky = deepcopy(request.observation)
    leaky["starting_castles"] = [0, 1]
    leaky["rng"] = "not-public"
    leaky["tile_bags"] = {"building": [1, 2, 3]}
    leaky["goods_bag"] = [1, 2, 3]
    leaked_decision = encode(leaky, request.legal_actions)
    assert torch.equal(decision.state, leaked_decision.state)
    assert torch.equal(decision.actions, leaked_decision.actions)

    # The first player's submitted castle remains private while player 2 chooses.
    env.step(request.legal_actions[0])
    second = env.state
    assert second.phase == 0
    assert all(not player.estate for player in second.players)


def test_full_episode_shapes_and_public_action_coverage():
    expected_kinds = {
        "choose_starting_castle", "take", "place", "sell", "workers",
        "buy", "collect", "skip", "end_turn",
    }
    for seed in (0, 17):
        env = BurgundyEnv()
        time_step = env.reset(
            seed=seed, board_ids=None, choose_starting_castles=True,
        )
        policy_rng = random.Random(seed + 100)
        decisions = 0
        seen_kinds: Counter[str] = Counter()

        while not time_step.terminated:
            request = time_step.request
            decision = encode(request.observation, request.legal_actions)
            assert decision.state.shape == (STATE_SIZE,)
            assert decision.actions.shape == (
                len(request.legal_actions), ACTION_FEATURE_SIZE,
            )
            assert torch.isfinite(decision.state).all()
            assert torch.isfinite(decision.actions).all()
            seen_kinds.update(action.kind for action in request.legal_actions)
            decisions += 1
            time_step = env.step(policy_rng.choice(request.legal_actions))

        assert decisions > 100
        assert expected_kinds <= set(seen_kinds)
        assert env.state.result is not None


def test_batch_padding_mask_and_gradients():
    opening = _opening_decision()[2]
    regular_observation = observe(new_game(seed=5))
    regular = encode(regular_observation, legal_actions(new_game(seed=5)))
    assert opening.actions.shape[0] != regular.actions.shape[0]

    states, candidates, valid_mask = batch_decisions([opening, regular], "cpu")
    max_actions = max(opening.actions.shape[0], regular.actions.shape[0])
    assert states.shape == (2, STATE_SIZE)
    assert candidates.shape == (2, max_actions, ACTION_FEATURE_SIZE)
    assert valid_mask.dtype == torch.bool
    assert valid_mask.tolist() == [
        [True] * opening.actions.shape[0] + [False] * (max_actions - opening.actions.shape[0]),
        [True] * regular.actions.shape[0] + [False] * (max_actions - regular.actions.shape[0]),
    ]
    assert torch.count_nonzero(candidates[~valid_mask]) == 0

    model = PolicyValueNet(width=32)
    logits, values = model(states, candidates, valid_mask)
    assert logits.shape == (2, max_actions)
    assert values.shape == (2,)
    assert torch.isneginf(logits[~valid_mask]).all()
    assert torch.isfinite(logits[valid_mask]).all()
    assert torch.all(values.abs() <= 1.0)

    model.eval()
    with torch.no_grad():
        changed_candidates = candidates.clone()
        changed_candidates[~valid_mask] = 1_000_000.0
        changed_logits, _ = model(states, changed_candidates, valid_mask)
    assert torch.allclose(logits[valid_mask], changed_logits[valid_mask])

    chosen = logits.gather(1, valid_mask.to(torch.int64).argmax(dim=1, keepdim=True)).squeeze(1)
    log_probs = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    loss = -log_probs.gather(1, valid_mask.to(torch.int64).argmax(dim=1, keepdim=True)).mean()
    loss = loss + values.square().mean()
    loss.backward()
    assert torch.isfinite(chosen).all()
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters() if parameter.grad is not None
    )


def test_candidate_permutation_is_row_permutation_only():
    observation = observe(new_game(seed=3))
    actions = legal_actions(new_game(seed=3))
    forward = encode(observation, actions)
    reverse = encode(observation, tuple(reversed(actions)))

    assert torch.equal(forward.state, reverse.state)
    assert torch.equal(reverse.actions, forward.actions.flip(0))

    model = PolicyValueNet(width=16)
    model.eval()
    with torch.no_grad():
        states, candidates, valid_mask = batch_decisions([forward, reverse], "cpu")
        logits, values = model(states, candidates, valid_mask)
    assert torch.allclose(logits[0].flip(0), logits[1])
    assert torch.allclose(values[0], values[1])


def test_network_rebuilds_from_width_and_state_dict():
    observation = observe(new_game(seed=7))
    decision = encode(observation, legal_actions(new_game(seed=7)))
    states, candidates, valid_mask = batch_decisions([decision], "cpu")

    model = PolicyValueNet(width=24)
    model.eval()
    with torch.no_grad():
        expected_logits, expected_values = model(states, candidates, valid_mask)

    restored = PolicyValueNet(width=24)
    restored.load_state_dict(model.state_dict())
    restored.eval()
    with torch.no_grad():
        logits, values = restored(states, candidates, valid_mask)
    assert torch.allclose(logits, expected_logits)
    assert torch.allclose(values, expected_values)
    assert restored.width == 24


def test_length_limits_reject_instead_of_truncating():
    observation = observe(new_game(seed=1))
    actions = legal_actions(new_game(seed=1))

    too_many_tiles = deepcopy(observation)
    too_many_tiles["depots"][1].append(too_many_tiles["depots"][1][0])
    with pytest.raises(ValueError, match="depot 1"):
        encode(too_many_tiles, actions)

    too_many_goods = deepcopy(observation)
    too_many_goods["round_goods"].append(1)
    with pytest.raises(ValueError, match="round_goods"):
        encode(too_many_goods, actions)


def test_public_bonus_and_pending_orders_are_encoded():
    state = new_game(seed=1)
    observation = observe(state)
    actions = legal_actions(state)
    observation["bonus_claims"] = {"castle": [0, 1]}
    observation["pending"] = [{"kind": "castle", "data": {}}, {"kind": "market", "data": {}}]
    original = encode(observation, actions).state

    swapped = deepcopy(observation)
    swapped["bonus_claims"]["castle"].reverse()
    assert not torch.equal(original, encode(swapped, actions).state)
    swapped = deepcopy(observation)
    swapped["pending"].reverse()
    assert not torch.equal(original, encode(swapped, actions).state)
    swapped["pending"][0]["data"] = {"unexpected": 1}
    with pytest.raises(ValueError, match="unexpected pending payload"):
        encode(swapped, actions)
