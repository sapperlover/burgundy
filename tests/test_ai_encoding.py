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
    BLACK_DEPOT_TOKEN_SLICE,
    BOARD_ID_SLICE,
    DEPOT_TOKEN_SIZE,
    DEPOT_TOKEN_SLICE,
    ENCODING_VERSION,
    GLOBAL_FEATURE_SIZE,
    OPPONENT_STORAGE_TOKEN_SLICE,
    PLAYER_FEATURE_SIZE,
    SELF_STORAGE_TOKEN_SLICE,
    SPACE_TOKEN_SIZE,
    SPACE_TOKEN_SLICE,
    STATE_SIZE,
    TILE_SLOT_SIZE,
    TOKEN_COUNT,
    batch_decisions,
    encode,
)
from burgundy.ai.network import PolicyValueNet
from burgundy.catalog import BOARDS, TILES


def _opening_decision(seed: int = 12):
    env = BurgundyEnv()
    request = env.reset(
        seed=seed, board_ids=None, first_player=1, choose_starting_castles=True,
    ).request
    return env, request, encode(request.observation, request.legal_actions)


def test_encoding_contract_and_opening_has_no_private_leakage():
    assert ENCODING_VERSION == "burgundy-entity-v2"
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
    public = observe(env.state)
    assert not {"rng", "tile_bags", "goods_bag", "black_bag", "starting_castles"} & public.keys()

    # The first player's submitted castle remains private while player 2 chooses.
    env.step(request.legal_actions[0])
    second = env.state
    assert second.phase == 0
    assert all(not player.estate for player in second.players)


def test_entity_layout_constants():
    assert TOKEN_COUNT == 56
    assert GLOBAL_FEATURE_SIZE == 249
    assert PLAYER_FEATURE_SIZE == 100
    assert SPACE_TOKEN_SIZE == 121
    assert DEPOT_TOKEN_SIZE == 124
    assert TILE_SLOT_SIZE == 54
    assert STATE_SIZE == 6210
    assert ACTION_FEATURE_SIZE == 176
    assert BOARD_ID_SLICE == slice(0, 10)
    assert SPACE_TOKEN_SLICE == slice(3, 40)
    assert DEPOT_TOKEN_SLICE == slice(40, 46)
    assert BLACK_DEPOT_TOKEN_SLICE == slice(46, 50)
    assert SELF_STORAGE_TOKEN_SLICE == slice(50, 53)
    assert OPPONENT_STORAGE_TOKEN_SLICE == slice(53, 56)
    assert STATE_SIZE == (
        GLOBAL_FEATURE_SIZE
        + 2 * PLAYER_FEATURE_SIZE
        + (SPACE_TOKEN_SLICE.stop - SPACE_TOKEN_SLICE.start) * SPACE_TOKEN_SIZE
        + (DEPOT_TOKEN_SLICE.stop - DEPOT_TOKEN_SLICE.start) * DEPOT_TOKEN_SIZE
        + (
            (BLACK_DEPOT_TOKEN_SLICE.stop - BLACK_DEPOT_TOKEN_SLICE.start)
            + 2 * (SELF_STORAGE_TOKEN_SLICE.stop - SELF_STORAGE_TOKEN_SLICE.start)
        ) * TILE_SLOT_SIZE
    )


def test_all_boards_encode_and_forward():
    model = PolicyValueNet(width=16).eval()
    for board_id in range(1, 11):
        state = new_game(seed=board_id, board_ids=board_id)
        decision = encode(observe(state), legal_actions(state))
        assert decision.state[BOARD_ID_SLICE].argmax().item() == board_id - 1
        assert torch.isfinite(decision.state).all()
        assert torch.isfinite(decision.actions).all()
        states, candidates, valid_mask = batch_decisions([decision], "cpu")
        with torch.no_grad():
            logits, values = model(states, candidates, valid_mask)
        assert logits.shape == (1, len(decision.actions))
        assert torch.isfinite(logits[valid_mask]).all()
        assert torch.isfinite(values).all()


def test_relation_table_matches_all_board_graphs():
    model = PolicyValueNet(width=16)
    table = model.relation_table
    assert table.shape == (len(BOARDS), TOKEN_COUNT, TOKEN_COUNT)
    assert table.dtype == torch.int64
    assert "relation_table" not in model.state_dict()

    space_start = SPACE_TOKEN_SLICE.start
    space_count = SPACE_TOKEN_SLICE.stop - SPACE_TOKEN_SLICE.start
    non_space = [index for index in range(TOKEN_COUNT) if not SPACE_TOKEN_SLICE.start <= index < SPACE_TOKEN_SLICE.stop]
    for board_index, board_id in enumerate(range(1, 11)):
        board = BOARDS[board_id]
        assert len(board.spaces) == space_count
        neighbors = tuple(set(space.neighbors) for space in board.spaces)
        for first in range(space_count):
            for second in range(space_count):
                if first == second:
                    expected = 4
                else:
                    expected = (
                        (1 if second in neighbors[first] else 0)
                        + (2 if board.spaces[first].region == board.spaces[second].region else 0)
                    )
                assert table[board_index, space_start + first, space_start + second].item() == expected
        for index in non_space:
            assert (table[board_index, index] == 5).all()
            assert (table[board_index, :, index] == 5).all()
        assert torch.equal(table[board_index], table[board_index].T)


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
        changed_logits, changed_values = model(states, changed_candidates, valid_mask)
    assert torch.allclose(logits[valid_mask], changed_logits[valid_mask])
    assert torch.allclose(values, changed_values)
    assert torch.isneginf(changed_logits[~valid_mask]).all()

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
    permutation = list(range(len(actions)))
    random.Random(17).shuffle(permutation)
    permuted = encode(observation, tuple(actions[index] for index in permutation))

    assert torch.equal(forward.state, permuted.state)
    assert torch.equal(permuted.actions, forward.actions[permutation])

    model = PolicyValueNet(width=16)
    model.eval()
    with torch.no_grad():
        states, candidates, valid_mask = batch_decisions([forward, permuted], "cpu")
        logits, values = model(states, candidates, valid_mask)
    assert torch.allclose(logits[0][permutation], logits[1])
    assert torch.allclose(values[0], values[1])


def test_network_rebuilds_from_architecture_and_state_dict():
    observation = observe(new_game(seed=7))
    decision = encode(observation, legal_actions(new_game(seed=7)))
    states, candidates, valid_mask = batch_decisions([decision], "cpu")

    model = PolicyValueNet(width=24, layers=3, heads=6)
    model.eval()
    with torch.no_grad():
        expected_logits, expected_values = model(states, candidates, valid_mask)

    restored = PolicyValueNet(width=24, layers=3, heads=6)
    restored.load_state_dict(model.state_dict())
    restored.eval()
    with torch.no_grad():
        logits, values = restored(states, candidates, valid_mask)
    assert torch.allclose(logits, expected_logits)
    assert torch.allclose(values, expected_values)
    assert (restored.width, restored.layers, restored.heads) == (24, 3, 6)


def test_empty_candidates_forward_safely():
    decision = encode(observe(new_game(seed=8)), legal_actions(new_game(seed=8)))
    model = PolicyValueNet(width=16).eval()
    states = decision.state.unsqueeze(0).repeat(2, 1)
    candidates = torch.empty((2, 0, ACTION_FEATURE_SIZE), dtype=torch.float32)
    valid_mask = torch.empty((2, 0), dtype=torch.bool)
    with torch.no_grad():
        logits, values = model(states, candidates, valid_mask)
    assert logits.shape == (2, 0)
    assert values.shape == (2,)
    assert torch.isfinite(values).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0}, {"width": -1}, {"width": True},
        {"layers": 0}, {"layers": -1}, {"layers": True},
        {"heads": 0}, {"heads": -1}, {"heads": True},
        {"width": 16, "heads": 5},
    ],
)
def test_network_rejects_invalid_architecture(kwargs):
    with pytest.raises(ValueError):
        PolicyValueNet(**kwargs)


def test_default_network_parameter_count_is_compact():
    model = PolicyValueNet()
    assert (model.width, model.layers, model.heads) == (128, 2, 4)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert 550_000 <= parameter_count <= 850_000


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

    nonfinite = deepcopy(observation)
    nonfinite["players"][0]["workers"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        encode(nonfinite, actions)


def test_depot_and_storage_tile_order_is_canonical():
    state = new_game(seed=5, board_ids=1)
    observation = observe(state)
    actions = legal_actions(state)
    tiles = [tile for tile in TILES if not tile.black]
    first, second = next(
        (left.id, right.id)
        for left in tiles for right in tiles
        if (left.kind, left.subtype, left.count, left.black)
        != (right.kind, right.subtype, right.count, right.black)
    )

    def encoded(order, location):
        modified = deepcopy(observation)
        if location == "depot":
            modified["depots"][1] = list(order)
        elif location == "black":
            modified["black_depot"] = list(order)
        elif location == "player0_storage":
            modified["players"][0]["storage"] = list(order)
        else:
            modified["players"][1]["storage"] = list(order)
        return encode(modified, actions).state

    for location in ("depot", "black", "player0_storage", "player1_storage"):
        assert torch.equal(
            encoded((first, second), location),
            encoded((second, first), location),
        )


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
