from collections import Counter
from math import ceil
from random import Random

import pytest

torch = pytest.importorskip("torch")

from burgundy import (
    Action, BurgundyEnv, DecisionRequest, legal_actions, new_game, observe, step as engine_step,
)
from burgundy.ai import search
from burgundy.ai.encoding import encode
from burgundy.ai.search import (
    Edge,
    Node,
    SearchConfig,
    SearchResult,
    _DICE_STRATA,
    _apply_round_roll,
    _chance_outcome,
    _cpw_child_limit,
    _sample_stratified_roll,
    mcts_policy,
    mcts_policies,
    mcts_search_batch,
    validate_search_config,
)


DEVICE = torch.device("cpu")


class ConstantModel:
    def __init__(self, value: float = 0.0, bias: tuple[float, ...] | None = None):
        self.value = value
        self.bias = bias

    def __call__(self, states, candidates, mask):
        del mask
        batch, count = candidates.shape[:2]
        logits = torch.zeros((batch, count), dtype=torch.float32, device=states.device)
        if self.bias is not None:
            logits[:, 0] += self.bias[0]
            if count > 1 and len(self.bias) > 1:
                logits[:, 1:] += self.bias[1]
        values = torch.full((batch,), self.value, dtype=torch.float32, device=states.device)
        return logits, values


class SequencedModel:
    def __init__(self, first_value: float, other_value: float):
        self.first_value = first_value
        self.other_value = other_value
        self.calls = 0

    def __call__(self, states, candidates, mask):
        del mask
        batch, count = candidates.shape[:2]
        value = self.first_value if self.calls == 0 else self.other_value
        self.calls += 1
        logits = torch.zeros((batch, count), dtype=torch.float32, device=states.device)
        values = torch.full((batch,), value, dtype=torch.float32, device=states.device)
        return logits, values


def _track_nodes(monkeypatch):
    created = []
    real_node = search.Node

    class Factory:
        def __call__(self, *args, **kwargs):
            node = real_node(*args, **kwargs)
            created.append(node)
            return node

    monkeypatch.setattr(search, "Node", Factory())
    return created


def _set_last_turn(state):
    state.current_player = state.round_order[-1]
    state.turn_pos = len(state.round_order) - 1
    state.dice_used[state.current_player] = [True, True]


def _synthetic_end_turn_request(state):
    actions = (Action("end_turn"), Action("end_turn"))
    observation = observe(state)
    request = DecisionRequest(state.current_player, observation, actions)
    return request, encode(observation, actions)


def _goods_total(state):
    return (
        sum(len(items) for items in state.goods_depots.values())
        + sum(sum(player.goods.values()) for player in state.players)
        + sum(state.round_goods[state.round:])
        + len(state.goods_bag)
    )


def _pair_layer(pair):
    for index, layer in enumerate(_DICE_STRATA):
        if pair in layer:
            return index
    raise AssertionError(f"pair not covered by strata: {pair}")


def test_search_config_defaults_and_validation():
    config = SearchConfig()
    assert (
        config.cpuct,
        config.fpu_reduction,
        config.max_round_crossings,
        config.cpw_k,
        config.cpw_alpha,
    ) == (1.0, 0.3, 1, 1.0, 0.5)
    validate_search_config(config)
    validate_search_config(SearchConfig(fpu_reduction=None))

    invalid = [
        SearchConfig(cpuct=0.0),
        SearchConfig(cpuct=float("inf")),
        SearchConfig(cpuct=True),
        SearchConfig(fpu_reduction=-0.1),
        SearchConfig(fpu_reduction=float("nan")),
        SearchConfig(max_round_crossings=-1),
        SearchConfig(max_round_crossings=True),
        SearchConfig(max_round_crossings=1.5),
        SearchConfig(cpw_k=0.0),
        SearchConfig(cpw_k=float("inf")),
        SearchConfig(cpw_alpha=-0.01),
        SearchConfig(cpw_alpha=1.01),
        SearchConfig(cpw_alpha=float("nan")),
    ]
    for invalid_config in invalid:
        with pytest.raises(ValueError):
            validate_search_config(invalid_config)
    with pytest.raises(TypeError):
        validate_search_config(object())


def test_large_phase_boundary_truncates_without_child(monkeypatch):
    state = new_game(seed=5, board_ids=1)
    state.phase = 1
    state.round = 5
    _set_last_turn(state)
    request, root = _synthetic_end_turn_request(state)
    created = _track_nodes(monkeypatch)

    result = mcts_search_batch(
        [state], [request], [root], ConstantModel(value=0.25), DEVICE, [Random(11)],
        simulations=2, max_round_crossings=5, fpu_reduction=None,
    )[0]

    assert len(created) == 1
    root_node = created[0]
    assert root_node.value == pytest.approx(0.25)
    assert all(
        edge.deterministic_child is None and not edge.chance_children
        for edge in root_node.edges
    )
    assert result.root_visits == result.simulations == 2


def test_max_round_crossings_zero_truncates_at_first_small_boundary(monkeypatch):
    state = new_game(seed=5, board_ids=1)
    _set_last_turn(state)
    request, root = _synthetic_end_turn_request(state)
    created = _track_nodes(monkeypatch)

    result = mcts_search_batch(
        [state], [request], [root], ConstantModel(value=0.1), DEVICE, [Random(13)],
        simulations=2, max_round_crossings=0, fpu_reduction=None,
    )[0]

    assert len(created) == 1
    assert all(
        edge.deterministic_child is None and not edge.chance_children
        for edge in created[0].edges
    )
    assert result.root_visits == 2


def test_max_round_crossings_one_penetrates_once_and_truncates_the_second(monkeypatch):
    state = new_game(seed=5, board_ids=1)
    _set_last_turn(state)
    request, root = _synthetic_end_turn_request(state)
    real_step = search.step

    def forced_round_end(world, action):
        if world.phase == 1 and world.round in (1, 2):
            _set_last_turn(world)
            return real_step(world, Action("end_turn"))
        return real_step(world, action)

    monkeypatch.setattr(search, "step", forced_round_end)
    created = _track_nodes(monkeypatch)
    result = mcts_search_batch(
        [state], [request], [root], ConstantModel(value=0.0), DEVICE, [Random(17)],
        simulations=4, max_round_crossings=1, cpw_k=1.0, cpw_alpha=0.0,
        fpu_reduction=None,
    )[0]

    assert len(created) == 3
    root_node = created[0]
    assert result.root_visits == 4
    for edge in root_node.edges:
        assert len(edge.chance_children) == 1
        chance_node = edge.chance_children[0].node
        assert chance_node.value == pytest.approx(0.0)
        assert all(
            grandchild.deterministic_child is None and not grandchild.chance_children
            for grandchild in chance_node.edges
        )


def test_six_dice_strata_are_exact_and_first_six_lhs_cover_all_layers():
    assert _DICE_STRATA == (
        ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)),
        ((1, 4), (2, 5), (3, 6)),
        ((1, 2), (2, 3), (3, 4)),
        ((4, 5), (5, 6), (1, 6)),
        ((1, 3), (2, 4), (3, 5)),
        ((4, 6), (1, 5), (2, 6)),
    )
    all_pairs = [pair for layer in _DICE_STRATA for pair in layer]
    assert len(all_pairs) == 21
    assert len(set(all_pairs)) == 21
    assert set(all_pairs) == {
        (low, high) for low in range(1, 7) for high in range(low, 7)
    }

    for seed in range(20):
        edge = Edge(prior=1.0)
        rng = Random(seed)
        draws = [_sample_stratified_roll(edge, rng) for _ in range(6)]
        assert {_pair_layer(d0) for d0, _, _ in draws} == set(range(6))
        assert {_pair_layer(d1) for _, d1, _ in draws} == set(range(6))
        assert {white for _, _, white in draws} == set(range(1, 7))

    edge = Edge(prior=1.0)
    rng = Random(123)
    draws = [_sample_stratified_roll(edge, rng) for _ in range(6000)]
    assert Counter(_pair_layer(d0) for d0, _, _ in draws) == {
        layer: 1000 for layer in range(6)
    }
    assert Counter(white for _, _, white in draws) == {
        die: 1000 for die in range(1, 7)
    }
    pair_counts = Counter(d0 for d0, _, _ in draws)
    for pair in all_pairs:
        expected = 6000 / (36 if pair[0] == pair[1] else 18)
        assert abs(pair_counts[pair] - expected) < 80


def test_cpw_children_are_bounded_by_visit_formula(monkeypatch):
    config = SearchConfig(cpw_k=2.5, cpw_alpha=0.5)
    for visits in range(20):
        assert _cpw_child_limit(visits, config) == max(
            1, ceil(2.5 * ((visits + 1) ** 0.5)),
        )

    state = new_game(seed=5, board_ids=1)
    _set_last_turn(state)
    request, root = _synthetic_end_turn_request(state)
    real_step = search.step

    def forced_round_end(world, action):
        if world.phase == 1 and world.round in (1, 2):
            _set_last_turn(world)
            return real_step(world, Action("end_turn"))
        return real_step(world, action)

    monkeypatch.setattr(search, "step", forced_round_end)
    created = _track_nodes(monkeypatch)
    result = mcts_search_batch(
        [state], [request], [root], ConstantModel(value=0.0, bias=(12.0, 0.0)),
        DEVICE, [Random(123)], simulations=10, max_round_crossings=1,
        cpw_k=1.0, cpw_alpha=0.5, fpu_reduction=None,
    )[0]

    root_edge = created[0].edges[0]
    assert root_edge.visits == result.root_visits == 10
    assert len(root_edge.chance_children) == _cpw_child_limit(9, SearchConfig())


def test_apply_round_roll_updates_dice_and_preserves_goods_conservation():
    state = new_game(seed=5, board_ids=1)
    _set_last_turn(state)
    engine_step(state, Action("end_turn"))
    assert state.round == 2
    total = _goods_total(state)
    old_white = state.white_die
    goods = state.round_goods[state.round - 1]
    assert state.goods_depots[old_white][-1] == goods
    old_depot = list(state.goods_depots[old_white])
    new_white = old_white % 6 + 1

    _apply_round_roll(state, (1, 6), (2, 2), new_white)

    assert state.dice == [[1, 6], [2, 2]]
    assert state.white_die == new_white
    assert state.goods_depots[old_white] == old_depot[:-1]
    assert state.goods_depots[new_white][-1] == goods
    assert _goods_total(state) == total

    current_depot = list(state.goods_depots[new_white])
    _apply_round_roll(state, (6, 1), (5, 2), new_white)
    assert state.dice == [[6, 1], [5, 2]]
    assert state.goods_depots[new_white] == current_depot
    assert _goods_total(state) == total


def test_fpu_reduction_changes_unvisited_child_scores():
    action = Action("skip")
    node = Node(
        0,
        (action, action),
        [Edge(prior=0.0, visits=1, value_sum=0.2), Edge(prior=0.1)],
        value=0.0,
    )
    assert node.select(1.0, None) == 0
    assert node.select(1.0, 0.0) == 1
    assert node.select(1.0, 0.5) == 0

    node = Node(
        0,
        (action, action),
        [Edge(prior=0.0, visits=1, value_sum=0.2), Edge(prior=0.2)],
        value=0.0,
    )
    assert node.select(1.0, None) == 1
    assert node.select(1.0, 0.5) == 0


def test_search_result_reports_exact_root_diagnostics_and_forced_zeroes(monkeypatch):
    state = new_game(seed=5, board_ids=1)
    request = DecisionRequest(state.current_player, observe(state), legal_actions(state))
    root = encode(request.observation, request.legal_actions)
    created = _track_nodes(monkeypatch)
    single = mcts_search_batch(
        [state], [request], [root], SequencedModel(0.5, 0.25), DEVICE, [Random(19)],
        simulations=1, fpu_reduction=None,
    )[0]

    assert isinstance(single, SearchResult)
    assert created[0].value == pytest.approx(0.5)
    assert single.root_visits == 1
    assert single.root_value_sum == pytest.approx(0.25)
    assert single.simulations == 1
    assert single.root_visits == sum(edge.visits for edge in created[0].edges)
    assert single.root_value_sum == pytest.approx(
        sum(edge.value_sum for edge in created[0].edges),
    )

    created.clear()
    multiple = mcts_search_batch(
        [state], [request], [root], ConstantModel(value=0.25), DEVICE, [Random(19)],
        simulations=4, fpu_reduction=None,
    )[0]
    root_node = created[0]
    assert multiple.simulations == 4
    assert multiple.root_visits == 4
    assert multiple.root_visits == sum(edge.visits for edge in root_node.edges)
    assert multiple.root_value_sum == pytest.approx(
        sum(edge.value_sum for edge in root_node.edges),
    )
    expected_policy = [edge.visits / 4 for edge in root_node.edges]
    torch.testing.assert_close(
        multiple.policy, torch.tensor(expected_policy, dtype=torch.float32),
    )

    observation = observe(state)
    forced_request = DecisionRequest(0, observation, (Action("skip"),))
    forced_root = encode(observation, forced_request.legal_actions)

    class FailingModel:
        def __call__(self, *_args):
            raise AssertionError("forced roots must not run simulations or inference")

    forced = mcts_search_batch(
        [state], [forced_request], [forced_root], FailingModel(), DEVICE, [Random(1)],
        simulations=9,
    )[0]
    assert torch.equal(forced.policy, torch.ones(1, dtype=torch.float32))
    assert forced.root_value_sum == 0.0
    assert forced.root_visits == 0
    assert forced.simulations == 0


def test_mcts_policy_accepts_search_config_or_individual_arguments():
    env = BurgundyEnv()
    opening = env.reset(seed=19, board_ids=1, choose_starting_castles=True)
    request = env.step(opening.request.legal_actions[0]).request
    root = encode(request.observation, request.legal_actions)
    options = {
        "cpuct": 2.0,
        "fpu_reduction": None,
        "max_round_crossings": 0,
        "cpw_k": 2.0,
        "cpw_alpha": 0.25,
    }
    config = SearchConfig(**options)

    configured = mcts_policy(
        env.state, request, root, ConstantModel(), DEVICE, Random(23), simulations=3,
        search_config=config,
    )
    explicit = mcts_policy(
        env.state, request, root, ConstantModel(), DEVICE, Random(23), simulations=3,
        **options,
    )
    torch.testing.assert_close(configured, explicit, atol=0, rtol=0)


def test_search_entry_points_reject_invalid_backend():
    state = new_game(seed=5, board_ids=1)
    request = DecisionRequest(state.current_player, observe(state), legal_actions(state))
    root = encode(request.observation, request.legal_actions)
    model = ConstantModel()
    rng = Random(9)

    with pytest.raises(ValueError, match="search_backend"):
        mcts_search_batch(
            [state], [request], [root], model, DEVICE, [rng],
            simulations=1, search_backend="bogus",
        )
    with pytest.raises(ValueError, match="search_backend"):
        mcts_policies(
            [state], [request], [root], model, DEVICE, [rng],
            simulations=1, search_backend="bogus",
        )
    with pytest.raises(ValueError, match="search_backend"):
        mcts_policy(
            state, request, root, model, DEVICE, rng,
            simulations=1, search_backend="bogus",
        )


def test_chance_outcome_normalizes_action_dice_order():
    state = new_game(seed=5)
    state.dice = [[1, 6], [2, 5]]
    first = _chance_outcome(state, state.phase, state.round - 1)
    state.dice = [[6, 1], [5, 2]]
    second = _chance_outcome(state, state.phase, state.round - 1)
    assert first == second
    assert first[2] == ((1, 6), (2, 5))
