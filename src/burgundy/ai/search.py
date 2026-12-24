"""Policy/value PUCT with sampled future chance outcomes."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from math import ceil, isfinite, sqrt
from random import Random
from time import perf_counter
from typing import Any

import torch

from ..engine import legal_actions, resample_future, step
from ..env import DecisionRequest
from ..model import Action, GameState
from ..observation import observe
from .encoding import EncodedDecision, batch_decisions, encode
from .network import PolicyValueNet


@torch.no_grad()
def predict_batch(
    model: PolicyValueNet,
    decisions: Sequence[EncodedDecision],
    device: torch.device,
    *,
    timings: dict[str, float] | None = None,
) -> list[tuple[torch.Tensor, float]]:
    """Score independent decisions together, preserving their candidate counts."""
    if not decisions:
        return []

    device = torch.device(device)
    started = perf_counter() if timings is not None else 0.0
    if len(decisions) == 1 and device.type == "cpu":
        decision = decisions[0]
        states = decision.state.unsqueeze(0).to(device)
        candidates = decision.actions.unsqueeze(0).to(device)
        mask = torch.ones(candidates.shape[:2], dtype=torch.bool, device=device)
    else:
        states, candidates, mask = batch_decisions(decisions, device)
    logits, values = model(states, candidates, mask)
    valid_logits = (logits.isfinite() | ~mask).all(dim=-1)
    # Search needs both heads on the host. Transfer once per wave and reject bad rows before use.
    outputs = torch.cat((logits.softmax(dim=-1), values[:, None], valid_logits[:, None]), dim=-1).cpu()
    if not outputs[:, -1].bool().all() or not outputs[:, :-1].isfinite().all():
        raise FloatingPointError("nonfinite policy or value during inference")
    if timings is not None:
        timings["inference_seconds"] = (
            timings.get("inference_seconds", 0.0) + perf_counter() - started
        )
        timings["inference_batches"] = timings.get("inference_batches", 0.0) + 1
        timings["inference_positions"] = (
            timings.get("inference_positions", 0.0) + len(decisions)
        )
    return [
        (outputs[index, : decision.actions.shape[0]], float(outputs[index, -2]))
        for index, decision in enumerate(decisions)
    ]


def predict(
    model: PolicyValueNet, decision: EncodedDecision, device: torch.device,
) -> tuple[torch.Tensor, float]:
    return predict_batch(model, [decision], device)[0]


@dataclass(frozen=True, slots=True)
class SearchConfig:
    cpuct: float = 1.0
    fpu_reduction: float | None = 0.3
    max_round_crossings: int = 1
    cpw_k: float = 1.0
    cpw_alpha: float = 0.5


@dataclass(frozen=True, slots=True)
class SearchResult:
    policy: torch.Tensor
    root_value_sum: float
    root_visits: int
    simulations: int


def validate_search_config(config: SearchConfig) -> None:
    """Validate all search hyperparameters before a search starts."""
    if not isinstance(config, SearchConfig):
        raise TypeError("config must be a SearchConfig")
    if (
        isinstance(config.cpuct, bool)
        or not isinstance(config.cpuct, (int, float))
        or not isfinite(config.cpuct)
        or config.cpuct <= 0
    ):
        raise ValueError("cpuct must be finite and positive")
    if config.fpu_reduction is not None and (
        isinstance(config.fpu_reduction, bool)
        or not isinstance(config.fpu_reduction, (int, float))
        or not isfinite(config.fpu_reduction)
        or config.fpu_reduction < 0
    ):
        raise ValueError("fpu_reduction must be finite and nonnegative, or None")
    if (
        isinstance(config.max_round_crossings, bool)
        or not isinstance(config.max_round_crossings, int)
        or config.max_round_crossings < 0
    ):
        raise ValueError("max_round_crossings must be a nonnegative integer")
    if (
        isinstance(config.cpw_k, bool)
        or not isinstance(config.cpw_k, (int, float))
        or not isfinite(config.cpw_k)
        or config.cpw_k <= 0
    ):
        raise ValueError("cpw_k must be finite and positive")
    if (
        isinstance(config.cpw_alpha, bool)
        or not isinstance(config.cpw_alpha, (int, float))
        or not isfinite(config.cpw_alpha)
        or not 0.0 <= config.cpw_alpha <= 1.0
    ):
        raise ValueError("cpw_alpha must be finite and in [0, 1]")


def _validate_search_backend(search_backend: str) -> None:
    if search_backend not in ("python", "native"):
        raise ValueError("search_backend must be 'python' or 'native'")


@torch.no_grad()
def _native_mcts_search_batch(
    native_module: Any,
    states: Sequence[GameState],
    model: PolicyValueNet,
    device: torch.device,
    rngs: Sequence[Random],
    *,
    simulations: int,
    explore: bool,
    config: SearchConfig,
    timings: dict[str, float] | None,
) -> list[SearchResult]:
    seeds = [rng.getrandbits(64) for rng in rngs]
    batch = native_module.NativeMctsBatch(
        states,
        seeds,
        simulations=simulations,
        explore=explore,
        search_config=config,
    )
    device = torch.device(device)
    state_size = native_module.STATE_SIZE
    action_feature_size = native_module.ACTION_FEATURE_SIZE
    packed = None
    capacity = 0
    while not batch.all_done():
        batch.prepare_wave()
        rows, max_actions = batch.wave_shape()
        if rows == 0:
            break

        state_end = rows * state_size * 4
        action_end = state_end + rows * max_actions * action_feature_size * 4
        total_bytes = action_end + rows * max_actions
        if total_bytes > capacity:
            packed = torch.empty(
                total_bytes,
                dtype=torch.uint8,
                pin_memory=device.type == "cuda",
            )
            capacity = total_bytes

        state_buf = packed[:state_end].view(torch.float32).view(rows, state_size)
        action_buf = packed[state_end:action_end].view(torch.float32).view(
            rows, max_actions, action_feature_size,
        )
        mask_buf = packed[action_end:total_bytes].view(torch.bool).view(rows, max_actions)

        started = perf_counter() if timings is not None else 0.0
        batch.encode_wave(state_buf, action_buf, mask_buf)
        if device.type == "cuda":
            device_packed = packed[:total_bytes].to(device, non_blocking=True)
            states_t = device_packed[:state_end].view(torch.float32).view(rows, state_size)
            actions_t = device_packed[state_end:action_end].view(torch.float32).view(
                rows, max_actions, action_feature_size,
            )
            mask_t = device_packed[action_end:total_bytes].view(torch.bool).view(
                rows, max_actions,
            )
        else:
            states_t, actions_t, mask_t = state_buf, action_buf, mask_buf

        logits, values = model(states_t, actions_t, mask_t)
        valid_logits = (logits.isfinite() | ~mask_t).all(dim=-1)
        outputs = torch.cat(
            (logits.softmax(dim=-1), values[:, None], valid_logits[:, None]), dim=-1,
        ).cpu()
        if not outputs[:, -1].bool().all() or not outputs[:, :-1].isfinite().all():
            raise FloatingPointError("nonfinite policy or value during inference")
        batch.feed_predictions(outputs[:, :max_actions], outputs[:, -2])
        if timings is not None:
            timings["inference_seconds"] = (
                timings.get("inference_seconds", 0.0) + perf_counter() - started
            )
            timings["inference_batches"] = timings.get("inference_batches", 0.0) + 1
            timings["inference_positions"] = timings.get("inference_positions", 0.0) + rows

    return [
        SearchResult(
            torch.tensor(result.policy, dtype=torch.float32),
            float(result.root_value_sum),
            int(result.root_visits),
            int(result.simulations),
        )
        for result in batch.results()
    ]


_DICE_STRATA: tuple[tuple[tuple[int, int], ...], ...] = (
    ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)),
    ((1, 4), (2, 5), (3, 6)),
    ((1, 2), (2, 3), (3, 4)),
    ((4, 5), (5, 6), (1, 6)),
    ((1, 3), (2, 4), (3, 5)),
    ((4, 6), (1, 5), (2, 6)),
)


@dataclass(slots=True)
class ChanceChild:
    key: tuple[tuple[int, int], tuple[int, int], int]
    node: Node
    visits: int = 1


@dataclass(slots=True)
class Edge:
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    deterministic_child: Node | None = None
    chance_children: list[ChanceChild] = field(default_factory=list)
    chance_permutations: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]] | None = None
    chance_index: int = 0


@dataclass(slots=True)
class Node:
    player: int
    actions: tuple[Action, ...]
    edges: list[Edge]
    value: float = 0.0

    def select(self, cpuct: float, fpu_reduction: float | None = 0.3) -> int:
        total_visits = sum(edge.visits for edge in self.edges)
        scale = cpuct * sqrt(1 + total_visits)
        if fpu_reduction is None:
            parent_q = None
        else:
            parent_q = (
                sum(edge.value_sum for edge in self.edges) / total_visits
                if total_visits > 0 else self.value
            )

        def score(edge: Edge) -> float:
            if edge.visits > 0:
                q = edge.value_sum / edge.visits
            elif parent_q is None:
                q = 0.0
            else:
                q = parent_q - fpu_reduction
            return q + scale * edge.prior / (1 + edge.visits)

        return max(range(len(self.edges)), key=lambda index: score(self.edges[index]))


def _chance_outcome(state: GameState, previous_phase: int, previous_round: int) -> tuple:
    """Distinguish public reveals reached by the same edge."""
    if (previous_phase, previous_round) == (state.phase, state.round):
        return ()
    opening = ()
    if previous_phase == 0:
        opening = tuple(tuple(player.estate.items()) for player in state.players)
    market = ()
    if previous_phase != state.phase:
        market = (
            tuple(tuple(state.depots[number]) for number in range(1, 7)),
            tuple(state.black_depot),
            tuple(state.round_goods),
        )
    dice = tuple(tuple(sorted(pair)) for pair in state.dice)
    return opening, market, dice, state.white_die


def _sample_stratified_roll(
    edge: Edge, rng: Random,
) -> tuple[tuple[int, int], tuple[int, int], int]:
    """Draw a blocked Latin-hypercube roll for both players and the white die."""
    if edge.chance_permutations is None or edge.chance_index >= 6:
        perm_p0 = list(range(6))
        perm_p1 = list(range(6))
        perm_white = list(range(6))
        rng.shuffle(perm_p0)
        rng.shuffle(perm_p1)
        rng.shuffle(perm_white)
        edge.chance_permutations = (tuple(perm_p0), tuple(perm_p1), tuple(perm_white))
        edge.chance_index = 0

    perm_p0, perm_p1, perm_white = edge.chance_permutations
    index = edge.chance_index
    d0 = rng.choice(_DICE_STRATA[perm_p0[index]])
    d1 = rng.choice(_DICE_STRATA[perm_p1[index]])
    white_die = perm_white[index] + 1
    edge.chance_index = index + 1
    return d0, d1, white_die


def _apply_round_roll(
    world: GameState,
    d0: tuple[int, int],
    d1: tuple[int, int],
    white_die: int,
) -> None:
    """Overwrite a freshly rolled round while preserving goods conservation."""
    old_white_die = world.white_die
    if old_white_die is None:
        raise ValueError("cannot apply a round roll before the white die is set")
    goods = world.round_goods[world.round - 1]
    old_depot = world.goods_depots[old_white_die]
    if not old_depot or old_depot[-1] != goods:
        raise ValueError("fresh round goods are missing from the old white-die depot")
    old_depot.pop()
    world.dice = [[int(d0[0]), int(d0[1])], [int(d1[0]), int(d1[1])]]
    world.white_die = int(white_die)
    world.goods_depots.setdefault(world.white_die, []).append(goods)


def _cpw_child_limit(visits: int, config: SearchConfig) -> int:
    return max(1, ceil(config.cpw_k * ((visits + 1) ** config.cpw_alpha)))


def _mcts_search(
    state: GameState,
    request: DecisionRequest,
    root_input: EncodedDecision,
    rng: Random,
    *,
    simulations: int,
    explore: bool = False,
    config: SearchConfig | None = None,
) -> Generator[EncodedDecision, tuple[torch.Tensor, float], SearchResult]:
    """One root's search loop, yielding each decision that needs inference."""
    if config is None:
        config = SearchConfig()
    actions = request.legal_actions
    if len(actions) == 1:
        return SearchResult(
            policy=torch.ones(1, dtype=torch.float32),
            root_value_sum=0.0,
            root_visits=0,
            simulations=0,
        )

    priors, root_value = yield root_input
    if explore:
        noise = torch.tensor([rng.gammavariate(0.3, 1.0) for _ in actions])
        priors = 0.75 * priors + 0.25 * noise / noise.sum()
    root = Node(
        request.player, actions, [Edge(prior) for prior in priors.tolist()], value=root_value,
    )

    opening_weights = None
    if state.phase == 0:
        opponent = 1 - request.player
        opponent_view = observe(state, opponent)
        # Neither player has seen the other's choice when submitting a castle.
        opponent_view["current_player"] = opponent
        opponent_priors, _ = yield encode(opponent_view, actions)
        opening_weights = opponent_priors.tolist()

    for _ in range(simulations):
        world = resample_future(state, rng.getrandbits(64))
        round_crossings = 0
        if opening_weights is not None:
            opposing_castle = rng.choices(actions, weights=opening_weights, k=1)[0]
            if request.player != world.round_order[0]:
                # Replace the private first submission with an independent sample.
                world.starting_castles[1 - request.player] = opposing_castle.space
        node = root
        path: list[tuple[int, Edge]] = []
        while True:
            index = node.select(config.cpuct, config.fpu_reduction)
            edge = node.edges[index]
            path.append((node.player, edge))
            phase, round_number = world.phase, world.round
            step(world, node.actions[index])
            if phase == 0 and world.phase == 0:
                # The second chooser follows the sampled public policy.
                step(world, opposing_castle)
            value_player = world.current_player
            if world.result is not None:
                value = world.result.payoff(value_player)
                break

            if phase != world.phase:
                _, value = yield encode(observe(world), legal_actions(world))
                break

            if round_number == world.round:
                child = edge.deterministic_child
                if child is None:
                    child_actions = legal_actions(world)
                    child_input = encode(observe(world), child_actions)
                    child_priors, value = yield child_input
                    edge.deterministic_child = Node(
                        value_player,
                        child_actions,
                        [Edge(prior) for prior in child_priors.tolist()],
                        value=value,
                    )
                    break
                node = child
                continue

            round_crossings += 1
            if round_crossings > config.max_round_crossings:
                _, value = yield encode(observe(world), legal_actions(world))
                break

            allowed = _cpw_child_limit(edge.visits, config)
            if len(edge.chance_children) < allowed:
                d0, d1, white_die = _sample_stratified_roll(edge, rng)
                _apply_round_roll(world, d0, d1, white_die)
                key = (d0, d1, white_die)
                existing = next(
                    (child for child in edge.chance_children if child.key == key), None,
                )
                if existing is not None:
                    existing.visits += 1
                    node = existing.node
                    continue
                child_actions = legal_actions(world)
                child_input = encode(observe(world), child_actions)
                child_priors, value = yield child_input
                new_node = Node(
                    value_player,
                    child_actions,
                    [Edge(prior) for prior in child_priors.tolist()],
                    value=value,
                )
                edge.chance_children.append(ChanceChild(
                    key=key, node=new_node, visits=1,
                ))
                break

            minimum = min(child.visits for child in edge.chance_children)
            candidates = [
                child for child in edge.chance_children if child.visits == minimum
            ]
            child = candidates[0] if len(candidates) == 1 else rng.choice(candidates)
            child.visits += 1
            _apply_round_roll(world, child.key[0], child.key[1], child.key[2])
            node = child.node
            continue

        for player, edge in path:
            edge.visits += 1
            edge.value_sum += value if player == value_player else -value

    return SearchResult(
        policy=torch.tensor(
            [edge.visits / simulations for edge in root.edges], dtype=torch.float32,
        ),
        root_value_sum=float(sum(edge.value_sum for edge in root.edges)),
        root_visits=int(sum(edge.visits for edge in root.edges)),
        simulations=simulations,
    )


def _resolve_search_config(
    *,
    cpuct: float,
    fpu_reduction: float | None,
    max_round_crossings: int,
    cpw_k: float,
    cpw_alpha: float,
    search_config: SearchConfig | None,
) -> SearchConfig:
    if search_config is None:
        search_config = SearchConfig(
            cpuct=cpuct,
            fpu_reduction=fpu_reduction,
            max_round_crossings=max_round_crossings,
            cpw_k=cpw_k,
            cpw_alpha=cpw_alpha,
        )
    elif not isinstance(search_config, SearchConfig):
        raise TypeError("search_config must be a SearchConfig or None")
    validate_search_config(search_config)
    return search_config


def mcts_search_batch(
    states: Sequence[GameState],
    requests: Sequence[DecisionRequest],
    root_inputs: Sequence[EncodedDecision] | None,
    model: PolicyValueNet,
    device: torch.device,
    rngs: Sequence[Random],
    *,
    simulations: int,
    explore: bool = False,
    cpuct: float = 1.0,
    fpu_reduction: float | None = 0.3,
    max_round_crossings: int = 1,
    cpw_k: float = 1.0,
    cpw_alpha: float = 0.5,
    search_config: SearchConfig | None = None,
    search_backend: str = "python",
    timings: dict[str, float] | None = None,
) -> list[SearchResult]:
    """Run independent MCTS roots in inference waves and return root diagnostics."""
    _validate_search_backend(search_backend)
    if isinstance(simulations, bool) or not isinstance(simulations, int) or simulations < 1:
        raise ValueError("simulations must be a positive integer")
    if root_inputs is None:
        if search_backend != "native":
            raise ValueError("python search requires root_inputs")
        if not (len(states) == len(requests) == len(rngs)):
            raise ValueError("states, requests and rngs must have equal lengths")
    elif not (len(states) == len(requests) == len(root_inputs) == len(rngs)):
        raise ValueError("states, requests, root_inputs and rngs must have equal lengths")
    config = _resolve_search_config(
        cpuct=cpuct,
        fpu_reduction=fpu_reduction,
        max_round_crossings=max_round_crossings,
        cpw_k=cpw_k,
        cpw_alpha=cpw_alpha,
        search_config=search_config,
    )
    if search_backend == "native":
        from .. import native

        if not states:
            return []
        return _native_mcts_search_batch(
            native,
            states,
            model,
            device,
            rngs,
            simulations=simulations,
            explore=explore,
            config=config,
            timings=timings,
        )
    if not states:
        return []

    searches = [
        _mcts_search(
            state, request, root_input, rng,
            simulations=simulations, explore=explore, config=config,
        )
        for state, request, root_input, rng in zip(
            states, requests, root_inputs, rngs, strict=True,
        )
    ]
    responses: list[tuple[torch.Tensor, float] | None] = [None] * len(searches)
    results: list[SearchResult | None] = [None] * len(searches)
    active = list(range(len(searches)))

    while active:
        wave: list[tuple[int, EncodedDecision]] = []
        remaining = []
        for index in active:
            try:
                decision = searches[index].send(responses[index])
            except StopIteration as finished:
                results[index] = finished.value
            else:
                wave.append((index, decision))
                remaining.append(index)
        active = remaining
        if wave:
            predictions = predict_batch(
                model, [decision for _, decision in wave], device, timings=timings,
            )
            for (index, _), prediction in zip(wave, predictions, strict=True):
                responses[index] = prediction

    return [result for result in results if result is not None]


def mcts_policies(
    states: Sequence[GameState],
    requests: Sequence[DecisionRequest],
    root_inputs: Sequence[EncodedDecision] | None,
    model: PolicyValueNet,
    device: torch.device,
    rngs: Sequence[Random],
    *,
    simulations: int,
    explore: bool = False,
    cpuct: float = 1.0,
    fpu_reduction: float | None = 0.3,
    max_round_crossings: int = 1,
    cpw_k: float = 1.0,
    cpw_alpha: float = 0.5,
    search_config: SearchConfig | None = None,
    search_backend: str = "python",
    timings: dict[str, float] | None = None,
) -> list[torch.Tensor]:
    """Run independent MCTS roots in inference waves."""
    _validate_search_backend(search_backend)
    return [
        result.policy for result in mcts_search_batch(
            states, requests, root_inputs, model, device, rngs,
            simulations=simulations, explore=explore, cpuct=cpuct,
            fpu_reduction=fpu_reduction, max_round_crossings=max_round_crossings,
            cpw_k=cpw_k, cpw_alpha=cpw_alpha, search_config=search_config,
            search_backend=search_backend,
            timings=timings,
        )
    ]


def mcts_policy(
    state: GameState,
    request: DecisionRequest,
    root_input: EncodedDecision,
    model: PolicyValueNet,
    device: torch.device,
    rng: Random,
    *,
    simulations: int,
    explore: bool = False,
    cpuct: float = 1.0,
    fpu_reduction: float | None = 0.3,
    max_round_crossings: int = 1,
    cpw_k: float = 1.0,
    cpw_alpha: float = 0.5,
    search_config: SearchConfig | None = None,
    search_backend: str = "python",
) -> torch.Tensor:
    """Return root visit fractions in the order of the request's legal candidates."""
    _validate_search_backend(search_backend)
    return mcts_policies(
        [state], [request], [root_input], model, device, [rng],
        simulations=simulations, explore=explore, cpuct=cpuct,
        fpu_reduction=fpu_reduction, max_round_crossings=max_round_crossings,
        cpw_k=cpw_k, cpw_alpha=cpw_alpha, search_config=search_config,
        search_backend=search_backend,
    )[0]
