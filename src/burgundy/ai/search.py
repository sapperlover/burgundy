"""Policy/value PUCT with sampled future chance outcomes."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from dataclasses import dataclass, field
from math import sqrt
from random import Random
from time import perf_counter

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

    started = perf_counter() if timings is not None else 0.0
    if len(decisions) == 1:
        decision = decisions[0]
        states = decision.state.unsqueeze(0).to(device)
        candidates = decision.actions.unsqueeze(0).to(device)
        mask = torch.ones(candidates.shape[:2], dtype=torch.bool, device=device)
    else:
        states, candidates, mask = batch_decisions(decisions, device)
    logits, values = model(states, candidates, mask)
    probabilities = logits.softmax(dim=-1).cpu()
    values = values.float().cpu()
    if timings is not None:
        timings["inference_seconds"] = (
            timings.get("inference_seconds", 0.0) + perf_counter() - started
        )
        timings["inference_batches"] = timings.get("inference_batches", 0.0) + 1
        timings["inference_positions"] = (
            timings.get("inference_positions", 0.0) + len(decisions)
        )
    return [
        (probabilities[index, : decision.actions.shape[0]], float(values[index]))
        for index, decision in enumerate(decisions)
    ]


def predict(
    model: PolicyValueNet, decision: EncodedDecision, device: torch.device,
) -> tuple[torch.Tensor, float]:
    return predict_batch(model, [decision], device)[0]


@dataclass(slots=True)
class Edge:
    prior: float
    visits: int = 0
    value_sum: float = 0.0
    outcomes: dict[tuple, Node] = field(default_factory=dict)


@dataclass(slots=True)
class Node:
    player: int
    actions: tuple[Action, ...]
    edges: list[Edge]

    def select(self, cpuct: float) -> int:
        scale = cpuct * sqrt(1 + sum(edge.visits for edge in self.edges))
        return max(
            range(len(self.edges)),
            key=lambda index: (
                self.edges[index].value_sum / max(self.edges[index].visits, 1)
                + scale * self.edges[index].prior / (1 + self.edges[index].visits)
            ),
        )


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
    return opening, market, tuple(map(tuple, state.dice)), state.white_die


def _mcts_search(
    state: GameState,
    request: DecisionRequest,
    root_input: EncodedDecision,
    rng: Random,
    *,
    simulations: int,
    explore: bool = False,
    cpuct: float = 1.5,
) -> Generator[EncodedDecision, tuple[torch.Tensor, float], torch.Tensor]:
    """One root's search loop, yielding each decision that needs inference."""
    actions = request.legal_actions
    if len(actions) == 1:
        return torch.ones(1, dtype=torch.float32)

    priors, _ = yield root_input
    if explore:
        noise = torch.tensor([rng.gammavariate(0.3, 1.0) for _ in actions])
        priors = 0.75 * priors + 0.25 * noise / noise.sum()
    root = Node(request.player, actions, [Edge(prior) for prior in priors.tolist()])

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
        if opening_weights is not None:
            opposing_castle = rng.choices(actions, weights=opening_weights, k=1)[0]
            if request.player != world.round_order[0]:
                # Replace the private first submission with an independent sample.
                world.starting_castles[1 - request.player] = opposing_castle.space
        node = root
        path: list[tuple[int, Edge]] = []
        while True:
            index = node.select(cpuct)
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

            outcome = _chance_outcome(world, phase, round_number)
            child = edge.outcomes.get(outcome)
            if child is None:
                child_actions = legal_actions(world)
                child_input = encode(observe(world), child_actions)
                child_priors, value = yield child_input
                edge.outcomes[outcome] = Node(
                    value_player, child_actions, [Edge(prior) for prior in child_priors.tolist()],
                )
                break
            node = child

        for player, edge in path:
            edge.visits += 1
            edge.value_sum += value if player == value_player else -value

    return torch.tensor([edge.visits / simulations for edge in root.edges], dtype=torch.float32)


def mcts_policies(
    states: Sequence[GameState],
    requests: Sequence[DecisionRequest],
    root_inputs: Sequence[EncodedDecision],
    model: PolicyValueNet,
    device: torch.device,
    rngs: Sequence[Random],
    *,
    simulations: int,
    explore: bool = False,
    cpuct: float = 1.5,
    timings: dict[str, float] | None = None,
) -> list[torch.Tensor]:
    """Run independent MCTS roots in inference waves."""
    if simulations < 1:
        raise ValueError("simulations must be positive")
    if not (len(states) == len(requests) == len(root_inputs) == len(rngs)):
        raise ValueError("states, requests, root_inputs and rngs must have equal lengths")
    if not states:
        return []

    searches = [
        _mcts_search(
            state, request, root_input, rng,
            simulations=simulations, explore=explore, cpuct=cpuct,
        )
        for state, request, root_input, rng in zip(
            states, requests, root_inputs, rngs, strict=True,
        )
    ]
    responses: list[tuple[torch.Tensor, float] | None] = [None] * len(searches)
    results: list[torch.Tensor | None] = [None] * len(searches)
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
    cpuct: float = 1.5,
) -> torch.Tensor:
    """Return root visit fractions in the order of the request's legal candidates."""
    return mcts_policies(
        [state], [request], [root_input], model, device, [rng],
        simulations=simulations, explore=explore, cpuct=cpuct,
    )[0]
