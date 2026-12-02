"""Policy/value PUCT with sampled future chance outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from random import Random

import torch

from ..engine import legal_actions, resample_future, step
from ..env import DecisionRequest
from ..model import Action, GameState
from ..observation import observe
from .encoding import EncodedDecision, encode
from .network import PolicyValueNet


@torch.no_grad()
def predict(
    model: PolicyValueNet, decision: EncodedDecision, device: torch.device,
) -> tuple[torch.Tensor, float]:
    states = decision.state.unsqueeze(0).to(device)
    candidates = decision.actions.unsqueeze(0).to(device)
    mask = torch.ones(candidates.shape[:2], dtype=torch.bool, device=device)
    logits, values = model(states, candidates, mask)
    return logits[0].softmax(dim=-1).cpu(), float(values[0])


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
    if simulations < 1:
        raise ValueError("simulations must be positive")
    actions = request.legal_actions
    if len(actions) == 1:
        return torch.ones(1, dtype=torch.float32)

    priors, _ = predict(model, root_input, device)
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
        opening_weights = predict(model, encode(opponent_view, actions), device)[0].tolist()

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
                child_priors, value = predict(model, child_input, device)
                edge.outcomes[outcome] = Node(
                    value_player, child_actions, [Edge(prior) for prior in child_priors.tolist()],
                )
                break
            node = child

        for player, edge in path:
            edge.visits += 1
            edge.value_sum += value if player == value_player else -value

    return torch.tensor([edge.visits / simulations for edge in root.edges], dtype=torch.float32)
