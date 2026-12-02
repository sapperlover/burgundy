"""Small candidate-action interface for policies, search and self-play collectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .engine import legal_actions, new_game, step
from .model import Action, Event
from .observation import observe
from .replay import ReplayRecorder


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    player: int
    observation: dict[str, Any]
    legal_actions: tuple[Action, ...]


@dataclass(frozen=True, slots=True)
class TimeStep:
    request: DecisionRequest | None
    rewards: tuple[float, float]
    terminated: bool
    events: tuple[Event, ...]


class BurgundyEnv:
    """The mutable full state is for engine/debugging; policies receive requests."""

    def __init__(self, *, record: bool = False, check_legal: bool = False):
        self.record = record
        self.check_legal = check_legal
        self.state = None
        self.recorder = None

    def reset(
        self,
        seed: int = 0,
        board_ids: int | tuple[int, int] | None = (1, 1),
        first_player: int = 0,
        starting_castles: tuple[int, int] | None = None,
        *,
        choose_starting_castles: bool = False,
    ) -> TimeStep:
        self.state = new_game(
            seed=seed, board_ids=board_ids, first_player=first_player,
            starting_castles=starting_castles, choose_starting_castles=choose_starting_castles,
        )
        self.recorder = ReplayRecorder(self.state, metadata={
            "seed": seed, "board_ids": [player.board_id for player in self.state.players],
            "first_player": first_player,
            "starting_castles": list(starting_castles) if starting_castles is not None else None,
            "choose_starting_castles": choose_starting_castles,
        }) if self.record else None
        return self._time_step(())

    def step(self, action: Action) -> TimeStep:
        events = step(self.state, action, check_legal=self.check_legal)
        if self.recorder is not None:
            self.recorder.append(action, events)
        return self._time_step(events)

    def _time_step(self, events: tuple[Event, ...]) -> TimeStep:
        if self.state.result is not None:
            rewards = tuple(float(self.state.result.payoff(player)) for player in (0, 1))
            return TimeStep(None, rewards, True, events)
        player = self.state.current_player
        request = DecisionRequest(player, observe(self.state, player), legal_actions(self.state))
        return TimeStep(request, (0.0, 0.0), False, events)

    def replay_trace(self) -> dict[str, Any]:
        if self.recorder is None:
            raise ValueError("recording was not enabled")
        return self.recorder.finish(self.state)
