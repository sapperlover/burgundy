from __future__ import annotations

from dataclasses import dataclass, field

from .rng import SplitMix64


@dataclass(frozen=True)
class Action:
    kind: str
    die: int = -1
    tile: int = -1
    space: int = -1
    depot: int = -1
    discard: int = -1
    goods: tuple[int, ...] = ()
    depots: tuple[int, ...] = ()


@dataclass(frozen=True)
class Event:
    kind: str
    data: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Pending:
    kind: str
    data: dict = field(default_factory=dict)


@dataclass
class PlayerState:
    board_id: int
    estate: dict[int, int] = field(default_factory=dict)
    storage: list[int] = field(default_factory=list)
    goods: dict[int, int] = field(default_factory=dict)
    sold_goods: dict[int, int] = field(default_factory=dict)
    workers: int = 0
    silver: int = 0
    points: int = 0
    bonus_tiles: dict[str, str] = field(default_factory=dict)


@dataclass
class GameResult:
    scores: tuple[int, int]
    occupied: tuple[int, int]
    winner: int
    payoffs: tuple[int, int]

    def payoff(self, player: int) -> float:
        return float(self.payoffs[player])


@dataclass
class GameState:
    phase: int
    round: int
    current_player: int
    round_order: tuple[int, ...]
    turn_pos: int
    dice: list[list[int]]
    dice_used: list[list[bool]]
    bought: list[bool]
    white_die: int | None
    pending: list[Pending]
    depots: dict[int, list[int]]
    black_depot: list[int]
    goods_depots: dict[int, list[int]]
    round_goods: list[int]
    goods_bag: list[int]
    tile_bags: dict[str, list[int]]
    black_bag: list[int]
    discarded_tiles: list[int]
    players: list[PlayerState]
    ship_positions: list[int]
    ship_levels: list[int]
    shipping_order: tuple[int, ...]
    bonus_claims: dict[str, list[int]]
    rng: SplitMix64
    result: GameResult | None = None
    game_over: bool = False
    last_events: tuple[Event, ...] = ()
    starting_castles: list[int | None] | None = None
