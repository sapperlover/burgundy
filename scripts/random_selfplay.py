#!/usr/bin/env python3
"""Finite headless smoke games with a policy RNG independent of the engine."""

from __future__ import annotations

import argparse
import json
import random

from burgundy import BurgundyEnv
from burgundy.catalog import BOARDS
from burgundy.replay import replay, save_replay
from burgundy.serialization import state_to_dict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    boards = parser.add_mutually_exclusive_group()
    boards.add_argument("--board", type=int, choices=sorted(BOARDS), default=1)
    boards.add_argument("--random-board", action="store_true", help="draw one shared board per game")
    parser.add_argument("--first-player", type=int, choices=(0, 1), default=0)
    parser.add_argument("--replay", help="save and verify a single full-information trace")
    parser.add_argument("--max-decisions", type=int, default=1000, help="smoke-run guard, not a game rule")
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")
    if args.replay and args.games != 1:
        parser.error("--replay requires --games 1")

    for game in range(args.games):
        seed = args.seed + game
        policy_rng = random.Random(seed ^ 0xB0670D)
        env = BurgundyEnv(record=bool(args.replay))
        board_ids = None if args.random_board else args.board
        time_step = env.reset(seed=seed, board_ids=board_ids, first_player=args.first_player,
                              choose_starting_castles=True)
        decisions = 0
        while not time_step.terminated:
            if decisions >= args.max_decisions:
                raise RuntimeError(f"game seed {seed} exceeded the smoke-run decision limit")
            action = policy_rng.choice(time_step.request.legal_actions)
            time_step = env.step(action)
            decisions += 1
        if args.replay:
            trace = env.replay_trace()
            replay(trace)
            save_replay(trace, args.replay)
        print(json.dumps({
            "seed": seed,
            "board": env.state.players[0].board_id,
            "decisions": decisions,
            "result": state_to_dict(env.state)["state"]["result"],
            "rewards": time_step.rewards,
        }, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
