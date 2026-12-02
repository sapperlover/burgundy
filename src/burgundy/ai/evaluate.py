"""Play fixed-seed, seat-swapped pairs with heuristics or frozen checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random

from ..catalog import BOARDS
from ..env import BurgundyEnv
from .heuristic import heuristic_action


def _policy(name: str, simulations: int, device_name: str):
    if name == "heuristic":
        return lambda env, request, rng: heuristic_action(request)
    if name == "random":
        return lambda env, request, rng: rng.choice(request.legal_actions)

    import torch

    from .encoding import encode
    from .network import PolicyValueNet
    from .search import mcts_policy, predict
    from .train import load_checkpoint

    device = torch.device(device_name)
    if device.type == "cpu":
        torch.set_num_threads(1)
    checkpoint = load_checkpoint(Path(name), device)
    model = PolicyValueNet(checkpoint["config"]["width"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    def select(env, request, rng):
        if len(request.legal_actions) == 1:
            return request.legal_actions[0]
        decision = encode(request.observation, request.legal_actions)
        if simulations:
            probabilities = mcts_policy(
                env.state, request, decision, model, device, rng, simulations=simulations,
            )
        else:
            probabilities, _ = predict(model, decision, device)
        return request.legal_actions[int(probabilities.argmax())]

    return select


def evaluate(challenger, opponent, *, pairs: int, seed: int, board: int | None) -> dict:
    wins = 0
    margins = []
    results = []
    for pair_seed in range(seed, seed + pairs):
        for seat in (0, 1):
            challenger_rng = Random(pair_seed ^ 0x1458)
            opponent_rng = Random(pair_seed ^ 0x7681)
            env = BurgundyEnv()
            timestep = env.reset(pair_seed, board, choose_starting_castles=True)
            for _ in range(1000):
                request = timestep.request
                if request.player == seat:
                    action = challenger(env, request, challenger_rng)
                else:
                    action = opponent(env, request, opponent_rng)
                timestep = env.step(action)
                if timestep.terminated:
                    break
            else:
                raise RuntimeError(f"evaluation seed {pair_seed} exceeded 1000 decisions")
            result = env.state.result
            wins += int(result.winner == seat)
            margins.append(result.scores[seat] - result.scores[1 - seat])
            results.append({
                "seed": pair_seed, "board": env.state.players[0].board_id, "challenger_seat": seat,
                "scores": result.scores, "winner": result.winner,
            })
    return {
        "pairs": pairs, "games": 2 * pairs, "wins": wins, "win_rate": wins / (2 * pairs),
        "mean_score_margin": sum(margins) / (2 * pairs), "results": results,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenger", default="heuristic", help="heuristic, random, or checkpoint path")
    parser.add_argument("--opponent", default="random", help="heuristic, random, or checkpoint path")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--board", type=int, choices=sorted(BOARDS))
    parser.add_argument("--simulations", type=int, default=0, help="challenger PUCT budget")
    parser.add_argument("--opponent-simulations", type=int, default=0, help="opponent PUCT budget")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    for name, simulations in ((args.challenger, args.simulations), (args.opponent, args.opponent_simulations)):
        if simulations < 0 or (simulations and name in {"heuristic", "random"}):
            parser.error("search budget must be nonnegative and requires a checkpoint")
    result = evaluate(
        _policy(args.challenger, args.simulations, args.device),
        _policy(args.opponent, args.opponent_simulations, args.device),
        pairs=args.pairs, seed=args.seed, board=args.board,
    )
    print(json.dumps({
        "challenger": args.challenger, "opponent": args.opponent,
        "simulations": args.simulations, "opponent_simulations": args.opponent_simulations,
        **result,
    }))


if __name__ == "__main__":
    main()
