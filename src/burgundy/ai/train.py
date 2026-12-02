"""Collect self-play and update a shared policy/value model with PPO or MCTS targets."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, fields
from math import log
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..catalog import BOARDS, DATA_FINGERPRINT
from ..env import BurgundyEnv, DecisionRequest
from ..identity import RULESET_ID, SCHEMA_VERSION
from .encoding import ENCODING_VERSION, EncodedDecision, batch_decisions, encode
from .network import PolicyValueNet
from .archive import decision_record
from .run_files import derive_seed
from .search import mcts_policies, predict_batch

CHECKPOINT_IDENTITY = {
    "checkpoint_schema": 1,
    "ruleset": RULESET_ID,
    "engine_schema": SCHEMA_VERSION,
    "data_fingerprint": DATA_FINGERPRINT,
    "encoding_version": ENCODING_VERSION,
}


@dataclass(frozen=True, slots=True)
class TrainConfig:
    algorithm: str = "ppo"
    seed: int = 0
    board: int | None = None
    width: int = 128
    games: int = 4
    epochs: int = 3
    batch_size: int = 128
    learning_rate: float = 3e-4
    simulations: int = 32
    active_games: int = 4
    holdout_games: int = 1
    history_games: int = 4
    eval_pairs: int = 1
    eval_simulations: int = 4


@dataclass(slots=True)
class Example:
    decision: EncodedDecision
    player: int
    action: int
    old_value: float = 0.0
    old_log_prob: float = 0.0
    policy_target: torch.Tensor | None = None
    advantage: float = 0.0
    value_target: float = 0.0


@dataclass(frozen=True, slots=True)
class GameSpec:
    index: int
    seed: int
    board: int | None
    first_player: int


def assign_ppo_targets(
    examples: list[Example], rewards: tuple[float, float], *, gae_lambda: float = 0.95,
) -> None:
    """GAE with gamma=1 and values expressed from each decision's actor."""
    next_example = None
    next_advantage = 0.0
    for example in reversed(examples):
        if next_example is None:
            advantage = rewards[example.player] - example.old_value
        else:
            sign = 1 if example.player == next_example.player else -1
            advantage = (
                sign * (next_example.old_value + gae_lambda * next_advantage)
                - example.old_value
            )
        example.advantage = advantage
        example.value_target = example.old_value + advantage
        next_example = example
        next_advantage = advantage


def _finish_examples(examples: list[Example], algorithm: str, rewards: tuple[float, float]) -> None:
    if algorithm == "ppo":
        assign_ppo_targets(examples, rewards)
    else:
        for example in examples:
            example.value_target = rewards[example.player]


@dataclass(slots=True)
class ActiveGame:
    spec: GameSpec
    env: BurgundyEnv
    request: DecisionRequest
    search_rng: Random
    action_rng: Random
    examples: list[Example]
    records: list[dict]


def collect_games(
    model: PolicyValueNet,
    config: TrainConfig,
    device: torch.device,
    specs: Iterable[GameSpec],
    timings: dict[str, float],
    *,
    record: bool = True,
) -> Iterator[ActiveGame]:
    """Yield terminal games while batching the currently available decisions."""
    for key in ("environment_seconds", "encoding_seconds", "policy_seconds", "record_seconds"):
        timings.setdefault(key, 0.0)
    model.eval()
    waiting = iter(specs)
    active = []
    while True:
        start = perf_counter()
        while len(active) < config.active_games:
            spec = next(waiting, None)
            if spec is None:
                break
            env = BurgundyEnv()
            request = env.reset(
                spec.seed, spec.board, spec.first_player, choose_starting_castles=True,
            ).request
            active.append(ActiveGame(
                spec, env, request, Random(derive_seed(spec.seed, "search")),
                Random(derive_seed(spec.seed, "action")), [], [],
            ))
        timings["environment_seconds"] += perf_counter() - start
        if not active:
            return

        requests = [game.request for game in active]
        start = perf_counter()
        encoded = [encode(request.observation, request.legal_actions) for request in requests]
        timings["encoding_seconds"] += perf_counter() - start
        start = perf_counter()
        if config.algorithm == "ppo":
            predictions = predict_batch(model, encoded, device, timings=timings)
        else:
            policies = mcts_policies(
                [game.env.state for game in active], requests, encoded,
                model, device, [game.search_rng for game in active],
                simulations=config.simulations, explore=True, timings=timings,
            )
            predictions = [(policy, 0.0) for policy in policies]
        timings["policy_seconds"] += perf_counter() - start

        still_active = []
        for game, decision, (probabilities, value) in zip(active, encoded, predictions, strict=True):
            if len(game.examples) >= 1000:
                raise RuntimeError(f"self-play seed {game.spec.seed} exceeded 1000 decisions")
            index = game.action_rng.choices(range(len(probabilities)), weights=probabilities.tolist())[0]
            old_log_prob = log(float(probabilities[index])) if config.algorithm == "ppo" else 0.0
            target = probabilities if config.algorithm == "mcts" else None
            game.examples.append(Example(decision, game.request.player, index, value, old_log_prob, target))
            if record:
                start = perf_counter()
                game.records.append(decision_record(
                    game.request, index, old_value=value, old_log_prob=old_log_prob, policy_target=target,
                ))
                timings["record_seconds"] += perf_counter() - start
            start = perf_counter()
            timestep = game.env.step(game.request.legal_actions[index])
            timings["environment_seconds"] += perf_counter() - start
            if timestep.terminated:
                _finish_examples(game.examples, config.algorithm, timestep.rewards)
                yield game
            else:
                game.request = timestep.request
                still_active.append(game)
        active = still_active


def collect_game(model: PolicyValueNet, config: TrainConfig, device: torch.device, game_index: int) -> list[Example]:
    spec = GameSpec(game_index, config.seed + game_index, config.board, game_index % 2)
    return next(collect_games(model, config, device, [spec], defaultdict(float), record=False)).examples


def update_model(
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    examples: list[Example],
    config: TrainConfig,
    device: torch.device,
    generator: torch.Generator,
) -> dict[str, float]:
    model.train()
    value_targets = torch.tensor([sample.value_target for sample in examples], device=device)
    if config.algorithm == "ppo":
        actions = torch.tensor([sample.action for sample in examples], device=device)
        old_log_probs = torch.tensor([sample.old_log_prob for sample in examples], device=device)
        advantages = torch.tensor([sample.advantage for sample in examples], device=device)
        choices = torch.tensor([len(sample.decision.actions) > 1 for sample in examples], device=device)
        if int(choices.sum()) > 1:
            selected = advantages[choices]
            advantages[choices] = (selected - selected.mean()) / selected.std(unbiased=False).clamp_min(1e-8)

    totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}
    for _ in range(config.epochs):
        order = torch.randperm(len(examples), generator=generator)
        for indices in order.split(config.batch_size):
            batch = [examples[index] for index in indices.tolist()]
            states, candidates, mask = batch_decisions([example.decision for example in batch], device)
            logits, values = model(states, candidates, mask)
            log_probs = F.log_softmax(logits, dim=-1).masked_fill(~mask, 0.0)
            probs = logits.softmax(dim=-1)
            nonforced = mask.sum(dim=-1) > 1
            policy_count = nonforced.sum().clamp_min(1)
            entropy = -(probs * log_probs).sum() / policy_count
            rows = indices.to(device)
            value_loss = F.mse_loss(values, value_targets[rows])
            if config.algorithm == "ppo":
                chosen = log_probs.gather(1, actions[rows, None]).squeeze(1)
                ratio = (chosen - old_log_probs[rows]).exp()
                advantage = advantages[rows]
                surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
                policy_loss = -surrogate.masked_fill(~nonforced, 0.0).sum() / policy_count
                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            else:
                targets = pad_sequence([example.policy_target for example in batch], batch_first=True).to(device)
                policy_loss = -(targets * log_probs).sum() / policy_count
                loss = policy_loss + value_loss

            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

            for name, value in (("policy_loss", policy_loss), ("value_loss", value_loss), ("entropy", entropy)):
                totals[name] += float(value.detach()) * len(batch)
    return {name: total / (len(examples) * config.epochs) for name, total in totals.items()}


def save_checkpoint(
    path: Path, model, optimizer, config: TrainConfig, completed: int, *, round_info: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = {
        **CHECKPOINT_IDENTITY,
        "config": asdict(config),
        "completed_iterations": completed,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "round_info": round_info,
    }
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        torch.save(contents, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(path: Path, device: torch.device) -> dict:
    contents = torch.load(path, map_location=device, weights_only=True)
    for key, expected in CHECKPOINT_IDENTITY.items():
        if contents.get(key) != expected:
            raise ValueError(f"{path}: incompatible {key}")
    return contents


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ppo", "mcts"))
    parser.add_argument("--output", type=Path, required=True, help="checkpoint path")
    parser.add_argument("--resume", action="store_true", help="continue from --output")
    parser.add_argument("--iterations", type=int, default=1, help="number of additional iterations")
    parser.add_argument("--board", type=int, choices=sorted(BOARDS), help="default: random shared board")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--games", type=int, help="complete self-play games per iteration")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--simulations", type=int, help="PUCT simulations per unforced decision")
    parser.add_argument("--active-games", type=int, help="maximum games advanced together")
    parser.add_argument("--holdout-games", type=int, help="frozen holdout games per run")
    parser.add_argument("--history-games", type=int, help="maximum prior MCTS games reused per round")
    parser.add_argument("--eval-pairs", type=int, help="fixed pairs per round and evaluation panel")
    parser.add_argument("--eval-simulations", type=int, help="per-decision search budget in the search panel")
    parser.add_argument("--offline-from", type=Path, help="existing MCTS run directory or output checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    overrides = {
        field.name: getattr(args, field.name) for field in fields(TrainConfig)
        if getattr(args, field.name) is not None
    }
    from .experiment import run_experiment

    try:
        run_experiment(args.output, args.resume, overrides, args.iterations, device, args.offline_from)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    # Keep one module instance when the experiment imports the trainer helpers.
    import sys
    sys.modules["burgundy.ai.train"] = sys.modules[__name__]
    main()
