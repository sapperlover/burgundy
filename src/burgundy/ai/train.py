"""Collect self-play and update a shared policy/value model with PPO or MCTS targets."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, fields
from math import log
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..catalog import BOARDS, DATA_FINGERPRINT
from ..env import BurgundyEnv
from ..identity import RULESET_ID, SCHEMA_VERSION
from .encoding import ENCODING_VERSION, EncodedDecision, batch_decisions, encode
from .network import PolicyValueNet
from .search import mcts_policy, predict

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


def collect_game(
    model: PolicyValueNet, config: TrainConfig, device: torch.device, game_index: int,
) -> list[Example]:
    seed = config.seed + game_index
    rng = Random(seed ^ 0xB0670D)
    env = BurgundyEnv()
    timestep = env.reset(seed, config.board, game_index % 2, choose_starting_castles=True)
    examples = []
    model.eval()
    while not timestep.terminated:
        if len(examples) >= 1000:
            raise RuntimeError(f"self-play seed {seed} exceeded 1000 decisions")
        request = timestep.request
        decision = encode(request.observation, request.legal_actions)
        if config.algorithm == "ppo":
            probs, value = predict(model, decision, device)
            index = rng.choices(range(len(probs)), weights=probs.tolist(), k=1)[0]
            examples.append(Example(decision, request.player, index, value, log(float(probs[index]))))
        else:
            probs = mcts_policy(
                env.state, request, decision, model, device, rng,
                simulations=config.simulations, explore=True,
            )
            index = rng.choices(range(len(probs)), weights=probs.tolist(), k=1)[0]
            examples.append(Example(decision, request.player, index, policy_target=probs))
        timestep = env.step(request.legal_actions[index])

    if config.algorithm == "ppo":
        assign_ppo_targets(examples, timestep.rewards)
    else:
        for example in examples:
            example.value_target = timestep.rewards[example.player]
    return examples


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


def save_checkpoint(path: Path, model, optimizer, config: TrainConfig, completed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    contents = {
        **CHECKPOINT_IDENTITY,
        "config": asdict(config),
        "completed_iterations": completed,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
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
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.output.exists() and not args.resume:
        parser.error(f"{args.output} already exists; use --resume or another output path")

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    overrides = {
        field.name: getattr(args, field.name) for field in fields(TrainConfig)
        if getattr(args, field.name) is not None
    }
    checkpoint = None
    completed = 0
    if args.resume:
        if not args.output.is_file():
            parser.error(f"checkpoint does not exist: {args.output}")
        checkpoint = load_checkpoint(args.output, device)
        config = TrainConfig(**checkpoint["config"])
        completed = checkpoint["completed_iterations"]
        if any(getattr(config, name) != value for name, value in overrides.items()):
            parser.error("resume uses the checkpoint's training configuration")
    else:
        config = TrainConfig(**overrides)
    if min(config.width, config.games, config.epochs, config.batch_size, config.simulations) < 1:
        parser.error("width, games, epochs, batch size and simulations must be positive")
    if not 0 <= config.seed < 2**63 or not 0 < config.learning_rate < float("inf"):
        parser.error("seed must be in [0, 2**63), and learning rate must be finite and positive")

    torch.manual_seed(config.seed)
    model = PolicyValueNet(config.width).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

    for iteration in range(completed, completed + args.iterations):
        examples = []
        start = iteration * config.games
        for game_index in range(start, start + config.games):
            examples.extend(collect_game(model, config, device, game_index))
        generator = torch.Generator().manual_seed((config.seed + iteration) % 2**63)
        metrics = update_model(model, optimizer, examples, config, device, generator)
        save_checkpoint(args.output, model, optimizer, config, iteration + 1)
        print(json.dumps({
            "algorithm": config.algorithm, "iteration": iteration + 1, "games": config.games,
            "decisions": len(examples), "checkpoint": str(args.output), **metrics,
        }), flush=True)


if __name__ == "__main__":
    main()
