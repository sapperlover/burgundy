"""Collect self-play and update a shared policy/value model with PPO or MCTS targets."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field, fields
from math import isfinite, log
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .. import native
from ..catalog import BOARDS, DATA_FINGERPRINT
from ..env import BurgundyEnv, DecisionRequest
from ..identity import RULESET_ID, SCHEMA_VERSION
from .compact_cache import CompactDataset, CompactGame
from .encoding import ENCODING_VERSION, EncodedDecision, batch_decisions, encode
from .network import PolicyValueNet
from .archive import PlayedDecision
from .run_files import create_durable_directory, derive_seed, read_json, sync_directory
from .search import SearchConfig, mcts_search_batch, predict_batch, validate_search_config
from .training_prefetch import CompactBatchPrefetcher

CHECKPOINT_IDENTITY = {
    "checkpoint_schema": 2,
    "ruleset": RULESET_ID,
    "engine_schema": SCHEMA_VERSION,
    "data_fingerprint": DATA_FINGERPRINT,
    "encoding_version": ENCODING_VERSION,
}


@dataclass(frozen=True, slots=True)
class TrainConfig:
    algorithm: str = "ppo"
    search_backend: str = "python"
    seed: int = 0
    board: int | None = None
    width: int = 128
    layers: int = 2
    heads: int = 4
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
    checkpoint_every_steps: int = 16
    checkpoint_every_seconds: float = 30.0
    cpuct: float = 1.0
    fpu_reduction: float | None = 0.3
    max_round_crossings: int = 1
    cpw_k: float = 1.0
    cpw_alpha: float = 0.5
    cache_mib: int = 2048
    training_workers: int = 0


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
    policy_weight: float = 1.0
    root_value_sum: float = 0.0
    root_visits: int = 0
    simulations: int = 0


@dataclass(frozen=True, slots=True)
class GameSpec:
    index: int
    seed: int
    board: int | None
    first_player: int


_METRIC_NAMES = ("policy_loss", "value_loss", "entropy")
_PROGRESS_SCHEMA = "burgundy-learner-progress-v1"
_SNAPSHOT_SCHEMA = "burgundy-learner-snapshot-v1"
_DEVICE_VALUE_COUNT = 6


def _load_config(path: Path) -> dict:
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: config must be a JSON object")
    if "meta" in config and not isinstance(config["meta"], dict):
        raise ValueError(f"{path}: meta must be a JSON object")
    values = {key: value for key, value in config.items() if key != "meta"}
    allowed = {field.name for field in fields(TrainConfig)}
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"{path}: unknown config key(s): {', '.join(unknown)}")
    return values


def _parse_fpu_reduction(value: str) -> float | None:
    if value.strip().lower() == "none":
        return None
    try:
        return float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "fpu reduction must be a number or 'none'",
        ) from error


def _metric_sums_from_progress(
    progress: dict | None,
    total_steps: int,
    device: torch.device,
) -> tuple[int, dict[str, torch.Tensor]]:
    if progress is None:
        return 0, {
            name: torch.zeros((), dtype=torch.float64, device=device)
            for name in _METRIC_NAMES
        }
    if not isinstance(progress, dict) or progress.get("schema") != _PROGRESS_SCHEMA:
        raise ValueError("incompatible learner progress schema")

    steps = progress.get("steps")
    if type(steps) is not int or not 0 <= steps <= total_steps:
        raise ValueError("learner progress steps must be an integer within the round")
    if progress.get("total_steps") != total_steps:
        raise ValueError("learner progress belongs to a different number of optimizer steps")

    sums = progress.get("metric_sums")
    if not isinstance(sums, dict) or set(sums) != set(_METRIC_NAMES):
        raise ValueError("learner progress metric sums are missing or invalid")

    tensors = {}
    for name in _METRIC_NAMES:
        value = float(sums[name])
        if not isfinite(value):
            raise FloatingPointError("nonfinite learner progress metric")
        tensors[name] = torch.tensor(value, dtype=torch.float64, device=device)
    return steps, tensors


def _progress_snapshot(
    steps: int,
    total_steps: int,
    samples: int,
    metric_sums: dict[str, torch.Tensor],
    total_weight: int,
) -> dict:
    values = torch.stack([metric_sums[name] for name in _METRIC_NAMES]).detach().cpu().tolist()
    if not all(isfinite(value) for value in values):
        raise FloatingPointError("nonfinite accumulated training metric")
    raw = dict(zip(_METRIC_NAMES, values, strict=True))
    return {
        "schema": _PROGRESS_SCHEMA,
        "steps": steps,
        "total_steps": total_steps,
        "samples": samples,
        "metrics": {name: raw[name] / total_weight for name in _METRIC_NAMES},
        "metric_sums": raw,
    }


def _raw_progress_snapshot(
    steps: int,
    total_steps: int,
    samples: int,
    metric_sums: dict[str, torch.Tensor],
    loss_bad_step: torch.Tensor,
    grad_bad_step: torch.Tensor,
    total_weight: int,
) -> dict:
    device = metric_sums[_METRIC_NAMES[0]].device
    device_values = torch.stack((
        *(metric_sums[name] for name in _METRIC_NAMES),
        loss_bad_step,
        grad_bad_step,
        torch.full((), total_weight, dtype=torch.float64, device=device),
    )).detach()
    return {
        "schema": _SNAPSHOT_SCHEMA,
        "steps": steps,
        "total_steps": total_steps,
        "samples": samples,
        "device_values": device_values,
    }


def materialize_learner_progress(snapshot: dict) -> dict:
    """Read a training snapshot without adding synchronization to its producer."""
    if not isinstance(snapshot, dict) or snapshot.get("schema") != _SNAPSHOT_SCHEMA:
        raise ValueError("incompatible learner snapshot schema")

    fields = {}
    for name in ("steps", "total_steps", "samples"):
        value = snapshot.get(name)
        if type(value) is not int or value < 0:
            raise ValueError(f"learner snapshot {name} must be a nonnegative integer")
        fields[name] = value
    if fields["steps"] > fields["total_steps"]:
        raise ValueError("learner snapshot steps exceed total_steps")

    device_values = snapshot.get("device_values")
    if not isinstance(device_values, torch.Tensor):
        raise ValueError("learner snapshot device_values must be a tensor")
    if device_values.ndim != 1 or device_values.numel() != _DEVICE_VALUE_COUNT:
        raise ValueError("learner snapshot device_values has an invalid shape")
    if not device_values.is_floating_point():
        raise ValueError("learner snapshot device_values must be floating point")

    values = device_values.detach().to(device="cpu", dtype=torch.float64).tolist()
    loss_bad_step, grad_bad_step = values[3], values[4]
    if loss_bad_step != 0:
        raise FloatingPointError("nonfinite training loss")
    if grad_bad_step != 0:
        raise FloatingPointError("nonfinite training gradient")

    raw = dict(zip(_METRIC_NAMES, values[:3], strict=True))
    if not all(isfinite(value) for value in raw.values()):
        raise FloatingPointError("nonfinite accumulated training metric")
    total_weight = values[5]
    if not isfinite(total_weight) or total_weight <= 0 or not total_weight.is_integer():
        raise ValueError("learner snapshot total weight is invalid")
    if fields["samples"] > total_weight:
        raise ValueError("learner snapshot sample count exceeds total weight")

    return {
        "schema": _PROGRESS_SCHEMA,
        **fields,
        "metrics": {name: raw[name] / total_weight for name in _METRIC_NAMES},
        "metric_sums": raw,
    }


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
    records: list[PlayedDecision]
    positions: bytearray = field(default_factory=bytearray)
    players: list[int] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    candidate_counts: list[int] = field(default_factory=list)
    old_values: list[float] = field(default_factory=list)
    old_log_probs: list[float] = field(default_factory=list)
    policy_weights: list[float] = field(default_factory=list)
    root_value_sums: list[float] = field(default_factory=list)
    root_visits: list[int] = field(default_factory=list)
    simulations: list[int] = field(default_factory=list)
    policy_targets_flat: list[float] = field(default_factory=list)
    compact_game: CompactGame | None = None

    @property
    def examples(self) -> list[Example]:
        return [] if self.compact_game is None else self.compact_game.to_examples()


def _finish_active_game(
    game: ActiveGame, algorithm: str, rewards: tuple[float, float],
) -> CompactGame:
    steps = len(game.players)
    positions = np.frombuffer(game.positions, dtype=np.uint8).reshape(
        steps, native.PUBLIC_POSITION_SIZE,
    ).copy()
    candidate_counts = np.asarray(game.candidate_counts, dtype=np.uint16)
    if algorithm == "mcts":
        offsets64 = np.zeros(steps + 1, dtype=np.int64)
        np.cumsum(candidate_counts, dtype=np.int64, out=offsets64[1:])
        if offsets64[-1] > np.iinfo(np.int32).max:
            raise RuntimeError("MCTS policy target offsets exceed int32 range")
        policy_target_offsets = offsets64.astype(np.int32)
        policy_targets_flat = np.asarray(game.policy_targets_flat, dtype=np.float32)
        if len(policy_targets_flat) != int(policy_target_offsets[-1]):
            raise RuntimeError("MCTS policy target length does not match candidate counts")
    else:
        policy_target_offsets = np.zeros(steps + 1, dtype=np.int32)
        policy_targets_flat = np.empty(0, dtype=np.float32)
    reward_pair = (float(rewards[0]), float(rewards[1]))
    compact_game = CompactGame(
        algorithm=algorithm,
        positions=positions,
        players=np.asarray(game.players, dtype=np.uint8),
        actions=np.asarray(game.actions, dtype=np.uint16),
        candidate_counts=candidate_counts,
        old_values=np.asarray(game.old_values, dtype=np.float32),
        old_log_probs=np.asarray(game.old_log_probs, dtype=np.float32),
        advantages=np.zeros(steps, dtype=np.float32),
        value_targets=np.zeros(steps, dtype=np.float32),
        policy_weights=np.asarray(game.policy_weights, dtype=np.float32),
        root_value_sums=np.asarray(game.root_value_sums, dtype=np.float32),
        root_visits=np.asarray(game.root_visits, dtype=np.int32),
        simulations=np.asarray(game.simulations, dtype=np.int32),
        policy_target_offsets=policy_target_offsets,
        policy_targets_flat=policy_targets_flat,
        rewards=reward_pair,
    )
    compact_game.assign_targets(reward_pair)
    game.compact_game = compact_game
    return compact_game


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
                Random(derive_seed(spec.seed, "action")), [],
            ))
        timings["environment_seconds"] += perf_counter() - start
        if not active:
            return

        requests = [game.request for game in active]
        needs_encoding = config.algorithm == "ppo" or config.search_backend != "native"
        start = perf_counter()
        if needs_encoding:
            encoded = [
                encode(request.observation, request.legal_actions) for request in requests
            ]
        else:
            encoded = None
        timings["encoding_seconds"] += perf_counter() - start
        start = perf_counter()
        if config.algorithm == "ppo":
            predictions = predict_batch(model, encoded, device, timings=timings)
            outcomes = [((probabilities, value), None) for probabilities, value in predictions]
        else:
            search_config = SearchConfig(
                cpuct=config.cpuct,
                fpu_reduction=config.fpu_reduction,
                max_round_crossings=config.max_round_crossings,
                cpw_k=config.cpw_k,
                cpw_alpha=config.cpw_alpha,
            )
            search_results = mcts_search_batch(
                [game.env.state for game in active], requests,
                encoded if config.search_backend == "python" else None,
                model, device, [game.search_rng for game in active],
                simulations=config.simulations, explore=True,
                search_config=search_config, search_backend=config.search_backend,
                timings=timings,
            )
            outcomes = [((result.policy, 0.0), result) for result in search_results]
        timings["policy_seconds"] += perf_counter() - start

        still_active = []
        for game, ((probabilities, value), search_result) in zip(
            active, outcomes, strict=True,
        ):
            if len(game.players) >= 1000:
                raise RuntimeError(f"self-play seed {game.spec.seed} exceeded 1000 decisions")
            weights = probabilities.tolist()
            candidate_count = len(game.request.legal_actions)
            if len(weights) != candidate_count:
                raise RuntimeError("policy candidate count does not match legal actions")
            index = game.action_rng.choices(range(candidate_count), weights=weights)[0]
            old_log_prob = log(float(probabilities[index])) if config.algorithm == "ppo" else 0.0
            target = probabilities if config.algorithm == "mcts" else None
            if search_result is None:
                simulations = 0
                policy_weight = 0.0 if candidate_count == 1 else 1.0
                root_value_sum = 0.0
                root_visits = 0
            else:
                simulations = search_result.simulations
                policy_weight = (
                    1.0 if candidate_count > 1 and simulations > 0 else 0.0
                )
                root_value_sum = search_result.root_value_sum
                root_visits = search_result.root_visits
            game.positions.extend(native.pack_public_position(game.env.state))
            game.players.append(game.request.player)
            game.actions.append(index)
            game.candidate_counts.append(candidate_count)
            game.old_values.append(float(value))
            game.old_log_probs.append(float(old_log_prob))
            game.policy_weights.append(float(policy_weight))
            game.root_value_sums.append(float(root_value_sum))
            game.root_visits.append(int(root_visits))
            game.simulations.append(int(simulations))
            if target is not None:
                game.policy_targets_flat.extend(float(weight) for weight in weights)
            if record:
                start = perf_counter()
                game.records.append(PlayedDecision(
                    game.request.player, game.request.legal_actions, index, value, old_log_prob,
                    tuple(weights) if target is not None else None,
                    simulations=simulations, policy_weight=policy_weight,
                    root_value_sum=root_value_sum, root_visits=root_visits,
                ))
                timings["record_seconds"] += perf_counter() - start
            start = perf_counter()
            timestep = game.env.step(game.request.legal_actions[index])
            timings["environment_seconds"] += perf_counter() - start
            if timestep.terminated:
                _finish_active_game(game, config.algorithm, timestep.rewards)
                yield game
            else:
                game.request = timestep.request
                still_active.append(game)
        active = still_active


def collect_game(model: PolicyValueNet, config: TrainConfig, device: torch.device, game_index: int) -> list[Example]:
    spec = GameSpec(game_index, config.seed + game_index, config.board, game_index % 2)
    return next(collect_games(model, config, device, [spec], defaultdict(float), record=False)).examples


def _torch_dtype(dtype: np.dtype) -> torch.dtype:
    if dtype == np.dtype(np.float32):
        return torch.float32
    if dtype == np.dtype(np.bool_):
        return torch.bool
    if dtype == np.dtype(np.int64):
        return torch.int64
    raise TypeError(f"unsupported compact training dtype: {dtype}")


class _BatchTransfer:
    """Transfer one compact batch through a reusable packed pinned CPU buffer."""

    def __init__(self, device: torch.device):
        self.device = torch.device(device)
        self.capacity = 0
        self.packed: torch.Tensor | None = None
        self.event: torch.cuda.Event | None = None

    def __call__(self, arrays: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
        if self.device.type != "cuda":
            return {
                name: torch.from_numpy(np.ascontiguousarray(array)).to(self.device)
                for name, array in arrays.items()
            }

        if self.event is not None:
            self.event.synchronize()
            self.event = None
        layout = []
        used = 0
        for name, array in arrays.items():
            offset = (used + 7) // 8 * 8
            array = np.ascontiguousarray(array)
            nbytes = int(array.nbytes)
            layout.append((name, array, offset, nbytes))
            used = offset + nbytes
        if used > self.capacity:
            self.packed = torch.empty(used, dtype=torch.uint8, pin_memory=True)
            self.capacity = used
        assert self.packed is not None
        host = self.packed[:used].numpy()
        for _name, array, offset, nbytes in layout:
            if nbytes:
                view = np.ndarray(array.shape, dtype=array.dtype, buffer=host, offset=offset)
                view[...] = array
        with torch.cuda.device(self.device):
            device_packed = self.packed[:used].to(self.device, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        self.event = event
        result = {}
        for name, array, offset, nbytes in layout:
            if nbytes:
                result[name] = device_packed[offset:offset + nbytes].view(
                    _torch_dtype(array.dtype),
                ).view(tuple(array.shape))
            else:
                result[name] = torch.empty(
                    array.shape, dtype=_torch_dtype(array.dtype), device=self.device,
                )
        return result


def update_model(
    model: PolicyValueNet,
    optimizer: torch.optim.Optimizer,
    examples: list[Example] | CompactDataset,
    config: TrainConfig,
    device: torch.device,
    generator: torch.Generator,
    *,
    progress: dict | None = None,
    on_progress: Callable[[dict], None] | None = None,
    on_snapshot: Callable[[dict], None] | None = None,
) -> dict[str, float]:
    compact = isinstance(examples, CompactDataset)
    if not compact and not isinstance(examples, list):
        examples = list(examples)
    if not examples:
        raise ValueError("at least one training example is required")
    if config.batch_size < 1 or config.epochs < 1:
        raise ValueError("batch size and epochs must be positive")
    if compact and examples.algorithm != config.algorithm:
        raise ValueError("compact dataset algorithm does not match training algorithm")

    total_weight = len(examples) * config.epochs
    steps_per_epoch = (len(examples) + config.batch_size - 1) // config.batch_size
    total_steps = config.epochs * steps_per_epoch
    completed_steps, metric_sums = _metric_sums_from_progress(
        progress, total_steps, device,
    )
    resumed_samples = 0
    if progress is not None:
        epochs_done, steps_done = divmod(completed_steps, steps_per_epoch)
        expected_samples = epochs_done * len(examples) + min(
            steps_done * config.batch_size, len(examples),
        )
        if progress.get("samples") != expected_samples:
            raise ValueError("learner progress sample count does not match the optimizer step")
        resumed_samples = expected_samples
    if completed_steps == total_steps:
        return _progress_snapshot(total_steps, total_steps, total_weight, metric_sums, total_weight)["metrics"]

    model.train()
    defer_host_checks = device.type == "cuda"
    if compact:
        if config.algorithm == "ppo":
            standardized = examples.advantages.copy()
            choices = np.flatnonzero(examples.candidate_counts > 1)
            if len(choices) > 1:
                advantages_cpu = torch.from_numpy(standardized)
                choice_tensor = torch.from_numpy(choices)
                selected = advantages_cpu[choice_tensor]
                advantages_cpu[choice_tensor] = (
                    (selected - selected.mean())
                    / selected.std(unbiased=False).clamp_min(1e-8)
                )
            training_dataset = examples.with_advantages(standardized)
        else:
            training_dataset = examples
    else:
        value_targets = torch.tensor([sample.value_target for sample in examples], device=device)
        if config.algorithm == "ppo":
            actions = torch.tensor([sample.action for sample in examples], device=device)
            old_log_probs = torch.tensor([sample.old_log_prob for sample in examples], device=device)
            advantages = torch.tensor([sample.advantage for sample in examples], device=device)
            choices = [
                index for index, sample in enumerate(examples)
                if len(sample.decision.actions) > 1
            ]
            if len(choices) > 1:
                indices = torch.tensor(choices, device=device)
                selected = advantages[indices]
                advantages[indices] = (
                    (selected - selected.mean())
                    / selected.std(unbiased=False).clamp_min(1e-8)
                )
        else:
            policy_targets = pad_sequence(
                [example.policy_target for example in examples], batch_first=True,
            ).to(device)
            policy_weights = torch.tensor(
                [example.policy_weight for example in examples],
                dtype=torch.float32, device=device,
            )

    step = completed_steps
    samples = resumed_samples
    session_updates = 0
    last_progress_time = perf_counter()
    final_metrics = None
    loss_bad_step = torch.zeros((), dtype=torch.float64, device=device)
    grad_bad_step = torch.zeros((), dtype=torch.float64, device=device)

    def run_batch(
        states: torch.Tensor,
        candidates: torch.Tensor,
        mask: torch.Tensor,
        batch_value_targets: torch.Tensor,
        batch_len: int,
        *,
        batch_actions: torch.Tensor | None = None,
        batch_old_log_probs: torch.Tensor | None = None,
        batch_advantages: torch.Tensor | None = None,
        batch_policy_targets: torch.Tensor | None = None,
        batch_policy_weights: torch.Tensor | None = None,
        list_rows: torch.Tensor | None = None,
    ) -> None:
        nonlocal step, samples, session_updates, last_progress_time, final_metrics
        logits, values = model(states, candidates, mask)
        log_probs = F.log_softmax(logits, dim=-1).masked_fill(~mask, 0.0)
        probs = logits.softmax(dim=-1)
        nonforced = mask.sum(dim=-1) > 1
        policy_count = nonforced.sum().clamp_min(1)
        entropy = -(probs * log_probs).sum() / policy_count
        value_loss = F.mse_loss(values, batch_value_targets)
        if config.algorithm == "ppo":
            assert batch_actions is not None
            assert batch_old_log_probs is not None
            assert batch_advantages is not None
            chosen = log_probs.gather(1, batch_actions[:, None]).squeeze(1)
            ratio = (chosen - batch_old_log_probs).exp()
            advantage = batch_advantages
            surrogate = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage)
            policy_loss = -surrogate.masked_fill(~nonforced, 0.0).sum() / policy_count
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        else:
            assert batch_policy_targets is not None
            assert batch_policy_weights is not None
            if list_rows is None:
                targets = batch_policy_targets[:, :logits.shape[1]]
                target_weights = batch_policy_weights * nonforced.to(
                    dtype=batch_policy_weights.dtype,
                )
            else:
                targets = batch_policy_targets[list_rows, :logits.shape[1]]
                target_weights = batch_policy_weights[list_rows] * nonforced.to(
                    dtype=batch_policy_weights.dtype,
                )
            cross_entropy = -(targets * log_probs).sum(dim=-1)
            weight_sum = target_weights.sum()
            policy_loss = (cross_entropy * target_weights).sum() / weight_sum.clamp_min(1e-8)
            loss = policy_loss + value_loss

        loss_finite = torch.isfinite(loss.detach())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=False,
        )
        grad_finite = torch.isfinite(grad_norm)
        if defer_host_checks:
            loss_bad_step.copy_(torch.where(
                (loss_bad_step == 0) & ~loss_finite,
                torch.full_like(loss_bad_step, float(step + 1)),
                loss_bad_step,
            ))
            grad_bad_step.copy_(torch.where(
                (grad_bad_step == 0) & ~grad_finite,
                torch.full_like(grad_bad_step, float(step + 1)),
                grad_bad_step,
            ))
        else:
            # On CPU we can reject the update immediately.
            loss_ok, grad_ok = torch.stack((loss_finite, grad_finite)).tolist()
            if not loss_ok:
                raise FloatingPointError("nonfinite training loss")
            if not grad_ok:
                raise FloatingPointError("nonfinite training gradient")
        optimizer.step()

        for name, value in (
            ("policy_loss", policy_loss), ("value_loss", value_loss), ("entropy", entropy),
        ):
            metric_sums[name].add_(value.detach().to(torch.float64) * batch_len)

        step += 1
        samples += batch_len
        session_updates += 1
        now = perf_counter()
        due = (
            session_updates == 1
            or step == total_steps
            or (config.checkpoint_every_steps > 0
                and step % config.checkpoint_every_steps == 0)
            or (config.checkpoint_every_seconds > 0
                and now - last_progress_time >= config.checkpoint_every_seconds)
        )
        if due and (on_progress is not None or on_snapshot is not None):
            step_metrics = None
            raw_snapshot = None
            if on_snapshot is not None or defer_host_checks:
                raw_snapshot = _raw_progress_snapshot(
                    step, total_steps, samples, metric_sums,
                    loss_bad_step, grad_bad_step, total_weight,
                )
            materialized = None
            if on_progress is not None:
                if defer_host_checks:
                    materialized = materialize_learner_progress(raw_snapshot)
                    snapshot = materialized
                else:
                    snapshot = _progress_snapshot(
                        step, total_steps, samples, metric_sums, total_weight,
                    )
                on_progress(snapshot)
                step_metrics = snapshot["metrics"]
            if on_snapshot is not None:
                on_snapshot(raw_snapshot)
                if step == total_steps:
                    if materialized is None:
                        materialized = materialize_learner_progress(raw_snapshot)
                    step_metrics = materialized["metrics"]
            last_progress_time = now
            if step == total_steps:
                final_metrics = step_metrics

    skipped = completed_steps

    def batch_indices_iter() -> Iterator[torch.Tensor]:
        nonlocal skipped
        for _ in range(config.epochs):
            order = torch.randperm(
                len(examples), generator=generator, pin_memory=defer_host_checks,
            )
            for batch_indices in order.split(config.batch_size):
                if skipped:
                    skipped -= 1
                    continue
                yield batch_indices

    if compact:
        transfer = _BatchTransfer(device)
        with CompactBatchPrefetcher(
            training_dataset,
            workers=config.training_workers,
            algorithm=config.algorithm,
        ) as prefetcher:
            batch_iter = batch_indices_iter()

            def submit_next() -> bool:
                try:
                    batch_indices = next(batch_iter)
                except StopIteration:
                    return False
                prefetcher.submit(np.asarray(
                    batch_indices.detach().cpu().numpy(), dtype=np.int64,
                ))
                return True

            for _ in range(min(prefetcher.max_inflight, total_steps - completed_steps)):
                if not submit_next():
                    break
            for _ in range(total_steps - completed_steps):
                batch_data = prefetcher.next_batch()
                submit_next()
                device_batch = transfer(batch_data)
                batch_len = int(batch_data["states"].shape[0])
                if config.algorithm == "ppo":
                    run_batch(
                        device_batch["states"],
                        device_batch["actions"],
                        device_batch["mask"],
                        device_batch["value_targets"],
                        batch_len,
                        batch_actions=device_batch["actions_taken"],
                        batch_old_log_probs=device_batch["old_log_probs"],
                        batch_advantages=device_batch["advantages"],
                    )
                else:
                    run_batch(
                        device_batch["states"],
                        device_batch["actions"],
                        device_batch["mask"],
                        device_batch["value_targets"],
                        batch_len,
                        batch_policy_targets=device_batch["policy_targets"],
                        batch_policy_weights=device_batch["policy_weights"],
                    )
    else:
        for indices in batch_indices_iter():
            batch = [examples[index] for index in indices.tolist()]
            states, candidates, mask = batch_decisions(
                [example.decision for example in batch], device,
            )
            rows = indices.to(device, non_blocking=defer_host_checks)
            if config.algorithm == "ppo":
                run_batch(
                    states, candidates, mask, value_targets[rows], len(batch),
                    batch_actions=actions[rows],
                    batch_old_log_probs=old_log_probs[rows],
                    batch_advantages=advantages[rows],
                )
            else:
                run_batch(
                    states, candidates, mask, value_targets[rows], len(batch),
                    batch_policy_targets=policy_targets,
                    batch_policy_weights=policy_weights,
                    list_rows=rows,
                )

    if final_metrics is None and defer_host_checks:
        final_snapshot = _raw_progress_snapshot(
            total_steps, total_steps, samples, metric_sums,
            loss_bad_step, grad_bad_step, total_weight,
        )
        final_metrics = materialize_learner_progress(final_snapshot)["metrics"]
    if final_metrics is None:
        final_metrics = _progress_snapshot(
            total_steps, total_steps, samples, metric_sums, total_weight,
        )["metrics"]
    return {name: final_metrics[name] for name in _METRIC_NAMES}


def save_checkpoint(
    path: Path, model, optimizer, config: TrainConfig, completed: int, *, round_info: dict | None = None,
) -> None:
    create_durable_directory(path.parent)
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
        with temporary_path.open("wb") as handle:
            torch.save(contents, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        sync_directory(path.parent)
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
    parser.add_argument("--config", type=Path, help="JSON defaults file")
    parser.add_argument("--algorithm", choices=("ppo", "mcts"), default=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, required=True, help="checkpoint path")
    parser.add_argument("--resume", action="store_true", help="continue from --output")
    parser.add_argument("--iterations", type=int, default=1, help="number of additional iterations")
    parser.add_argument(
        "--board", type=int, choices=sorted(BOARDS), default=argparse.SUPPRESS,
        help="default: random shared board",
    )
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--width", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--layers", type=int, default=argparse.SUPPRESS, help="Transformer encoder layers")
    parser.add_argument("--heads", type=int, default=argparse.SUPPRESS, help="Attention heads")
    parser.add_argument("--games", type=int, default=argparse.SUPPRESS, help="complete self-play games per iteration")
    parser.add_argument("--epochs", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--batch-size", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--learning-rate", type=float, default=argparse.SUPPRESS)
    parser.add_argument(
        "--cache-mib", type=int, default=argparse.SUPPRESS,
        help="compact game cache byte budget in MiB",
    )
    parser.add_argument(
        "--training-workers", type=int, default=argparse.SUPPRESS,
        help="spawned CPU prefetch workers (0 uses the calling process)",
    )
    parser.add_argument(
        "--simulations", type=int, default=argparse.SUPPRESS,
        help="PUCT simulations per unforced decision",
    )
    parser.add_argument(
        "--search-backend", choices=("python", "native"), default=argparse.SUPPRESS,
        help="MCTS search implementation",
    )
    parser.add_argument(
        "--active-games", type=int, default=argparse.SUPPRESS,
        help="maximum games advanced together",
    )
    parser.add_argument(
        "--holdout-games", type=int, default=argparse.SUPPRESS,
        help="frozen holdout games per run",
    )
    parser.add_argument(
        "--history-games", type=int, default=argparse.SUPPRESS,
        help="maximum prior MCTS games reused per round",
    )
    parser.add_argument(
        "--eval-pairs", type=int, default=argparse.SUPPRESS,
        help="fixed pairs per round and evaluation panel",
    )
    parser.add_argument(
        "--eval-simulations", type=int, default=argparse.SUPPRESS,
        help="per-decision search budget in the search panel",
    )
    parser.add_argument(
        "--cpuct", type=float, default=argparse.SUPPRESS,
        help="PUCT exploration constant",
    )
    parser.add_argument(
        "--fpu-reduction", type=_parse_fpu_reduction, default=argparse.SUPPRESS,
        help="unvisited-child FPU reduction, or 'none' for Q=0",
    )
    parser.add_argument(
        "--max-round-crossings", type=int, default=argparse.SUPPRESS,
        help="maximum small-round boundaries per simulation",
    )
    parser.add_argument("--cpw-k", type=float, default=argparse.SUPPRESS, help="CPW widening coefficient")
    parser.add_argument("--cpw-alpha", type=float, default=argparse.SUPPRESS, help="CPW widening exponent")
    parser.add_argument(
        "--checkpoint-every-steps", type=int, default=argparse.SUPPRESS,
        help="optimizer steps between learner checkpoints",
    )
    parser.add_argument(
        "--checkpoint-every-seconds", type=float, default=argparse.SUPPRESS,
        help="seconds between learner checkpoints",
    )
    parser.add_argument("--offline-from", type=Path, help="existing MCTS run directory or output checkpoint")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    overrides = {}
    if args.config is not None:
        try:
            overrides.update(_load_config(args.config))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    for field in fields(TrainConfig):
        if hasattr(args, field.name):
            overrides[field.name] = getattr(args, field.name)
    defaults = TrainConfig()
    if overrides.get("search_backend", defaults.search_backend) not in ("python", "native"):
        parser.error("search_backend must be 'python' or 'native'")
    cache_mib = overrides.get("cache_mib", defaults.cache_mib)
    if type(cache_mib) is not int or cache_mib < 1:
        parser.error("cache_mib must be a positive integer")
    training_workers = overrides.get("training_workers", defaults.training_workers)
    if type(training_workers) is not int or training_workers < 0:
        parser.error("training_workers must be a nonnegative integer")
    try:
        validate_search_config(SearchConfig(
            cpuct=overrides.get("cpuct", defaults.cpuct),
            fpu_reduction=overrides.get("fpu_reduction", defaults.fpu_reduction),
            max_round_crossings=overrides.get(
                "max_round_crossings", defaults.max_round_crossings,
            ),
            cpw_k=overrides.get("cpw_k", defaults.cpw_k),
            cpw_alpha=overrides.get("cpw_alpha", defaults.cpw_alpha),
        ))
    except ValueError as error:
        parser.error(str(error))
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
