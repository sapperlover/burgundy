"""Default disk-backed collection, learning, validation and evaluation loop."""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .archive import (
    load_compact_game, load_compact_game_document, prepare_game_record,
)
from .checkpoint_writer import CheckpointWriter
from .compact_cache import CompactDataset, CompactGame, CompactGameCache
from .encoding import batch_decisions
from .evaluate import evaluate_specs
from .network import PolicyValueNet
from .search import SearchConfig, validate_search_config
from .run_files import (
    append_jsonl, atomic_json, batch_paths, create_durable_directory,
    derive_seed, file_sha256, read_batch, read_json, run_lock, sync_directory,
)
from .train import (
    CHECKPOINT_IDENTITY, Example, GameSpec, TrainConfig,
    collect_games, load_checkpoint, save_checkpoint, update_model,
)
from .writer import AsyncBatchCommitter, wait_for_writer

RUN_IDENTITY = {"run_schema": 1, **CHECKPOINT_IDENTITY}
GAME_BATCH_KIND = "selfplay-games"
EXECUTION_OPTIONS = {
    "checkpoint_every_steps", "checkpoint_every_seconds",
    "cache_mib", "training_workers",
}


@dataclass(frozen=True, slots=True)
class GameSource:
    path: Path
    index: int

    @property
    def batched(self) -> bool:
        return self.path.name.startswith("batch-")


def _round_path(directory: Path, number: int) -> Path:
    return directory / "rounds" / f"round-{number:06d}"


def _publish(source: Path, destination: Path) -> None:
    create_durable_directory(destination.parent)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        copyfile(source, temporary)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        sync_directory(destination.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _emit(directory: Path, event: str, **fields) -> None:
    record = {"event": event, **fields}
    append_jsonl(directory / "metrics.jsonl", record, sync=False)
    print(json.dumps(record), flush=True)


def _offline_snapshot(path: Path) -> dict:
    source = (path if path.is_dir() else path.with_suffix(".run")).resolve()
    if not (source / "manifest.json").is_file():
        raise ValueError(f"{source}: source run manifest is missing")
    manifest = read_json(source / "manifest.json")
    _check_run_identity(manifest)
    if manifest["config"]["algorithm"] != "mcts" or manifest["offline"] is not None:
        raise ValueError("offline training requires a run that collected MCTS games")
    completed = [
        folder for folder in sorted((source / "rounds").glob("round-*"))
        if (folder / "summary.json").is_file()
    ]
    cache = GameCache(1)
    train_games = [game for folder in completed for game in _completed_games(folder, cache)]
    if not train_games:
        raise ValueError(f"{source}: no committed MCTS training games")
    holdout_games = list(cache.sources(source / "holdout").values())
    if len(holdout_games) != TrainConfig(**manifest["config"]).holdout_games:
        raise ValueError(f"{source}: fixed holdout game count changed")
    return {
        "source": str(source),
        "train": [[str(game.path), cache.sha(game.path), game.index] for game in train_games],
        "holdout": [[str(game.path), cache.sha(game.path), game.index] for game in holdout_games],
    }


def _check_run_identity(manifest: dict) -> None:
    for key, expected in RUN_IDENTITY.items():
        if manifest.get(key) != expected:
            raise ValueError(f"incompatible run {key}")


def _source_hashes() -> dict[str, str]:
    package = Path(__file__).resolve().parents[1]
    return {
        str(path.relative_to(package)): file_sha256(path)
        for path in sorted((*package.glob("*.py"), *(package / "ai").glob("*.py")))
    }


def _open_run(directory, output, resume, overrides, device, offline_from) -> dict:
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        if not resume:
            raise ValueError(f"{directory} already exists; use --resume")
        manifest = read_json(manifest_path)
        _check_run_identity(manifest)
        if manifest["output_name"] != output.name:
            raise ValueError(f"{directory} belongs to {manifest['output_name']}")
        saved = asdict(TrainConfig(**manifest["config"]))
        if any(saved[name] != value for name, value in overrides.items() if name not in EXECUTION_OPTIONS):
            raise ValueError("resume uses the run's training configuration")
        if offline_from is not None:
            source = (offline_from if offline_from.is_dir() else offline_from.with_suffix(".run")).resolve()
            if manifest["offline"] is None or manifest["offline"]["source"] != str(source):
                raise ValueError("resume uses the run's frozen offline source")
        return manifest

    start = 0
    legacy_sha = None
    if resume:
        if not output.is_file():
            raise ValueError(f"no run or checkpoint at {output}")
        old = load_checkpoint(output, device)
        if offline_from is not None or any(
            name not in EXECUTION_OPTIONS and name in old["config"] and old["config"][name] != value
            for name, value in overrides.items()
        ):
            raise ValueError("resume uses the checkpoint's training configuration")
        config = TrainConfig(**{**old["config"], **overrides})
        start = old["completed_iterations"]
        legacy_sha = file_sha256(output)
    else:
        if output.exists():
            raise ValueError(f"{output} already exists; use --resume or another output path")
        config = TrainConfig(**({"algorithm": "mcts", **overrides} if offline_from else overrides))
    _validate_config(config)
    if offline_from is not None and config.algorithm != "mcts":
        raise ValueError("offline training uses MCTS policy and value targets")
    manifest = {
        **RUN_IDENTITY, "config": asdict(config), "base_iterations": start,
        "legacy_sha256": legacy_sha, "offline": _offline_snapshot(offline_from) if offline_from else None,
        "output_name": output.name,
        "source_sha256": _source_hashes(),
        "initial_device": str(device), "torch_version": str(torch.__version__),
    }
    atomic_json(manifest_path, manifest)
    return manifest


def _validate_config(config: TrainConfig) -> None:
    if config.search_backend not in ("python", "native"):
        raise ValueError("search_backend must be 'python' or 'native'")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in (config.width, config.layers, config.heads)
    ):
        raise ValueError("width, layers and heads must be positive integers")
    if config.width % config.heads != 0:
        raise ValueError("width must be divisible by heads")
    if min(config.games, config.epochs, config.batch_size, config.simulations, config.active_games) < 1:
        raise ValueError("games, epochs, batch size, simulations and active games must be positive")
    if min(config.holdout_games, config.history_games, config.eval_pairs, config.eval_simulations) < 0:
        raise ValueError("holdout, history and evaluation budgets must be nonnegative")
    if not 0 <= config.seed < 2**63 or not 0 < config.learning_rate < float("inf"):
        raise ValueError("seed must be in [0, 2**63), and learning rate must be finite and positive")
    if config.checkpoint_every_steps < 1 or not 0 < config.checkpoint_every_seconds < float("inf"):
        raise ValueError("checkpoint intervals must be finite and positive")
    if isinstance(config.cache_mib, bool) or not isinstance(config.cache_mib, int) or config.cache_mib < 1:
        raise ValueError("cache_mib must be a positive integer")
    if (
        isinstance(config.training_workers, bool)
        or not isinstance(config.training_workers, int)
        or config.training_workers < 0
    ):
        raise ValueError("training_workers must be a nonnegative integer")
    validate_search_config(SearchConfig(
        cpuct=config.cpuct,
        fpu_reduction=config.fpu_reduction,
        max_round_crossings=config.max_round_crossings,
        cpw_k=config.cpw_k,
        cpw_alpha=config.cpw_alpha,
    ))


class GameCache:
    def __init__(self, capacity: int | None = None, *, max_bytes: int | None = None):
        self._cache = CompactGameCache(capacity, max_bytes=max_bytes)
        self.capacity = self._cache.capacity
        self.max_bytes = self._cache.max_bytes
        self.games = self._cache.games
        self.batches = OrderedDict()
        self.hashes: dict[Path, str] = {}

    def stats(self) -> dict[str, int | float | None]:
        return self._cache.stats()

    def sha(self, path: Path) -> str:
        if path not in self.hashes:
            self.hashes[path] = file_sha256(path)
        return self.hashes[path]

    def _batch(self, path: Path) -> dict[int, dict]:
        if path not in self.batches:
            self.batches[path] = read_batch(path, kind=GAME_BATCH_KIND)
            if len(self.batches) > 4:
                self.batches.popitem(last=False)
        self.batches.move_to_end(path)
        return self.batches[path]

    def sources(self, directory: Path) -> dict[int, GameSource]:
        directory = directory.resolve()
        seal_path = directory / "sealed.json"
        files = _archive_files(directory)
        seal = read_json(seal_path) if seal_path.is_file() else None
        if seal is not None and {path.name: self.sha(path) for path in files} != seal["files"]:
            raise ValueError(f"{directory}: sealed game archives changed or are missing")
        games = {}
        for path in files:
            if path.name.startswith("batch-"):
                indices = self._batch(path)
            else:
                indices = [_legacy_index(path)]
            for index in indices:
                if index in games:
                    raise ValueError(f"{directory}: duplicate committed game {index}")
                games[index] = GameSource(path, index)
        if seal is not None and len(games) != seal["games"]:
            raise ValueError(f"{directory}: sealed game count changed")
        return dict(sorted(games.items()))

    def remember(self, directory: Path, index: int, game: CompactGame, identity: dict) -> None:
        self._cache.remember(directory, index, game, identity)

    def read(self, source: GameSource, expected: dict, *, holdout: bool = False) -> CompactGame:
        path, index = source.path, source.index
        expected = {**expected, "game_index": index}
        key = path.parent, index
        existing = self._cache.get(key[0], index, expected)
        if existing is not None:
            if holdout and existing.algorithm == "ppo":
                if existing.rewards is None:
                    raise ValueError(f"{path}: compact game is missing rewards")
                return replace(
                    existing,
                    value_targets=np.asarray(
                        existing.rewards, dtype=np.float32,
                    )[existing.players.astype(np.int64, copy=False)],
                )
            return existing
        if source.batched:
            document = self._batch(path).get(index)
            if document is None:
                raise ValueError(f"{path}: committed game {index} is missing")
            game = load_compact_game_document(document, path=path, expected=expected)
        else:
            game = load_compact_game(path, expected=expected)
        if game.rewards is None:
            raise ValueError(f"{path}: compact game is missing rewards")
        game.assign_targets(game.rewards, holdout=holdout)
        self.remember(key[0], index, game, dict(expected))
        return game


def _archive_files(directory: Path) -> list[Path]:
    directory = directory.resolve()
    return [*batch_paths(directory), *sorted(directory.glob("game-*.json"))]


def _legacy_index(path: Path) -> int:
    suffix = path.stem.removeprefix("game-")
    if not suffix.isascii() or not suffix.isdecimal():
        raise ValueError(f"{path}: invalid game archive filename")
    return int(suffix)


def _completed_games(folder: Path, cache: GameCache) -> list[GameSource]:
    games = list(cache.sources(folder / "games").values())
    expected = read_json(folder / "summary.json")["training"].get("collection", {}).get("games")
    if expected is not None and expected != len(games):
        raise ValueError(f"{folder}: completed collection is missing game archives")
    return games


def _frozen_sources(rows) -> list[tuple[GameSource, str]]:
    sources = []
    for path, digest, *indices in rows:
        file = Path(path)
        index = indices[0] if indices else _legacy_index(file)
        sources.append((GameSource(file, index), digest))
    return sources


def _read_frozen(cache: GameCache, item: tuple[GameSource, str], *, holdout: bool = False) -> CompactGame:
    source, expected_sha = item
    if not source.path.is_file() or cache.sha(source.path) != expected_sha:
        raise ValueError(f"{source.path}: frozen offline archive changed or is missing")
    return cache.read(source, {"algorithm": "mcts"}, holdout=holdout)


def _collection(
    directory: Path, model, config, device, specs: list[GameSpec],
    teacher_sha: str, cache: GameCache, *, holdout: bool = False,
) -> tuple[CompactDataset, dict]:
    start = perf_counter()
    timings = defaultdict(float)
    missing = []
    games = {}
    directory = directory.resolve()
    mark = perf_counter()
    wait_for_writer(directory)
    committed = cache.sources(directory)
    if committed.keys() - {spec.index for spec in specs}:
        raise ValueError(f"{directory}: committed games outside the configured collection")
    timings["archive_read_seconds"] += perf_counter() - mark
    expected = {}
    for spec in specs:
        head = {
            "algorithm": config.algorithm, "behavior_sha256": teacher_sha, "game_index": spec.index,
            "seed": spec.seed, "first_player": spec.first_player,
        }
        if spec.board is not None:
            head["board"] = spec.board
        expected[spec.index] = head
        if spec.index in committed:
            mark = perf_counter()
            games[spec.index] = cache.read(committed[spec.index], head, holdout=holdout)
            timings["archive_read_seconds"] += perf_counter() - mark
        else:
            missing.append(spec)

    if missing:
        with AsyncBatchCommitter(directory, kind=GAME_BATCH_KIND, prepare=prepare_game_record) as writer:
            for active in collect_games(model, config, device, missing, timings):
                spec = active.spec
                result = active.env.state.result
                board = active.env.state.players[0].board_id
                mark = perf_counter()
                writer.add(spec.index, {
                    "algorithm": config.algorithm, "game_index": spec.index, "seed": spec.seed,
                    "board": board, "first_player": spec.first_player, "behavior_sha256": teacher_sha,
                    "decisions": active.records, "result": result,
                })
                timings["archive_enqueue_seconds"] += perf_counter() - mark
                compact_game = active.compact_game
                if compact_game is None or compact_game.rewards is None:
                    raise RuntimeError("collected game is missing compact training data")
                compact_game.assign_targets(compact_game.rewards, holdout=holdout)
                cache.remember(
                    directory,
                    spec.index,
                    compact_game,
                    {**expected[spec.index], "board": board},
                )
                games[spec.index] = compact_game
            mark = perf_counter()
        timings["archive_drain_seconds"] += perf_counter() - mark
    mark = perf_counter()
    seal = directory / "sealed.json"
    if specs and not seal.is_file():
        atomic_json(seal, {
            "games": len(specs), "files": {path.name: cache.sha(path) for path in _archive_files(directory)},
        })
    timings["archive_seal_seconds"] += perf_counter() - mark
    total = perf_counter() - start
    dataset = CompactDataset.from_games(
        [games[spec.index] for spec in specs], config.algorithm,
    )
    cache_stats = cache.stats()
    return dataset, {
        **timings, "games": len(specs), "new_games": len(missing),
        "wall_seconds_this_session": total, "new_games_per_minute": len(missing) * 60 / max(total, 1e-9),
        "cache_bytes": cache_stats["current_bytes"],
        "cache_peak_bytes": cache_stats["peak_bytes"],
        "cache_games": cache_stats["games_cached"],
        "avg_bytes_per_game": cache_stats["avg_bytes_per_game"],
        "cache_hits": cache_stats["hits"],
        "cache_misses": cache_stats["misses"],
    }


@torch.no_grad()
def validate(model, examples: list[Example] | CompactDataset, config: TrainConfig, device) -> dict:
    if not examples:
        return {"available": False, "positions": 0}
    compact = isinstance(examples, CompactDataset)
    if compact and config.algorithm != examples.algorithm:
        raise ValueError("compact validation dataset algorithm does not match config")
    start = perf_counter()
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    invalid = torch.zeros((), dtype=torch.bool, device=device)
    if compact:
        unforced_positions = [
            index for index in range(len(examples))
            if examples.candidate_counts[index] > 1
        ]
    else:
        unforced_positions = [
            index for index, example in enumerate(examples)
            if len(example.decision.actions) > 1
        ]
    choices = len(unforced_positions)
    probe_count = min(len(unforced_positions), 8)
    probe_positions = [
        unforced_positions[index * len(unforced_positions) // probe_count] for index in range(probe_count)
    ]
    probe_rows = []
    probe_outputs = []
    if not compact:
        value_targets = torch.tensor([example.value_target for example in examples], device=device)
        if config.algorithm == "mcts":
            policy_targets = pad_sequence(
                [example.policy_target for example in examples], batch_first=True,
            ).to(device)
        else:
            played_actions = torch.tensor([example.action for example in examples], device=device)
    for lower in range(0, len(examples), config.batch_size):
        if compact:
            end = min(lower + config.batch_size, len(examples))
            batch_data = examples.collate_batch(np.arange(lower, end, dtype=np.int64))
            states = torch.from_numpy(batch_data["states"]).to(device)
            candidates = torch.from_numpy(batch_data["actions"]).to(device)
            mask = torch.from_numpy(batch_data["mask"]).to(device)
            batch_value_targets = torch.from_numpy(batch_data["value_targets"]).to(device)
            if config.algorithm == "mcts":
                batch_policy_targets = torch.from_numpy(batch_data["policy_targets"]).to(device)
            else:
                batch_actions = torch.from_numpy(batch_data["actions_taken"]).to(device)
        else:
            batch = examples[lower:lower + config.batch_size]
            end = lower + len(batch)
            states, candidates, mask = batch_decisions(
                [example.decision for example in batch], device,
            )
            batch_value_targets = value_targets[lower:end]
        logits, values = model(states, candidates, mask)
        totals[2].add_(F.mse_loss(values, batch_value_targets, reduction="sum"))
        invalid.logical_or_((~logits.isfinite() & mask).any() | (~values.isfinite()).any())
        log_probabilities = F.log_softmax(logits, dim=-1).masked_fill(~mask, 0)
        unforced = mask.sum(dim=-1) > 1
        kl = torch.zeros((), device=device)
        if config.algorithm == "mcts":
            if compact:
                targets = batch_policy_targets[:, :logits.shape[1]]
            else:
                targets = policy_targets[lower:end, :logits.shape[1]]
            cross_entropy = -(targets * log_probabilities).sum(-1)
            target_entropy = -torch.special.xlogy(targets, targets).sum(-1)
            kl = (cross_entropy - target_entropy).masked_fill(~unforced, 0).sum()
        else:
            if compact:
                actions = batch_actions.unsqueeze(1)
            else:
                actions = played_actions[lower:end].unsqueeze(1)
            cross_entropy = -log_probabilities.gather(1, actions).squeeze(1)
        totals[0].add_(cross_entropy.masked_fill(~unforced, 0).sum())
        totals[1].add_(kl)
        for position in probe_positions:
            if lower <= position < end:
                row = position - lower
                probe_rows.append(position)
                probe_outputs.append(torch.stack((logits[row].argmax(), values[row])))
    ce, kl, mse, bad, *observations = torch.cat((totals, invalid.reshape(1), *probe_outputs)).cpu().tolist()
    if bad or not all(isfinite(value) for value in (ce, kl, mse)):
        raise FloatingPointError("nonfinite holdout input or prediction")
    probes = [
        {"position": position, "predicted_action": int(action),
         "played_action": examples[position].action,
         "value": prediction, "terminal_reward": examples[position].value_target}
        for position, action, prediction in zip(probe_rows, observations[::2], observations[1::2], strict=True)
    ]
    return {
        "available": True, "positions": len(examples), "policy_positions": choices,
        "policy_ce": ce / choices if choices else None,
        "policy_kl": kl / choices if choices and config.algorithm == "mcts" else None,
        "value_mse": mse / len(examples), "probes": probes,
        "wall_seconds_this_session": perf_counter() - start,
    }


def _restore(path, model, optimizer, device) -> dict:
    checkpoint = load_checkpoint(path, device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint


def _check_finite_checkpoint(model, optimizer) -> None:
    checks = defaultdict(list)
    tensors = list(model.state_dict().values())
    tensors.extend(value for state in optimizer.state.values() for value in state.values()
                   if isinstance(value, torch.Tensor))
    for tensor in tensors:
        if tensor.is_floating_point() or tensor.is_complex():
            checks[tensor.device].append(tensor.isfinite().all())
    if any(not torch.stack(device_checks).all().item() for device_checks in checks.values()):
        raise FloatingPointError("nonfinite model parameters or optimizer state at checkpoint")


def _history_games(directory: Path, number: int, limit: int, cache: GameCache) -> list[GameSource]:
    paths = []
    for previous in range(number - 1, 0, -1):
        folder = _round_path(directory, previous)
        if (folder / "summary.json").is_file():
            paths.extend(reversed(_completed_games(folder, cache)))
        if len(paths) >= limit:
            break
    return list(reversed(paths[:limit]))


def run_experiment(output: Path, resume: bool, overrides: dict, iterations: int, device, offline_from: Path | None) -> None:
    directory = output.with_suffix(".run")
    with run_lock(directory):
        manifest = _open_run(directory, output, resume, overrides, device, offline_from)
        execution = {key: value for key, value in overrides.items() if key in EXECUTION_OPTIONS}
        config = TrainConfig(**{**manifest["config"], **execution})
        _validate_config(config)
        offline = manifest["offline"]
        base = manifest["base_iterations"]
        torch.manual_seed(config.seed)
        model = PolicyValueNet(
            config.width, layers=config.layers, heads=config.heads,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        initial = directory / "initial.pt"
        initial_marker = directory / "initial-checkpoint.json"
        if initial_marker.is_file():
            initial_sha = read_json(initial_marker)["checkpoint_sha256"]
            if not initial.is_file() or file_sha256(initial) != initial_sha:
                raise ValueError(f"{initial}: initial checkpoint changed or is missing")
        else:
            legacy = manifest["legacy_sha256"]
            if not initial.is_file() and legacy is not None:
                if not output.is_file() or file_sha256(output) != legacy:
                    raise ValueError("original checkpoint changed before it could be imported")
                _publish(output, initial)
            elif not initial.is_file():
                save_checkpoint(initial, model, optimizer, config, base)
            initial_sha = file_sha256(initial)
        _restore(initial, model, optimizer, device)
        if not initial_marker.is_file():
            _check_finite_checkpoint(model, optimizer)
            atomic_json(initial_marker, {"checkpoint_sha256": initial_sha})
        cache = GameCache(max_bytes=config.cache_mib * 1024 * 1024)

        if offline is None:
            holdout_specs = [
                GameSpec(index, derive_seed(config.seed, "holdout", index), config.board, index % 2)
                for index in range(config.holdout_games)
            ]
            _emit(directory, "holdout_start", games=len(holdout_specs))
            holdout, stats = _collection(directory / "holdout", model, config, device, holdout_specs,
                                         initial_sha, cache, holdout=True)
            _emit(directory, "holdout_ready", **stats)
            offline_games = []
        else:
            offline_games = _frozen_sources(offline["train"])
            holdout = CompactDataset.from_games(
                [
                    _read_frozen(cache, item, holdout=True)
                    for item in _frozen_sources(offline["holdout"])
                ],
                "mcts",
            )

        completed = base
        parent = initial
        while (_round_path(directory, completed + 1) / "summary.json").is_file():
            completed += 1
            parent = _round_path(directory, completed) / "checkpoint.pt"
        if completed > base:
            summary = read_json(parent.with_name("summary.json"))
            if not parent.is_file() or file_sha256(parent) != summary["checkpoint_sha256"]:
                raise ValueError(f"{parent}: completed round checkpoint changed or is missing")
        _restore(parent, model, optimizer, device)

        for number in range(completed + 1, completed + iterations + 1):
            round_started = perf_counter()
            folder = _round_path(directory, number)
            trained = folder / "checkpoint.pt"
            published = folder / "learner-complete.json"
            wait_for_writer(folder)
            parent_sha = file_sha256(parent)
            if published.is_file():
                trained_sha = read_json(published)["checkpoint_sha256"]
                if not trained.is_file() or file_sha256(trained) != trained_sha:
                    raise ValueError(f"{trained}: published learner checkpoint changed or is missing")
            elif trained.is_file() and not (folder / "learner-progress.json").is_file():
                trained_sha = file_sha256(trained)  # Existing round from before learner checkpoints.
            else:
                trained_sha = None
            if trained_sha is not None:
                snapshot = _restore(trained, model, optimizer, device)
                info = snapshot["round_info"]
                if (snapshot["completed_iterations"] != number or info is None
                        or info["parent_sha256"] != parent_sha or not _same_training_config(snapshot["config"], config)):
                    raise ValueError(f"{trained}: checkpoint belongs to a different round or parent")
            else:
                info = _train_round(directory, folder, model, optimizer, config, device, number,
                                    parent_sha, cache, offline_games)
                trained_sha = read_json(published)["checkpoint_sha256"]
            panels = _finish_round(directory, folder, trained, trained_sha, model, config, device, number, holdout)
            _publish(trained, output)
            summary = {"iteration": number, "algorithm": config.algorithm, "checkpoint": str(output),
                       "checkpoint_sha256": trained_sha, "training": info,
                       "wall_seconds_this_session": perf_counter() - round_started, **panels}
            atomic_json(folder / "summary.json", summary)
            _emit(directory, "round_complete", **summary)
            parent = trained


def _same_training_config(saved: dict, expected: TrainConfig) -> bool:
    actual = asdict(TrainConfig(**saved))
    return all(actual[key] == value for key, value in asdict(expected).items() if key not in EXECUTION_OPTIONS)


def _checkpoint_progress(folder, model, optimizer, config, device, number, parent_sha, dataset_sha):
    marker = folder / "learner-progress.json"
    identity = {"parent_sha256": parent_sha, "dataset_sha256": dataset_sha}
    slot = 1
    progress = None
    if marker.is_file():
        committed = read_json(marker)
        slot = committed.get("slot")
        if type(slot) is not int or slot not in (0, 1):
            raise ValueError(f"{marker}: invalid learner checkpoint slot")
        path = folder / f"learner-{slot}.pt"
        if not path.is_file() or file_sha256(path) != committed.get("checkpoint_sha256"):
            raise ValueError(f"{path}: committed learner checkpoint changed or is missing")
        snapshot = load_checkpoint(path, device)
        info = snapshot.get("round_info") or {}
        progress = info.get("progress")
        if (snapshot["completed_iterations"] != number - 1
                or not _same_training_config(snapshot["config"], config)
                or any(info.get(key) != value for key, value in identity.items())
                or not isinstance(progress, dict) or progress.get("steps") != committed.get("steps")):
            raise ValueError(f"{path}: learner checkpoint belongs to a different round or dataset")
        model.load_state_dict(snapshot["model"])
        optimizer.load_state_dict(snapshot["optimizer"])

    return progress, slot, identity


def _train_round(directory, folder, model, optimizer, config, device, number, parent_sha, cache, offline_games):
    _emit(directory, "collection_start", iteration=number, offline=bool(offline_games))
    history = []
    if offline_games:
        start = perf_counter()
        rng = Random(derive_seed(config.seed, "offline_games", number))
        chosen = rng.sample(offline_games, min(config.games, len(offline_games)))
        examples = CompactDataset.from_games(
            [_read_frozen(cache, item) for item in chosen], "mcts",
        )
        inputs = [[str(source.path), digest, source.index] for source, digest in chosen]
        collection = {"offline_games": len(chosen), "archive_read_seconds": perf_counter() - start,
                      "selected_games": inputs}
    else:
        first = (number - 1) * config.games
        specs = [
            GameSpec(index, derive_seed(config.seed, "training", index), config.board, index % 2)
            for index in range(first, first + config.games)
        ]
        examples, collection = _collection(folder / "games", model, config, device, specs, parent_sha, cache)
        inputs = [[str(path), cache.sha(path)] for path in _archive_files(folder / "games")]
        if config.algorithm == "mcts" and config.history_games:
            history = _history_games(directory, number, config.history_games, cache)
            start = perf_counter()
            history_games = [cache.read(source, {"algorithm": "mcts"}) for source in history]
            if isinstance(examples, CompactDataset):
                if history_games:
                    examples = CompactDataset.concat([
                        examples,
                        CompactDataset.from_games(history_games, "mcts"),
                    ], config.algorithm)
            else:
                examples.extend(
                    entry for game in history_games for entry in game.to_examples()
                )
            inputs.extend([str(source.path), cache.sha(source.path), source.index] for source in history)
            collection["history_read_seconds"] = perf_counter() - start
    _emit(directory, "collection_complete", iteration=number, **collection)
    start = perf_counter()
    dataset_sha = hashlib.sha256(json.dumps(inputs, separators=(",", ":")).encode("utf-8")).hexdigest()
    progress, slot, identity = _checkpoint_progress(folder, model, optimizer, config, device, number, parent_sha, dataset_sha)
    writer = CheckpointWriter(folder, active_slot=slot)

    def capture(snapshot: dict) -> None:
        if snapshot["steps"] == snapshot["total_steps"] and (snapshot["steps"] > 1 or progress):
            return  # The complete checkpoint is queued at the learner boundary.
        writer.submit_progress(model, optimizer, config, number - 1, identity, snapshot)

    generator = torch.Generator().manual_seed(derive_seed(config.seed, "minibatches", number))
    try:
        metrics = update_model(model, optimizer, examples, config, device, generator,
                               progress=progress, on_snapshot=capture)
        info = {
            "parent_sha256": parent_sha, "dataset_sha256": dataset_sha, "history_games": len(history),
            "positions": len(examples), "collection": collection,
            "learner": {**metrics, "steps_resumed": progress["steps"] if progress else 0,
                        "wall_seconds_this_session": perf_counter() - start},
        }
        writer.submit_final(folder / "checkpoint.pt", model, optimizer, config, number, info,
                            marker=folder / "learner-complete.json")
    except BaseException:
        writer.abort()
        raise
    writer.close()
    return info


def _finish_round(directory, folder, checkpoint, checkpoint_sha, model, config, device, number, holdout) -> dict:
    validation_path = folder / "validation.json"
    if validation_path.is_file():
        validation = read_json(validation_path)
        if validation.get("checkpoint_sha256") != checkpoint_sha:
            raise ValueError(f"{validation_path}: holdout results belong to a different checkpoint")
    else:
        validation = {**validate(model, holdout, config, device), "checkpoint_sha256": checkpoint_sha}
        atomic_json(validation_path, validation)
        _emit(directory, "validation_complete", iteration=number, **validation)

    evaluation = {}
    if config.eval_pairs:
        settings = {"pairs": config.eval_pairs, "seed": derive_seed(config.seed, "evaluation"),
                    "board": config.board, "device": str(device)}
        search_settings = {
            "search_backend": config.search_backend,
            "cpuct": config.cpuct,
            "fpu_reduction": config.fpu_reduction,
            "max_round_crossings": config.max_round_crossings,
            "cpw_k": config.cpw_k,
            "cpw_alpha": config.cpw_alpha,
        }
        panels = [("direct", "heuristic", 0)]
        if config.eval_simulations:
            panels.append(("search", str(checkpoint), config.eval_simulations))
        for name, opponent, simulations in panels:
            start = perf_counter()
            options = {**settings, "simulations": simulations,
                       "output_dir": folder / "evaluation" / name}
            if name == "search":
                options.update(search_settings)
            result = evaluate_specs(str(checkpoint), opponent, **options)
            evaluation[name] = {key: result[key] for key in ("pairs", "games", "win_rate", "mean_score_margin")}
            evaluation[name]["wall_seconds_this_session"] = perf_counter() - start
            _emit(directory, "evaluation_complete", iteration=number, panel=name, **evaluation[name])
    return {"validation": validation, "evaluation": evaluation}
