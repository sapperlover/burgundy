"""Default disk-backed collection, learning, validation and evaluation loop."""

from __future__ import annotations

import json
import os
from collections import OrderedDict, defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random
from shutil import copyfile
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .archive import load_game, write_game
from .encoding import batch_decisions
from .evaluate import evaluate_specs
from .network import PolicyValueNet
from .run_files import append_jsonl, atomic_json, derive_seed, file_sha256, read_json, run_lock
from .train import (
    CHECKPOINT_IDENTITY, Example, GameSpec, TrainConfig, _finish_examples,
    collect_games, load_checkpoint, save_checkpoint, update_model,
)

RUN_IDENTITY = {"run_schema": 1, **CHECKPOINT_IDENTITY}


def _round_path(directory: Path, number: int) -> Path:
    return directory / "rounds" / f"round-{number:06d}"


def _publish(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _emit(directory: Path, event: str, **fields) -> None:
    record = {"event": event, **fields}
    append_jsonl(directory / "metrics.jsonl", record)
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
    train_paths = [path for folder in completed for path in sorted((folder / "games").glob("game-*.json"))]
    if not train_paths:
        raise ValueError(f"{source}: no committed MCTS training games")
    holdout_paths = sorted((source / "holdout").glob("game-*.json"))
    return {
        "source": str(source),
        "train": [[str(path), file_sha256(path)] for path in train_paths],
        "holdout": [[str(path), file_sha256(path)] for path in holdout_paths],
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
        if any(manifest["config"].get(name) != value for name, value in overrides.items()):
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
            name in old["config"] and old["config"][name] != value for name, value in overrides.items()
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
    if min(config.width, config.games, config.epochs, config.batch_size, config.simulations, config.active_games) < 1:
        raise ValueError("width, games, epochs, batch size, simulations and active games must be positive")
    if min(config.holdout_games, config.history_games, config.eval_pairs, config.eval_simulations) < 0:
        raise ValueError("holdout, history and evaluation budgets must be nonnegative")
    if not 0 <= config.seed < 2**63 or not 0 < config.learning_rate < float("inf"):
        raise ValueError("seed must be in [0, 2**63), and learning rate must be finite and positive")


class GameCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.games = OrderedDict()

    def remember(self, path: Path, examples: list[Example], identity: dict) -> None:
        self.games[path] = examples, identity
        self.games.move_to_end(path)
        if len(self.games) > self.capacity:
            self.games.popitem(last=False)

    def read(self, path: Path, expected: dict, *, holdout: bool = False) -> list[Example]:
        existing = self.games.get(path)
        if existing is not None and all(existing[1].get(key) == value for key, value in expected.items()):
            self.games.move_to_end(path)
            return existing[0]
        game = load_game(path, expected=expected)
        examples = [
            Example(entry.decision, entry.player, entry.action, entry.old_value, entry.old_log_prob, entry.policy_target)
            for entry in game.decisions
        ]
        if holdout:
            for entry in examples:
                entry.value_target = game.rewards[entry.player]
        else:
            _finish_examples(examples, game.algorithm, game.rewards)
        identity = {key: getattr(game, key) for key in ("algorithm", "behavior_sha256", "game_index", "seed", "board", "first_player")}
        self.remember(path, examples, identity)
        return examples


def _collection(
    directory: Path, model, config, device, specs: list[GameSpec],
    teacher_sha: str, cache: GameCache, *, holdout: bool = False,
) -> tuple[list[Example], dict]:
    start = perf_counter()
    timings = defaultdict(float)
    missing = []
    games = {}
    paths = {spec.index: directory / f"game-{spec.index:09d}.json" for spec in specs}
    expected = {}
    for spec in specs:
        head = {
            "algorithm": config.algorithm, "behavior_sha256": teacher_sha, "game_index": spec.index,
            "seed": spec.seed, "first_player": spec.first_player,
        }
        if spec.board is not None:
            head["board"] = spec.board
        expected[spec.index] = head
        path = paths[spec.index]
        if path.is_file():
            mark = perf_counter()
            games[spec.index] = cache.read(path, head, holdout=holdout)
            timings["archive_read_seconds"] += perf_counter() - mark
        else:
            missing.append(spec)

    for active in collect_games(model, config, device, missing, timings):
        spec = active.spec
        result = active.env.state.result
        board = active.env.state.players[0].board_id
        path = paths[spec.index]
        mark = perf_counter()
        write_game(
            path, algorithm=config.algorithm, game_index=spec.index, seed=spec.seed,
            board=board, first_player=spec.first_player, behavior_sha256=teacher_sha,
            decisions=active.records, result=result,
        )
        timings["archive_write_seconds"] += perf_counter() - mark
        if holdout:
            for entry in active.examples:
                entry.value_target = result.payoff(entry.player)
        cache.remember(path, active.examples, {**expected[spec.index], "board": board})
        games[spec.index] = active.examples
    total = perf_counter() - start
    return [entry for spec in specs for entry in games[spec.index]], {
        **timings, "games": len(specs), "new_games": len(missing),
        "wall_seconds_this_session": total, "new_games_per_minute": len(missing) * 60 / max(total, 1e-9),
    }


@torch.no_grad()
def validate(model, examples: list[Example], config: TrainConfig, device) -> dict:
    if not examples:
        return {"available": False, "positions": 0}
    start = perf_counter()
    model.eval()
    ce = kl = mse = 0.0
    choices = 0
    unforced_positions = [index for index, example in enumerate(examples) if len(example.decision.actions) > 1]
    probe_count = min(len(unforced_positions), 8)
    probe_positions = [
        unforced_positions[index * len(unforced_positions) // probe_count] for index in range(probe_count)
    ]
    probes = []
    for lower in range(0, len(examples), config.batch_size):
        batch = examples[lower:lower + config.batch_size]
        states, candidates, mask = batch_decisions([example.decision for example in batch], device)
        logits, values = model(states, candidates, mask)
        value_targets = torch.tensor([example.value_target for example in batch], device=device)
        mse += float(F.mse_loss(values, value_targets, reduction="sum"))
        log_probabilities = F.log_softmax(logits, dim=-1).masked_fill(~mask, 0)
        unforced = mask.sum(dim=-1) > 1
        choices += int(unforced.sum())
        if config.algorithm == "mcts":
            targets = pad_sequence([item.policy_target for item in batch], batch_first=True).to(device)
            cross_entropy = -(targets * log_probabilities).sum(-1)
            target_entropy = -torch.special.xlogy(targets, targets).sum(-1)
            ce += float(cross_entropy[unforced].sum())
            kl += float((cross_entropy - target_entropy)[unforced].sum())
        else:
            actions = torch.tensor([item.action for item in batch], device=device).unsqueeze(1)
            ce -= float(log_probabilities.gather(1, actions).squeeze(1)[unforced].sum())
        rows = [position - lower for position in probe_positions if lower <= position < lower + len(batch)]
        if rows:
            top = logits[rows].argmax(dim=-1).tolist()
            predictions = values[rows].tolist()
            probes.extend({
                "position": lower + row, "predicted_action": action, "played_action": batch[row].action,
                "value": prediction, "terminal_reward": batch[row].value_target,
            } for row, action, prediction in zip(rows, top, predictions, strict=True))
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


def _history_paths(directory: Path, number: int, limit: int) -> list[Path]:
    paths = []
    for previous in range(number - 1, 0, -1):
        folder = _round_path(directory, previous)
        if (folder / "summary.json").is_file():
            paths.extend(sorted((folder / "games").glob("game-*.json"), reverse=True))
        if len(paths) >= limit:
            break
    return list(reversed(paths[:limit]))


def run_experiment(output: Path, resume: bool, overrides: dict, iterations: int, device, offline_from: Path | None) -> None:
    directory = output.with_suffix(".run")
    with run_lock(directory):
        manifest = _open_run(directory, output, resume, overrides, device, offline_from)
        config = TrainConfig(**manifest["config"])
        _validate_config(config)
        offline = manifest["offline"]
        base = manifest["base_iterations"]
        torch.manual_seed(config.seed)
        model = PolicyValueNet(config.width).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        initial = directory / "initial.pt"
        if not initial.is_file():
            legacy = manifest["legacy_sha256"]
            if legacy is not None:
                if not output.is_file() or file_sha256(output) != legacy:
                    raise ValueError("original checkpoint changed before it could be imported")
                _publish(output, initial)
            else:
                save_checkpoint(initial, model, optimizer, config, base)
        _restore(initial, model, optimizer, device)
        cache = GameCache(max(1, config.games + config.history_games + config.holdout_games))

        if offline is None:
            holdout_specs = [
                GameSpec(index, derive_seed(config.seed, "holdout", index), config.board, index % 2)
                for index in range(config.holdout_games)
            ]
            _emit(directory, "holdout_start", games=len(holdout_specs))
            holdout, stats = _collection(directory / "holdout", model, config, device, holdout_specs,
                                         file_sha256(initial), cache, holdout=True)
            _emit(directory, "holdout_ready", **stats)
            offline_paths = []
        else:
            if any(not Path(path).is_file() or file_sha256(Path(path)) != sha
                   for path, sha in offline["train"] + offline["holdout"]):
                raise ValueError("frozen offline game archives changed or are missing")
            offline_paths = [Path(path) for path, _ in offline["train"]]
            holdout = [entry for path, _ in offline["holdout"]
                       for entry in cache.read(Path(path), {"algorithm": "mcts"}, holdout=True)]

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
            parent_sha = file_sha256(parent)
            if trained.is_file():
                snapshot = _restore(trained, model, optimizer, device)
                info = snapshot["round_info"]
                if (snapshot["completed_iterations"] != number or info is None
                        or info["parent_sha256"] != parent_sha or snapshot["config"] != asdict(config)):
                    raise ValueError(f"{trained}: checkpoint belongs to a different round or parent")
            else:
                info = _train_round(directory, folder, model, optimizer, config, device, number,
                                    parent_sha, cache, offline_paths)
                save_checkpoint(trained, model, optimizer, config, number, round_info=info)
            trained_sha = file_sha256(trained)
            panels = _finish_round(directory, folder, trained, trained_sha, model, config, device, number, holdout)
            _publish(trained, output)
            summary = {"iteration": number, "algorithm": config.algorithm, "checkpoint": str(output),
                       "checkpoint_sha256": trained_sha, "training": info,
                       "wall_seconds_this_session": perf_counter() - round_started, **panels}
            atomic_json(folder / "summary.json", summary)
            _emit(directory, "round_complete", **summary)
            parent = trained


def _train_round(directory, folder, model, optimizer, config, device, number, parent_sha, cache, offline_paths):
    _emit(directory, "collection_start", iteration=number, offline=bool(offline_paths))
    history = []
    if offline_paths:
        start = perf_counter()
        rng = Random(derive_seed(config.seed, "offline_games", number))
        chosen = rng.sample(offline_paths, min(config.games, len(offline_paths)))
        examples = [entry for path in chosen for entry in cache.read(path, {"algorithm": "mcts"})]
        collection = {"offline_games": len(chosen), "archive_read_seconds": perf_counter() - start,
                      "selected_games": [str(path) for path in chosen]}
    else:
        first = (number - 1) * config.games
        specs = [
            GameSpec(index, derive_seed(config.seed, "training", index), config.board, index % 2)
            for index in range(first, first + config.games)
        ]
        examples, collection = _collection(folder / "games", model, config, device, specs, parent_sha, cache)
        if config.algorithm == "mcts" and config.history_games:
            history = _history_paths(directory, number, config.history_games)
            start = perf_counter()
            examples.extend(entry for path in history for entry in cache.read(path, {"algorithm": "mcts"}))
            collection["history_read_seconds"] = perf_counter() - start
    _emit(directory, "collection_complete", iteration=number, **collection)
    start = perf_counter()
    generator = torch.Generator().manual_seed(derive_seed(config.seed, "minibatches", number))
    metrics = update_model(model, optimizer, examples, config, device, generator)
    return {
        "parent_sha256": parent_sha, "history_games": len(history),
        "positions": len(examples), "collection": collection,
        "learner": {**metrics, "wall_seconds_this_session": perf_counter() - start},
    }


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
        panels = [("direct", "heuristic", 0)]
        if config.eval_simulations:
            panels.append(("search", str(checkpoint), config.eval_simulations))
        for name, opponent, simulations in panels:
            start = perf_counter()
            result = evaluate_specs(str(checkpoint), opponent, **settings, simulations=simulations,
                                    output_dir=folder / "evaluation" / name)
            evaluation[name] = {key: result[key] for key in ("pairs", "games", "win_rate", "mean_score_margin")}
            evaluation[name]["wall_seconds_this_session"] = perf_counter() - start
            _emit(directory, "evaluation_complete", iteration=number, panel=name, **evaluation[name])
    return {"validation": validation, "evaluation": evaluation}
