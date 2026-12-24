"""Play fixed-seed, seat-swapped pairs with heuristics or frozen checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path
from random import Random
from typing import Any, Callable

from ..catalog import BOARDS, DATA_FINGERPRINT
from ..env import BurgundyEnv
from ..identity import RULESET_ID, SCHEMA_VERSION
from . import ENCODING_VERSION
from .heuristic import heuristic_action
from .run_files import atomic_json as _atomic_json
from .run_files import derive_seed as _derive_seed
from .run_files import file_sha256 as _file_sha256
from .run_files import read_committed_batches as _read_committed_batches
from .run_files import read_json as _read_json
from .run_files import run_lock as _run_lock
from .writer import AsyncBatchCommitter, wait_for_writer


_BUILTIN_POLICIES = {"heuristic", "random"}
_EVALUATION_FORMAT = "burgundy-paired-evaluation-v1"
_PAIRING_RULE = "same-env-seed-challenger-seat-swap-v1"
_BOOTSTRAP_REPLICATES = 2000
_BOOTSTRAP_CONFIDENCE = 0.95
_MAX_DECISIONS = 1000
_EVALUATION_BATCH_KIND = "evaluation-pairs"

Policy = Callable[[BurgundyEnv, Any, Random], Any]

_CONFIG_DEFAULTS = {
    "challenger": "heuristic",
    "opponent": "random",
    "pairs": 4,
    "seed": 100000,
    "board": None,
    "simulations": 0,
    "opponent_simulations": 0,
    "search_backend": "python",
    "cpuct": 1.0,
    "fpu_reduction": 0.3,
    "max_round_crossings": 1,
    "cpw_k": 1.0,
    "cpw_alpha": 0.5,
    "device": "cpu",
    "output_dir": None,
    "commit_pairs": 8,
    "commit_seconds": 20.0,
}
_CONFIG_KEYS = frozenset(_CONFIG_DEFAULTS)


def _validate_search_backend(search_backend: str) -> None:
    if search_backend not in ("python", "native"):
        raise ValueError("search_backend must be 'python' or 'native'")


def _load_config(path: Path) -> dict[str, Any]:
    config = _read_json(path)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: config must be a JSON object")
    if "meta" in config and not isinstance(config["meta"], dict):
        raise ValueError(f"{path}: meta must be a JSON object")
    values = {key: value for key, value in config.items() if key != "meta"}
    unknown = sorted(set(values) - _CONFIG_KEYS)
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


def _policy(
    name: str,
    simulations: int,
    device_name: str,
    *,
    cpuct: float = 1.0,
    fpu_reduction: float | None = 0.3,
    max_round_crossings: int = 1,
    cpw_k: float = 1.0,
    cpw_alpha: float = 0.5,
    search_backend: str = "python",
) -> Policy:
    _validate_search_backend(search_backend)
    name = str(name)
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
    config = checkpoint.get("config")
    if not isinstance(config, dict) or "width" not in config:
        raise ValueError("checkpoint config must contain width")
    width = config["width"]
    layers = config.get("layers", 2)
    heads = config.get("heads", 4)
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in (width, layers, heads)
    ):
        raise ValueError("checkpoint width, layers and heads must be positive integers")
    if width % heads != 0:
        raise ValueError("checkpoint width must be divisible by heads")
    model = PolicyValueNet(width, layers=layers, heads=heads).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    def select(env, request, rng):
        if len(request.legal_actions) == 1:
            return request.legal_actions[0]
        decision = encode(request.observation, request.legal_actions)
        if simulations:
            probabilities = mcts_policy(
                env.state, request, decision, model, device, rng, simulations=simulations,
                cpuct=cpuct, fpu_reduction=fpu_reduction,
                max_round_crossings=max_round_crossings,
                cpw_k=cpw_k, cpw_alpha=cpw_alpha, search_backend=search_backend,
            )
        else:
            probabilities, _ = predict(model, decision, device)
        return request.legal_actions[int(probabilities.argmax())]

    return select


def _validate_search_parameters(
    cpuct: float,
    fpu_reduction: float | None,
    max_round_crossings: int,
    cpw_k: float,
    cpw_alpha: float,
) -> None:
    if (
        isinstance(cpuct, bool) or not isinstance(cpuct, (int, float))
        or not math.isfinite(cpuct) or cpuct <= 0
    ):
        raise ValueError("cpuct must be finite and positive")
    if fpu_reduction is not None and (
        isinstance(fpu_reduction, bool) or not isinstance(fpu_reduction, (int, float))
        or not math.isfinite(fpu_reduction) or fpu_reduction < 0
    ):
        raise ValueError("fpu_reduction must be finite and nonnegative, or None")
    if (
        isinstance(max_round_crossings, bool) or not isinstance(max_round_crossings, int)
        or max_round_crossings < 0
    ):
        raise ValueError("max_round_crossings must be a nonnegative integer")
    if (
        isinstance(cpw_k, bool) or not isinstance(cpw_k, (int, float))
        or not math.isfinite(cpw_k) or cpw_k <= 0
    ):
        raise ValueError("cpw_k must be finite and positive")
    if (
        isinstance(cpw_alpha, bool) or not isinstance(cpw_alpha, (int, float))
        or not math.isfinite(cpw_alpha) or not 0.0 <= cpw_alpha <= 1.0
    ):
        raise ValueError("cpw_alpha must be finite and in [0, 1]")


def _validate_configuration(
    challenger: str, opponent: str, pairs: int, board: int | None,
    simulations: int, opponent_simulations: int,
    *,
    cpuct: float = 1.0,
    fpu_reduction: float | None = 0.3,
    max_round_crossings: int = 1,
    cpw_k: float = 1.0,
    cpw_alpha: float = 0.5,
    search_backend: str = "python",
) -> None:
    _validate_search_backend(search_backend)
    if not challenger or not opponent:
        raise ValueError("challenger and opponent must be nonempty")
    if pairs < 1:
        raise ValueError("pairs must be positive")
    if board is not None and board not in BOARDS:
        raise ValueError(f"unknown board id: {board}")
    for name, budget in (
        (challenger, simulations), (opponent, opponent_simulations),
    ):
        if budget < 0:
            raise ValueError("search budgets must be nonnegative")
        if budget and name in _BUILTIN_POLICIES:
            raise ValueError("a search budget requires a checkpoint")
        if name not in _BUILTIN_POLICIES and not Path(name).is_file():
            raise FileNotFoundError(f"checkpoint does not exist: {name}")
    _validate_search_parameters(
        cpuct, fpu_reduction, max_round_crossings, cpw_k, cpw_alpha,
    )


def _policy_identity(name: str) -> dict[str, Any]:
    if name in _BUILTIN_POLICIES:
        return {"spec": name, "checkpoint_sha256": None}
    path = Path(name)
    return {"spec": name, "checkpoint_sha256": _file_sha256(path)}


def _evaluation_identity(
    challenger: str, opponent: str, *, pairs: int, seed: int, board: int | None,
    simulations: int, opponent_simulations: int, device: str,
    cpuct: float = 1.0, fpu_reduction: float | None = 0.3,
    max_round_crossings: int = 1, cpw_k: float = 1.0, cpw_alpha: float = 0.5,
    search_backend: str = "python",
) -> tuple[dict[str, Any], str]:
    _validate_search_backend(search_backend)
    identity = {
        "format": _EVALUATION_FORMAT,
        "challenger": _policy_identity(challenger),
        "opponent": _policy_identity(opponent),
        "ruleset": RULESET_ID,
        "engine_schema": SCHEMA_VERSION,
        "data_fingerprint": DATA_FINGERPRINT,
        "encoding_version": ENCODING_VERSION,
        "seed": int(seed),
        "pairs": int(pairs),
        "board": board,
        "budget": {
            "challenger_simulations": int(simulations),
            "opponent_simulations": int(opponent_simulations),
            "search_backend": search_backend,
            "device": str(device),
            "cpuct": float(cpuct),
            "fpu_reduction": None if fpu_reduction is None else float(fpu_reduction),
            "max_round_crossings": int(max_round_crossings),
            "cpw_k": float(cpw_k),
            "cpw_alpha": float(cpw_alpha),
        },
        "pairing": _PAIRING_RULE,
    }
    canonical = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return identity, hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "checkpoint"


def _default_output_dir(identity: dict[str, Any], configuration_sha256: str) -> Path:
    def model_tag(entry: dict[str, Any]) -> str:
        spec = entry["spec"]
        name = spec if spec in _BUILTIN_POLICIES else Path(spec).stem or Path(spec).name
        digest = entry["checkpoint_sha256"]
        if digest is None:
            digest = hashlib.sha256(spec.encode("utf-8")).hexdigest()
        return f"{_slug(name)}-{digest[:12]}"

    challenger = model_tag(identity["challenger"])
    opponent = model_tag(identity["opponent"])
    board = identity["board"]
    board_tag = "random" if board is None else str(board)
    configuration = (
        f"seed-{identity['seed']}_pairs-{identity['pairs']}_board-{board_tag}_"
        f"sim-{identity['budget']['challenger_simulations']}-"
        f"{identity['budget']['opponent_simulations']}_"
        f"{_slug(identity['budget']['device'])}_{configuration_sha256[:12]}"
    )
    return Path("runtime") / "evaluations" / f"{challenger}__vs__{opponent}" / configuration


def _prepare_output(
    output_dir: Path, identity: dict[str, Any], configuration_sha256: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    pair_paths = list((output_dir / "pairs").glob("*.json")) if (output_dir / "pairs").is_dir() else []
    if not manifest_path.exists():
        if pair_paths:
            raise ValueError(f"{output_dir}: missing evaluation manifest")
        _atomic_json(manifest_path, {
            "format": _EVALUATION_FORMAT,
            "configuration": identity,
            "configuration_sha256": configuration_sha256,
        })
        return

    manifest = _read_json(manifest_path)
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != _EVALUATION_FORMAT
        or manifest.get("configuration_sha256") != configuration_sha256
        or manifest.get("configuration") != identity
    ):
        raise ValueError(f"{output_dir}: evaluation configuration does not match existing results")


def _pair_path(output_dir: Path, pair_index: int) -> Path:
    return output_dir / "pairs" / f"pair-{pair_index:06d}.json"


def _pairs_dir(output_dir: Path) -> Path:
    return output_dir / "pairs"


def _play_game(
    challenger: Policy, opponent: Policy, *, pair_seed: int, challenger_seat: int,
    board: int | None,
) -> dict[str, Any]:
    challenger_rng = Random(pair_seed ^ 0x1458)
    opponent_rng = Random(pair_seed ^ 0x7681)
    env = BurgundyEnv()
    started = time.perf_counter()
    timestep = env.reset(pair_seed, board, choose_starting_castles=True)
    decisions = 0
    while not timestep.terminated:
        if decisions >= _MAX_DECISIONS:
            raise RuntimeError(f"evaluation seed {pair_seed} exceeded {_MAX_DECISIONS} decisions")
        request = timestep.request
        if request.player == challenger_seat:
            action = challenger(env, request, challenger_rng)
        else:
            action = opponent(env, request, opponent_rng)
        if action not in request.legal_actions:
            raise ValueError(f"evaluation seed {pair_seed} produced an illegal action")
        timestep = env.step(action)
        decisions += 1

    result = env.state.result
    if result is None:
        raise RuntimeError(f"evaluation seed {pair_seed} ended without a result")
    return {
        "seed": pair_seed,
        "board": env.state.players[0].board_id,
        "challenger_seat": challenger_seat,
        "scores": result.scores,
        "winner": result.winner,
        "decisions": decisions,
        "duration_seconds": time.perf_counter() - started,
        "completed": True,
    }


def _play_pair(
    challenger: Policy, opponent: Policy, *, pair_index: int, pair_seed: int,
    board: int | None,
) -> dict[str, Any]:
    started = time.perf_counter()
    games = [
        _play_game(
            challenger, opponent, pair_seed=pair_seed, challenger_seat=seat, board=board,
        )
        for seat in (0, 1)
    ]
    if len({game["board"] for game in games}) != 1:
        raise RuntimeError(f"evaluation pair {pair_index} did not use one shared board")
    return {
        "pair_index": pair_index,
        "pair_seed": pair_seed,
        "board": games[0]["board"],
        "games": games,
        "duration_seconds": time.perf_counter() - started,
        "completed": True,
    }


def _validate_pair_record(
    record: Any, *, source: str | Path, pair_index: int, pair_seed: int,
    configuration_sha256: str, allow_incomplete: bool,
) -> dict[str, Any] | None:
    if not isinstance(record, dict):
        raise ValueError(f"{source}: invalid evaluation pair")
    if record.get("configuration_sha256") != configuration_sha256:
        raise ValueError(f"{source}: evaluation configuration does not match existing results")
    if record.get("pair_index") != pair_index or record.get("pair_seed") != pair_seed:
        raise ValueError(f"{source}: evaluation pair identity does not match its filename")
    games = record.get("games")
    completed = record.get("completed", isinstance(games, list) and len(games) == 2)
    if completed is not True:
        if allow_incomplete:
            return None
        raise ValueError(f"{source}: committed evaluation pair is incomplete")
    if not isinstance(games, list) or len(games) != 2:
        raise ValueError(f"{source}: completed evaluation pair must contain two games")
    if [game.get("challenger_seat") for game in games if isinstance(game, dict)] != [0, 1]:
        raise ValueError(f"{source}: evaluation pair did not swap seats")
    for game in games:
        if not isinstance(game, dict):
            raise ValueError(f"{source}: completed evaluation pair contains an invalid game")
        if game.get("completed") is not True:
            if allow_incomplete:
                return None
            raise ValueError(f"{source}: committed evaluation pair contains an incomplete game")
        scores = game.get("scores")
        if (
            not isinstance(scores, (list, tuple)) or len(scores) != 2
            or any(type(score) is not int for score in scores)
            or type(game.get("winner")) is not int or game["winner"] not in (0, 1)
            or game.get("board") != record.get("board")
            or game.get("board") not in BOARDS
            or game.get("seed") != pair_seed
        ):
            raise ValueError(f"{source}: invalid completed game result")
        if scores[0] != scores[1] and game["winner"] != int(scores[1] > scores[0]):
            raise ValueError(f"{source}: winner does not match the final scores")
        game["scores"] = tuple(scores)
    return record


def _load_pair(
    path: Path, *, pair_index: int, pair_seed: int, configuration_sha256: str,
) -> dict[str, Any] | None:
    return _validate_pair_record(
        _read_json(path), source=path, pair_index=pair_index, pair_seed=pair_seed,
        configuration_sha256=configuration_sha256, allow_incomplete=True,
    )


def _load_committed_pairs(
    output_dir: Path, *, pairs: int, seed: int, configuration_sha256: str,
) -> dict[int, dict[str, Any]]:
    directory = _pairs_dir(output_dir)
    committed = (
        _read_committed_batches(directory, kind=_EVALUATION_BATCH_KIND)
        if directory.is_dir() else {}
    )
    if not isinstance(committed, dict):
        raise ValueError(f"{directory}: invalid committed evaluation batches")

    records = {}
    for index, record in committed.items():
        if type(index) is not int or not 0 <= index < pairs:
            raise ValueError(f"{directory}: committed evaluation pair id is out of range: {index!r}")
        records[index] = _validate_pair_record(
            record, source=f"{directory}/batch-*.json[{index}]", pair_index=index,
            pair_seed=seed + index, configuration_sha256=configuration_sha256,
            allow_incomplete=False,
        )

    for index in range(pairs):
        path = _pair_path(output_dir, index)
        if not path.is_file():
            continue
        record = _load_pair(
            path, pair_index=index, pair_seed=seed + index,
            configuration_sha256=configuration_sha256,
        )
        if record is None:
            continue
        if index in records:
            raise ValueError(f"{path}: duplicate evaluation pair id {index}")
        records[index] = record
    return records


def _validate_commit_options(commit_pairs: int, commit_seconds: float) -> None:
    if type(commit_pairs) is not int or commit_pairs < 1:
        raise ValueError("commit_pairs must be a positive integer")
    if (
        not isinstance(commit_seconds, (int, float))
        or isinstance(commit_seconds, bool)
        or not math.isfinite(commit_seconds)
        or commit_seconds < 0
    ):
        raise ValueError("commit_seconds must be a finite nonnegative number")


def _percentile(sorted_values: list[float], quantile: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _paired_bootstrap_ci(
    pair_win_rates: list[float], pair_margins: list[float], *, seed: int,
    replicates: int = _BOOTSTRAP_REPLICATES, confidence: float = _BOOTSTRAP_CONFIDENCE,
) -> tuple[list[float], list[float]]:
    if len(pair_win_rates) != len(pair_margins):
        raise ValueError("paired bootstrap inputs must have equal lengths")
    if not pair_win_rates:
        raise ValueError("paired bootstrap requires at least one pair")
    rng = Random(seed)
    count = len(pair_win_rates)
    win_estimates = []
    margin_estimates = []
    for _ in range(replicates):
        win_total = 0.0
        margin_total = 0.0
        for _ in range(count):
            index = rng.randrange(count)
            win_total += pair_win_rates[index]
            margin_total += pair_margins[index]
        win_estimates.append(win_total / count)
        margin_estimates.append(margin_total / count)
    win_estimates.sort()
    margin_estimates.sort()
    tail = (1.0 - confidence) / 2.0
    return (
        [_percentile(win_estimates, tail), _percentile(win_estimates, 1.0 - tail)],
        [_percentile(margin_estimates, tail), _percentile(margin_estimates, 1.0 - tail)],
    )


def _aggregate(pair_records: list[dict[str, Any]]) -> dict[str, Any]:
    by_board: dict[int, dict[str, Any]] = {}
    results = []
    wins = 0
    margin_total = 0
    for record in sorted(pair_records, key=lambda item: item["pair_index"]):
        board = int(record["board"])
        group = by_board.setdefault(board, {"pairs": 0, "games": 0, "wins": 0, "margin_total": 0})
        group["pairs"] += 1
        for game in record["games"]:
            seat = int(game["challenger_seat"])
            margin = int(game["scores"][seat]) - int(game["scores"][1 - seat])
            won = int(game["winner"] == seat)
            wins += won
            margin_total += margin
            group["games"] += 1
            group["wins"] += won
            group["margin_total"] += margin
            results.append(game)

    games = len(results)
    return {
        "pairs": len(pair_records),
        "games": games,
        "wins": wins,
        "win_rate": wins / games,
        "mean_score_margin": margin_total / games,
        "results": results,
        "by_board": {
            board: {
                "pairs": group["pairs"],
                "games": group["games"],
                "wins": group["wins"],
                "win_rate": group["wins"] / group["games"],
                "mean_score_margin": group["margin_total"] / group["games"],
            }
            for board, group in sorted(by_board.items())
        },
    }


def _summarize(pair_records: list[dict[str, Any]], *, pairs: int, seed: int) -> dict[str, Any]:
    summary = _aggregate(pair_records)
    pair_win_rates = []
    pair_margins = []
    for record in sorted(pair_records, key=lambda item: item["pair_index"]):
        pair_wins = 0
        pair_margin = 0
        for game in record["games"]:
            seat = int(game["challenger_seat"])
            pair_wins += int(game["winner"] == seat)
            pair_margin += int(game["scores"][seat]) - int(game["scores"][1 - seat])
        pair_win_rates.append(pair_wins / 2.0)
        pair_margins.append(pair_margin / 2.0)
    bootstrap_seed = _derive_seed(seed, "evaluation-bootstrap", pairs)
    win_ci, margin_ci = _paired_bootstrap_ci(
        pair_win_rates, pair_margins, seed=bootstrap_seed,
    )
    summary.update({
        "pairs": pairs,
        "games": 2 * pairs,
        "completed_pairs": len(pair_records),
        "win_rate_ci95": win_ci,
        "mean_score_margin_ci95": margin_ci,
        "bootstrap": {
            "unit": "pair",
            "method": "percentile",
            "replicates": _BOOTSTRAP_REPLICATES,
            "confidence": _BOOTSTRAP_CONFIDENCE,
            "seed": bootstrap_seed,
        },
        "duration_seconds": sum(float(record.get("duration_seconds", 0.0)) for record in pair_records),
        "overall": {
            "pairs": pairs,
            "games": 2 * pairs,
            "wins": summary["wins"],
            "win_rate": summary["win_rate"],
            "mean_score_margin": summary["mean_score_margin"],
            "win_rate_ci95": win_ci,
            "mean_score_margin_ci95": margin_ci,
        },
    })
    return summary


def evaluate(challenger: Policy, opponent: Policy, *, pairs: int, seed: int, board: int | None) -> dict:
    if pairs < 1:
        raise ValueError("pairs must be positive")
    if board is not None and board not in BOARDS:
        raise ValueError(f"unknown board id: {board}")
    started = time.perf_counter()
    records = [
        _play_pair(
            challenger, opponent, pair_index=index, pair_seed=seed + index, board=board,
        )
        for index in range(pairs)
    ]
    result = _summarize(records, pairs=pairs, seed=seed)
    result["elapsed_seconds"] = time.perf_counter() - started
    return result


def _write_summary(path: Path, summary: dict[str, Any]) -> None:
    if path.exists():
        try:
            previous = _read_json(path)
        except (OSError, ValueError, json.JSONDecodeError):
            previous = None
        if isinstance(previous, dict):
            current_comparable = dict(summary)
            previous_comparable = dict(previous)
            for invocation_key in ("elapsed_seconds", "new_pairs", "reused_pairs"):
                current_comparable.pop(invocation_key, None)
                previous_comparable.pop(invocation_key, None)
            current_json = json.dumps(
                current_comparable, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            )
            previous_json = json.dumps(
                previous_comparable, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            )
            if previous_json == current_json:
                return
    _atomic_json(path, summary)


def evaluate_specs(
    challenger: str, opponent: str, *, pairs: int, seed: int, board: int | None,
    simulations: int = 0, opponent_simulations: int = 0,
    search_backend: str = "python", device: str = "cpu",
    cpuct: float = 1.0, fpu_reduction: float | None = 0.3,
    max_round_crossings: int = 1, cpw_k: float = 1.0, cpw_alpha: float = 0.5,
    output_dir: Path | None = None, commit_pairs: int = 8,
    commit_seconds: float = 20.0,
) -> dict:
    challenger = str(challenger)
    opponent = str(opponent)
    _validate_configuration(
        challenger, opponent, pairs, board, simulations, opponent_simulations,
        search_backend=search_backend, cpuct=cpuct, fpu_reduction=fpu_reduction,
        max_round_crossings=max_round_crossings, cpw_k=cpw_k, cpw_alpha=cpw_alpha,
    )
    _validate_commit_options(commit_pairs, commit_seconds)
    identity, configuration_sha256 = _evaluation_identity(
        challenger, opponent, pairs=pairs, seed=seed, board=board,
        simulations=simulations, opponent_simulations=opponent_simulations, device=device,
        cpuct=cpuct, fpu_reduction=fpu_reduction, search_backend=search_backend,
        max_round_crossings=max_round_crossings, cpw_k=cpw_k, cpw_alpha=cpw_alpha,
    )
    if output_dir is None:
        output_dir = _default_output_dir(identity, configuration_sha256)
    output_dir = Path(output_dir)
    started = time.perf_counter()

    with _run_lock(output_dir):
        wait_for_writer(_pairs_dir(output_dir))
        _prepare_output(output_dir, identity, configuration_sha256)
        records = _load_committed_pairs(
            output_dir, pairs=pairs, seed=seed,
            configuration_sha256=configuration_sha256,
        )
        missing = [
            (index, seed + index) for index in range(pairs) if index not in records
        ]

        if missing:
            challenger_policy = _policy(
                challenger, simulations, device, cpuct=cpuct, fpu_reduction=fpu_reduction,
                max_round_crossings=max_round_crossings, cpw_k=cpw_k, cpw_alpha=cpw_alpha,
                search_backend=search_backend,
            )
            opponent_policy = _policy(
                opponent, opponent_simulations, device, cpuct=cpuct,
                fpu_reduction=fpu_reduction, max_round_crossings=max_round_crossings,
                cpw_k=cpw_k, cpw_alpha=cpw_alpha,
                search_backend=search_backend,
            )
            for entry in (identity["challenger"], identity["opponent"]):
                digest = entry["checkpoint_sha256"]
                if digest is not None and _file_sha256(Path(entry["spec"])) != digest:
                    raise RuntimeError(f"{entry['spec']}: checkpoint changed during evaluation")
            with AsyncBatchCommitter(
                _pairs_dir(output_dir), kind=_EVALUATION_BATCH_KIND,
                count=commit_pairs, seconds=commit_seconds,
            ) as committer:
                for index, pair_seed in missing:
                    record = _play_pair(
                        challenger_policy, opponent_policy, pair_index=index,
                        pair_seed=pair_seed, board=board,
                    )
                    record["configuration_sha256"] = configuration_sha256
                    if board is not None and record["board"] != board:
                        raise ValueError(f"{output_dir}: game used a different board from the protocol")
                    records[index] = _validate_pair_record(
                        record, source=output_dir, pair_index=index, pair_seed=pair_seed,
                        configuration_sha256=configuration_sha256, allow_incomplete=False,
                    )
                    committer.add(index, record)

        ordered = [records[index] for index in range(pairs)]
        result = _summarize(ordered, pairs=pairs, seed=seed)
        result.update({
            "challenger": challenger,
            "opponent": opponent,
            "challenger_sha256": identity["challenger"]["checkpoint_sha256"],
            "opponent_sha256": identity["opponent"]["checkpoint_sha256"],
            "configuration_sha256": configuration_sha256,
            "simulations": simulations,
            "opponent_simulations": opponent_simulations,
            "search_backend": search_backend,
            "cpuct": cpuct,
            "fpu_reduction": fpu_reduction,
            "max_round_crossings": max_round_crossings,
            "cpw_k": cpw_k,
            "cpw_alpha": cpw_alpha,
            "device": device,
            "output_dir": str(output_dir),
            "new_pairs": len(missing),
            "reused_pairs": pairs - len(missing),
        })
        result["elapsed_seconds"] = time.perf_counter() - started
        _write_summary(output_dir / "summary.json", result)
        return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON defaults file")
    parser.add_argument(
        "--challenger", default=argparse.SUPPRESS,
        help="heuristic, random, or checkpoint path",
    )
    parser.add_argument(
        "--opponent", default=argparse.SUPPRESS,
        help="heuristic, random, or checkpoint path",
    )
    parser.add_argument("--pairs", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--board", type=int, choices=sorted(BOARDS), default=argparse.SUPPRESS)
    parser.add_argument("--simulations", type=int, default=argparse.SUPPRESS, help="challenger PUCT budget")
    parser.add_argument("--opponent-simulations", type=int, default=argparse.SUPPRESS, help="opponent PUCT budget")
    parser.add_argument(
        "--search-backend", choices=("python", "native"), default=argparse.SUPPRESS,
        help="MCTS search implementation",
    )
    parser.add_argument("--cpuct", type=float, default=argparse.SUPPRESS, help="PUCT exploration constant")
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
    parser.add_argument("--device", default=argparse.SUPPRESS)
    parser.add_argument(
        "--output-dir", type=Path, default=argparse.SUPPRESS,
        help="default: frozen identity under runtime/evaluations",
    )
    parser.add_argument(
        "--commit-pairs", type=int, default=argparse.SUPPRESS,
        help="completed pairs per durable batch",
    )
    parser.add_argument(
        "--commit-seconds", type=float, default=argparse.SUPPRESS,
        help="maximum batch age in seconds",
    )
    args = parser.parse_args(argv)
    settings = dict(_CONFIG_DEFAULTS)
    if args.config is not None:
        try:
            settings.update(_load_config(args.config))
        except (OSError, ValueError) as error:
            parser.error(str(error))
    for key in _CONFIG_KEYS:
        if hasattr(args, key):
            settings[key] = getattr(args, key)
    if (
        isinstance(settings["pairs"], bool)
        or not isinstance(settings["pairs"], int)
        or settings["pairs"] < 1
    ):
        parser.error("--pairs must be positive")
    board = settings["board"]
    if board is not None and board not in BOARDS:
        parser.error(f"unknown board id: {board}")
    for name_key, simulations_key in (
        ("challenger", "simulations"), ("opponent", "opponent_simulations"),
    ):
        name = str(settings[name_key])
        simulations = settings[simulations_key]
        if (
            isinstance(simulations, bool)
            or not isinstance(simulations, int)
            or simulations < 0
            or (simulations and name in _BUILTIN_POLICIES)
        ):
            parser.error("search budget must be nonnegative and requires a checkpoint")
    if (
        isinstance(settings["commit_pairs"], bool)
        or not isinstance(settings["commit_pairs"], int)
        or settings["commit_pairs"] < 1
    ):
        parser.error("--commit-pairs must be positive")
    if (
        isinstance(settings["commit_seconds"], bool)
        or not isinstance(settings["commit_seconds"], (int, float))
        or not math.isfinite(settings["commit_seconds"])
        or settings["commit_seconds"] < 0
    ):
        parser.error("--commit-seconds must be finite and nonnegative")
    try:
        _validate_search_backend(settings["search_backend"])
        _validate_search_parameters(
            settings["cpuct"], settings["fpu_reduction"], settings["max_round_crossings"],
            settings["cpw_k"], settings["cpw_alpha"],
        )
        result = evaluate_specs(
            settings["challenger"], settings["opponent"], pairs=settings["pairs"],
            seed=settings["seed"], board=board, simulations=settings["simulations"],
            opponent_simulations=settings["opponent_simulations"],
            search_backend=settings["search_backend"], device=settings["device"],
            cpuct=settings["cpuct"], fpu_reduction=settings["fpu_reduction"],
            max_round_crossings=settings["max_round_crossings"],
            cpw_k=settings["cpw_k"], cpw_alpha=settings["cpw_alpha"],
            output_dir=settings["output_dir"],
            commit_pairs=settings["commit_pairs"], commit_seconds=settings["commit_seconds"],
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
