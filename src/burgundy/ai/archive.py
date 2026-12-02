"""Compact, verifiable JSON archives for complete self-play games."""

from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from operator import attrgetter
from pathlib import Path
import re
from typing import Any

import torch

from ..catalog import BOARDS, DATA_FINGERPRINT
from ..env import BurgundyEnv, DecisionRequest
from ..identity import RULESET_ID, SCHEMA_VERSION
from ..model import Action, GameResult
from ..serialization import action_from_dict, action_to_dict
from .encoding import ENCODING_VERSION, EncodedDecision, encode
from .run_files import atomic_json, read_json


ARCHIVE_SCHEMA_VERSION = 1
ARCHIVE_IDENTITY = {
    "archive_schema": ARCHIVE_SCHEMA_VERSION,
    "ruleset": RULESET_ID,
    "engine_schema": SCHEMA_VERSION,
    "data_fingerprint": DATA_FINGERPRINT,
    "encoding_version": ENCODING_VERSION,
}

_ALGORITHMS = frozenset({"ppo", "mcts"})
_DECISION_FIELDS = frozenset({
    "player", "action", "action_data", "candidate_count", "candidate_signature",
    "old_value", "old_log_prob", "policy_target",
})
_HEADER_FIELDS = frozenset({
    *ARCHIVE_IDENTITY,
    "algorithm", "game_index", "seed", "board", "first_player", "behavior_sha256",
})
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_ACTION_FIELDS = tuple(field.name for field in fields(Action))
_ACTION_VALUES = attrgetter(*_ACTION_FIELDS)


@dataclass(frozen=True, slots=True)
class ArchivedDecision:
    decision: EncodedDecision
    player: int
    action: int
    old_value: float
    old_log_prob: float
    policy_target: torch.Tensor | None


@dataclass(frozen=True, slots=True)
class ArchivedGame:
    algorithm: str
    game_index: int
    behavior_sha256: str
    seed: int
    board: int
    first_player: int
    rewards: tuple[float, float]
    decisions: list[ArchivedDecision]


def _location(path: Path, message: str) -> ValueError:
    return ValueError(f"{path}: {message}")


def _integer(value: Any, name: str, path: Path, *, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise _location(path, f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise _location(path, f"{name} must be at least {minimum}")
    return value


def _finite_float(value: Any, name: str, path: Path) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise _location(path, f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise _location(path, f"{name} must be finite")
    return number


def _digest(value: Any, name: str, path: Path) -> str:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise _location(path, f"{name} must be a lowercase SHA-256 hex digest")
    return value


def _identity_string(value: Any, name: str, path: Path) -> str:
    if not isinstance(value, str) or not value:
        raise _location(path, f"{name} must be a non-empty string")
    return value


def _candidate_signature(actions: tuple[Action, ...]) -> str:
    # JSON already normalizes the action tuple fields, so no per-action round trip is needed.
    payload = json.dumps(
        [dict(zip(_ACTION_FIELDS, _ACTION_VALUES(action))) for action in actions],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _policy_target_list(value: Any, count: int, path: Path) -> list[float] | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        if value.dtype == torch.bool:
            raise _location(path, "policy_target must contain numbers")
        try:
            tensor = value.detach().to(device="cpu", dtype=torch.float32)
        except (TypeError, RuntimeError) as error:
            raise _location(path, "policy_target must be a real-valued tensor") from error
        if tensor.ndim != 1 or tensor.numel() != count:
            raise _location(path, f"policy_target must have {count} entries")
        if not bool(torch.isfinite(tensor).all()):
            raise _location(path, "policy_target must be finite")
        if bool((tensor < 0).any()):
            raise _location(path, "policy_target must be nonnegative")
        values = tensor.tolist()
    elif isinstance(value, (list, tuple)):
        if len(value) != count:
            raise _location(path, f"policy_target must have {count} entries")
        values = []
        for entry in value:
            if not isinstance(entry, (int, float)) or isinstance(entry, bool):
                raise _location(path, "policy_target must contain numbers")
            number = float(entry)
            if not math.isfinite(number):
                raise _location(path, "policy_target must be finite")
            values.append(number)
    else:
        raise _location(path, "policy_target must be a tensor, sequence, or null")

    if any(number < 0 for number in values):
        raise _location(path, "policy_target must be nonnegative")
    if not math.isclose(math.fsum(values), 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise _location(path, "policy_target must sum to one")
    return [float(number) for number in values]


def decision_record(
    request: DecisionRequest,
    index: int,
    *,
    old_value: float = 0.0,
    old_log_prob: float = 0.0,
    policy_target: torch.Tensor | None = None,
) -> dict:
    """Encode one decision without retaining the state or candidate tensors."""

    if not isinstance(index, int) or isinstance(index, bool):
        raise TypeError("index must be an integer")
    if not 0 <= index < len(request.legal_actions):
        raise IndexError(f"action index outside candidate range: {index}")
    path = Path("<decision>")
    player = _integer(request.player, "player", path, minimum=0)
    if player not in (0, 1):
        raise _location(path, "player must be 0 or 1")
    action = request.legal_actions[index]
    target = _policy_target_list(policy_target, len(request.legal_actions), path)
    old_value = _finite_float(old_value, "old_value", path)
    old_log_prob = _finite_float(old_log_prob, "old_log_prob", path)
    return {
        "player": player,
        "action": index,
        "action_data": action_to_dict(action),
        "candidate_count": len(request.legal_actions),
        "candidate_signature": _candidate_signature(request.legal_actions),
        "old_value": old_value,
        "old_log_prob": old_log_prob,
        "policy_target": target,
    }


def _normalise_decision(
    record: Any, algorithm: str, position: int, path: Path,
) -> dict[str, Any]:
    if not isinstance(record, dict) or set(record) != _DECISION_FIELDS:
        raise _location(path, f"decision {position} fields do not match archive schema")

    player = _integer(record["player"], f"decision {position} player", path, minimum=0)
    if player not in (0, 1):
        raise _location(path, f"decision {position} player must be 0 or 1")
    action_index = _integer(
        record["action"], f"decision {position} action", path, minimum=0,
    )
    candidate_count = _integer(
        record["candidate_count"], f"decision {position} candidate_count", path, minimum=1,
    )
    if action_index >= candidate_count:
        raise _location(path, f"decision {position} action is outside its candidate range")

    action_data = record["action_data"]
    if not isinstance(action_data, dict):
        raise _location(path, f"decision {position} action_data must be an object")
    try:
        action = action_from_dict(action_data)
    except (KeyError, TypeError, ValueError) as error:
        raise _location(path, f"decision {position} action_data is invalid") from error
    if action_to_dict(action) != action_data:
        raise _location(path, f"decision {position} action_data is not canonical")

    signature = _digest(
        record["candidate_signature"], f"decision {position} candidate_signature", path,
    )
    old_value = _finite_float(record["old_value"], f"decision {position} old_value", path)
    old_log_prob = _finite_float(
        record["old_log_prob"], f"decision {position} old_log_prob", path,
    )
    if old_log_prob > 0:
        raise _location(path, f"decision {position} old_log_prob must not be positive")
    target = _policy_target_list(record["policy_target"], candidate_count, path)

    if algorithm == "ppo":
        if target is not None:
            raise _location(path, f"decision {position} mixes PPO metadata with a policy target")
    elif target is None:
        raise _location(path, f"decision {position} MCTS decision is missing its policy target")
    elif old_value != 0.0 or old_log_prob != 0.0:
        raise _location(path, f"decision {position} mixes MCTS labels with PPO metadata")

    return {
        "player": player,
        "action": action_index,
        "action_data": action_to_dict(action),
        "candidate_count": candidate_count,
        "candidate_signature": signature,
        "old_value": old_value,
        "old_log_prob": old_log_prob,
        "policy_target": target,
    }


def _normalise_header(
    *,
    algorithm: Any,
    game_index: Any,
    seed: Any,
    board: Any,
    first_player: Any,
    behavior_sha256: Any,
    path: Path,
) -> dict[str, Any]:
    if algorithm not in _ALGORITHMS:
        raise _location(path, f"algorithm must be one of {sorted(_ALGORITHMS)}")
    game_index = _integer(game_index, "game_index", path, minimum=0)
    seed = _integer(seed, "seed", path, minimum=0)
    if seed >= 2**63:
        raise _location(path, "seed must be below 2**63")
    board = _integer(board, "board", path)
    if board not in BOARDS:
        raise _location(path, f"unknown board: {board}")
    first_player = _integer(first_player, "first_player", path, minimum=0)
    if first_player not in (0, 1):
        raise _location(path, "first_player must be 0 or 1")
    behavior_sha256 = _identity_string(behavior_sha256, "behavior_sha256", path)
    return {
        "algorithm": algorithm,
        "game_index": game_index,
        "seed": seed,
        "board": board,
        "first_player": first_player,
        "behavior_sha256": behavior_sha256,
    }


def _pair(value: Any, name: str, path: Path, *, integer: bool) -> tuple[Any, Any]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _location(path, f"{name} must contain two entries")
    convert = _integer if integer else _finite_float
    return (
        convert(value[0], f"{name}[0]", path),
        convert(value[1], f"{name}[1]", path),
    )


def _result_payload(result: GameResult, path: Path) -> tuple[list[float], dict[str, Any]]:
    if not isinstance(result, GameResult):
        raise TypeError("result must be a GameResult")
    scores = _pair(result.scores, "result.scores", path, integer=True)
    occupied = _pair(result.occupied, "result.occupied", path, integer=True)
    winner = _integer(result.winner, "result.winner", path, minimum=0)
    if winner not in (0, 1):
        raise _location(path, "result.winner must be 0 or 1")
    payoffs = _pair(result.payoffs, "result.payoffs", path, integer=False)
    rewards = [float(payoffs[0]), float(payoffs[1])]
    return rewards, {
        "scores": list(scores),
        "occupied": list(occupied),
        "winner": winner,
        "payoffs": rewards,
    }


def write_game(
    path: Path,
    *,
    algorithm: str,
    game_index: int,
    seed: int,
    board: int,
    first_player: int,
    behavior_sha256: str,
    decisions: list[dict],
    result: GameResult,
) -> None:
    """Atomically write one identity-tagged complete game archive."""

    path = Path(path)
    header = _normalise_header(
        algorithm=algorithm,
        game_index=game_index,
        seed=seed,
        board=board,
        first_player=first_player,
        behavior_sha256=behavior_sha256,
        path=path,
    )
    if not isinstance(decisions, list) or not decisions:
        raise _location(path, "decisions must be a non-empty list")
    normalised = [
        _normalise_decision(record, header["algorithm"], position, path)
        for position, record in enumerate(decisions)
    ]
    rewards, result_data = _result_payload(result, path)
    document = {
        **ARCHIVE_IDENTITY,
        **header,
        "rewards": rewards,
        "result": result_data,
        "decisions": normalised,
    }
    atomic_json(path, document)


def _read_header(document: dict[str, Any], path: Path) -> dict[str, Any]:
    for name, expected in ARCHIVE_IDENTITY.items():
        if document.get(name) != expected:
            raise _location(path, f"incompatible {name}")
    return _normalise_header(
        algorithm=document.get("algorithm"),
        game_index=document.get("game_index"),
        seed=document.get("seed"),
        board=document.get("board"),
        first_player=document.get("first_player"),
        behavior_sha256=document.get("behavior_sha256"),
        path=path,
    )


def _check_expected(header: dict[str, Any], expected: dict | None, path: Path) -> None:
    if expected is None:
        return
    if not isinstance(expected, dict):
        raise TypeError("expected must be a dict or None")
    unknown = set(expected) - _HEADER_FIELDS
    if unknown:
        raise _location(path, f"expected contains non-header fields: {sorted(unknown)}")
    actual = {**ARCHIVE_IDENTITY, **header}
    for name, wanted in expected.items():
        if actual[name] != wanted:
            raise _location(path, f"header {name} mismatch: expected {wanted!r}")


def _read_outcome(
    document: dict[str, Any], path: Path,
) -> tuple[tuple[float, float], tuple[int, int], tuple[int, int], int, tuple[float, float]]:
    rewards = _pair(document.get("rewards"), "rewards", path, integer=False)
    result = document.get("result")
    if not isinstance(result, dict):
        raise _location(path, "result must be an object")
    if set(result) != {"scores", "occupied", "winner", "payoffs"}:
        raise _location(path, "result fields do not match archive schema")
    scores = _pair(result["scores"], "result.scores", path, integer=True)
    occupied = _pair(result["occupied"], "result.occupied", path, integer=True)
    winner = _integer(result["winner"], "result.winner", path, minimum=0)
    if winner not in (0, 1):
        raise _location(path, "result.winner must be 0 or 1")
    payoffs = _pair(result["payoffs"], "result.payoffs", path, integer=False)
    if tuple(float(value) for value in payoffs) != tuple(float(value) for value in rewards):
        raise _location(path, "rewards do not match result.payoffs")
    return rewards, scores, occupied, winner, payoffs


def load_game(path: Path, *, expected: dict | None = None) -> ArchivedGame:
    """Load an archive and verify its complete deterministic replay."""

    path = Path(path)
    document = read_json(path)
    if not isinstance(document, dict):
        raise _location(path, "archive must be a JSON object")
    header = _read_header(document, path)
    _check_expected(header, expected, path)
    rewards, scores, occupied, winner, payoffs = _read_outcome(document, path)

    raw_decisions = document.get("decisions")
    if not isinstance(raw_decisions, list) or not raw_decisions:
        raise _location(path, "decisions must be a non-empty list")

    environment = BurgundyEnv()
    timestep = environment.reset(
        header["seed"],
        header["board"],
        header["first_player"],
        choose_starting_castles=True,
    )
    decisions: list[ArchivedDecision] = []
    for position, raw_record in enumerate(raw_decisions):
        record = _normalise_decision(raw_record, header["algorithm"], position, path)
        if timestep.terminated or timestep.request is None:
            raise _location(path, f"decision {position} occurs after game end")
        request = timestep.request
        if request.player != record["player"]:
            raise _location(path, f"decision {position} player mismatch")
        if len(request.legal_actions) != record["candidate_count"]:
            raise _location(path, f"decision {position} candidate count mismatch")
        if _candidate_signature(request.legal_actions) != record["candidate_signature"]:
            raise _location(path, f"decision {position} candidate signature mismatch")
        action_index = record["action"]
        if action_to_dict(request.legal_actions[action_index]) != record["action_data"]:
            raise _location(path, f"decision {position} action mismatch")

        target = record["policy_target"]
        decisions.append(ArchivedDecision(
            decision=encode(request.observation, request.legal_actions),
            player=record["player"],
            action=action_index,
            old_value=record["old_value"],
            old_log_prob=record["old_log_prob"],
            policy_target=(
                None if target is None else torch.tensor(target, dtype=torch.float32)
            ),
        ))
        timestep = environment.step(request.legal_actions[action_index])

    if not timestep.terminated or environment.state.result is None:
        raise _location(path, "archive does not reach a terminal state")
    final = environment.state.result
    if tuple(final.scores) != scores:
        raise _location(path, "result scores mismatch")
    if tuple(final.occupied) != occupied:
        raise _location(path, "result occupied mismatch")
    if final.winner != winner:
        raise _location(path, "result winner mismatch")
    if tuple(float(value) for value in final.payoffs) != tuple(payoffs):
        raise _location(path, "result payoffs mismatch")
    if tuple(float(value) for value in final.payoffs) != tuple(rewards):
        raise _location(path, "rewards mismatch")

    return ArchivedGame(
        algorithm=header["algorithm"],
        game_index=header["game_index"],
        behavior_sha256=header["behavior_sha256"],
        seed=header["seed"],
        board=header["board"],
        first_player=header["first_player"],
        rewards=tuple(float(value) for value in rewards),
        decisions=decisions,
    )


__all__ = [
    "ARCHIVE_IDENTITY", "ARCHIVE_SCHEMA_VERSION", "ArchivedDecision", "ArchivedGame",
    "decision_record", "load_game", "write_game",
]
