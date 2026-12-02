"""Versioned JSON snapshots and stable semantic action records."""

from __future__ import annotations

from dataclasses import asdict
import json
from typing import Any

from .catalog import BOARDS, DATA_FINGERPRINT
from .identity import RULESET_ID, SCHEMA_VERSION
from .model import Action, Event, GameResult, GameState, Pending, PlayerState
from .rng import SplitMix64


RNG_ALGORITHM = "splitmix64-v1"


def _json_value(value: Any) -> Any:
    # Snapshots/traces are an offline boundary: normalize tuples and integer keys.
    return json.loads(json.dumps(value))


def action_to_dict(action: Action) -> dict[str, Any]:
    return _json_value(asdict(action))


def action_from_dict(value: dict[str, Any]) -> Action:
    return Action(**{**value, "goods": tuple(value["goods"]), "depots": tuple(value["depots"])})


def event_to_dict(event: Event) -> dict[str, Any]:
    return _json_value(asdict(event))


def _restore_event_data(kind: str, data: dict[str, Any]) -> dict[str, Any]:
    if kind == "setup":
        data["board_ids"] = tuple(data["board_ids"])
        data["starting_castles"] = tuple(data["starting_castles"])
        data["workers"] = tuple(data["workers"])
        data["goods"] = tuple(
            {int(key): count for key, count in goods.items()}
            for goods in data["goods"]
        )
    elif kind == "phase_setup":
        data["depots"] = {
            int(key): tuple(tiles) for key, tiles in data["depots"].items()
        }
        data["black_depot"] = tuple(data["black_depot"])
        data["round_goods"] = tuple(data["round_goods"])
    elif kind == "round":
        data["order"] = tuple(data["order"])
        data["dice"] = tuple(tuple(dice) for dice in data["dice"])
    elif kind == "ship_order":
        data["order"] = tuple(data["order"])
    elif kind == "collect":
        data["depots"] = tuple(data["depots"])
        data["goods"] = tuple(data["goods"])
        if "counts" in data:
            data["counts"] = {
                int(key): count for key, count in data["counts"].items()
            }
    elif kind == "game_end":
        for name in ("scores", "occupied", "shipping_order", "payoff"):
            data[name] = tuple(data[name])
    return data


def state_to_dict(state: GameState) -> dict[str, Any]:
    payload = _json_value(asdict(state))
    payload["rng"]["algorithm"] = RNG_ALGORITHM
    return {
        "schema_version": SCHEMA_VERSION,
        "ruleset": RULESET_ID,
        "data_fingerprint": DATA_FINGERPRINT,
        "state": payload,
    }


def state_from_dict(document: dict[str, Any]) -> GameState:
    if (document["schema_version"] != SCHEMA_VERSION or document["ruleset"] != RULESET_ID
            or document["data_fingerprint"] != DATA_FINGERPRINT):
        raise ValueError("snapshot identity does not match this engine")
    payload = _json_value(document["state"])
    if payload["rng"]["algorithm"] != RNG_ALGORITHM:
        raise ValueError("snapshot RNG algorithm does not match this engine")
    payload["rng"] = SplitMix64(payload["rng"]["state"])
    for name in ("depots", "goods_depots"):
        payload[name] = {int(key): value for key, value in payload[name].items()}
    players = []
    for value in payload["players"]:
        for name in ("estate", "goods", "sold_goods"):
            value[name] = {int(key): count for key, count in value[name].items()}
        players.append(PlayerState(**value))
    if len(players) != 2 or players[0].board_id != players[1].board_id:
        raise ValueError("snapshot must contain two players on the same board")
    if players[0].board_id not in BOARDS:
        raise ValueError(f"unknown board id in snapshot: {players[0].board_id}")
    payload["players"] = players
    payload["pending"] = [Pending(**value) for value in payload["pending"]]
    payload["last_events"] = tuple(
        Event(value["kind"], _restore_event_data(value["kind"], value["data"]))
        for value in payload["last_events"]
    )
    payload["round_order"] = tuple(payload["round_order"])
    payload["shipping_order"] = tuple(payload["shipping_order"])
    if payload["result"] is not None:
        result = payload["result"]
        for name in ("scores", "occupied", "payoffs"):
            result[name] = tuple(result[name])
        payload["result"] = GameResult(**result)
    return GameState(**payload)
