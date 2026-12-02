"""Full-information research traces; never pass a trace to a policy."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .catalog import DATA_FINGERPRINT
from .engine import step
from .identity import RULESET_ID, SCHEMA_VERSION
from .serialization import action_from_dict, action_to_dict, event_to_dict, state_from_dict, state_to_dict


class ReplayRecorder:
    """Keep growing history outside the state copied by search."""

    def __init__(self, state, *, metadata: dict[str, Any] | None = None):
        self.trace = {
            "schema_version": SCHEMA_VERSION,
            "ruleset": RULESET_ID,
            "data_fingerprint": DATA_FINGERPRINT,
            "metadata": dict(metadata or {}),
            "initial_state": state_to_dict(state),
            "steps": [],
            "final_state": None,
        }

    def append(self, action, events) -> None:
        self.trace["steps"].append({
            "action": action_to_dict(action),
            "events": [event_to_dict(event) for event in events],
        })

    def finish(self, state) -> dict[str, Any]:
        self.trace["final_state"] = state_to_dict(state)
        return copy.deepcopy(self.trace)


def replay(trace: dict[str, Any], *, check_events: bool = True):
    """Offline verification checks every action, stochastic event and final state."""
    if (trace["schema_version"] != SCHEMA_VERSION or trace["ruleset"] != RULESET_ID
            or trace["data_fingerprint"] != DATA_FINGERPRINT):
        raise ValueError("replay identity does not match this engine")
    state = state_from_dict(trace["initial_state"])
    for index, record in enumerate(trace["steps"]):
        action = action_from_dict(record["action"])
        events = step(state, action, check_legal=True)
        if check_events and [event_to_dict(event) for event in events] != record["events"]:
            raise ValueError(f"replay event mismatch at step {index}")
    if trace["final_state"] is not None and state_to_dict(state) != trace["final_state"]:
        raise ValueError("replay final state mismatch")
    return state


def save_replay(trace: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(trace, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def load_replay(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
