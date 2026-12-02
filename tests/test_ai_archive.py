from copy import deepcopy
import hashlib
import json
from math import log
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")

from burgundy.ai import run_files
from burgundy.ai.archive import ArchivedDecision, decision_record, load_game, write_game
from burgundy.ai.encoding import EncodedDecision
from burgundy.ai.run_files import (
    append_jsonl,
    atomic_json,
    derive_seed,
    file_sha256,
    read_json,
    run_lock,
)
from burgundy.env import BurgundyEnv
from burgundy.model import GameResult
from burgundy.serialization import action_to_dict


def _play_random_game(seed: int, algorithm: str):
    env = BurgundyEnv()
    timestep = env.reset(seed, 1, 1, choose_starting_castles=True)
    rng = Random(seed ^ 0xA11CE)
    records = []
    while not timestep.terminated:
        if len(records) >= 1000:
            raise AssertionError("test game exceeded decision limit")
        request = timestep.request
        index = rng.randrange(len(request.legal_actions))
        if algorithm == "mcts":
            target = torch.zeros(len(request.legal_actions), dtype=torch.float32)
            target[index] = 1.0
            record = decision_record(request, index, policy_target=target)
        else:
            record = decision_record(
                request, index, old_value=0.25, old_log_prob=log(0.5),
            )
        records.append(record)
        timestep = env.step(request.legal_actions[index])
    return env, records


def _write_ppo_game(path: Path, seed: int = 23):
    env, records = _play_random_game(seed, "ppo")
    write_game(
        path,
        algorithm="ppo",
        game_index=4,
        seed=seed,
        board=1,
        first_player=1,
        behavior_sha256="a" * 64,
        decisions=records,
        result=env.state.result,
    )
    return env, records


def test_atomic_json_append_and_sha256(tmp_path):
    path = tmp_path / "nested" / "value.json"
    atomic_json(path, {"first": 1})
    assert read_json(path) == {"first": 1}
    original = path.read_bytes()

    with pytest.raises(TypeError):
        atomic_json(path, {"tensor": torch.zeros(2)})
    assert path.read_bytes() == original
    assert not list(path.parent.glob(".value.json.*.tmp"))

    atomic_json(path, {"second": [2, 3]})
    assert read_json(path) == {"second": [2, 3]}
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()

    lines = tmp_path / "events.jsonl"
    append_jsonl(lines, {"event": 1, "ok": True})
    append_jsonl(lines, {"event": 2, "ok": False})
    assert [json.loads(line) for line in lines.read_text(encoding="utf-8").splitlines()] == [
        {"event": 1, "ok": True}, {"event": 2, "ok": False},
    ]

    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"value": NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        read_json(invalid)
    invalid.write_text('{"value": 1e999}', encoding="utf-8")
    with pytest.raises(ValueError, match="finite float"):
        read_json(invalid)


def test_run_lock_rejects_concurrency_and_releases(tmp_path):
    with run_lock(tmp_path):
        with pytest.raises(BlockingIOError):
            with run_lock(tmp_path):
                pass
    with run_lock(tmp_path):
        pass


def test_derive_seed_is_stable_separated_and_in_range():
    first = derive_seed(7, "selfplay", 3, 9)
    assert first == derive_seed(7, "selfplay", 3, 9)
    assert 0 <= first < 2**63
    assert len({
        first,
        derive_seed(7, "evaluation", 3, 9),
        derive_seed(8, "selfplay", 3, 9),
        derive_seed(7, "selfplay", 3),
        derive_seed(7, "selfplay", 3, 10),
    }) == 5


def test_decision_record_keeps_semantics_without_large_tensors():
    request = BurgundyEnv().reset(3).request
    index = len(request.legal_actions) - 1
    target = [0.0] * len(request.legal_actions)
    target[0] = 1.0
    record = decision_record(
        request,
        index,
        old_value=0.125,
        old_log_prob=-0.75,
        policy_target=torch.tensor(target),
    )

    assert record["player"] == request.player
    assert record["action"] == index
    assert record["action_data"] == action_to_dict(request.legal_actions[index])
    assert record["candidate_count"] == len(request.legal_actions)
    assert len(record["candidate_signature"]) == 64
    assert record["old_value"] == pytest.approx(0.125)
    assert record["old_log_prob"] == pytest.approx(-0.75)
    assert record["policy_target"] == target
    json.dumps(record, allow_nan=False)

    with pytest.raises(IndexError):
        decision_record(request, len(request.legal_actions))


@pytest.mark.parametrize("algorithm", ["ppo", "mcts"])
def test_complete_game_archive_round_trip(tmp_path, algorithm):
    seed = 31
    env, records = _play_random_game(seed, algorithm)
    path = tmp_path / f"{algorithm}.json"
    write_game(
        path,
        algorithm=algorithm,
        game_index=7,
        seed=seed,
        board=1,
        first_player=1,
        behavior_sha256="b" * 64,
        decisions=records,
        result=env.state.result,
    )

    game = load_game(
        path,
        expected={
            "algorithm": algorithm,
            "game_index": 7,
            "seed": seed,
            "board": 1,
            "first_player": 1,
            "behavior_sha256": "b" * 64,
        },
    )
    assert game.algorithm == algorithm
    assert game.game_index == 7
    assert game.behavior_sha256 == "b" * 64
    assert game.seed == seed
    assert game.board == 1
    assert game.first_player == 1
    assert game.rewards == tuple(float(value) for value in env.state.result.payoffs)
    assert len(game.decisions) == len(records)
    assert len(game.decisions) >= 100
    assert path.stat().st_size < 250_000

    for archived in game.decisions:
        assert isinstance(archived, ArchivedDecision)
        assert isinstance(archived.decision, EncodedDecision)
        assert archived.decision.state.dtype == torch.float32
        assert archived.decision.actions.dtype == torch.float32
        assert not archived.decision.state.requires_grad
        assert 0 <= archived.action < archived.decision.actions.shape[0]
        if algorithm == "ppo":
            assert archived.policy_target is None
            assert archived.old_log_prob <= 0
        else:
            assert archived.policy_target is not None
            assert archived.policy_target.shape == (archived.decision.actions.shape[0],)
            assert float(archived.policy_target.sum()) == pytest.approx(1.0)
            assert archived.old_value == 0
            assert archived.old_log_prob == 0


def test_tampered_game_is_rejected(tmp_path):
    path = tmp_path / "game.json"
    env, _records = _write_ppo_game(path)
    base = read_json(path)
    assert load_game(path).rewards == tuple(float(value) for value in env.state.result.payoffs)

    def check_rejected(mutate):
        tampered = deepcopy(base)
        mutate(tampered)
        atomic_json(path, tampered)
        with pytest.raises(ValueError):
            load_game(path)

    check_rejected(lambda data: data.__setitem__("ruleset", "other-rules"))
    check_rejected(lambda data: data["decisions"][0].__setitem__("player", 0))
    check_rejected(lambda data: data["decisions"][0].__setitem__(
        "candidate_signature", "0" * 64,
    ))
    check_rejected(lambda data: data["decisions"][0].__setitem__(
        "action_data", {**data["decisions"][0]["action_data"], "kind": "end_turn"},
    ))
    check_rejected(lambda data: data["decisions"][0].__setitem__("policy_target", [1.0]))
    check_rejected(lambda data: data["decisions"][0].__setitem__("old_log_prob", 1.0))
    check_rejected(lambda data: data["rewards"].__setitem__(0, -base["rewards"][0]))
    check_rejected(lambda data: data["result"].__setitem__(
        "winner", 1 - base["result"]["winner"],
    ))
    check_rejected(lambda data: data["decisions"].pop())
    check_rejected(lambda data: data["decisions"].append(deepcopy(data["decisions"][-1])))

    atomic_json(path, base)
    with pytest.raises(ValueError, match="header"):
        load_game(path, expected={"behavior_sha256": "c" * 64})
    with pytest.raises(ValueError, match="non-header"):
        load_game(path, expected={"not_a_header": 1})


def test_write_rejects_mixed_algorithm_metadata(tmp_path):
    request = BurgundyEnv().reset(5).request
    result = GameResult(scores=(0, 0), occupied=(0, 0), winner=0, payoffs=(1, -1))
    target = [0.0] * len(request.legal_actions)
    target[0] = 1.0

    ppo_with_target = decision_record(request, 0, policy_target=torch.tensor(target))
    with pytest.raises(ValueError, match="mixes PPO"):
        write_game(
            tmp_path / "ppo.json", algorithm="ppo", game_index=0, seed=5, board=1,
            first_player=0, behavior_sha256="d" * 64,
            decisions=[ppo_with_target], result=result,
        )

    mcts_without_target = decision_record(request, 0)
    with pytest.raises(ValueError, match="missing its policy target"):
        write_game(
            tmp_path / "mcts.json", algorithm="mcts", game_index=0, seed=5, board=1,
            first_player=0, behavior_sha256="d" * 64,
            decisions=[mcts_without_target], result=result,
        )
