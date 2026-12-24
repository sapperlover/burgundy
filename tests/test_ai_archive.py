from copy import deepcopy
import hashlib
import json
from math import log
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")

from burgundy.ai import run_files
from burgundy.ai.archive import (
    ArchivedDecision,
    decision_record,
    game_document,
    load_game,
    load_game_document,
    write_game,
)
from burgundy.ai.encoding import EncodedDecision
from burgundy.ai.run_files import (
    BatchCommitter,
    append_jsonl,
    atomic_json,
    derive_seed,
    file_sha256,
    read_batch,
    read_json,
    run_lock,
)
from burgundy.env import BurgundyEnv, DecisionRequest
from burgundy.model import Action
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
    assert record["simulations"] == 0
    assert record["policy_weight"] == 1.0
    assert record["root_value_sum"] == 0.0
    assert record["root_visits"] == 0
    json.dumps(record, allow_nan=False)

    with pytest.raises(IndexError):
        decision_record(request, len(request.legal_actions))


def test_decision_record_search_defaults_follow_forced_status():
    request = BurgundyEnv().reset(3).request
    nonforced = decision_record(request, 0)
    forced_request = DecisionRequest(
        request.player, request.observation, (request.legal_actions[0],),
    )
    forced = decision_record(forced_request, 0)
    assert nonforced["policy_weight"] == 1.0
    assert forced["policy_weight"] == 0.0

    weighted = decision_record(
        request, 0, simulations=4, policy_weight=0.25,
        root_value_sum=-1.5, root_visits=3,
    )
    assert weighted["simulations"] == 4
    assert weighted["policy_weight"] == 0.25
    assert weighted["root_value_sum"] == -1.5
    assert weighted["root_visits"] == 3

    with pytest.raises(ValueError, match="forced decision"):
        decision_record(forced_request, 0, policy_target=[1.0], simulations=1)
    with pytest.raises(ValueError, match="forced decision"):
        decision_record(forced_request, 0, policy_weight=1.0)
    with pytest.raises(ValueError, match="policy_weight"):
        decision_record(request, 0, policy_weight=1.1)


def test_archive_v2_search_metadata_round_trip(tmp_path):
    seed = 53
    env, records = _play_random_game(seed, "mcts")
    records[0] = {
        **records[0],
        "simulations": 4,
        "policy_weight": 0.75,
        "root_value_sum": -1.5,
        "root_visits": 3,
    }
    path = tmp_path / "v2.json"
    document = game_document(
        algorithm="mcts", game_index=3, seed=seed, board=1, first_player=1,
        behavior_sha256="9" * 64, decisions=records, result=env.state.result,
    )
    write_game(
        path, algorithm="mcts", game_index=3, seed=seed, board=1, first_player=1,
        behavior_sha256="9" * 64, decisions=records, result=env.state.result,
    )
    assert document["archive_schema"] == 2
    game = load_game(path)
    archived = game.decisions[0]
    assert archived.simulations == 4
    assert archived.policy_weight == pytest.approx(0.75)
    assert archived.root_value_sum == pytest.approx(-1.5)
    assert archived.root_visits == 3
    assert load_game_document(document, path=path).decisions[0].simulations == 4


def test_archive_v2_rejects_invalid_search_metadata(tmp_path):
    seed = 59
    env, records = _play_random_game(seed, "mcts")
    document = game_document(
        algorithm="mcts", game_index=4, seed=seed, board=1, first_player=1,
        behavior_sha256="8" * 64, decisions=records, result=env.state.result,
    )
    path = tmp_path / "bad-v2.json"
    assert load_game_document(document, path=path).decisions

    def reject(field, value):
        tampered = deepcopy(document)
        tampered["decisions"][0][field] = value
        with pytest.raises(ValueError):
            load_game_document(tampered, path=path)

    reject("simulations", -1)
    reject("simulations", 1.5)
    reject("simulations", True)
    reject("root_visits", -1)
    reject("root_visits", 1.5)
    reject("root_value_sum", float("inf"))
    reject("policy_weight", -0.1)
    reject("policy_weight", 1.1)
    reject("policy_weight", float("nan"))

    zero_visits = deepcopy(document)
    zero_visits["decisions"][0]["root_visits"] = 0
    zero_visits["decisions"][0]["root_value_sum"] = 0.5
    with pytest.raises(ValueError, match="root_value_sum"):
        load_game_document(zero_visits, path=path)

    too_large = deepcopy(document)
    too_large["decisions"][0].update(
        simulations=3, root_visits=2, root_value_sum=2.5,
    )
    with pytest.raises(ValueError, match="too large"):
        load_game_document(too_large, path=path)

    insufficient = deepcopy(document)
    insufficient["decisions"][0].update(
        simulations=1, root_visits=2, root_value_sum=0.5,
    )
    with pytest.raises(ValueError, match="at least root_visits"):
        load_game_document(insufficient, path=path)

    ppo_env, ppo_records = _play_random_game(seed, "ppo")
    ppo_document = game_document(
        algorithm="ppo", game_index=4, seed=seed, board=1, first_player=1,
        behavior_sha256="8" * 64, decisions=ppo_records, result=ppo_env.state.result,
    )
    for updates in (
        {"simulations": 1},
        {"simulations": 1, "root_visits": 1, "root_value_sum": 0.0},
        {"simulations": 1, "root_visits": 1, "root_value_sum": 0.5},
    ):
        tampered = deepcopy(ppo_document)
        tampered["decisions"][0].update(updates)
        with pytest.raises(ValueError, match="PPO"):
            load_game_document(tampered, path=path)


def test_archive_v2_rejects_old_schema_and_decision_fields(tmp_path):
    seed = 61
    env, records = _play_random_game(seed, "ppo")
    document = game_document(
        algorithm="ppo", game_index=5, seed=seed, board=1, first_player=1,
        behavior_sha256="7" * 64, decisions=records, result=env.state.result,
    )
    path = tmp_path / "old.json"
    old_header = deepcopy(document)
    old_header["archive_schema"] = 1
    with pytest.raises(ValueError, match="archive_schema"):
        load_game_document(old_header, path=path)

    old_decision = deepcopy(document)
    for field in ("simulations", "policy_weight", "root_value_sum", "root_visits"):
        old_decision["decisions"][0].pop(field)
    with pytest.raises(ValueError, match="fields do not match"):
        load_game_document(old_decision, path=path)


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


def test_game_document_matches_write_game_and_replays(tmp_path):
    seed = 37
    env, records = _play_random_game(seed, "mcts")
    path = tmp_path / "batch-000000000.json"
    expected = {
        "algorithm": "mcts",
        "game_index": 5,
        "seed": seed,
        "board": 1,
        "first_player": 1,
        "behavior_sha256": "e" * 64,
    }
    document = game_document(
        **expected, decisions=records, result=env.state.result,
    )
    write_game(path, **expected, decisions=records, result=env.state.result)

    assert read_json(path) == document
    game = load_game_document(document, path=path, expected=expected)
    assert game.algorithm == "mcts"
    assert game.game_index == 5
    assert game.seed == seed
    assert game.board == 1
    assert game.first_player == 1
    assert game.behavior_sha256 == "e" * 64
    assert game.rewards == tuple(float(value) for value in env.state.result.payoffs)
    assert len(game.decisions) == len(records)


def test_game_document_batch_round_trip(tmp_path):
    seed = 39
    env, records = _play_random_game(seed, "ppo")
    expected = {
        "algorithm": "ppo",
        "game_index": 6,
        "seed": seed,
        "board": 1,
        "first_player": 1,
        "behavior_sha256": "a" * 64,
    }
    document = game_document(
        **expected, decisions=records, result=env.state.result,
    )
    writer = BatchCommitter(tmp_path, kind="selfplay-games")
    writer.add(6, document)
    writer.flush()
    path = tmp_path / "batch-000000000.json"

    game = load_game_document(
        read_batch(path, kind="selfplay-games")[6],
        path=path,
        expected=expected,
    )
    assert game.game_index == 6
    assert game.rewards == tuple(float(value) for value in env.state.result.payoffs)
    assert len(game.decisions) == len(records)


def test_load_game_document_rejects_bad_documents(tmp_path):
    seed = 41
    env, records = _play_random_game(seed, "ppo")
    document = game_document(
        algorithm="ppo",
        game_index=9,
        seed=seed,
        board=1,
        first_player=1,
        behavior_sha256="f" * 64,
        decisions=records,
        result=env.state.result,
    )
    path = tmp_path / "batch-000000000.json"

    def check_rejected(mutate):
        tampered = deepcopy(document)
        mutate(tampered)
        with pytest.raises(ValueError):
            load_game_document(tampered, path=path)

    assert len(load_game_document(document, path=path).decisions) == len(records)
    check_rejected(lambda data: data.__setitem__("ruleset", "other-rules"))
    check_rejected(lambda data: data.__setitem__("extra", True))
    check_rejected(lambda data: data["rewards"].__setitem__(0, float("inf")))
    check_rejected(lambda data: data["result"].__setitem__("winner", 2))
    check_rejected(lambda data: data["decisions"][0].__setitem__("player", 0))
    check_rejected(lambda data: data["decisions"][0].__setitem__(
        "candidate_signature", "0" * 64,
    ))
    check_rejected(lambda data: data["decisions"][0].__setitem__(
        "action_data", {**data["decisions"][0]["action_data"], "kind": "end_turn"},
    ))
    check_rejected(lambda data: data["decisions"][0].__setitem__(
        "policy_target", [1.0],
    ))
    check_rejected(lambda data: data["decisions"].pop())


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
