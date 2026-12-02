import hashlib
import json

import pytest

from burgundy.ai import evaluate
from burgundy.ai.evaluate import evaluate_specs
from burgundy.catalog import DATA_FINGERPRINT
from burgundy.identity import RULESET_ID, SCHEMA_VERSION


def _inputs(tmp_path):
    return {
        "challenger": "heuristic",
        "opponent": "random",
        "pairs": 1,
        "seed": 17,
        "board": 1,
        "output_dir": tmp_path / "evaluation",
    }


def test_evaluate_keeps_callable_api_and_reports_paired_ci():
    result = evaluate.evaluate(
        lambda env, request, rng: evaluate.heuristic_action(request),
        lambda env, request, rng: rng.choice(request.legal_actions),
        pairs=1,
        seed=5,
        board=1,
    )

    assert result["pairs"] == 1
    assert result["games"] == 2
    assert result["completed_pairs"] == 1
    assert [game["challenger_seat"] for game in result["results"]] == [0, 1]
    assert {game["board"] for game in result["results"]} == {1}
    assert result["win_rate"] == result["wins"] / 2
    assert result["overall"]["win_rate"] == result["win_rate"]
    for estimate, interval in (
        (result["win_rate"], result["win_rate_ci95"]),
        (result["mean_score_margin"], result["mean_score_margin_ci95"]),
    ):
        assert len(interval) == 2
        assert interval[0] <= estimate <= interval[1]


def test_paired_bootstrap_is_deterministic_and_uses_pair_values():
    first = evaluate._paired_bootstrap_ci(
        [1.0, 0.5, 0.0], [12.0, -4.0, 7.0], seed=91, replicates=500,
    )
    second = evaluate._paired_bootstrap_ci(
        [1.0, 0.5, 0.0], [12.0, -4.0, 7.0], seed=91, replicates=500,
    )
    other = evaluate._paired_bootstrap_ci(
        [1.0, 0.5, 0.0], [12.0, -4.0, 7.0], seed=92, replicates=500,
    )

    assert first == second
    assert first != other
    assert first[0][0] <= 0.5 <= first[0][1]
    assert first[1][0] <= 5.0 <= first[1][1]


def test_manifest_freezes_checkpoint_sha_and_identities(tmp_path):
    checkpoint = tmp_path / "candidate.pt"
    checkpoint.write_bytes(b"checkpoint contents")
    identity, digest = evaluate._evaluation_identity(
        "heuristic", str(checkpoint), pairs=2, seed=8, board=None,
        simulations=0, opponent_simulations=4, device="cpu",
    )

    assert identity["challenger"] == {"spec": "heuristic", "checkpoint_sha256": None}
    assert identity["opponent"]["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert identity["ruleset"] == RULESET_ID
    assert identity["engine_schema"] == SCHEMA_VERSION
    assert identity["data_fingerprint"] == DATA_FINGERPRINT
    assert identity["budget"] == {
        "challenger_simulations": 0, "opponent_simulations": 4, "device": "cpu",
    }
    assert len(digest) == 64


def test_evaluate_specs_resumes_only_the_missing_pair(tmp_path, monkeypatch):
    arguments = _inputs(tmp_path)
    original_play_pair = evaluate._play_pair
    first = evaluate_specs(**arguments)
    pair_path = next((arguments["output_dir"] / "pairs").glob("*.json"))
    pair_contents = pair_path.read_bytes()
    summary_path = arguments["output_dir"] / "summary.json"
    summary_contents = summary_path.read_bytes()

    def should_not_run(*args, **kwargs):
        raise AssertionError("completed evaluation must not reload or rerun")

    original_policy = evaluate._policy
    monkeypatch.setattr(evaluate, "_policy", should_not_run)
    monkeypatch.setattr(evaluate, "_play_pair", should_not_run)
    resumed = evaluate_specs(**arguments)
    assert resumed["results"] == first["results"]
    assert pair_path.read_bytes() == pair_contents
    assert summary_path.read_bytes() == summary_contents

    pair_path.unlink()
    monkeypatch.setattr(evaluate, "_policy", original_policy)
    calls = []

    def counted_play_pair(*args, **kwargs):
        calls.append(kwargs["pair_index"])
        return original_play_pair(*args, **kwargs)

    monkeypatch.setattr(evaluate, "_play_pair", counted_play_pair)
    completed = evaluate_specs(**arguments)
    assert calls == [0]
    assert pair_path.is_file()
    assert completed["completed_pairs"] == 1


def test_interrupted_pair_is_not_counted_and_resumes_cleanly(tmp_path, monkeypatch):
    arguments = _inputs(tmp_path)
    original_play_game = evaluate._play_game
    calls = 0

    def interrupted_play_game(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return original_play_game(*args, **kwargs)

    monkeypatch.setattr(evaluate, "_play_game", interrupted_play_game)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluate_specs(**arguments)
    assert not list((arguments["output_dir"] / "pairs").glob("*.json"))
    assert not (arguments["output_dir"] / "summary.json").exists()

    monkeypatch.setattr(evaluate, "_play_game", original_play_game)
    result = evaluate_specs(**arguments)
    assert result["pairs"] == 1
    assert result["games"] == 2
    assert len(list((arguments["output_dir"] / "pairs").glob("*.json"))) == 1
    assert json.loads((arguments["output_dir"] / "summary.json").read_text())["completed_pairs"] == 1


def test_mismatched_configuration_is_rejected_without_touching_results(tmp_path):
    arguments = _inputs(tmp_path)
    evaluate_specs(**arguments)
    pair_path = next((arguments["output_dir"] / "pairs").glob("*.json"))
    before = pair_path.read_bytes()

    with pytest.raises(ValueError, match="does not match"):
        evaluate_specs(**{**arguments, "board": 2})

    assert pair_path.read_bytes() == before
    assert len(list((arguments["output_dir"] / "pairs").glob("*.json"))) == 1
