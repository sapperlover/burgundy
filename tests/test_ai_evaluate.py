import hashlib
import json

import pytest

from burgundy import Action
from burgundy.ai import evaluate
from burgundy.ai.evaluate import evaluate_specs
from burgundy.ai.run_files import read_committed_batches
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


def test_evaluate_rejects_an_illegal_policy_action():
    with pytest.raises(ValueError, match="illegal action"):
        evaluate.evaluate(
            lambda env, request, rng: Action("end_turn"),
            lambda env, request, rng: rng.choice(request.legal_actions),
            pairs=1, seed=5, board=1,
        )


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
        "challenger_simulations": 0, "opponent_simulations": 4,
        "search_backend": "python", "device": "cpu",
        "cpuct": 1.0, "fpu_reduction": 0.3, "max_round_crossings": 1,
        "cpw_k": 1.0, "cpw_alpha": 0.5,
    }
    assert len(digest) == 64


def test_search_identity_distinguishes_fpu_none_zero_and_recipes():
    common = {
        "pairs": 1,
        "seed": 8,
        "board": 1,
        "simulations": 4,
        "opponent_simulations": 0,
        "device": "cpu",
    }
    identity_none, digest_none = evaluate._evaluation_identity(
        "heuristic", "random", **common, fpu_reduction=None,
    )
    identity_zero, digest_zero = evaluate._evaluation_identity(
        "heuristic", "random", **common, fpu_reduction=0.0,
    )
    identity_cpuct, digest_cpuct = evaluate._evaluation_identity(
        "heuristic", "random", **common, fpu_reduction=0.0, cpuct=2.0,
    )

    assert identity_none["budget"]["fpu_reduction"] is None
    assert identity_zero["budget"]["fpu_reduction"] == 0.0
    assert len({digest_none, digest_zero, digest_cpuct}) == 3
    assert (
        evaluate._default_output_dir(identity_none, digest_none)
        != evaluate._default_output_dir(identity_zero, digest_zero)
    )


def test_search_identity_and_summary_distinguish_search_backend(tmp_path):
    common = {
        "pairs": 1,
        "seed": 8,
        "board": 1,
        "simulations": 4,
        "opponent_simulations": 0,
        "device": "cpu",
    }
    identity_python, digest_python = evaluate._evaluation_identity(
        "heuristic", "random", **common, search_backend="python",
    )
    identity_native, digest_native = evaluate._evaluation_identity(
        "heuristic", "random", **common, search_backend="native",
    )

    assert identity_python["budget"]["search_backend"] == "python"
    assert identity_native["budget"]["search_backend"] == "native"
    assert digest_python != digest_native
    assert (
        evaluate._default_output_dir(identity_python, digest_python)
        != evaluate._default_output_dir(identity_native, digest_native)
    )

    result = evaluate_specs(**{**_inputs(tmp_path), "search_backend": "native"})
    manifest = json.loads((_inputs(tmp_path)["output_dir"] / "manifest.json").read_text())
    assert result["search_backend"] == "native"
    assert manifest["configuration"]["budget"]["search_backend"] == "native"


def test_search_recipe_change_is_rejected_for_existing_output_dir(tmp_path):
    arguments = _inputs(tmp_path)
    evaluate_specs(**arguments)
    pair_path = next((arguments["output_dir"] / "pairs").glob("*.json"))
    before = pair_path.read_bytes()

    with pytest.raises(ValueError, match="does not match"):
        evaluate_specs(**{**arguments, "fpu_reduction": None})
    assert pair_path.read_bytes() == before


@pytest.mark.parametrize(
    "overrides",
    [
        {"cpuct": 0.0},
        {"fpu_reduction": -0.1},
        {"max_round_crossings": -1},
        {"max_round_crossings": 1.5},
        {"cpw_k": 0.0},
        {"cpw_alpha": 1.1},
        {"search_backend": "bogus"},
    ],
)
def test_evaluate_specs_validates_search_parameters(tmp_path, overrides):
    with pytest.raises(ValueError):
        evaluate_specs(**{**_inputs(tmp_path), **overrides})


def test_evaluate_cli_parses_search_parameters_and_fpu_none(monkeypatch, capsys):
    captured = []

    def fake_evaluate_specs(challenger, opponent, **kwargs):
        captured.append((challenger, opponent, kwargs))
        return {"ok": True}

    monkeypatch.setattr(evaluate, "evaluate_specs", fake_evaluate_specs)
    evaluate.main([
        "--pairs", "1", "--cpuct", "2.5", "--fpu-reduction", "none",
        "--max-round-crossings", "0", "--cpw-k", "3.0", "--cpw-alpha", "0.25",
    ])
    evaluate.main(["--pairs", "1", "--fpu-reduction", "0.0"])
    capsys.readouterr()

    first = captured[0][2]
    assert first["cpuct"] == 2.5
    assert first["fpu_reduction"] is None
    assert first["max_round_crossings"] == 0
    assert first["cpw_k"] == 3.0
    assert first["cpw_alpha"] == 0.25
    assert captured[1][2]["fpu_reduction"] == 0.0

    with pytest.raises(SystemExit) as error:
        evaluate.main(["--pairs", "1", "--cpuct", "0"])
    assert error.value.code == 2


def test_evaluate_cli_loads_config_and_cli_overrides(tmp_path, monkeypatch, capsys):
    captured = []

    def fake_evaluate_specs(challenger, opponent, **kwargs):
        captured.append((challenger, opponent, kwargs))
        return {"ok": True}

    monkeypatch.setattr(evaluate, "evaluate_specs", fake_evaluate_specs)
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps({
        "meta": {"name": "evaluation config"},
        "pairs": 25,
        "seed": 123456,
        "board": 2,
        "simulations": 32,
        "opponent_simulations": 0,
        "search_backend": "native",
        "cpuct": 2.0,
        "fpu_reduction": 0.4,
        "max_round_crossings": 0,
        "cpw_k": 3.0,
        "cpw_alpha": 0.25,
        "device": "cpu",
        "commit_pairs": 4,
        "commit_seconds": 5.0,
    }), encoding="utf-8")
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"checkpoint")

    evaluate.main([
        "--config", str(path),
        "--challenger", str(checkpoint),
        "--pairs", "1",
        "--fpu-reduction", "none",
        "--search-backend", "python",
    ])
    capsys.readouterr()

    challenger, opponent, kwargs = captured[0]
    assert challenger == str(checkpoint)
    assert opponent == "random"
    assert kwargs["pairs"] == 1
    assert kwargs["fpu_reduction"] is None
    assert kwargs["search_backend"] == "python"
    assert kwargs["seed"] == 123456
    assert kwargs["board"] == 2
    assert kwargs["simulations"] == 32
    assert kwargs["opponent_simulations"] == 0
    assert kwargs["cpuct"] == 2.0
    assert kwargs["max_round_crossings"] == 0
    assert kwargs["cpw_k"] == 3.0
    assert kwargs["cpw_alpha"] == 0.25
    assert kwargs["commit_pairs"] == 4
    assert kwargs["commit_seconds"] == 5.0


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"meta": []},
        {"unknown": 1},
        {"search_backend": "bogus"},
    ],
)
def test_evaluate_cli_rejects_invalid_config(tmp_path, payload):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        evaluate.main(["--config", str(path)])
    assert error.value.code == 2


@pytest.mark.parametrize("name", ["heuristic", "random"])
def test_policy_rejects_invalid_search_backend(name):
    with pytest.raises(ValueError, match="search_backend"):
        evaluate._policy(name, 0, "cpu", search_backend="bogus")


def test_evaluate_specs_resumes_only_the_missing_pair(tmp_path, monkeypatch):
    arguments = _inputs(tmp_path)
    original_play_pair = evaluate._play_pair
    first = evaluate_specs(**arguments)
    pair_path = next((arguments["output_dir"] / "pairs").glob("*.json"))
    pair_contents = pair_path.read_bytes()
    summary_path = arguments["output_dir"] / "summary.json"
    summary_contents = summary_path.read_bytes()
    assert first["new_pairs"] == 1
    assert first["reused_pairs"] == 0

    def should_not_run(*args, **kwargs):
        raise AssertionError("completed evaluation must not reload or rerun")

    original_policy = evaluate._policy
    monkeypatch.setattr(evaluate, "_policy", should_not_run)
    monkeypatch.setattr(evaluate, "_play_pair", should_not_run)
    resumed = evaluate_specs(**arguments)
    assert resumed["results"] == first["results"]
    assert resumed["new_pairs"] == 0
    assert resumed["reused_pairs"] == 1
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
    assert completed["new_pairs"] == 1
    assert completed["reused_pairs"] == 0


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


def test_committed_first_pair_survives_interruption_of_pending_batch(tmp_path, monkeypatch):
    arguments = {**_inputs(tmp_path), "pairs": 2}
    original_play_game = evaluate._play_game
    calls = 0

    def interrupted_play_game(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated interruption")
        return original_play_game(*args, **kwargs)

    monkeypatch.setattr(evaluate, "_play_game", interrupted_play_game)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluate_specs(**arguments, commit_pairs=8, commit_seconds=20.0)

    pairs_dir = arguments["output_dir"] / "pairs"
    assert len(list(pairs_dir.glob("batch-*.json"))) == 1
    assert set(read_committed_batches(pairs_dir, kind="evaluation-pairs")) == {0}
    assert not (arguments["output_dir"] / "summary.json").exists()

    monkeypatch.setattr(evaluate, "_play_game", original_play_game)
    original_play_pair = evaluate._play_pair
    replayed = []

    def counted_play_pair(*args, **kwargs):
        replayed.append(kwargs["pair_index"])
        return original_play_pair(*args, **kwargs)

    monkeypatch.setattr(evaluate, "_play_pair", counted_play_pair)
    result = evaluate_specs(**arguments, commit_pairs=8, commit_seconds=20.0)
    assert replayed == [1]
    assert result["completed_pairs"] == 2
    assert result["new_pairs"] == 1
    assert result["reused_pairs"] == 1


def test_tampered_batch_is_rejected_before_reuse(tmp_path, monkeypatch):
    arguments = _inputs(tmp_path)
    evaluate_specs(**arguments)
    batch_path = next((arguments["output_dir"] / "pairs").glob("batch-*.json"))
    document = json.loads(batch_path.read_text(encoding="utf-8"))
    document["records"][0]["record"]["games"][0]["scores"][0] += 1
    batch_path.write_text(json.dumps(document), encoding="utf-8")

    def should_not_run(*args, **kwargs):
        raise AssertionError("tampered evaluations must not be reused or rerun")

    monkeypatch.setattr(evaluate, "_policy", should_not_run)
    with pytest.raises(ValueError):
        evaluate_specs(**arguments)


def test_legacy_pair_layout_is_reused_and_duplicate_ids_are_rejected(tmp_path, monkeypatch):
    arguments = _inputs(tmp_path)
    first = evaluate_specs(**arguments)
    pairs_dir = arguments["output_dir"] / "pairs"
    batch_path = next(pairs_dir.glob("batch-*.json"))
    record = read_committed_batches(pairs_dir, kind="evaluation-pairs")[0]
    legacy_path = pairs_dir / "pair-000000.json"
    legacy_path.write_text(json.dumps(record), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate evaluation pair id"):
        evaluate_specs(**arguments)

    batch_path.unlink()

    def should_not_run(*args, **kwargs):
        raise AssertionError("legacy completed evaluation must not reload or rerun")

    monkeypatch.setattr(evaluate, "_policy", should_not_run)
    monkeypatch.setattr(evaluate, "_play_pair", should_not_run)
    resumed = evaluate_specs(**arguments)
    assert resumed["results"] == first["results"]
    assert resumed["new_pairs"] == 0
    assert resumed["reused_pairs"] == 1


def test_commit_options_do_not_change_evaluation_identity(tmp_path):
    common = {
        key: value for key, value in _inputs(tmp_path).items() if key != "output_dir"
    }
    first = evaluate_specs(**common, output_dir=tmp_path / "one", commit_pairs=1, commit_seconds=1.0)
    second = evaluate_specs(**common, output_dir=tmp_path / "two", commit_pairs=4, commit_seconds=9.0)
    first_manifest = json.loads((tmp_path / "one" / "manifest.json").read_text())
    second_manifest = json.loads((tmp_path / "two" / "manifest.json").read_text())

    assert first_manifest["configuration"] == second_manifest["configuration"]
    assert first["configuration_sha256"] == second["configuration_sha256"]
    assert [
        (game["seed"], game["challenger_seat"], game["scores"], game["winner"])
        for game in first["results"]
    ] == [
        (game["seed"], game["challenger_seat"], game["scores"], game["winner"])
        for game in second["results"]
    ]


def test_mismatched_configuration_is_rejected_without_touching_results(tmp_path):
    arguments = _inputs(tmp_path)
    evaluate_specs(**arguments)
    pair_path = next((arguments["output_dir"] / "pairs").glob("*.json"))
    before = pair_path.read_bytes()

    with pytest.raises(ValueError, match="does not match"):
        evaluate_specs(**{**arguments, "board": 2})

    assert pair_path.read_bytes() == before
    assert len(list((arguments["output_dir"] / "pairs").glob("*.json"))) == 1


def test_policy_reconstructs_checkpoint_architecture(tmp_path):
    torch = pytest.importorskip("torch")
    from random import Random

    from burgundy import BurgundyEnv
    from burgundy.ai.network import PolicyValueNet
    from burgundy.ai.train import TrainConfig, save_checkpoint

    path = tmp_path / "custom.pt"
    model = PolicyValueNet(24, layers=1, heads=3)
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(path, model, optimizer, TrainConfig(width=24, layers=1, heads=3), 0)

    policy = evaluate._policy(str(path), 0, "cpu")
    env = BurgundyEnv()
    request = env.reset(seed=3, board_ids=1).request
    assert policy(env, request, Random(0)) in request.legal_actions


def test_policy_defaults_architecture_when_checkpoint_omits_it(tmp_path):
    torch = pytest.importorskip("torch")
    from random import Random

    from burgundy import BurgundyEnv
    from burgundy.ai.network import PolicyValueNet
    from burgundy.ai.train import TrainConfig, save_checkpoint

    path = tmp_path / "legacy-config.pt"
    model = PolicyValueNet(24)
    optimizer = torch.optim.AdamW(model.parameters())
    save_checkpoint(path, model, optimizer, TrainConfig(width=24), 0)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint["config"].pop("layers")
    checkpoint["config"].pop("heads")
    torch.save(checkpoint, path)

    policy = evaluate._policy(str(path), 0, "cpu")
    env = BurgundyEnv()
    request = env.reset(seed=4, board_ids=1).request
    assert policy(env, request, Random(0)) in request.legal_actions


@pytest.mark.parametrize(
    "config",
    [
        {"width": 24, "layers": 0, "heads": 4},
        {"width": 24, "layers": 2, "heads": 0},
        {"width": 24, "layers": 2, "heads": 5},
        {"layers": 2, "heads": 4},
    ],
)
def test_policy_rejects_invalid_checkpoint_architecture(tmp_path, config):
    torch = pytest.importorskip("torch")
    from burgundy.ai.train import CHECKPOINT_IDENTITY

    path = tmp_path / "invalid.pt"
    torch.save({**CHECKPOINT_IDENTITY, "config": config, "model": {}}, path)
    with pytest.raises(ValueError):
        evaluate._policy(str(path), 0, "cpu")
