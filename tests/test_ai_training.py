import json
from math import isfinite
from random import Random
from time import monotonic, sleep

import pytest

torch = pytest.importorskip("torch")

from burgundy import Action, BurgundyEnv, new_game, resample_future, state_to_dict, step
from burgundy.ai import search, train
from burgundy.ai.encoding import encode
from burgundy.ai.network import PolicyValueNet
from burgundy.ai.search import _chance_outcome, mcts_policy, predict
from burgundy.ai.train import (
    Example,
    TrainConfig,
    assign_ppo_targets,
    collect_game,
    load_checkpoint,
    save_checkpoint,
    update_model,
)


@pytest.fixture
def cpu_model():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        yield PolicyValueNet(16).eval()
    torch.set_num_threads(old_threads)


def test_ppo_returns_follow_the_acting_seat():
    request = BurgundyEnv().reset().request
    decision = encode(request.observation, request.legal_actions)
    examples = [
        Example(decision, 0, 0, old_value=0.2),
        Example(decision, 0, 0, old_value=0.3),
        Example(decision, 1, 0, old_value=-0.4),
    ]

    assign_ppo_targets(examples, (1.0, -1.0), gae_lambda=0.5)
    assert [example.value_target for example in examples] == pytest.approx([0.5, 0.7, -1.0])
    assign_ppo_targets(examples, (1.0, -1.0), gae_lambda=1.0)
    assert [example.value_target for example in examples] == pytest.approx([1.0, 1.0, -1.0])


def test_resume_continues_game_schedule(tmp_path, monkeypatch, cpu_model):
    from burgundy.ai import experiment

    seen = []

    def collect(directory, model, config, device, specs, teacher_sha, cache, *, holdout=False):
        if not holdout:
            seen.extend((config.algorithm, config.seed, spec.index, spec.seed) for spec in specs)
        return [], {}

    monkeypatch.setattr(experiment, "_collection", collect)
    monkeypatch.setattr(experiment, "update_model", lambda *args, **kwargs: {})
    output = ["--output", str(tmp_path / "resume.pt")]
    train.main(output + ["--algorithm", "mcts", "--width", "16", "--games", "2", "--seed", "13", "--eval-pairs", "0"])
    train.main(output + ["--resume"])
    assert seen == [("mcts", 13, index, experiment.derive_seed(13, "training", index)) for index in range(4)]
    with pytest.raises(SystemExit) as error:
        train.main(output + ["--resume", "--algorithm", "ppo"])
    assert error.value.code == 2


def test_resume_after_checkpoint_only_finishes_evaluation(tmp_path, monkeypatch, cpu_model):
    from burgundy.ai import experiment

    calls = []

    def train_round(directory, folder, model, optimizer, config, device, number, parent_sha, cache, offline_paths):
        calls.append("train")
        info = {"parent_sha256": parent_sha}
        path = folder / "checkpoint.pt"
        save_checkpoint(path, model, optimizer, config, number, round_info=info)
        experiment.atomic_json(folder / "learner-complete.json", {"checkpoint_sha256": experiment.file_sha256(path)})
        return info

    def evaluate(challenger, opponent, *, output_dir, **kwargs):
        calls.append(output_dir.name)
        if calls.count("search") == 1 and output_dir.name == "search":
            raise RuntimeError("interrupted evaluation")
        return {"pairs": 1, "games": 2, "win_rate": 0.5, "mean_score_margin": 0}

    monkeypatch.setattr(experiment, "_train_round", train_round)
    monkeypatch.setattr(experiment, "evaluate_specs", evaluate)
    output = ["--output", str(tmp_path / "resume.pt")]
    with pytest.raises(RuntimeError, match="interrupted evaluation"):
        train.main(output + ["--width", "16", "--holdout-games", "0"])
    assert calls == ["train", "direct", "search"]
    assert not (tmp_path / "resume.pt").exists()
    train.main(output + ["--resume"])
    assert calls == ["train", "direct", "search", "direct", "search"]
    assert (tmp_path / "resume.pt").exists()
    assert (tmp_path / "resume.run/rounds/round-000001/summary.json").exists()


def test_collection_resume_reconstructs_completed_games(tmp_path, monkeypatch, cpu_model):
    from burgundy.ai import experiment

    config = TrainConfig(width=16, games=2, active_games=1)
    specs = [train.GameSpec(index, index + 12, 1, index) for index in (0, 1)]
    original = experiment.collect_games
    expected = []

    def interrupt(model, config, device, specs, timings):
        expected.extend(spec.index for spec in specs)
        for game in original(model, config, device, specs, timings):
            yield game
            raise RuntimeError("interrupted collection")

    monkeypatch.setattr(experiment, "collect_games", interrupt)
    device = torch.device("cpu")
    with pytest.raises(RuntimeError, match="interrupted collection"):
        experiment._collection(tmp_path, cpu_model, config, device, specs, "f" * 64, experiment.GameCache(2))
    assert expected == [0, 1]
    assert (tmp_path / "batch-000000000.json").exists()
    monkeypatch.setattr(experiment, "collect_games", original)
    examples, stats = experiment._collection(tmp_path, cpu_model, config, device, specs, "f" * 64, experiment.GameCache(2))
    assert stats["new_games"] == 1
    assert stats["games"] == 2
    assert len(examples) >= 200


def test_archive_worker_rejects_an_inconsistent_engine_result(tmp_path, monkeypatch, cpu_model):
    from burgundy.ai import experiment

    original = experiment.collect_games

    def bad_result(*args, **kwargs):
        for game in original(*args, **kwargs):
            game.env.state.result.payoffs = (1, 1)
            yield game

    monkeypatch.setattr(experiment, "collect_games", bad_result)
    config = TrainConfig(width=16, games=1)
    with pytest.raises(RuntimeError, match="payoffs do not match the winner"):
        experiment._collection(
            tmp_path, cpu_model, config, torch.device("cpu"),
            [train.GameSpec(0, 4, 1, 0)], "f" * 64, experiment.GameCache(1),
        )
    assert not list(tmp_path.glob("batch-*.json"))
    assert not (tmp_path / "sealed.json").exists()


def test_offline_consumes_committed_mcts_games_and_frozen_holdout(tmp_path, monkeypatch, cpu_model):
    from burgundy.ai import experiment

    sample_counts = []
    sampled_metadata = []

    def update(model, optimizer, examples, config, device, generator, **kwargs):
        sample_counts.append(len(examples))
        assert all(example.policy_target is not None for example in examples)
        sampled_metadata.append([
            (
                len(example.decision.actions), example.simulations, example.policy_weight,
                example.root_value_sum, example.root_visits,
            )
            for example in examples
        ])
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0}

    monkeypatch.setattr(experiment, "update_model", update)
    source = tmp_path / "source.pt"
    train.main([
        "--output", str(source), "--algorithm", "mcts", "--width", "16",
        "--games", "1", "--simulations", "1", "--eval-pairs", "0",
    ])
    round_path = tmp_path / "source.run/rounds/round-000001"
    online = experiment.read_json(round_path / "validation.json")
    assert online["available"] and len(online["probes"]) == 8
    assert (round_path / "games/batch-000000000.json").is_file()
    assert (tmp_path / "source.run/holdout/batch-000000000.json").is_file()

    def unexpected_collection(*args, **kwargs):
        pytest.fail("offline learning started self-play")

    monkeypatch.setattr(experiment, "collect_games", unexpected_collection)
    output = tmp_path / "offline.pt"
    train.main(["--output", str(output), "--offline-from", str(source), "--width", "16", "--eval-pairs", "0"])
    offline = experiment.read_json(tmp_path / "offline.run/rounds/round-000001/validation.json")
    assert offline["positions"] == online["positions"]
    assert [item["position"] for item in offline["probes"]] == [item["position"] for item in online["probes"]]
    assert len(sample_counts) == 2 and sample_counts[0] == sample_counts[1] > 100
    assert sampled_metadata[0] == sampled_metadata[1]
    restored = sampled_metadata[1]
    nonforced = [entry for entry in restored if entry[0] > 1]
    assert nonforced
    assert all(
        simulations == 1
        and policy_weight == 1.0
        and root_visits == 1
        and isfinite(root_value_sum)
        and abs(root_value_sum) <= root_visits + 1e-6
        for _, simulations, policy_weight, root_value_sum, root_visits in nonforced
    )
    assert all(
        entry[1:] == (0, 0.0, 0.0, 0)
        for entry in restored if entry[0] == 1
    )

    batch = experiment.read_batch(
        round_path / "games/batch-000000000.json", kind=experiment.GAME_BATCH_KIND,
    )
    decisions = batch[0]["decisions"]
    archived_nonforced = [
        entry for entry in decisions if entry["candidate_count"] > 1
    ]
    assert archived_nonforced
    assert all(
        entry["simulations"] == 1
        and entry["root_visits"] == 1
        and entry["policy_weight"] == 1.0
        and isfinite(entry["root_value_sum"])
        and abs(entry["root_value_sum"]) <= entry["root_visits"] + 1e-6
        for entry in archived_nonforced
    )
    assert all(
        entry["simulations"] == 0
        and entry["root_visits"] == 0
        and entry["root_value_sum"] == 0.0
        and entry["policy_weight"] == 0.0
        for entry in decisions if entry["candidate_count"] == 1
    )

    record = round_path / "games/batch-000000000.json"
    record.write_bytes(record.read_bytes() + b" ")
    with pytest.raises(SystemExit) as error:
        train.main(["--output", str(output), "--resume"])
    assert error.value.code == 2


def test_train_cli_parses_and_validates_search_parameters(tmp_path, monkeypatch):
    from burgundy.ai import experiment

    captured = []

    def fake_run_experiment(output, resume, overrides, iterations, device, offline_from):
        captured.append(overrides)

    monkeypatch.setattr(experiment, "run_experiment", fake_run_experiment)
    output = ["--output", str(tmp_path / "search.pt")]
    train.main(output + [
        "--cpuct", "2.5", "--fpu-reduction", "none", "--max-round-crossings", "0",
        "--cpw-k", "3.0", "--cpw-alpha", "0.25",
    ])
    train.main(output + ["--fpu-reduction", "0.0"])

    assert captured == [
        {
            "cpuct": 2.5,
            "fpu_reduction": None,
            "max_round_crossings": 0,
            "cpw_k": 3.0,
            "cpw_alpha": 0.25,
        },
        {"fpu_reduction": 0.0},
    ]
    for invalid in (
        ["--cpuct", "0"],
        ["--fpu-reduction", "-0.1"],
        ["--max-round-crossings", "-1"],
        ["--cpw-k", "0"],
        ["--cpw-alpha", "1.1"],
    ):
        with pytest.raises(SystemExit) as error:
            train.main(output + invalid)
        assert error.value.code == 2


def test_train_cli_loads_config_and_cli_overrides(tmp_path, monkeypatch):
    from burgundy.ai import experiment

    captured = []

    def fake_run_experiment(output, resume, overrides, iterations, device, offline_from):
        captured.append((output, resume, overrides, iterations, device, offline_from))

    monkeypatch.setattr(experiment, "run_experiment", fake_run_experiment)
    path = tmp_path / "training.json"
    path.write_text(json.dumps({
        "meta": {"name": "training config"},
        "algorithm": "mcts",
        "search_backend": "native",
        "width": 64,
        "layers": 2,
        "heads": 4,
        "games": 8,
        "simulations": 32,
        "epochs": 2,
        "batch_size": 128,
        "learning_rate": 0.0003,
        "fpu_reduction": 0.3,
        "cpw_alpha": 0.4,
    }), encoding="utf-8")
    output = tmp_path / "configured.pt"

    train.main([
        "--output", str(output),
        "--config", str(path),
        "--width", "32",
        "--fpu-reduction", "none",
        "--search-backend", "python",
    ])

    assert captured[0][0] == output
    overrides = captured[0][2]
    assert "meta" not in overrides
    assert overrides["algorithm"] == "mcts"
    assert overrides["search_backend"] == "python"
    assert overrides["width"] == 32
    assert overrides["fpu_reduction"] is None
    assert overrides["simulations"] == 32
    assert overrides["cpw_alpha"] == 0.4


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"meta": []},
        {"unknown": 1},
        {"search_backend": "bogus"},
    ],
)
def test_train_cli_rejects_invalid_config(tmp_path, monkeypatch, payload):
    from burgundy.ai import experiment

    monkeypatch.setattr(
        experiment, "run_experiment",
        lambda *args, **kwargs: pytest.fail("invalid config must not run"),
    )
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        train.main(["--output", str(tmp_path / "invalid.pt"), "--config", str(path)])
    assert error.value.code == 2


def test_train_cli_forwards_architecture_options(tmp_path, monkeypatch):
    from burgundy.ai import experiment

    captured = []

    def fake_run_experiment(output, resume, overrides, iterations, device, offline_from):
        captured.append(overrides)

    monkeypatch.setattr(experiment, "run_experiment", fake_run_experiment)
    train.main([
        "--output", str(tmp_path / "architecture.pt"),
        "--width", "32", "--layers", "3", "--heads", "4",
    ])
    assert captured == [{"width": 32, "layers": 3, "heads": 4}]


@pytest.mark.parametrize(
    "arguments",
    [
        ["--layers", "0"],
        ["--heads", "0"],
        ["--width", "16", "--heads", "5"],
    ],
)
def test_train_cli_rejects_invalid_architecture(tmp_path, arguments):
    with pytest.raises(SystemExit) as error:
        train.main(["--output", str(tmp_path / "invalid.pt"), *arguments])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"cpuct": 0.0},
        {"fpu_reduction": -0.1},
        {"fpu_reduction": float("nan")},
        {"max_round_crossings": -1},
        {"max_round_crossings": 1.5},
        {"cpw_k": 0.0},
        {"cpw_alpha": 1.1},
        {"layers": 0},
        {"heads": 0},
        {"heads": 5},
        {"search_backend": "bogus"},
    ],
)
def test_experiment_validate_config_reuses_search_validation(overrides):
    from burgundy.ai import experiment

    with pytest.raises(ValueError):
        experiment._validate_config(TrainConfig(width=16, **overrides))


def test_finish_round_forwards_search_recipe_to_search_panel(tmp_path, monkeypatch, cpu_model):
    from burgundy.ai import experiment

    calls = []
    monkeypatch.setattr(
        experiment, "validate", lambda *args, **kwargs: {"available": True, "positions": 0},
    )

    def fake_evaluate_specs(challenger, opponent, **kwargs):
        calls.append((kwargs["output_dir"].name, kwargs))
        return {"pairs": 1, "games": 2, "win_rate": 0.5, "mean_score_margin": 0.0}

    monkeypatch.setattr(experiment, "evaluate_specs", fake_evaluate_specs)
    folder = tmp_path / "rounds/round-000001"
    folder.mkdir(parents=True)
    config = TrainConfig(
        width=16, eval_pairs=1, eval_simulations=2, cpuct=2.0,
        fpu_reduction=None, max_round_crossings=0, cpw_k=3.0, cpw_alpha=0.25,
        search_backend="native",
    )
    experiment._finish_round(
        tmp_path, folder, folder / "checkpoint.pt", "a" * 64, cpu_model,
        config, torch.device("cpu"), 1, [],
    )

    panels = dict(calls)
    assert set(panels) == {"direct", "search"}
    search = panels["search"]
    assert search["cpuct"] == 2.0
    assert search["fpu_reduction"] is None
    assert search["max_round_crossings"] == 0
    assert search["cpw_k"] == 3.0
    assert search["cpw_alpha"] == 0.25
    assert search["search_backend"] == "native"


def test_mcts_update_weights_policy_cross_entropy(cpu_model):
    device = torch.device("cpu")
    request = BurgundyEnv().reset(seed=4, board_ids=1, choose_starting_castles=True).request
    decision = encode(request.observation, request.legal_actions)
    count = len(decision.actions)
    assert count > 1
    with torch.no_grad():
        probabilities, _ = predict(cpu_model, decision, device)
    first_target = torch.zeros(count)
    first_target[0] = 1.0
    second_target = torch.zeros(count)
    second_target[1] = 1.0
    expected = (
        0.25 * (-probabilities[0].log().item())
        + 0.75 * (-probabilities[1].log().item())
    )
    examples = [
        Example(decision, request.player, 0, policy_target=first_target, policy_weight=0.25),
        Example(decision, request.player, 1, policy_target=second_target, policy_weight=0.75),
    ]
    config = TrainConfig(algorithm="mcts", width=16, epochs=1, batch_size=8)
    optimizer = torch.optim.AdamW(cpu_model.parameters(), lr=3e-4)
    metrics = update_model(
        cpu_model, optimizer, examples, config, device, torch.Generator().manual_seed(0),
    )
    assert metrics["policy_loss"] == pytest.approx(expected, rel=1e-5, abs=1e-6)

    zero_model = PolicyValueNet(16)
    zero_examples = [
        Example(decision, request.player, 0, policy_target=first_target, policy_weight=0.0)
        for _ in range(2)
    ]
    zero_optimizer = torch.optim.AdamW(zero_model.parameters(), lr=3e-4)
    zero_metrics = update_model(
        zero_model, zero_optimizer, zero_examples, config, device,
        torch.Generator().manual_seed(1),
    )
    assert zero_metrics["policy_loss"] == 0.0
    assert all(isfinite(value) for value in zero_metrics.values())


def test_round_resumes_committed_optimizer_step_and_detects_corruption(tmp_path, monkeypatch, cpu_model):
    from burgundy.ai import experiment

    request = BurgundyEnv().reset().request
    decision = encode(request.observation, request.legal_actions)
    examples = [
        Example(decision, request.player, 0, advantage=1.0, value_target=1.0)
        for _ in range(6)
    ]
    monkeypatch.setattr(
        experiment, "_collection",
        lambda *args, holdout=False: ([], {}) if holdout else (examples, {}),
    )
    real_update = experiment.update_model

    directory = tmp_path / "learner.run/rounds/round-000001"

    def interrupt(*args, progress, on_snapshot):
        assert progress is None

        def persist_then_stop(record):
            on_snapshot(record)
            deadline = monotonic() + 15
            while not (directory / "learner-progress.json").is_file() and monotonic() < deadline:
                sleep(0.01)
            assert (directory / "learner-progress.json").is_file()
            raise RuntimeError("interrupted learner")

        return real_update(*args, progress=progress, on_snapshot=persist_then_stop)

    monkeypatch.setattr(experiment, "update_model", interrupt)
    output = ["--output", str(tmp_path / "learner.pt")]
    with pytest.raises(RuntimeError, match="interrupted learner"):
        train.main(output + ["--width", "16", "--holdout-games", "0", "--eval-pairs", "0",
                             "--games", "1", "--epochs", "1", "--batch-size", "2"])
    marker = experiment.read_json(directory / "learner-progress.json")
    assert marker["steps"] == 1
    checkpoint = directory / f"learner-{marker['slot']}.pt"
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original + b"tampered")
    with pytest.raises(SystemExit) as error:
        train.main(output + ["--resume"])
    assert error.value.code == 2

    checkpoint.write_bytes(original)
    (directory / f"learner-{1 - marker['slot']}.pt").write_bytes(b"uncommitted")
    monkeypatch.setattr(experiment, "update_model", real_update)
    train.main(output + ["--resume", "--checkpoint-every-steps", "2"])
    summary = experiment.read_json(directory / "summary.json")
    assert summary["training"]["learner"]["steps_resumed"] == 1


def test_prediction_rejects_nonfinite_values_before_search_uses_them(cpu_model, monkeypatch):
    request = BurgundyEnv().reset().request
    decision = encode(request.observation, request.legal_actions)
    forward = cpu_model.forward

    def bad_value(*args):
        logits, values = forward(*args)
        return logits, values.fill_(float("nan"))

    monkeypatch.setattr(cpu_model, "forward", bad_value)
    with pytest.raises(FloatingPointError, match="nonfinite policy or value"):
        predict(cpu_model, decision, torch.device("cpu"))


def test_search_cannot_see_the_opponents_private_castle(cpu_model, monkeypatch):
    results = []
    opposing_castles = []

    def trace_step(state, action):
        opening = state.phase == 0
        events = step(state, action)
        if opening and state.phase == 1:
            opposing_castles.append(next(iter(state.players[0].estate)))
        return events

    monkeypatch.setattr(search, "step", trace_step)
    samples = []
    for action_index in (0, -1):
        env = BurgundyEnv()
        opening = env.reset(seed=19, board_ids=1, choose_starting_castles=True)
        assert len(opening.request.legal_actions) > 1
        second = env.step(opening.request.legal_actions[action_index]).request
        assert second.player == 1
        decision = encode(second.observation, second.legal_actions)
        before = state_to_dict(env.state)
        visits = mcts_policy(
            env.state, second, decision, cpu_model, torch.device("cpu"),
            Random(17), simulations=12,
        )
        assert state_to_dict(env.state) == before
        assert float(visits.sum()) == pytest.approx(1.0)
        results.append(visits)
        samples.append(opposing_castles.copy())
        opposing_castles.clear()
    assert len(samples[0]) == 12
    assert samples[0] == samples[1]
    torch.testing.assert_close(*results, atol=0, rtol=0)


def test_search_distinguishes_public_rolls_after_the_same_action():
    state = new_game(seed=5)
    state.current_player = state.round_order[-1]
    state.turn_pos = 1
    state.dice_used[state.current_player] = [True, True]
    outcomes = set()
    for seed in range(3):
        branch = resample_future(state, seed)
        step(branch, Action("end_turn"), check_legal=True)
        assert branch.round == 2
        outcomes.add(_chance_outcome(branch, state.phase, state.round))
    assert len(outcomes) == 3


@pytest.mark.parametrize("algorithm", ["ppo", "mcts"])
def test_complete_self_play_update_and_checkpoint(tmp_path, cpu_model, algorithm):
    device = torch.device("cpu")
    config = TrainConfig(
        algorithm=algorithm, width=16, seed=3, games=1, epochs=1,
        batch_size=1000, simulations=2,
    )
    examples = collect_game(cpu_model, config, device, game_index=0)
    assert len(examples) >= 100
    assert {example.player for example in examples} == {0, 1}
    assert all(0 <= example.action < len(example.decision.actions) for example in examples)
    if algorithm == "mcts":
        assert {example.value_target for example in examples} == {-1, 1}
        assert all(float(example.policy_target.sum()) == pytest.approx(1.0) for example in examples)

    before = [parameter.detach().clone() for parameter in cpu_model.parameters()]
    optimizer = torch.optim.AdamW(cpu_model.parameters(), lr=config.learning_rate)
    metrics = update_model(cpu_model, optimizer, examples, config, device, torch.Generator().manual_seed(7))
    assert all(isfinite(metric) for metric in metrics.values())
    assert any(not torch.equal(old, new) for old, new in zip(before, cpu_model.parameters(), strict=True))

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, cpu_model, optimizer, config, completed=1)
    checkpoint = load_checkpoint(path, device)
    assert checkpoint["completed_iterations"] == 1
    assert TrainConfig(**checkpoint["config"]) == config
    restored = PolicyValueNet(config.width, layers=config.layers, heads=config.heads)
    restored.load_state_dict(checkpoint["model"])
    assert (restored.width, restored.layers, restored.heads) == (
        config.width, config.layers, config.heads,
    )
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    restored_optimizer.load_state_dict(checkpoint["optimizer"])
    assert restored_optimizer.state
    expected, expected_value = predict(cpu_model, examples[0].decision, device)
    actual, actual_value = predict(restored, examples[0].decision, device)
    torch.testing.assert_close(expected, actual)
    assert actual_value == pytest.approx(expected_value)

    checkpoint["encoding_version"] = "incompatible"
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="encoding_version"):
        load_checkpoint(path, device)


def test_train_resume_and_evaluate_custom_architecture(tmp_path):
    from burgundy.ai import experiment

    output = tmp_path / "entity-e2e.pt"
    arguments = [
        "--output", str(output),
        "--algorithm", "ppo",
        "--seed", "19",
        "--board", "1",
        "--width", "16",
        "--layers", "1",
        "--heads", "2",
        "--games", "1",
        "--epochs", "1",
        "--batch-size", "1024",
        "--simulations", "1",
        "--active-games", "1",
        "--holdout-games", "0",
        "--history-games", "0",
        "--eval-pairs", "1",
        "--eval-simulations", "0",
        "--checkpoint-every-steps", "1000",
        "--checkpoint-every-seconds", "1000",
    ]
    old_threads = torch.get_num_threads()
    try:
        train.main(arguments)
        run_dir = output.with_suffix(".run")
        checkpoint = load_checkpoint(output, torch.device("cpu"))
        assert (
            checkpoint["config"]["width"],
            checkpoint["config"]["layers"],
            checkpoint["config"]["heads"],
        ) == (16, 1, 2)
        restored = PolicyValueNet(16, layers=1, heads=2)
        restored.load_state_dict(checkpoint["model"])
        direct = experiment.read_json(
            run_dir / "rounds/round-000001/evaluation/direct/summary.json",
        )
        assert direct["pairs"] == 1 and direct["games"] == 2

        train.main(["--output", str(output), "--resume", "--iterations", "1"])
        resumed = load_checkpoint(output, torch.device("cpu"))
        assert (
            resumed["config"]["layers"],
            resumed["config"]["heads"],
        ) == (1, 2)
        round_two = experiment.read_json(run_dir / "rounds/round-000002/summary.json")
        assert round_two["algorithm"] == "ppo"
        assert round_two["evaluation"]["direct"]["games"] == 2
    finally:
        torch.set_num_threads(old_threads)


def test_train_native_search_e2e_with_evaluation_and_resume(tmp_path):
    from burgundy.ai import experiment

    output = tmp_path / "native-e2e.pt"
    arguments = [
        "--output", str(output),
        "--algorithm", "mcts",
        "--search-backend", "native",
        "--seed", "0",
        "--board", "1",
        "--width", "8",
        "--layers", "1",
        "--heads", "2",
        "--games", "1",
        "--epochs", "1",
        "--batch-size", "4096",
        "--simulations", "1",
        "--active-games", "1",
        "--holdout-games", "0",
        "--history-games", "0",
        "--eval-pairs", "1",
        "--eval-simulations", "1",
        "--checkpoint-every-steps", "1000",
        "--checkpoint-every-seconds", "1000",
    ]
    old_threads = torch.get_num_threads()
    try:
        train.main(arguments)
        run_dir = output.with_suffix(".run")
        checkpoint = load_checkpoint(output, torch.device("cpu"))
        assert checkpoint["config"]["search_backend"] == "native"
        round_one = experiment.read_json(run_dir / "rounds/round-000001/summary.json")
        assert round_one["algorithm"] == "mcts"
        assert round_one["evaluation"]["direct"]["games"] == 2
        assert round_one["evaluation"]["search"]["games"] == 2
        search_summary = experiment.read_json(
            run_dir / "rounds/round-000001/evaluation/search/summary.json",
        )
        assert search_summary["search_backend"] == "native"

        train.main(["--output", str(output), "--resume", "--iterations", "1"])
        resumed = load_checkpoint(output, torch.device("cpu"))
        assert resumed["completed_iterations"] == 2
        assert resumed["config"]["search_backend"] == "native"
        round_two = experiment.read_json(run_dir / "rounds/round-000002/summary.json")
        assert round_two["algorithm"] == "mcts"
        assert round_two["evaluation"]["search"]["games"] == 2
        search_two = experiment.read_json(
            run_dir / "rounds/round-000002/evaluation/search/summary.json",
        )
        assert search_two["search_backend"] == "native"
    finally:
        torch.set_num_threads(old_threads)
