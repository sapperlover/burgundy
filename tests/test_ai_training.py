from math import isfinite
from random import Random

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
    monkeypatch.setattr(experiment, "update_model", lambda *args: {})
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
        return {"parent_sha256": parent_sha}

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
    assert (tmp_path / "game-000000000.json").exists()
    monkeypatch.setattr(experiment, "collect_games", original)
    examples, stats = experiment._collection(tmp_path, cpu_model, config, device, specs, "f" * 64, experiment.GameCache(2))
    assert stats["new_games"] == 1
    assert stats["games"] == 2
    assert len(examples) >= 200


def test_offline_consumes_committed_mcts_games_and_frozen_holdout(tmp_path, monkeypatch, cpu_model):
    from burgundy.ai import experiment

    sample_counts = []

    def update(model, optimizer, examples, config, device, generator):
        sample_counts.append(len(examples))
        assert all(example.policy_target is not None for example in examples)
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
    assert (round_path / "games/game-000000000.json").is_file()
    assert (tmp_path / "source.run/holdout/game-000000000.json").is_file()

    def unexpected_collection(*args, **kwargs):
        pytest.fail("offline learning started self-play")

    monkeypatch.setattr(experiment, "collect_games", unexpected_collection)
    output = tmp_path / "offline.pt"
    train.main(["--output", str(output), "--offline-from", str(source), "--width", "16", "--eval-pairs", "0"])
    offline = experiment.read_json(tmp_path / "offline.run/rounds/round-000001/validation.json")
    assert offline["positions"] == online["positions"]
    assert [item["position"] for item in offline["probes"]] == [item["position"] for item in online["probes"]]
    assert len(sample_counts) == 2 and sample_counts[0] == sample_counts[1] > 100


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
    restored = PolicyValueNet(config.width)
    restored.load_state_dict(checkpoint["model"])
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
