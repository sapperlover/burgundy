from __future__ import annotations

import json
from copy import deepcopy
from math import isfinite

import pytest

torch = pytest.importorskip("torch")

from burgundy.ai.encoding import ACTION_FEATURE_SIZE, STATE_SIZE, EncodedDecision
from burgundy.ai.network import PolicyValueNet
from burgundy.ai import train
from burgundy.ai.train import (
    Example,
    TrainConfig,
    load_checkpoint,
    materialize_learner_progress,
    save_checkpoint,
    update_model,
)


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _initial_model() -> PolicyValueNet:
    torch.manual_seed(1234)
    return PolicyValueNet(8)


def _examples(algorithm: str) -> list[Example]:
    rng = torch.Generator().manual_seed(991)
    examples = []
    for index in range(5):
        action_count = 1 if index == 2 else 3
        state = torch.randn(STATE_SIZE, generator=rng) * 0.1
        state[0] = float(index + 1)
        actions = torch.randn(action_count, ACTION_FEATURE_SIZE, generator=rng) * 0.1
        decision = EncodedDecision(state, actions)
        target = torch.full((action_count,), 1.0 / action_count) if algorithm == "mcts" else None
        advantage = (index - 2) / 3.0
        example = Example(
            decision, index % 2, 0, policy_target=target,
            advantage=advantage, value_target=(-1.0 if index % 2 else 1.0),
        )
        examples.append(example)
    return examples


def _assert_optimizer_equal(left: torch.optim.Optimizer, right: torch.optim.Optimizer) -> None:
    left_state = left.state_dict()
    right_state = right.state_dict()
    assert left_state["param_groups"] == right_state["param_groups"]
    assert left_state["state"].keys() == right_state["state"].keys()
    for key, state in left_state["state"].items():
        assert state.keys() == right_state["state"][key].keys()
        for name, value in state.items():
            torch.testing.assert_close(
                value, right_state["state"][key][name], rtol=0, atol=0,
            )


@pytest.mark.parametrize("algorithm", ["ppo", "mcts"])
def test_resume_matches_uninterrupted_weights_adamw_and_batch_order(algorithm, tmp_path, monkeypatch):
    config = TrainConfig(
        algorithm=algorithm, width=8, epochs=2, batch_size=2,
        checkpoint_every_steps=2, checkpoint_every_seconds=1000.0,
    )
    examples = _examples(algorithm)
    device = torch.device("cpu")
    batches = []
    original_batch_decisions = train.batch_decisions

    def record_batches(*args, **kwargs):
        result = original_batch_decisions(*args, **kwargs)
        batches.append(result[0][:, 0].detach().cpu().tolist())
        return result

    monkeypatch.setattr(train, "batch_decisions", record_batches)

    continuous = _initial_model()
    continuous_optimizer = torch.optim.AdamW(continuous.parameters(), lr=config.learning_rate)
    continuous_progress = []
    continuous_metrics = update_model(
        continuous, continuous_optimizer, examples, config, device,
        torch.Generator().manual_seed(7), on_progress=continuous_progress.append,
    )
    assert [record["steps"] for record in continuous_progress] == [1, 2, 4, 6]
    assert continuous_progress[-1]["metrics"] == pytest.approx(continuous_metrics)
    assert all(isfinite(value) for value in continuous_metrics.values())
    json.dumps(continuous_progress[-1])
    continuous_batches = list(batches)

    interrupted = _initial_model()
    interrupted_optimizer = torch.optim.AdamW(interrupted.parameters(), lr=config.learning_rate)
    checkpoint_path = tmp_path / "learner.pt"

    class Interrupted(Exception):
        pass

    def interrupt(record):
        if record["steps"] == 4:
            save_checkpoint(
                checkpoint_path, interrupted, interrupted_optimizer, config, 0,
                round_info={"phase": "learner", "progress": deepcopy(record)},
            )
            raise Interrupted

    batches.clear()
    with pytest.raises(Interrupted):
        update_model(
            interrupted, interrupted_optimizer, examples, config, device,
            torch.Generator().manual_seed(7), on_progress=interrupt,
        )
    batches_before_resume = list(batches)
    assert len(batches_before_resume) == 4

    snapshot = load_checkpoint(checkpoint_path, device)
    restored_progress = snapshot["round_info"]["progress"]
    assert restored_progress["steps"] == 4
    assert snapshot["round_info"]["phase"] == "learner"
    restored = _initial_model()
    restored.load_state_dict(snapshot["model"])
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=config.learning_rate)
    restored_optimizer.load_state_dict(snapshot["optimizer"])

    batches.clear()
    resumed_metrics = update_model(
        restored, restored_optimizer, examples, config, device,
        torch.Generator().manual_seed(7), progress=restored_progress,
    )
    assert batches_before_resume + batches == continuous_batches
    for name, value in continuous.state_dict().items():
        torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
    _assert_optimizer_equal(continuous_optimizer, restored_optimizer)
    assert resumed_metrics == pytest.approx(continuous_metrics, rel=0, abs=1e-12)


def test_progress_callbacks_cover_first_step_time_and_final(monkeypatch):
    config = TrainConfig(
        width=8, epochs=1, batch_size=1,
        checkpoint_every_steps=100, checkpoint_every_seconds=60.0,
    )
    examples = _examples("ppo")
    model = _initial_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    times = iter([0.0, 0.0, 61.0, 61.0, 61.0, 61.0, 61.0])
    monkeypatch.setattr(train, "perf_counter", lambda: next(times))
    snapshots = []

    metrics = update_model(
        model, optimizer, examples, config, torch.device("cpu"),
        torch.Generator().manual_seed(5), on_progress=snapshots.append,
    )

    assert [record["steps"] for record in snapshots] == [1, 2, 5]
    assert snapshots[-1]["metrics"] == pytest.approx(metrics)


def test_snapshot_callback_keeps_compact_raw_values_until_boundary(monkeypatch):
    config = TrainConfig(
        width=8, epochs=2, batch_size=2,
        checkpoint_every_steps=2, checkpoint_every_seconds=1000.0,
    )
    examples = _examples("ppo")
    model = _initial_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    snapshots = []
    materialize_calls = []
    original_materialize = train.materialize_learner_progress

    def tracked_materialize(snapshot):
        materialize_calls.append(snapshot["steps"])
        return original_materialize(snapshot)

    monkeypatch.setattr(train, "materialize_learner_progress", tracked_materialize)
    metrics = update_model(
        model, optimizer, examples, config, torch.device("cpu"),
        torch.Generator().manual_seed(5), on_snapshot=snapshots.append,
    )

    assert [record["steps"] for record in snapshots] == [1, 2, 4, 6]
    assert materialize_calls == [6]
    assert len({record["device_values"].data_ptr() for record in snapshots}) == len(snapshots)
    for record in snapshots:
        assert set(record) == {"schema", "steps", "total_steps", "samples", "device_values"}
        assert type(record["steps"]) is int
        assert type(record["total_steps"]) is int
        assert type(record["samples"]) is int
        assert isinstance(record["device_values"], torch.Tensor)
        assert record["device_values"].dtype == torch.float64
        assert record["device_values"].ndim == 1

    progress = materialize_learner_progress(snapshots[-1])
    assert progress["schema"] == train._PROGRESS_SCHEMA
    assert progress["steps"] == 6
    assert progress["metrics"] == pytest.approx(metrics, rel=0, abs=1e-12)
    json.dumps(progress)


def test_materialize_rejects_observed_nonfinite_values():
    config = TrainConfig(width=8, epochs=1, batch_size=5)
    examples = _examples("ppo")
    model = _initial_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    snapshots = []
    update_model(
        model, optimizer, examples, config, torch.device("cpu"),
        torch.Generator().manual_seed(2), on_snapshot=snapshots.append,
    )
    snapshot = snapshots[-1]

    for index, match in ((3, "nonfinite training loss"), (4, "nonfinite training gradient")):
        bad = {**snapshot, "device_values": snapshot["device_values"].clone()}
        bad["device_values"][index] = 1.0
        with pytest.raises(FloatingPointError, match=match):
            materialize_learner_progress(bad)

    bad = {**snapshot, "device_values": snapshot["device_values"].clone()}
    bad["device_values"][0] = float("nan")
    with pytest.raises(FloatingPointError, match="nonfinite accumulated training metric"):
        materialize_learner_progress(bad)


def test_snapshot_progress_resume_matches_continuous_accumulation(tmp_path):
    config = TrainConfig(
        width=8, epochs=2, batch_size=2,
        checkpoint_every_steps=3, checkpoint_every_seconds=1000.0,
    )
    examples = _examples("ppo")
    device = torch.device("cpu")

    continuous = _initial_model()
    continuous_optimizer = torch.optim.AdamW(continuous.parameters(), lr=config.learning_rate)
    continuous_metrics = update_model(
        continuous, continuous_optimizer, examples, config, device,
        torch.Generator().manual_seed(7), on_snapshot=lambda record: None,
    )

    interrupted = _initial_model()
    interrupted_optimizer = torch.optim.AdamW(interrupted.parameters(), lr=config.learning_rate)
    checkpoint_path = tmp_path / "snapshot-learner.pt"

    class Interrupted(Exception):
        pass

    def interrupt(snapshot):
        if snapshot["steps"] == 3:
            progress = materialize_learner_progress(snapshot)
            save_checkpoint(
                checkpoint_path, interrupted, interrupted_optimizer, config, 0,
                round_info={"phase": "learner", "progress": progress},
            )
            raise Interrupted

    with pytest.raises(Interrupted):
        update_model(
            interrupted, interrupted_optimizer, examples, config, device,
            torch.Generator().manual_seed(7), on_snapshot=interrupt,
        )

    snapshot = load_checkpoint(checkpoint_path, device)
    restored_progress = snapshot["round_info"]["progress"]
    assert restored_progress["schema"] == train._PROGRESS_SCHEMA
    assert restored_progress["steps"] == 3
    restored = _initial_model()
    restored.load_state_dict(snapshot["model"])
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=config.learning_rate)
    restored_optimizer.load_state_dict(snapshot["optimizer"])

    resumed_metrics = update_model(
        restored, restored_optimizer, examples, config, device,
        torch.Generator().manual_seed(7), progress=restored_progress,
    )
    assert resumed_metrics == pytest.approx(continuous_metrics, rel=0, abs=1e-12)
    _assert_optimizer_equal(continuous_optimizer, restored_optimizer)
    for expected, actual in zip(continuous.parameters(), restored.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_nonfinite_detection_respects_device_stage_boundary():
    config = TrainConfig(
        width=8, epochs=1, batch_size=2,
        checkpoint_every_steps=1, checkpoint_every_seconds=1000.0,
    )
    examples = _examples("ppo")
    examples[0].value_target = float("nan")
    if not torch.cuda.is_available():
        device = torch.device("cpu")
        model = _initial_model()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        snapshots = []
        with pytest.raises(FloatingPointError, match="nonfinite training loss"):
            update_model(
                model, optimizer, examples, config, device,
                torch.Generator().manual_seed(2), on_snapshot=snapshots.append,
            )
        assert [record["steps"] for record in snapshots] == [1]
        assert all(record["device_values"].device == device for record in snapshots)
        assert optimizer.state_dict()["state"]
        return

    device = torch.device("cuda")
    model = _initial_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    snapshots = []

    with pytest.raises(FloatingPointError, match="nonfinite training loss"):
        update_model(
            model, optimizer, examples, config, device,
            torch.Generator().manual_seed(2), on_snapshot=snapshots.append,
        )

    assert [record["steps"] for record in snapshots] == [1, 2, 3]
    assert all(record["device_values"].device.type == device.type for record in snapshots)
    with pytest.raises(FloatingPointError, match="nonfinite training loss"):
        materialize_learner_progress(snapshots[-1])


def test_completed_progress_returns_metrics_without_updating():
    config = TrainConfig(width=8, epochs=1, batch_size=2)
    examples = _examples("ppo")
    device = torch.device("cpu")
    model = _initial_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    snapshots = []
    metrics = update_model(
        model, optimizer, examples, config, device,
        torch.Generator().manual_seed(3), on_progress=snapshots.append,
    )

    completed = _initial_model()
    completed_optimizer = torch.optim.AdamW(completed.parameters(), lr=config.learning_rate)
    before = [parameter.detach().clone() for parameter in completed.parameters()]
    callbacks = []
    resumed = update_model(
        completed, completed_optimizer, examples, config, device,
        torch.Generator().manual_seed(3), progress=deepcopy(snapshots[-1]),
        on_progress=callbacks.append,
    )

    assert resumed == pytest.approx(metrics, rel=0, abs=1e-12)
    assert callbacks == []
    assert completed_optimizer.state_dict()["state"] == {}
    for old, new in zip(before, completed.parameters(), strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_nonfinite_loss_is_rejected_before_any_checkpoint(tmp_path):
    config = TrainConfig(width=8, epochs=1, batch_size=5)
    examples = _examples("ppo")
    examples[0].value_target = float("nan")
    model = _initial_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    checkpoint_path = tmp_path / "checkpoint.pt"
    callbacks = []

    def save_on_progress(record):
        callbacks.append(record)
        save_checkpoint(checkpoint_path, model, optimizer, config, 0, round_info={"progress": record})

    with pytest.raises(FloatingPointError, match="nonfinite training loss"):
        update_model(
            model, optimizer, examples, config, torch.device("cpu"),
            torch.Generator().manual_seed(2), on_progress=save_on_progress,
        )

    assert callbacks == []
    assert not checkpoint_path.exists()
    assert optimizer.state_dict()["state"] == {}
    for old, new in zip(before, model.parameters(), strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_nonfinite_gradient_is_rejected_before_optimizer_step(tmp_path, monkeypatch):
    config = TrainConfig(width=8, epochs=1, batch_size=5)
    examples = _examples("ppo")
    model = _initial_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    checkpoint_path = tmp_path / "checkpoint.pt"
    callbacks = []

    def nonfinite_norm(*args, **kwargs):
        return torch.tensor(float("inf"))

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", nonfinite_norm)

    def save_on_progress(record):
        callbacks.append(record)
        save_checkpoint(checkpoint_path, model, optimizer, config, 0, round_info={"progress": record})

    with pytest.raises(FloatingPointError, match="nonfinite training gradient"):
        update_model(
            model, optimizer, examples, config, torch.device("cpu"),
            torch.Generator().manual_seed(2), on_progress=save_on_progress,
        )

    assert callbacks == []
    assert not checkpoint_path.exists()
    assert optimizer.state_dict()["state"] == {}
    for old, new in zip(before, model.parameters(), strict=True):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_cli_help_lists_checkpoint_interval_options(capsys):
    assert TrainConfig().checkpoint_every_steps == 16
    assert TrainConfig().checkpoint_every_seconds == pytest.approx(30.0)
    with pytest.raises(SystemExit) as error:
        train.main(["--help"])
    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--checkpoint-every-steps" in help_text
    assert "--checkpoint-every-seconds" in help_text
