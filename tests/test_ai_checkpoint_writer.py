from __future__ import annotations

import hashlib
import json
from math import isfinite
from pathlib import Path
import pickle
from threading import current_thread
import time

import pytest

torch = pytest.importorskip("torch")

from burgundy.ai import checkpoint_writer
from burgundy.ai.run_files import read_json
from burgundy.ai.train import TrainConfig, load_checkpoint, materialize_learner_progress


def _materialize(raw: dict) -> dict:
    if raw.get("device_error"):
        raise FloatingPointError("device reported a nonfinite learner value")
    values = raw["device_values"]
    assert isinstance(values, torch.Tensor)
    numbers = [float(value) for value in values.reshape(-1).tolist()]
    if not all(isfinite(value) for value in numbers):
        raise FloatingPointError("nonfinite learner progress metric")
    return {
        "schema": raw["schema"],
        "steps": raw["steps"],
        "total_steps": raw["total_steps"],
        "samples": raw["samples"],
        "metrics": {"policy_loss": numbers[0]},
        "metric_sums": {"policy_loss": numbers[0] * raw["samples"]},
    }


class _FakeBackgroundWriter:
    instances: list["_FakeBackgroundWriter"] = []

    def __init__(self, factory, args=(), *, directory: Path, max_pending: int = 8):
        self.directory = directory
        self.max_pending = max_pending
        self.worker = factory(*args)
        self.jobs: list[dict] = []
        self.closed = False
        self.aborted = False
        self.fail_after: int | None = None
        self.instances.append(self)

    def submit(self, job: dict) -> None:
        if self.fail_after is not None and len(self.jobs) >= self.fail_after:
            raise RuntimeError("simulated writer failure")
        pickle.dumps(job)
        self.jobs.append(job)
        self.worker.submit(job)

    def close(self) -> None:
        self.closed = True
        self.worker.finish()

    def abort(self) -> None:
        self.aborted = True


@pytest.fixture(autouse=True)
def fake_dependencies(monkeypatch):
    _FakeBackgroundWriter.instances.clear()
    monkeypatch.setattr(checkpoint_writer, "BackgroundWriter", _FakeBackgroundWriter)
    monkeypatch.setattr(checkpoint_writer, "materialize_learner_progress", _materialize)


def _snapshot(steps: int, value: float, *, device_error: bool = False) -> dict:
    return {
        "schema": "burgundy-learner-progress-raw-v1",
        "steps": steps,
        "total_steps": 2,
        "samples": steps * 3,
        "device_values": torch.tensor([value, 2.0, 3.0]),
        "device_error": device_error,
    }


def _real_snapshot(steps: int, *, loss_bad: bool = False) -> dict:
    return {
        "schema": "burgundy-learner-snapshot-v1",
        "steps": steps,
        "total_steps": 2,
        "samples": steps * 3,
        "device_values": torch.tensor(
            [0.3, 0.4, 0.5, float(loss_bad), 0.0, 3.0], dtype=torch.float64,
        ),
    }


def _clone_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: _clone_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clone_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_state(item) for item in value)
    return value


def _assert_state_equal(actual, expected) -> None:
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            _assert_state_equal(left, right)
    else:
        assert actual == expected


def _wait_for(path: Path, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if time.monotonic() >= deadline:
            raise AssertionError(f"timed out waiting for {path}")
        time.sleep(0.01)


def _make_model():
    torch.manual_seed(17)
    model = torch.nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    model(torch.ones(2)).sum().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return model, optimizer


def test_cpu_snapshots_are_frozen_before_later_training_mutation(tmp_path, monkeypatch):
    model, optimizer = _make_model()
    config = TrainConfig(width=2)
    identity = {"parent_sha256": "a" * 64, "dataset_sha256": "b" * 64}
    caller = current_thread()
    encode = checkpoint_writer._encode_tensor

    def background_encode(tensor):
        assert current_thread() is not caller
        return encode(tensor)

    monkeypatch.setattr(checkpoint_writer, "_encode_tensor", background_encode)
    writer = checkpoint_writer.CheckpointWriter(tmp_path, active_slot=1)

    first_model = _clone_state(model.state_dict())
    first_optimizer = _clone_state(optimizer.state_dict())
    writer.submit_progress(model, optimizer, config, 0, identity, _snapshot(1, 0.25))

    with torch.no_grad():
        model.weight.add_(10.0)
    for state in optimizer.state.values():
        for name, value in state.items():
            if isinstance(value, torch.Tensor):
                value.fill_(7.0)

    second_model = _clone_state(model.state_dict())
    second_optimizer = _clone_state(optimizer.state_dict())
    writer.submit_progress(model, optimizer, config, 0, identity, _snapshot(2, 0.5))
    writer.close()

    fake = _FakeBackgroundWriter.instances[-1]
    assert fake.max_pending == 2
    assert fake.closed
    marker = read_json(tmp_path / "learner-progress.json")
    assert marker["slot"] == 1
    assert marker["steps"] == 2

    first_path = tmp_path / "learner-0.pt"
    second_path = tmp_path / "learner-1.pt"
    first = load_checkpoint(first_path, torch.device("cpu"))
    second = load_checkpoint(second_path, torch.device("cpu"))
    assert first["round_info"]["progress"]["steps"] == 1
    assert second["round_info"]["progress"]["steps"] == 2
    _assert_state_equal(first["model"], first_model)
    _assert_state_equal(first["optimizer"], first_optimizer)
    _assert_state_equal(second["model"], second_model)
    _assert_state_equal(second["optimizer"], second_optimizer)
    assert marker["checkpoint_sha256"] == hashlib.sha256(second_path.read_bytes()).hexdigest()


def test_invalid_progress_is_not_published_and_preserves_active_checkpoint(tmp_path):
    model, optimizer = _make_model()
    config = TrainConfig(width=2)
    identity = {"parent_sha256": "a" * 64}
    writer = checkpoint_writer.CheckpointWriter(tmp_path, active_slot=1)
    writer.submit_progress(model, optimizer, config, 0, identity, _snapshot(1, 0.25))

    marker_path = tmp_path / "learner-progress.json"
    _wait_for(marker_path)
    before_marker = marker_path.read_bytes()
    before_checkpoint = (tmp_path / "learner-0.pt").read_bytes()

    writer.submit_progress(
        model, optimizer, config, 0, identity,
        _snapshot(2, 0.5, device_error=True),
    )
    with pytest.raises(FloatingPointError, match="device reported"):
        writer.close()

    assert marker_path.read_bytes() == before_marker
    assert (tmp_path / "learner-0.pt").read_bytes() == before_checkpoint
    assert not (tmp_path / "learner-1.pt").exists()
    assert read_json(marker_path)["steps"] == 1


def test_writer_failure_is_raised_and_previous_rotation_stays_active(tmp_path):
    model, optimizer = _make_model()
    config = TrainConfig(width=2)
    identity = {"parent_sha256": "a" * 64}
    writer = checkpoint_writer.CheckpointWriter(tmp_path, active_slot=1)
    fake = _FakeBackgroundWriter.instances[-1]
    fake.fail_after = 1

    writer.submit_progress(model, optimizer, config, 0, identity, _snapshot(1, 0.25))
    marker_path = tmp_path / "learner-progress.json"
    _wait_for(marker_path)
    before = marker_path.read_bytes()

    writer.submit_progress(model, optimizer, config, 0, identity, _snapshot(2, 0.5))
    with pytest.raises(RuntimeError, match="simulated writer failure"):
        writer.close()

    assert marker_path.read_bytes() == before
    assert read_json(marker_path)["slot"] == 0
    assert not (tmp_path / "learner-1.pt").exists()


def test_nonfinite_model_state_is_rejected_before_publication(tmp_path):
    model, optimizer = _make_model()
    with torch.no_grad():
        model.weight.fill_(float("inf"))
    writer = checkpoint_writer.CheckpointWriter(tmp_path, active_slot=1)
    writer.submit_progress(
        model, optimizer, TrainConfig(width=2), 0,
        {"parent_sha256": "a" * 64}, _snapshot(1, 0.25),
    )

    with pytest.raises(FloatingPointError, match="nonfinite model state"):
        writer.close()
    assert not (tmp_path / "learner-0.pt").exists()
    assert not (tmp_path / "learner-progress.json").exists()


def test_final_checkpoint_and_marker_keep_the_training_envelope(tmp_path):
    model, optimizer = _make_model()
    path = tmp_path / "round.pt"
    marker = tmp_path / "learner-complete.json"
    info = {"parent_sha256": "c" * 64, "learner": {"steps_resumed": 2}}
    writer = checkpoint_writer.CheckpointWriter(tmp_path)
    writer.submit_final(
        path, model, optimizer, TrainConfig(width=2), 3, info, marker=marker,
    )
    writer.close()

    checkpoint = load_checkpoint(path, torch.device("cpu"))
    assert checkpoint["completed_iterations"] == 3
    assert checkpoint["round_info"] == info
    published = json.loads(marker.read_text(encoding="utf-8"))
    assert published == {
        "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def test_real_child_process_persists_then_rejects_invalid_progress(tmp_path, monkeypatch):
    from burgundy.ai.writer import BackgroundWriter as RealBackgroundWriter

    monkeypatch.setattr(checkpoint_writer, "BackgroundWriter", RealBackgroundWriter)
    monkeypatch.setattr(
        checkpoint_writer, "materialize_learner_progress", materialize_learner_progress,
    )
    model, optimizer = _make_model()
    config = TrainConfig(width=2)
    identity = {"parent_sha256": "a" * 64}
    writer = checkpoint_writer.CheckpointWriter(tmp_path, active_slot=1)
    writer.submit_progress(model, optimizer, config, 0, identity, _real_snapshot(1))

    marker_path = tmp_path / "learner-progress.json"
    _wait_for(marker_path)
    before_marker = marker_path.read_bytes()
    before_checkpoint = (tmp_path / "learner-0.pt").read_bytes()
    saved = load_checkpoint(tmp_path / "learner-0.pt", torch.device("cpu"))
    assert saved["round_info"]["progress"]["steps"] == 1

    writer.submit_progress(
        model, optimizer, config, 0, identity, _real_snapshot(2, loss_bad=True),
    )
    with pytest.raises(RuntimeError, match="nonfinite training loss"):
        writer.close()

    assert marker_path.read_bytes() == before_marker
    assert (tmp_path / "learner-0.pt").read_bytes() == before_checkpoint
    assert not (tmp_path / "learner-1.pt").exists()
