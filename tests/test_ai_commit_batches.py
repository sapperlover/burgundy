import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from burgundy.ai import run_files
from burgundy.ai.run_files import (
    BATCH_SCHEMA_VERSION,
    BatchCommitter,
    append_jsonl,
    atomic_json,
    read_batch,
    read_committed_batches,
)


KIND = "selfplay-games"


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _batch_document(records: list[tuple[int, dict]], *, kind: str = KIND) -> dict:
    entries = [{"index": index, "record": record} for index, record in records]
    content = {"schema": BATCH_SCHEMA_VERSION, "kind": kind, "records": entries}
    return {
        **content,
        "content_sha256": hashlib.sha256(_canonical(content).encode("utf-8")).hexdigest(),
    }


def _published(directory: Path) -> list[Path]:
    return sorted(directory.glob("batch-*.json"))


def test_first_record_is_immediate_then_count_groups(tmp_path):
    writer = BatchCommitter(tmp_path, kind=KIND, count=3, seconds=3600)
    writer.flush()
    assert not _published(tmp_path)

    writer.add(0, {"value": 0})
    assert [path.name for path in _published(tmp_path)] == ["batch-000000000.json"]
    assert read_batch(_published(tmp_path)[0], kind=KIND) == {0: {"value": 0}}

    writer.add(1, {"value": 1})
    writer.add(2, {"value": 2})
    assert len(_published(tmp_path)) == 1
    writer.add(3, {"value": 3})
    assert len(_published(tmp_path)) == 2
    writer.add(4, {"value": 4})
    writer.flush()

    assert [path.name for path in _published(tmp_path)] == [
        "batch-000000000.json", "batch-000000001.json", "batch-000000002.json",
    ]
    assert read_committed_batches(tmp_path, kind=KIND) == {
        index: {"value": index} for index in range(5)
    }


def test_seconds_trigger_at_add_boundary_and_new_committer_continues(tmp_path):
    writer = BatchCommitter(tmp_path, kind=KIND, count=100, seconds=0)
    writer.add(0, {"value": 0})
    writer.add(1, {"value": 1})
    assert [path.name for path in _published(tmp_path)] == [
        "batch-000000000.json", "batch-000000001.json",
    ]

    resumed = BatchCommitter(tmp_path, kind=KIND, count=100, seconds=100)
    resumed.add(2, {"value": 2})
    assert [path.name for path in _published(tmp_path)][-1] == "batch-000000002.json"
    assert read_committed_batches(tmp_path, kind=KIND) == {
        0: {"value": 0}, 1: {"value": 1}, 2: {"value": 2},
    }


def test_committer_rejects_duplicate_index_and_bad_records(tmp_path):
    writer = BatchCommitter(tmp_path, kind=KIND, count=8, seconds=3600)
    writer.add(0, {"value": 0})
    writer.add(1, {"value": 1})

    with pytest.raises(ValueError, match="duplicate"):
        writer.add(0, {"value": 0})
    with pytest.raises(ValueError, match="duplicate"):
        writer.add(1, {"value": 1})
    with pytest.raises(ValueError, match="nonnegative"):
        writer.add(-1, {"value": -1})
    with pytest.raises(TypeError, match="dict"):
        writer.add(2, ["not", "a", "record"])
    with pytest.raises(ValueError):
        writer.add(2, {"value": float("nan")})

    writer.add(2, {"value": 2})
    writer.flush()
    assert read_committed_batches(tmp_path, kind=KIND) == {
        0: {"value": 0}, 1: {"value": 1}, 2: {"value": 2},
    }


def test_committer_snapshots_records_and_each_batch_syncs_data_and_directory(
    tmp_path, monkeypatch,
):
    writer = BatchCommitter(tmp_path, kind=KIND)
    record = {"value": 1}
    writer.add(0, record)
    record["value"] = 99
    assert read_committed_batches(tmp_path, kind=KIND) == {0: {"value": 1}}

    calls = []
    real_fsync = run_files.os.fsync

    def recording_fsync(descriptor):
        calls.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(run_files.os, "fsync", recording_fsync)
    writer.add(1, {"value": 2})
    writer.flush()
    assert len(calls) == 2

    calls.clear()
    append_jsonl(tmp_path / "metrics.jsonl", {"event": "one"}, sync=False)
    assert calls == []
    append_jsonl(tmp_path / "metrics.jsonl", {"event": "two"})
    assert len(calls) == 1


def test_directory_fsync_failure_is_not_swallowed(tmp_path, monkeypatch):
    writer = BatchCommitter(tmp_path, kind=KIND)
    calls = 0
    real_fsync = run_files.os.fsync

    def failing_fsync(descriptor):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("directory sync failed")
        real_fsync(descriptor)

    monkeypatch.setattr(run_files.os, "fsync", failing_fsync)
    with pytest.raises(OSError, match="directory sync failed"):
        writer.add(0, {"value": 0})


def test_read_batch_rejects_identity_tampering_and_wrong_filename(tmp_path):
    path = tmp_path / "batch-000000000.json"
    atomic_json(path, _batch_document([(0, {"value": 1})]))
    assert read_batch(path, kind=KIND) == {0: {"value": 1}}

    with pytest.raises(ValueError, match="kind"):
        read_batch(path, kind="other-kind")

    document = _batch_document([(0, {"value": 1})])
    document["schema"] = BATCH_SCHEMA_VERSION + 1
    atomic_json(path, document)
    with pytest.raises(ValueError, match="schema"):
        read_batch(path, kind=KIND)

    document = _batch_document([(0, {"value": 1})])
    document["records"][0]["record"]["value"] = 2
    atomic_json(path, document)
    with pytest.raises(ValueError, match="content_sha256"):
        read_batch(path, kind=KIND)

    atomic_json(path, _batch_document([(0, {"value": 1})]))
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="canonical"):
        read_batch(path, kind=KIND)

    wrong = tmp_path / "batch-00000000.json"
    atomic_json(wrong, _batch_document([(0, {"value": 1})]))
    with pytest.raises(ValueError, match="filename"):
        read_batch(wrong, kind=KIND)


def test_read_batch_rejects_duplicate_index_even_with_valid_hash(tmp_path):
    path = tmp_path / "batch-000000000.json"
    atomic_json(path, _batch_document([(3, {"value": 1}), (3, {"value": 2})]))
    with pytest.raises(ValueError, match="duplicate"):
        read_batch(path, kind=KIND)


def test_read_committed_batches_rejects_cross_file_duplicates(tmp_path):
    atomic_json(tmp_path / "batch-000000000.json", _batch_document([(0, {"value": 0})]))
    atomic_json(tmp_path / "batch-000000001.json", _batch_document([(0, {"value": 1})]))
    with pytest.raises(ValueError, match="duplicate"):
        read_committed_batches(tmp_path, kind=KIND)


def test_read_committed_batches_ignores_unrenamed_temps_and_rejects_bad_published(
    tmp_path,
):
    (tmp_path / ".batch-000000000.json.incomplete.tmp").write_text("partial", encoding="utf-8")
    (tmp_path / "batch-000000000.json.incomplete.tmp").write_text("partial", encoding="utf-8")
    assert read_committed_batches(tmp_path, kind=KIND) == {}

    atomic_json(tmp_path / "batch-000000000.json", _batch_document([(0, {"value": 0})]))
    assert read_committed_batches(tmp_path, kind=KIND) == {0: {"value": 0}}

    bad = deepcopy(_batch_document([(1, {"value": 1})]))
    bad["records"][0]["record"]["value"] = 2
    atomic_json(tmp_path / "batch-000000001.json", bad)
    with pytest.raises(ValueError, match="content_sha256"):
        read_committed_batches(tmp_path, kind=KIND)


def test_read_committed_batches_rejects_bad_published_filename(tmp_path):
    atomic_json(tmp_path / "batch-00000000.json", _batch_document([(0, {"value": 0})]))
    with pytest.raises(ValueError, match="filename"):
        read_committed_batches(tmp_path, kind=KIND)


def test_missing_middle_batch_is_reported(tmp_path):
    writer = BatchCommitter(tmp_path, kind=KIND, count=1)
    for index in range(3):
        writer.add(index, {"value": index})
    (tmp_path / "batch-000000001.json").unlink()
    with pytest.raises(ValueError, match="missing sequence 1"):
        read_committed_batches(tmp_path, kind=KIND)
