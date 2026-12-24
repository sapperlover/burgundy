import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time

import pytest

from burgundy.ai.run_files import (
    append_jsonl,
    read_committed_batches,
    run_lock,
)
from burgundy.ai.writer import (
    AsyncBatchCommitter,
    BackgroundWriter,
    wait_for_writer,
)


KIND = "async-writer-games"


class _RecordingHandler:
    def __init__(self, path: Path, delay: float) -> None:
        self.path = Path(path)
        self.delay = delay

    def submit(self, job):
        if self.delay:
            time.sleep(self.delay)
        append_jsonl(
            self.path,
            {"event": "job", "job": job, "pid": os.getpid()},
            sync=False,
        )

    def finish(self):
        append_jsonl(
            self.path,
            {"event": "finish", "pid": os.getpid()},
            sync=False,
        )


class _FailingHandler:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def submit(self, job):
        raise ValueError("intentional worker failure " + "x" * 32768)

    def finish(self):
        append_jsonl(self.path, {"event": "finish"}, sync=False)


class _BrokenHandler:
    def __init__(self) -> None:
        raise ValueError("intentional factory failure")


def _prepare(record):
    return {
        "value": record["value"] * 2,
        "prepared_pid": os.getpid(),
    }


def _prepare_while_marker(record):
    marker = Path(record["marker"])
    marker.write_text(str(os.getpid()), encoding="utf-8")
    time.sleep(0.4)
    return {"value": record["value"]}


def _crash_parent(directory: Path, marker: Path) -> None:
    writer = AsyncBatchCommitter(
        directory,
        kind=KIND,
        count=1,
        seconds=3600,
        max_pending=4,
        prepare=_prepare_while_marker,
    )
    try:
        for index in range(1000):
            writer.add(index, {"value": index, "marker": str(marker)})
        time.sleep(60)
    finally:
        writer.abort()


@pytest.fixture
def writer_directory():
    base = Path("/dev/shm/burgundy-async-writer")
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="case-", dir=base))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def _wait_until(predicate, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition did not become true in time")
        time.sleep(0.02)


def test_background_writer_uses_child_and_submit_does_not_wait(writer_directory):
    events_path = writer_directory / "events.jsonl"
    writer = BackgroundWriter(
        _RecordingHandler,
        (events_path, 0.4),
        directory=writer_directory,
        max_pending=4,
    )
    try:
        assert writer.pid != os.getpid()
        started = time.monotonic()
        for job in range(4):
            writer.submit(job)
        assert time.monotonic() - started < 0.7
    finally:
        writer.close()

    events = _events(events_path)
    child_pids = {event["pid"] for event in events}
    assert child_pids == {writer.pid}
    assert [event["job"] for event in events if event["event"] == "job"] == [
        0, 1, 2, 3,
    ]
    assert events[-1]["event"] == "finish"


def test_worker_exception_is_propagated_with_reason(writer_directory):
    writer = BackgroundWriter(
        _FailingHandler,
        (writer_directory / "events.jsonl",),
        directory=writer_directory,
    )
    writer.submit(0)
    with pytest.raises(RuntimeError, match="intentional worker failure"):
        writer.close()


def test_missing_queue_delivery_does_not_report_completion(writer_directory):
    writer = BackgroundWriter(
        _RecordingHandler, (writer_directory / "events.jsonl", 0), directory=writer_directory,
    )
    writer.submit(lambda: None)  # The multiprocessing feeder cannot serialize this.
    with pytest.raises(RuntimeError, match="handled 0 of 1 submitted jobs"):
        writer.close()


def test_startup_exception_is_propagated_and_releases_writer_lock(writer_directory):
    with pytest.raises(RuntimeError, match="intentional factory failure"):
        BackgroundWriter(_BrokenHandler, directory=writer_directory)
    wait_for_writer(writer_directory)

    with pytest.raises(Exception):
        BackgroundWriter(lambda: _BrokenHandler(), directory=writer_directory)
    wait_for_writer(writer_directory)


def test_abort_drains_queued_jobs_without_finish(writer_directory):
    events_path = writer_directory / "events.jsonl"
    writer = BackgroundWriter(
        _RecordingHandler,
        (events_path, 0.05),
        directory=writer_directory,
        max_pending=8,
    )
    try:
        for job in range(5):
            writer.submit(job)
    finally:
        writer.abort()

    events = _events(events_path)
    assert sorted(event["job"] for event in events if event["event"] == "job") == list(range(5))
    assert all(event["event"] != "finish" for event in events)


def test_async_batch_committer_prepares_in_child_and_flushes_tail(writer_directory):
    writer = AsyncBatchCommitter(
        writer_directory,
        kind=KIND,
        count=2,
        seconds=3600,
        prepare=_prepare,
    )
    for index in range(4):
        writer.add(index, {"value": index})
    writer.close()

    records = read_committed_batches(writer_directory, kind=KIND)
    assert set(records) == set(range(4))
    assert records[0] == {"value": 0, "prepared_pid": records[0]["prepared_pid"]}
    assert records[3] == {"value": 6, "prepared_pid": records[3]["prepared_pid"]}
    assert all(record["prepared_pid"] != os.getpid() for record in records.values())
    assert len(list(writer_directory.glob("batch-*.json"))) == 3


def test_writer_lock_is_separate_from_run_lock(writer_directory):
    events_path = writer_directory / "events.jsonl"
    with run_lock(writer_directory):
        writer = BackgroundWriter(
            _RecordingHandler,
            (events_path, 0.0),
            directory=writer_directory,
        )
        writer.submit(0)
        writer.close()
    wait_for_writer(writer_directory)


def test_sigkilled_parent_leaves_no_writer_race_and_valid_batches(writer_directory):
    marker = writer_directory / "child-active"
    context = multiprocessing.get_context("spawn")
    parent = context.Process(target=_crash_parent, args=(writer_directory, marker))
    parent.start()
    try:
        _wait_until(marker.exists)
        child_pid = int(marker.read_text(encoding="utf-8"))
        assert child_pid != parent.pid
        os.kill(parent.pid, signal.SIGKILL)
        parent.join(5)
        assert not parent.is_alive()

        started = time.monotonic()
        wait_for_writer(writer_directory)
        assert time.monotonic() - started < 5

        before = read_committed_batches(writer_directory, kind=KIND)
        with AsyncBatchCommitter(
            writer_directory,
            kind=KIND,
            count=1,
            seconds=3600,
        ) as resumed:
            resumed.add(1000, {"value": 1000})
        after = read_committed_batches(writer_directory, kind=KIND)
        assert set(before) <= set(after)
        assert after[1000] == {"value": 1000}
    finally:
        if parent.is_alive():
            parent.kill()
            parent.join(5)
