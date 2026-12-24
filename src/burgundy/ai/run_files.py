"""Small, crash-safe primitives for local self-play run files."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - the research runs use Linux
    fcntl = None


BATCH_SCHEMA_VERSION = 1
_BATCH_FILE_PATTERN = re.compile(r"batch-([0-9]{9})\.json\Z")
_BATCH_FIELDS = frozenset({"schema", "kind", "records", "content_sha256"})
_BATCH_ENTRY_FIELDS = frozenset({"index", "record"})
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


def _json_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def create_durable_directory(directory: Path) -> None:
    """Persist new directory entries before publishing a checkpoint within them."""
    missing = []
    current = directory
    while not current.is_dir():
        if current.exists() or current == current.parent:
            raise NotADirectoryError(current)
        missing.append(current)
        current = current.parent
    for path in reversed(missing):
        path.mkdir(exist_ok=True)
        sync_directory(path.parent)


def atomic_json(path: Path, value: Any) -> None:
    """Replace ``path`` with canonical JSON, never exposing a partial file."""
    _atomic_json_text(path, _json_text(value))


def _atomic_json_text(path: Path, text: str) -> None:
    path = Path(path)
    create_durable_directory(path.parent)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        sync_directory(path.parent)
    finally:
        temporary_path.unlink(missing_ok=True)


def _loads_json(text: str) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    def finite_float(value: str) -> float:
        number = float(value)
        if number == float("inf") or number == float("-inf"):
            raise ValueError(f"JSON number is outside the finite float range: {value}")
        return number

    return json.loads(
        text,
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def read_json(path: Path) -> Any:
    """Read strict JSON, rejecting non-standard NaN and infinity constants."""

    return _loads_json(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_jsonl(path: Path, value: Any, *, sync: bool = True) -> None:
    """Append one canonical JSON line using a single append-mode descriptor.

    Non-recovery metrics may pass ``sync=False`` to avoid an fsync for every
    event. Durable state must keep the default.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (_json_text(value) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o666)
    try:
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            if written <= 0:
                raise OSError("failed to append JSON line")
            view = view[written:]
        if sync:
            os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _batch_error(path: Path, message: str) -> ValueError:
    return ValueError(f"{path}: {message}")


def _batch_sequence(path: Path) -> int:
    match = _BATCH_FILE_PATTERN.fullmatch(path.name)
    if match is None:
        raise _batch_error(path, "batch filename must match batch-XXXXXXXXX.json")
    return int(match.group(1))


def _batch_kind(kind: Any) -> str:
    if not isinstance(kind, str) or not kind:
        raise ValueError("kind must be a non-empty string")
    return kind


def _batch_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _batch_prefix(digest: str) -> str:
    # content_sha256 sorts ahead of all fields in the canonical batch envelope.
    return f'{{"content_sha256":"{digest}",'


def _batch_content(schema: Any, kind: Any, records: Any) -> dict[str, Any]:
    return {"schema": schema, "kind": kind, "records": records}


def batch_paths(directory: Path) -> list[Path]:
    """Discover published batches and reject missing entries inside the sequence."""
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise ValueError(f"{directory}: batch directory is not a directory")
    paths = sorted(
        entry for entry in directory.iterdir()
        if entry.name.startswith("batch-") and not entry.name.endswith(".tmp")
    )
    for expected_index, path in enumerate(paths):
        if not path.is_file() or _batch_sequence(path) != expected_index:
            raise _batch_error(path, f"invalid batch or missing sequence {expected_index}")
    return paths


class BatchCommitter:
    """Commit indexed records in small, atomically published JSON batches.

    The first record is committed immediately. Later records are grouped until
    ``count`` records are pending, ``seconds`` have elapsed at an ``add``
    boundary, or ``flush`` is called.
    """

    def __init__(
        self, directory: Path, *, kind: str, count: int = 8, seconds: float = 20.0,
    ) -> None:
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("count must be a positive integer")
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool):
            raise ValueError("seconds must be a finite nonnegative number")
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be a finite nonnegative number")
        self.directory = Path(directory)
        self.kind = _batch_kind(kind)
        self.count = count
        self.seconds = seconds
        self._next_sequence = len(batch_paths(self.directory))
        self._pending: list[tuple[int, dict[str, Any]]] = []
        self._pending_started: float | None = None
        self._indexes: set[int] = set()
        self._has_committed = False

    def add(self, index: int, record: dict) -> None:
        """Queue one completed record, validating it before any write."""

        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("index must be a nonnegative integer")
        if index in self._indexes:
            raise ValueError(f"duplicate record index: {index}")
        if not isinstance(record, dict):
            raise TypeError("record must be a dict")
        stored = deepcopy(record)
        _json_text(stored)

        if self._pending_started is None:
            self._pending_started = time.monotonic()
        self._pending.append((index, stored))
        self._indexes.add(index)
        if not self._has_committed:
            self.flush()
            return
        if (
            len(self._pending) >= self.count
            or time.monotonic() - self._pending_started >= self.seconds
        ):
            self.flush()

    def flush(self) -> None:
        """Atomically publish all pending records as one batch."""

        if not self._pending:
            return
        records = [
            {"index": index, "record": record} for index, record in self._pending
        ]
        content = _json_text(_batch_content(BATCH_SCHEMA_VERSION, self.kind, records))
        if self._next_sequence > 999_999_999:
            raise ValueError(f"{self.directory}: batch sequence space is exhausted")
        path = self.directory / f"batch-{self._next_sequence:09d}.json"
        _atomic_json_text(path, _batch_prefix(_batch_hash(content)) + content[1:])
        self._pending.clear()
        self._pending_started = None
        self._has_committed = True
        self._next_sequence += 1


def read_batch(path: Path, *, kind: str) -> dict[int, dict]:
    """Read and fully verify one committed batch file."""

    path = Path(path)
    _batch_sequence(path)
    kind = _batch_kind(kind)
    text = path.read_bytes().decode("utf-8")
    document = _loads_json(text)
    if not isinstance(document, dict):
        raise _batch_error(path, "batch must be a JSON object")
    if set(document) != _BATCH_FIELDS:
        raise _batch_error(path, "batch fields do not match schema")
    if (
        not isinstance(document["schema"], int)
        or isinstance(document["schema"], bool)
        or document["schema"] != BATCH_SCHEMA_VERSION
    ):
        raise _batch_error(path, "incompatible batch schema")
    if document["kind"] != kind:
        raise _batch_error(path, "batch kind mismatch")

    stored_hash = document["content_sha256"]
    if not isinstance(stored_hash, str) or _SHA256_PATTERN.fullmatch(stored_hash) is None:
        raise _batch_error(path, "content_sha256 must be a lowercase SHA-256 hex digest")
    prefix = _batch_prefix(stored_hash)
    if not text.startswith(prefix) or not text.endswith("}\n"):
        raise _batch_error(path, "batch JSON is not canonical")
    if _batch_hash("{" + text[len(prefix):-1]) != stored_hash:
        raise _batch_error(path, "content_sha256 mismatch")

    raw_records = document["records"]
    if not isinstance(raw_records, list) or not raw_records:
        raise _batch_error(path, "records must be a non-empty list")
    records: dict[int, dict] = {}
    for position, entry in enumerate(raw_records):
        if not isinstance(entry, dict) or set(entry) != _BATCH_ENTRY_FIELDS:
            raise _batch_error(path, f"record {position} fields do not match schema")
        index = entry["index"]
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise _batch_error(path, f"record {position} index must be a nonnegative integer")
        record = entry["record"]
        if not isinstance(record, dict):
            raise _batch_error(path, f"record {position} must be a JSON object")
        if index in records:
            raise _batch_error(path, f"duplicate record index: {index}")
        records[index] = record
    return records


def read_committed_batches(directory: Path, *, kind: str) -> dict[int, dict]:
    """Verify every published batch in ``directory`` and combine its records."""

    directory = Path(directory)
    kind = _batch_kind(kind)
    records: dict[int, dict] = {}
    for path in batch_paths(directory):
        for index, record in read_batch(path, kind=kind).items():
            if index in records:
                raise _batch_error(path, f"duplicate committed record index: {index}")
            records[index] = record
    return records


@contextmanager
def run_lock(directory: Path) -> Iterator[None]:
    """Hold a non-blocking per-directory run lock for the context lifetime."""

    if fcntl is None:  # pragma: no cover - supported runs are on Linux
        raise RuntimeError("run_lock requires fcntl on this platform")
    directory = Path(directory)
    create_durable_directory(directory)
    lock_path = directory / ".run.lock"
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BlockingIOError(f"run directory is already locked: {directory}") from error
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def derive_seed(base: int, domain: str, *parts: int) -> int:
    """Derive a stable, domain-separated seed in ``[0, 2**63)``."""

    if not isinstance(base, int) or isinstance(base, bool):
        raise TypeError("base must be an integer")
    if not isinstance(domain, str):
        raise TypeError("domain must be a string")
    if any(not isinstance(part, int) or isinstance(part, bool) for part in parts):
        raise TypeError("seed parts must be integers")
    payload = json.dumps(
        [base, domain, *parts],
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    digest = hashlib.sha256(b"burgundy-seed-v1\0" + payload).digest()
    return int.from_bytes(digest[:8], "big") >> 1


__all__ = [
    "BATCH_SCHEMA_VERSION", "BatchCommitter", "append_jsonl", "atomic_json", "batch_paths",
    "create_durable_directory", "derive_seed", "file_sha256", "read_batch",
    "read_committed_batches", "read_json", "run_lock", "sync_directory",
]
