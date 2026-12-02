"""Small, crash-safe primitives for local self-play run files."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - the research runs use Linux
    fcntl = None


def _json_text(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def atomic_json(path: Path, value: Any) -> None:
    """Replace ``path`` with canonical JSON, never exposing a partial file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(_json_text(value))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    finally:
        temporary_path.unlink(missing_ok=True)


def read_json(path: Path) -> Any:
    """Read strict JSON, rejecting non-standard NaN and infinity constants."""

    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant: {value}")

    def finite_float(value: str) -> float:
        number = float(value)
        if number == float("inf") or number == float("-inf"):
            raise ValueError(f"JSON number is outside the finite float range: {value}")
        return number

    return json.loads(
        Path(path).read_text(encoding="utf-8"),
        parse_constant=reject_constant,
        parse_float=finite_float,
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_jsonl(path: Path, value: Any) -> None:
    """Append one canonical JSON line using a single append-mode descriptor."""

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
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def run_lock(directory: Path) -> Iterator[None]:
    """Hold a non-blocking per-directory run lock for the context lifetime."""

    if fcntl is None:  # pragma: no cover - supported runs are on Linux
        raise RuntimeError("run_lock requires fcntl on this platform")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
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
    "append_jsonl", "atomic_json", "derive_seed", "file_sha256", "read_json", "run_lock",
]
