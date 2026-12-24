"""Read-only shared-memory compact batches with bounded ordered prefetching."""

from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import ctypes
from dataclasses import dataclass
import mmap
import multiprocessing as mp
from multiprocessing.connection import wait as wait_connections
import os
import signal
import time
import traceback
from typing import Any

import numpy as np

from .compact_cache import CompactDataset


_DATASET_ARRAYS = (
    "positions",
    "players",
    "actions",
    "candidate_counts",
    "old_values",
    "old_log_probs",
    "advantages",
    "value_targets",
    "policy_weights",
    "root_value_sums",
    "root_visits",
    "simulations",
    "policy_target_offsets",
    "policy_targets_flat",
)

_worker_mapping: mmap.mmap | None = None
_worker_dataset: CompactDataset | None = None


def _align64(value: int) -> int:
    return (value + 63) // 64 * 64


def _anonymous_file(capacity: int) -> int:
    library = ctypes.CDLL(None, use_errno=True)
    create = library.memfd_create
    create.argtypes = (ctypes.c_char_p, ctypes.c_uint)
    create.restype = ctypes.c_int
    descriptor = create(b"burgundy-training-cache", 1)
    if descriptor < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    try:
        os.ftruncate(descriptor, max(int(capacity), 1))
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


class SharedCompactArena:
    """One aligned anonymous memfd holding all arrays of a compact dataset."""

    def __init__(self, dataset: CompactDataset):
        if not isinstance(dataset, CompactDataset):
            raise TypeError("dataset must be a CompactDataset")
        self.algorithm = dataset.algorithm
        self.game_lengths = dataset.game_lengths
        self.layout: dict[str, tuple[int, tuple[int, ...], str]] = {}
        used = 0
        for name in _DATASET_ARRAYS:
            array = getattr(dataset, name)
            if not array.flags.c_contiguous:
                array = np.ascontiguousarray(array)
            if array.nbytes == 0:
                self.layout[name] = (0, tuple(array.shape), array.dtype.str)
                continue
            offset = _align64(used)
            self.layout[name] = (offset, tuple(array.shape), array.dtype.str)
            used = offset + int(array.nbytes)
        self.used_bytes = used
        self.capacity = max(used, 1)
        self.descriptor = _anonymous_file(self.capacity)
        self.fd = self.descriptor
        self.closed = False
        try:
            mapping = mmap.mmap(self.descriptor, self.capacity, access=mmap.ACCESS_WRITE)
            try:
                for name in _DATASET_ARRAYS:
                    array = getattr(dataset, name)
                    offset, shape, _dtype = self.layout[name]
                    if array.nbytes == 0:
                        continue
                    target = np.ndarray(
                        shape, dtype=array.dtype, buffer=mapping, offset=offset,
                    )
                    target[...] = array
                    del target
            finally:
                mapping.close()
        except BaseException:
            self.close()
            raise

    @property
    def path(self) -> str:
        return f"/proc/{os.getpid()}/fd/{self.descriptor}"

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        descriptor = self.descriptor
        self.descriptor = -1
        self.fd = -1
        if descriptor >= 0:
            os.close(descriptor)

    def __enter__(self) -> SharedCompactArena:
        return self

    def __exit__(self, exc_type, exc, trace) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _mapped_dataset(
    arena_path: str,
    capacity: int,
    layout: dict[str, tuple[int, tuple[int, ...], str]],
    algorithm: str,
    game_lengths: tuple[int, ...],
) -> CompactDataset:
    global _worker_mapping, _worker_dataset
    descriptor = os.open(arena_path, os.O_RDONLY)
    try:
        mapping = mmap.mmap(descriptor, capacity, access=mmap.ACCESS_READ)
    finally:
        os.close(descriptor)
    arrays = {}
    for name in _DATASET_ARRAYS:
        offset, shape, dtype = layout[name]
        array = np.ndarray(shape, dtype=np.dtype(dtype), buffer=mapping, offset=offset)
        array.flags.writeable = False
        arrays[name] = array
    dataset = object.__new__(CompactDataset)
    dataset.algorithm = algorithm
    for name in _DATASET_ARRAYS:
        setattr(dataset, name, arrays[name])
    dataset.game_lengths = tuple(int(length) for length in game_lengths)
    _worker_mapping = mapping
    _worker_dataset = dataset
    return dataset


def _serve_worker(
    connection,
    arena_path: str,
    capacity: int,
    layout: dict[str, tuple[int, tuple[int, ...], str]],
    algorithm: str,
    game_lengths: tuple[int, ...],
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    pid = os.getpid()
    with connection:
        try:
            dataset = _mapped_dataset(
                arena_path, capacity, layout, algorithm, game_lengths,
            )
        except BaseException:
            try:
                connection.send((False, None, traceback.format_exc(), pid))
            except OSError:
                pass
            return
        try:
            connection.send((True, "ready", None, pid))
        except OSError:
            return
        while True:
            try:
                indices = connection.recv()
            except (EOFError, OSError):
                return
            if indices is None:
                return
            try:
                batch = dataset.collate_batch(indices)
            except BaseException:
                try:
                    connection.send((False, None, traceback.format_exc(), pid))
                except OSError:
                    pass
                return
            try:
                connection.send((True, batch, None, pid))
            except (BrokenPipeError, EOFError, OSError):
                return
            del batch


def _exchange(process, connection, indices: np.ndarray) -> dict[str, np.ndarray]:
    try:
        connection.send(indices)
        success, payload, detail, pid = connection.recv()
    except (EOFError, OSError) as error:
        if process.exitcode is None:
            process.join(timeout=0.1)
        raise RuntimeError(
            f"compact prefetch worker PID {process.pid} exited unexpectedly "
            f"(exitcode={process.exitcode})"
        ) from error
    if not success:
        raise RuntimeError(f"compact prefetch worker PID {pid} failed:\n{detail}")
    return payload


@dataclass(slots=True)
class _PendingBatch:
    indices: np.ndarray
    future: Future | None = None
    channel: tuple[Any, Any] | None = None


class CompactBatchPrefetcher:
    """Bounded ordered batch collation over an immutable shared compact dataset."""

    def __init__(
        self,
        dataset: CompactDataset,
        *,
        workers: int,
        algorithm: str,
        max_inflight: int | None = None,
    ):
        if not isinstance(dataset, CompactDataset):
            raise TypeError("dataset must be a CompactDataset")
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
            raise ValueError("workers must be a nonnegative integer")
        if algorithm not in ("ppo", "mcts"):
            raise ValueError("algorithm must be 'ppo' or 'mcts'")
        if dataset.algorithm != algorithm:
            raise ValueError("dataset algorithm does not match prefetcher algorithm")
        if max_inflight is None:
            max_inflight = 2 * workers if workers > 0 else 1
        if (
            isinstance(max_inflight, bool)
            or not isinstance(max_inflight, int)
            or max_inflight < 1
        ):
            raise ValueError("max_inflight must be a positive integer")

        self.workers = workers
        self.algorithm = algorithm
        self.max_inflight = max_inflight
        self.closed = False
        self.worker_pids: tuple[int, ...] = ()
        self.pids: tuple[int, ...] = ()
        self.arena: SharedCompactArena | None = None
        self.dataset: CompactDataset | None = dataset if workers == 0 else None
        self._pending: deque[_PendingBatch] = deque()
        self._queued: deque[_PendingBatch] = deque()
        self._channels: list[tuple[Any, Any]] = []
        self._idle: deque[tuple[Any, Any]] = deque()
        self._executor: ThreadPoolExecutor | None = None

        if workers == 0:
            return

        self.arena = SharedCompactArena(dataset)
        context = mp.get_context("spawn")
        try:
            self._executor = ThreadPoolExecutor(max_workers=workers)
            for index in range(workers):
                parent, child = context.Pipe(duplex=True)
                process = context.Process(
                    name=f"burgundy-prefetch-{index + 1}",
                    target=_serve_worker,
                    args=(
                        child,
                        self.arena.path,
                        self.arena.capacity,
                        self.arena.layout,
                        algorithm,
                        dataset.game_lengths,
                    ),
                    daemon=True,
                )
                try:
                    process.start()
                except BaseException:
                    parent.close()
                    raise
                finally:
                    child.close()
                self._channels.append((process, parent))
            self.worker_pids = tuple(process.pid for process, _ in self._channels)
            self.pids = self.worker_pids
            self._idle.extend(self._channels)
            ready: list[Any] = [connection for _, connection in self._channels]
            deadline = time.monotonic() + 60.0
            for process, connection in self._channels:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not wait_connections([connection], timeout=remaining):
                    raise RuntimeError(
                        f"compact prefetch worker PID {process.pid} failed to start"
                    )
                try:
                    success, message, detail, pid = connection.recv()
                except (EOFError, OSError) as error:
                    raise RuntimeError(
                        f"compact prefetch worker PID {process.pid} exited during startup"
                    ) from error
                if not success:
                    raise RuntimeError(f"compact prefetch worker PID {pid} failed:\n{detail}")
                if message != "ready":
                    raise RuntimeError(
                        f"compact prefetch worker PID {pid} sent an invalid startup message"
                    )
        except BaseException:
            self.close(abort=True)
            raise

    def _dispatch(self) -> None:
        if self._executor is None:
            return
        while self._queued and self._idle:
            record = self._queued.popleft()
            channel = self._idle.popleft()
            process, connection = channel
            record.channel = channel
            record.future = self._executor.submit(_exchange, process, connection, record.indices)

    def submit(self, indices: np.ndarray) -> None:
        if self.closed:
            raise RuntimeError("compact prefetch is closed")
        if len(self._pending) >= self.max_inflight:
            raise RuntimeError("compact prefetch max_inflight is full")
        values = np.array(indices, dtype=np.int64, copy=True)
        if values.ndim != 1:
            raise ValueError("indices must be one-dimensional")
        record = _PendingBatch(values)
        self._pending.append(record)
        if self.workers == 0:
            return
        self._queued.append(record)
        self._dispatch()

    def _fail(self, error: BaseException) -> None:
        self.close(abort=True)
        raise error

    def _check_workers(self) -> None:
        for channel in self._channels:
            process, _connection = channel
            if process.is_alive():
                continue
            record = next(
                (item for item in self._pending if item.channel is channel and item.future is not None),
                None,
            )
            if record is not None:
                try:
                    record.future.result(timeout=1.0)
                except BaseException as error:  # Preserve the worker traceback.
                    self._fail(error)
            process.join(timeout=0.05)
            self._fail(RuntimeError(
                f"compact prefetch worker PID {process.pid} exited unexpectedly "
                f"(exitcode={process.exitcode})"
            ))

    def _wait_earliest(self) -> dict[str, np.ndarray]:
        if not self._pending:
            raise StopIteration
        for record in self._pending:
            if record.future is not None and record.future.done():
                error = record.future.exception()
                if error is not None:
                    self._fail(error)
        self._check_workers()
        earliest = self._pending[0]
        if earliest.future is None:
            self._dispatch()
            if earliest.future is None:
                self._fail(RuntimeError("compact prefetch has no available worker"))
        active = [record.future for record in self._pending if record.future is not None]
        while True:
            done, _ = wait(active, timeout=0.05, return_when=FIRST_COMPLETED)
            for record in self._pending:
                if record.future is not None and record.future in done:
                    error = record.future.exception()
                    if error is not None:
                        self._fail(error)
            self._check_workers()
            if earliest.future in done:
                try:
                    batch = earliest.future.result()
                except BaseException as error:
                    self._fail(error)
                self._pending.popleft()
                if earliest.channel is not None:
                    self._idle.append(earliest.channel)
                    self._dispatch()
                return batch
            active = [record.future for record in self._pending if record.future is not None and not record.future.done()]
            if not active:
                self._fail(RuntimeError("compact prefetch lost all active workers"))

    def next_batch(self) -> dict[str, np.ndarray]:
        if self.closed:
            raise RuntimeError("compact prefetch is closed")
        if self.workers == 0:
            if not self._pending:
                raise StopIteration
            assert self.dataset is not None
            record = self._pending.popleft()
            return self.dataset.collate_batch(record.indices)
        return self._wait_earliest()

    def __next__(self) -> dict[str, np.ndarray]:
        return self.next_batch()

    def close(self, *, abort: bool = False) -> None:
        if self.closed:
            return
        self.closed = True
        active = any(
            record.future is not None and not record.future.done()
            for record in self._pending
        )
        if self._channels:
            if abort or active:
                for process, _ in self._channels:
                    if process.is_alive():
                        process.terminate()
            else:
                for _process, connection in self._channels:
                    try:
                        connection.send(None)
                    except (BrokenPipeError, EOFError, OSError):
                        pass
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
            for process, connection in self._channels:
                try:
                    connection.close()
                except OSError:
                    pass
                process.join(timeout=2.0)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
        elif self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        self._pending.clear()
        self._queued.clear()
        self._idle.clear()
        self._channels.clear()
        self.dataset = None
        if self.arena is not None:
            self.arena.close()

    def __enter__(self) -> CompactBatchPrefetcher:
        return self

    def __exit__(self, exc_type, exc, trace) -> None:
        self.close(abort=exc_type is not None)


__all__ = ["CompactBatchPrefetcher", "SharedCompactArena"]
