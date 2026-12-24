"""Asynchronous, crash-safe persistence workers.

The worker process owns the potentially slow and fsync-heavy part of writing
while the parent only performs a bounded queue insertion.  A dedicated writer
lock makes ``wait_for_writer`` a safe recovery barrier without reusing the
directory-wide run lock.
"""

from __future__ import annotations

import multiprocessing
from multiprocessing import reduction as multiprocessing_reduction
import os
from pathlib import Path
import queue as queue_module
import signal
import sys
import time
import traceback
from typing import Any, Callable, Protocol

try:
    import fcntl
except ImportError:  # pragma: no cover - supported runs are on Linux
    fcntl = None

from .run_files import BatchCommitter, create_durable_directory


_WRITER_LOCK_NAME = ".writer.lock"
_STARTUP_TIMEOUT = 30.0
_POLL_INTERVAL = 0.05
_ABORT_JOIN_TIMEOUT = 10.0
_TERMINATE_JOIN_TIMEOUT = 5.0
_ABORT_DRAIN_QUIET = 0.2
_MAX_STATUS_TEXT = 16_384


class WriterHandler(Protocol):
    """Handler implemented by a :class:`BackgroundWriter` factory."""

    def submit(self, job: Any) -> None:
        ...

    def finish(self) -> None:
        ...


class _Finish:
    pass


class _Abort:
    pass


def _lock_path(directory: Path) -> Path:
    return Path(directory) / _WRITER_LOCK_NAME


def _acquire_writer_lock(directory: Path) -> int:
    if fcntl is None:  # pragma: no cover - supported runs are on Linux
        raise RuntimeError("BackgroundWriter requires fcntl on this platform")
    create_durable_directory(directory)
    descriptor = os.open(_lock_path(directory), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException as error:
        os.close(descriptor)
        if isinstance(error, BlockingIOError):
            raise BlockingIOError(
                f"writer directory is already locked: {directory}",
            ) from error
        raise
    return descriptor


def wait_for_writer(directory: Path) -> None:
    """Wait until no writer process can still mutate ``directory``.

    The lock is separate from ``run_files.run_lock``.  A killed parent keeps
    the writer lock held by its child until the child exits, so recovery can
    take this lock before inspecting data files without racing the writer.
    """

    if fcntl is None:  # pragma: no cover - supported runs are on Linux
        raise RuntimeError("wait_for_writer requires fcntl on this platform")
    directory = Path(directory)
    if not directory.exists():
        return
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    descriptor = os.open(_lock_path(directory), os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _install_parent_death_signal(parent_pid: int) -> bool:
    """Kill this child when its parent disappears, including during startup."""

    if sys.platform.startswith("linux"):
        try:
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            # PR_SET_PDEATHSIG = 1.  SIGKILL cannot be delayed by Python code.
            libc.prctl(1, signal.SIGKILL, 0, 0, 0)
        except Exception:
            pass
    return os.getppid() == parent_pid


def _parent_alive(parent_pid: int) -> bool:
    return os.getppid() == parent_pid


def _send_status(connection: Any, message: tuple[Any, ...]) -> None:
    try:
        connection.send(message)
    except (BrokenPipeError, EOFError, OSError, ValueError):
        pass


def _error_status(error: BaseException) -> tuple[Any, ...]:
    summary = f"{type(error).__name__}: {error}"
    detail = traceback.format_exc()
    return ("error", summary[:_MAX_STATUS_TEXT], detail[:_MAX_STATUS_TEXT])


def _drain_without_finish(
    task_queue: Any,
    handler: WriterHandler,
    parent_pid: int,
) -> None:
    """Best-effort drain used by ``abort``; ``handler.finish`` is never called."""

    quiet_until = time.monotonic() + _ABORT_DRAIN_QUIET
    while _parent_alive(parent_pid):
        try:
            job = task_queue.get(timeout=_POLL_INTERVAL)
        except queue_module.Empty:
            if time.monotonic() >= quiet_until:
                return
            continue
        except (EOFError, OSError):
            return
        if isinstance(job, (_Finish, _Abort)):
            return
        quiet_until = time.monotonic() + _ABORT_DRAIN_QUIET
        try:
            handler.submit(job)
        except BaseException:
            # A production failure caused the abort.  Continue draining other
            # already-enqueued jobs, but never run finish on this path.
            continue


def _worker_main(
    factory: Callable[..., WriterHandler],
    args: tuple[Any, ...],
    task_queue: Any,
    status_connection: Any,
    abort_event: Any,
    lock_token: Any,
    parent_pid: int,
) -> int:
    lock_descriptor: int | None = None
    try:
        if not _install_parent_death_signal(parent_pid):
            return 0
        # The descriptor is a duplicate of the parent's already-locked open
        # file description.  Holding it keeps the flock alive across parent
        # death; closing it here (without LOCK_UN) is the only release needed.
        lock_descriptor = lock_token.detach()

        handler = factory(*args)
        _send_status(status_connection, ("ready", os.getpid()))
        handled_jobs = 0

        while True:
            if abort_event.is_set():
                _drain_without_finish(task_queue, handler, parent_pid)
                _send_status(status_connection, ("aborted",))
                return 0
            if not _parent_alive(parent_pid):
                return 0
            try:
                job = task_queue.get(timeout=0.1)
            except queue_module.Empty:
                continue
            except (EOFError, OSError):
                return 0 if abort_event.is_set() else 1

            if isinstance(job, _Finish):
                handler.finish()
                _send_status(status_connection, ("done", handled_jobs))
                return 0
            if isinstance(job, _Abort):
                return 0
            handler.submit(job)
            handled_jobs += 1
    except BaseException as error:
        _send_status(status_connection, _error_status(error))
        return 1
    finally:
        if lock_descriptor is not None:
            os.close(lock_descriptor)
        try:
            task_queue.close()
        except Exception:
            pass
        try:
            status_connection.close()
        except Exception:
            pass


class BackgroundWriter:
    """Run one stateful writer handler in a spawned child process.

    ``submit`` is non-blocking unless the bounded task queue is full.  ``close``
    is the one normal wait boundary: it enqueues ``finish``, joins the worker,
    and propagates any worker exception.  ``abort`` drains queued work on a
    best-effort basis without invoking ``finish`` and force-stops a worker that
    does not exit in bounded time.
    """

    def __init__(
        self,
        factory: Callable[..., WriterHandler],
        args: tuple[Any, ...] = (),
        *,
        directory: Path,
        max_pending: int = 8,
    ) -> None:
        if not callable(factory):
            raise TypeError("factory must be callable")
        if not isinstance(args, tuple):
            raise TypeError("args must be a tuple")
        if (
            not isinstance(max_pending, int)
            or isinstance(max_pending, bool)
            or max_pending < 1
        ):
            raise ValueError("max_pending must be a positive integer")

        self.directory = Path(directory)
        self.max_pending = max_pending
        self._context = multiprocessing.get_context("spawn")
        self._lock_descriptor: int | None = _acquire_writer_lock(self.directory)
        self._task_queue = self._context.Queue(maxsize=max_pending)
        self._status_recv, self._status_send = self._context.Pipe(duplex=False)
        self._abort_event = self._context.Event()
        self._process: multiprocessing.Process | None = None
        self._failure: tuple[str, str] | None = None
        self._ready = False
        self._submitted_jobs = 0
        self._finished_jobs: int | None = None
        self._abort_requested = False
        self._closed = False

        try:
            lock_token = multiprocessing_reduction.DupFd(self._lock_descriptor)
            self._process = self._context.Process(
                target=_worker_main,
                args=(
                    factory,
                    args,
                    self._task_queue,
                    self._status_send,
                    self._abort_event,
                    lock_token,
                    os.getpid(),
                ),
                daemon=True,
            )
            self._process.start()
        except BaseException:
            self._release_resources()
            raise

        # The child has its own duplicated endpoint.  Closing ours makes EOF
        # meaningful if the worker exits without writing a status message.
        self._status_send.close()
        self._status_send = None
        try:
            self._wait_until_ready()
            # Ownership has been handed to the child, which must keep the
            # flock alive until it exits.  The parent's duplicate is no longer
            # needed and would otherwise delay a recovery barrier if the
            # worker died while this parent object was still alive.
            self._release_lock_descriptor()
        except BaseException:
            self._terminate_process()
            self._release_resources()
            raise

    @property
    def pid(self) -> int | None:
        return None if self._process is None else self._process.pid

    def _collect_status(self, timeout: float = 0.0) -> None:
        if self._status_recv is None:
            return
        try:
            ready = self._status_recv.poll(timeout)
        except (EOFError, OSError):
            return
        while ready:
            try:
                message = self._status_recv.recv()
            except (EOFError, OSError):
                return
            self._apply_status(message)
            try:
                ready = self._status_recv.poll(0)
            except (EOFError, OSError):
                return

    def _apply_status(self, message: Any) -> None:
        if not isinstance(message, tuple) or not message:
            self._failure = self._failure or (
                "invalid worker status message", repr(message)[:_MAX_STATUS_TEXT],
            )
            return
        kind = message[0]
        if kind == "ready" and len(message) == 2:
            self._ready = True
        elif kind == "done" and len(message) == 2 and type(message[1]) is int:
            self._finished_jobs = message[1]
        elif kind == "aborted" and len(message) == 1:
            pass
        elif kind == "error" and len(message) == 3:
            self._failure = self._failure or (str(message[1]), str(message[2]))
        else:
            self._failure = self._failure or (
                "invalid worker status message", repr(message)[:_MAX_STATUS_TEXT],
            )

    def _raise_failure(self) -> None:
        if self._failure is None:
            return
        summary, detail = self._failure
        trace = f"\n{detail}" if detail else ""
        raise RuntimeError(f"background writer failed: {summary}{trace}")

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + _STARTUP_TIMEOUT
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"background writer did not start within {_STARTUP_TIMEOUT:.1f}s",
                )
            self._collect_status(min(remaining, _POLL_INTERVAL))
            self._raise_failure()
            if self._ready:
                return
            process = self._process
            if process is not None and process.exitcode is not None:
                self._collect_status(0.1)
                self._raise_failure()
                raise RuntimeError(
                    f"background writer exited during startup with code "
                    f"{process.exitcode}",
                )

    def _check_worker(self) -> None:
        self._collect_status(0)
        self._raise_failure()
        process = self._process
        if process is None:
            raise RuntimeError("background writer process is not available")
        if process.exitcode is not None:
            # Give the status pipe a moment to expose the child's reason before
            # reporting a generic unexpected exit.
            self._collect_status(0.1)
            self._raise_failure()
            raise RuntimeError(
                f"background writer exited unexpectedly with code {process.exitcode}",
            )

    def _enqueue_waiting(self, item: Any) -> None:
        while True:
            self._check_worker()
            try:
                self._task_queue.put(item, timeout=_POLL_INTERVAL)
                return
            except queue_module.Full:
                continue
            except (BrokenPipeError, EOFError, OSError) as error:
                self._check_worker()
                raise RuntimeError(f"background writer queue failed: {error}") from error

    def submit(self, job: Any) -> None:
        """Enqueue one job, applying backpressure only when the queue is full."""

        if self._closed or self._abort_requested:
            raise RuntimeError("background writer is closed")
        self._check_worker()
        try:
            self._task_queue.put_nowait(job)
        except queue_module.Full:
            self._enqueue_waiting(job)
        except (BrokenPipeError, EOFError, OSError, ValueError) as error:
            self._check_worker()
            raise RuntimeError(f"background writer queue failed: {error}") from error
        self._submitted_jobs += 1

    def close(self) -> None:
        """Flush queued work, run ``finish``, and join the worker."""

        if self._closed:
            return
        if self._abort_requested:
            self._closed = True
            self._release_resources()
            return

        try:
            self._check_worker()
            self._enqueue_waiting(_Finish())
            process = self._process
            if process is None:
                raise RuntimeError("background writer process is not available")
            while process.exitcode is None:
                # The worker may send a traceback larger than the pipe buffer.
                self._collect_status(_POLL_INTERVAL)
                self._raise_failure()
                process.join(_POLL_INTERVAL)
            self._collect_status(0.1)
            self._raise_failure()
            if process.exitcode != 0:
                raise RuntimeError(
                    f"background writer exited with code {process.exitcode}",
                )
            if self._finished_jobs != self._submitted_jobs:
                raise RuntimeError(
                    f"background writer handled {self._finished_jobs} of {self._submitted_jobs} submitted jobs",
                )
        except BaseException:
            self._terminate_process()
            raise
        finally:
            self._closed = True
            self._release_resources()

    def abort(self) -> None:
        """Stop without ``finish`` while best-effort draining queued jobs."""

        if self._closed:
            return
        self._abort_requested = True
        self._abort_event.set()
        try:
            self._task_queue.put_nowait(_Abort())
        except (queue_module.Full, ValueError, OSError):
            pass

        process = self._process
        if process is not None:
            process.join(_ABORT_JOIN_TIMEOUT)
            if process.is_alive():
                self._terminate_process()
        self._closed = True
        self._release_resources()

    def _terminate_process(self) -> None:
        process = self._process
        if process is None:
            return
        if process.is_alive():
            process.terminate()
            process.join(_TERMINATE_JOIN_TIMEOUT)
        if process.is_alive():
            process.kill()
            process.join(_TERMINATE_JOIN_TIMEOUT)
        if process.is_alive():  # pragma: no cover - SIGKILL should always work
            process.join()

    def _release_resources(self) -> None:
        if self._status_send is not None:
            try:
                self._status_send.close()
            except Exception:
                pass
            self._status_send = None
        if self._status_recv is not None:
            try:
                self._status_recv.close()
            except Exception:
                pass
            self._status_recv = None
        if self._task_queue is not None:
            try:
                self._task_queue.cancel_join_thread()
            except Exception:
                pass
            try:
                self._task_queue.close()
            except Exception:
                pass
            self._task_queue = None
        self._release_lock_descriptor(unlock=True)

    def _release_lock_descriptor(self, *, unlock: bool = False) -> None:
        if self._lock_descriptor is not None:
            if unlock and fcntl is not None:
                try:
                    fcntl.flock(self._lock_descriptor, fcntl.LOCK_UN)
                except OSError:
                    pass
            try:
                os.close(self._lock_descriptor)
            except OSError:
                pass
            self._lock_descriptor = None

    def __enter__(self) -> BackgroundWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback_value: Any) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


class _BatchHandler:
    def __init__(
        self,
        directory: Path,
        kind: str,
        count: int,
        seconds: float,
        prepare: Callable[[dict[str, Any]], dict[str, Any]] | None,
    ) -> None:
        self._committer = BatchCommitter(
            directory,
            kind=kind,
            count=count,
            seconds=seconds,
        )
        self._prepare = prepare

    def submit(self, job: Any) -> None:
        index, record = job
        if self._prepare is not None:
            record = self._prepare(record)
        self._committer.add(index, record)

    def finish(self) -> None:
        self._committer.flush()


class AsyncBatchCommitter:
    """Asynchronous front-end for :class:`run_files.BatchCommitter`."""

    def __init__(
        self,
        directory: Path,
        *,
        kind: str,
        count: int = 8,
        seconds: float = 20.0,
        max_pending: int = 8,
        prepare: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.directory = Path(directory)
        self._writer = BackgroundWriter(
            _BatchHandler,
            (self.directory, kind, count, seconds, prepare),
            directory=self.directory,
            max_pending=max_pending,
        )

    def add(self, index: int, record: dict[str, Any]) -> None:
        """Transfer ``record`` ownership and enqueue it without waiting."""

        self._writer.submit((index, record))

    def close(self) -> None:
        self._writer.close()

    def abort(self) -> None:
        self._writer.abort()

    def __enter__(self) -> AsyncBatchCommitter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback_value: Any) -> bool:
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False


__all__ = ["AsyncBatchCommitter", "BackgroundWriter", "WriterHandler", "wait_for_writer"]
