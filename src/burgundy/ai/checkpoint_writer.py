"""Asynchronous, crash-safe learner checkpoint persistence.

The training loop must not wait for model serialization or device-to-host
copies.  This module freezes CPU state immediately, schedules an ordered,
non-blocking CUDA transfer for GPU state, and hands an independent CPU byte
payload to :class:`BackgroundWriter`.  The child process performs progress
materialization, finite-value checks, atomic checkpoint publication, hashing,
and atomic progress-marker publication.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from ctypes import string_at
from dataclasses import asdict, dataclass
import math
import os
import queue
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
from typing import Any, Callable

import torch

from .run_files import atomic_json, create_durable_directory, file_sha256, sync_directory
from .train import CHECKPOINT_IDENTITY, materialize_learner_progress
from .writer import BackgroundWriter


_MAX_PENDING = 2
_STOP = object()


@dataclass(frozen=True)
class _TensorBlob:
    dtype: str
    shape: tuple[int, ...]
    data: bytes


@dataclass(frozen=True)
class _TensorRef:
    index: int


@dataclass
class _GpuTransfer:
    device: torch.device
    stream: Any
    clone: torch.Tensor | None
    pinned: torch.Tensor | None


@dataclass
class _DispatchItem:
    capture: "_Capture"
    build_job: Callable[[dict], dict]


def _dtype_name(dtype: torch.dtype) -> str:
    name = str(dtype)
    return name.split(".", 1)[1] if name.startswith("torch.") else name


def _tensor_bytes(tensor: torch.Tensor) -> bytes:
    if tensor.device.type != "cpu":
        raise ValueError("checkpoint tensor must reach CPU memory before serialization")
    contiguous = tensor.detach().contiguous()
    size = contiguous.numel() * contiguous.element_size()
    return string_at(contiguous.data_ptr(), size) if size else b""


def _encode_tensor(tensor: torch.Tensor) -> _TensorBlob:
    return _TensorBlob(_dtype_name(tensor.dtype), tuple(tensor.shape), _tensor_bytes(tensor))


def _decode_tensor(blob: _TensorBlob) -> torch.Tensor:
    dtype = getattr(torch, blob.dtype, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unsupported checkpoint tensor dtype: {blob.dtype}")
    shape = tuple(blob.shape)
    if any(type(size) is not int or size < 0 for size in shape):
        raise ValueError("checkpoint tensor has an invalid shape")
    elements = math.prod(shape) if shape else 1
    expected = elements * torch.empty((), dtype=dtype).element_size()
    if len(blob.data) != expected:
        raise ValueError("checkpoint tensor byte length does not match its shape and dtype")
    if expected == 0:
        return torch.empty(shape, dtype=dtype)
    source = torch.frombuffer(bytearray(blob.data), dtype=torch.uint8)
    return source.view(dtype).reshape(shape).clone()


class _Capture:
    """Freeze one nested state dictionary without synchronizing the hot path."""

    def __init__(self) -> None:
        self.transfers: list[_GpuTransfer] = []
        self.tree: Any = None
        self._done_events: list[Any] = []
        self._start_events: list[Any] = []
        self._copy_streams: list[Any] = []
        self._prepared = False

    def visit(self, value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            if value.device.type == "cpu":
                return value.detach().clone()
            if value.device.type != "cuda":
                raise ValueError(f"unsupported checkpoint tensor device: {value.device}")
            clone = value.detach().clone().contiguous()
            pinned = torch.empty(tuple(clone.shape), dtype=clone.dtype, pin_memory=True)
            index = len(self.transfers)
            self.transfers.append(_GpuTransfer(
                value.device, torch.cuda.current_stream(value.device), clone, pinned,
            ))
            return _TensorRef(index)
        if isinstance(value, dict):
            return {key: self.visit(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.visit(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.visit(item) for item in value)
        return deepcopy(value)

    def prepare(self) -> None:
        """Schedule pinned D2H copies after every source clone on its stream."""

        if self._prepared:
            return
        self._prepared = True
        by_stream: dict[Any, list[int]] = defaultdict(list)
        for index, transfer in enumerate(self.transfers):
            by_stream[transfer.stream].append(index)
        for stream, indexes in by_stream.items():
            start = torch.cuda.Event()
            start.record(stream)
            device = self.transfers[indexes[0]].device
            copy_stream = torch.cuda.Stream(device=device)
            copy_stream.wait_event(start)
            with torch.cuda.stream(copy_stream):
                for index in indexes:
                    transfer = self.transfers[index]
                    assert transfer.clone is not None and transfer.pinned is not None
                    transfer.pinned.copy_(transfer.clone, non_blocking=True)
                    transfer.clone.record_stream(copy_stream)
            done = torch.cuda.Event()
            done.record(copy_stream)
            self._start_events.append(start)
            self._copy_streams.append(copy_stream)
            self._done_events.append(done)

    def resolve(self) -> Any:
        """Wait in the bridge thread, then encode an independent CPU payload."""

        self.prepare()
        for event in self._done_events:
            event.synchronize()
        blobs = []
        for transfer in self.transfers:
            if transfer.pinned is None:
                raise RuntimeError("CUDA checkpoint tensor was released before transfer")
            blobs.append(_encode_tensor(transfer.pinned))
        tree = _replace_tensor_refs(self.tree, blobs)
        for transfer in self.transfers:
            transfer.clone = None
            transfer.pinned = None
        self._done_events.clear()
        self._start_events.clear()
        self._copy_streams.clear()
        return tree

    def release(self) -> None:
        """Release an unsent capture after its asynchronous copies finish."""

        self.prepare()
        for event in self._done_events:
            event.synchronize()
        for transfer in self.transfers:
            transfer.clone = None
            transfer.pinned = None
        self._done_events.clear()
        self._start_events.clear()
        self._copy_streams.clear()


def _replace_tensor_refs(value: Any, blobs: list[_TensorBlob]) -> Any:
    if isinstance(value, torch.Tensor):
        return _encode_tensor(value)
    if isinstance(value, _TensorRef):
        if not 0 <= value.index < len(blobs):
            raise ValueError("invalid checkpoint tensor reference")
        return blobs[value.index]
    if isinstance(value, dict):
        return {key: _replace_tensor_refs(item, blobs) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_tensor_refs(item, blobs) for item in value]
    if isinstance(value, tuple):
        return tuple(_replace_tensor_refs(item, blobs) for item in value)
    return value


def _decode_value(value: Any) -> Any:
    if isinstance(value, _TensorBlob):
        return _decode_tensor(value)
    if isinstance(value, dict):
        return {key: _decode_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_decode_value(item) for item in value)
    return value


def _iter_tensors(value: Any):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_tensors(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


def _check_finite(value: Any, label: str) -> None:
    nonfinite = False
    for tensor in _iter_tensors(value):
        if (tensor.is_floating_point() or tensor.is_complex()) and not bool(
            torch.isfinite(tensor).all()
        ):
            nonfinite = True
            break
    if not nonfinite:
        for item in _iter_python_numbers(value):
            if not math.isfinite(item):
                nonfinite = True
                break
    if nonfinite:
        raise FloatingPointError(f"nonfinite {label} state at checkpoint")


def _iter_python_numbers(value: Any):
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_python_numbers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_python_numbers(item)


def _materialize_progress(snapshot: dict) -> dict:
    progress = materialize_learner_progress(snapshot)
    if not isinstance(progress, dict):
        raise ValueError("materialized learner progress must be a dict")
    steps = progress.get("steps")
    if type(steps) is not int or steps < 0:
        raise ValueError("materialized learner progress has invalid steps")
    return progress


def _checkpoint_contents(model, optimizer, config, completed: int, round_info: dict) -> dict:
    return {
        **CHECKPOINT_IDENTITY,
        "config": config,
        "completed_iterations": completed,
        "model": model,
        "optimizer": optimizer,
        "round_info": round_info,
    }


def _atomic_torch_save(path: Path, contents: dict) -> None:
    create_durable_directory(path.parent)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        with temporary_path.open("wb") as handle:
            torch.save(contents, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        sync_directory(path.parent)
    finally:
        temporary_path.unlink(missing_ok=True)


def _publish_checkpoint(path: Path, contents: dict) -> str:
    _atomic_torch_save(path, contents)
    return file_sha256(path)


def _validate_completed(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("completed iterations must be a nonnegative integer")
    return value


def _persist_progress(job: dict, directory: Path, active_slot: int) -> int:
    slot = job.get("slot")
    if type(slot) is not int or slot not in (0, 1) or slot == active_slot:
        raise ValueError("invalid learner checkpoint slot")
    expected_slot = 1 - active_slot
    if slot != expected_slot:
        raise ValueError("learner checkpoint slot does not follow the active slot")

    snapshot = _decode_value(job.get("snapshot"))
    if not isinstance(snapshot, dict):
        raise ValueError("learner progress snapshot must be a dict")
    progress = _materialize_progress(snapshot)
    model = _decode_value(job.get("model"))
    optimizer = _decode_value(job.get("optimizer"))
    config = _decode_value(job.get("config"))
    identity = _decode_value(job.get("identity"))
    if not isinstance(config, dict) or not isinstance(identity, dict):
        raise ValueError("learner checkpoint metadata must be dictionaries")
    completed = _validate_completed(job.get("completed"))

    _check_finite(model, "model")
    _check_finite(optimizer, "optimizer")

    path = directory / f"learner-{slot}.pt"
    contents = _checkpoint_contents(
        model, optimizer, config, completed, {**identity, "progress": progress},
    )
    digest = _publish_checkpoint(path, contents)
    atomic_json(directory / "learner-progress.json", {
        "slot": slot,
        "steps": progress["steps"],
        "checkpoint_sha256": digest,
    })
    return slot


def _persist_final(job: dict) -> None:
    path = Path(job.get("path", ""))
    marker = Path(job.get("marker", ""))
    if not path.name or not marker.name:
        raise ValueError("final checkpoint and marker paths are required")
    model = _decode_value(job.get("model"))
    optimizer = _decode_value(job.get("optimizer"))
    config = _decode_value(job.get("config"))
    info = _decode_value(job.get("info"))
    if not isinstance(config, dict) or not isinstance(info, dict):
        raise ValueError("final checkpoint metadata must be dictionaries")
    completed = _validate_completed(job.get("completed"))
    _check_finite(model, "model")
    _check_finite(optimizer, "optimizer")
    contents = _checkpoint_contents(model, optimizer, config, completed, info)
    digest = _publish_checkpoint(path, contents)
    atomic_json(marker, {"checkpoint_sha256": digest})


class _CheckpointWorker:
    """Child-side writer created by ``BackgroundWriter``."""

    def __init__(self, directory: str, active_slot: int) -> None:
        if active_slot not in (0, 1):
            raise ValueError("active_slot must be 0 or 1")
        self.directory = Path(directory)
        self.active_slot = active_slot
        self._failure: BaseException | None = None

    def submit(self, job: dict) -> None:
        if self._failure is not None:
            raise RuntimeError("checkpoint worker is unusable after an earlier failure") from self._failure
        try:
            if not isinstance(job, dict):
                raise TypeError("checkpoint job must be a dict")
            kind = job.get("kind")
            if kind == "progress":
                self.active_slot = _persist_progress(job, self.directory, self.active_slot)
            elif kind == "final":
                _persist_final(job)
            else:
                raise ValueError(f"unknown checkpoint job kind: {kind!r}")
        except BaseException as error:
            self._failure = error
            raise

    def finish(self) -> None:
        if self._failure is not None:
            raise self._failure


class CheckpointWriter:
    """Capture learner checkpoints and persist them outside the training path."""

    def __init__(self, directory: Path, *, active_slot: int = 1) -> None:
        if active_slot not in (0, 1):
            raise ValueError("active_slot must be 0 or 1")
        self.directory = Path(directory)
        self._slot = active_slot
        self._submit_lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue(maxsize=_MAX_PENDING)
        self._failure: BaseException | None = None
        self._closed = False
        self._aborted = False
        self._close_error: BaseException | None = None
        self._writer = BackgroundWriter(
            _CheckpointWorker,
            (str(self.directory), active_slot),
            directory=self.directory,
            max_pending=_MAX_PENDING,
        )
        self._thread = threading.Thread(
            target=self._dispatch, name="burgundy-checkpoint-writer", daemon=True,
        )
        self._thread.start()

    def _dispatch(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _STOP:
                    return
                if self._failure is not None or self._aborted:
                    continue
                try:
                    resolved = item.capture.resolve()
                    if not self._aborted:
                        self._writer.submit(item.build_job(resolved))
                except BaseException as error:
                    self._failure = error
            finally:
                self._queue.task_done()

    def _enqueue(self, item: _DispatchItem) -> None:
        while True:
            if self._failure is not None:
                raise RuntimeError("checkpoint writer failed") from self._failure
            if self._closed or self._aborted:
                raise RuntimeError("checkpoint writer is closed")
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    def _capture(self, values: dict) -> _Capture:
        capture = _Capture()
        capture.tree = {key: capture.visit(value) for key, value in values.items()}
        capture.prepare()
        return capture

    def submit_progress(self, model, optimizer, config, completed: int, identity: dict, snapshot: dict) -> None:
        if not isinstance(identity, dict) or not isinstance(snapshot, dict):
            raise TypeError("identity and snapshot must be dictionaries")
        _validate_completed(completed)
        with self._submit_lock:
            if self._failure is not None:
                raise RuntimeError("checkpoint writer failed") from self._failure
            if self._closed or self._aborted:
                raise RuntimeError("checkpoint writer is closed")
            slot = 1 - self._slot
            values = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": asdict(config),
                "identity": identity,
                "snapshot": snapshot,
            }
            capture = self._capture(values)

            def build_job(resolved: dict) -> dict:
                return {
                    "kind": "progress",
                    "slot": slot,
                    "completed": completed,
                    **resolved,
                }

            try:
                self._enqueue(_DispatchItem(capture, build_job))
            except BaseException:
                try:
                    capture.release()
                except BaseException:
                    pass
                raise
            self._slot = slot

    def submit_final(
        self,
        path: Path,
        model,
        optimizer,
        config,
        completed: int,
        info: dict,
        *,
        marker: Path,
    ) -> None:
        if not isinstance(info, dict):
            raise TypeError("info must be a dictionary")
        _validate_completed(completed)
        with self._submit_lock:
            if self._failure is not None:
                raise RuntimeError("checkpoint writer failed") from self._failure
            if self._closed or self._aborted:
                raise RuntimeError("checkpoint writer is closed")
            values = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": asdict(config),
                "info": info,
            }
            capture = self._capture(values)

            def build_job(resolved: dict) -> dict:
                return {
                    "kind": "final",
                    "path": str(Path(path)),
                    "marker": str(Path(marker)),
                    "completed": completed,
                    **resolved,
                }

            try:
                self._enqueue(_DispatchItem(capture, build_job))
            except BaseException:
                try:
                    capture.release()
                except BaseException:
                    pass
                raise

    def close(self) -> None:
        with self._submit_lock:
            if self._closed:
                if self._close_error is not None:
                    raise self._close_error
                return
            if self._aborted:
                raise RuntimeError("checkpoint writer was aborted")
            self._closed = True
            self._queue.put(_STOP)
        self._thread.join()
        close_error = None
        try:
            self._writer.close()
        except BaseException as error:
            close_error = error
        if self._failure is not None:
            failure = self._failure
            if close_error is not None and close_error is not failure:
                self._close_error = failure
                raise failure from close_error
            self._close_error = failure
            raise failure
        if close_error is not None:
            self._close_error = close_error
            raise close_error

    def abort(self) -> None:
        with self._submit_lock:
            if self._closed or self._aborted:
                return
            self._aborted = True
        try:
            self._writer.abort()
        finally:
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
                self._queue.task_done()
            self._queue.put_nowait(_STOP)
            self._thread.join(timeout=1.0)
