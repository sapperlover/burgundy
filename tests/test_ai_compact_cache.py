from __future__ import annotations

import copy
from collections import defaultdict
from dataclasses import replace
import json
from math import log
import mmap
import os
from pathlib import Path
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from burgundy import native
from burgundy.ai import experiment, train
from burgundy.ai.archive import (
    decision_record,
    game_document,
    load_compact_game,
    load_compact_game_document,
    load_game,
    write_game,
)
from burgundy.ai.compact_cache import (
    CompactDataset,
    CompactGame,
    CompactGameCache,
    CompactSample,
)
from burgundy.ai.encoding import ACTION_FEATURE_SIZE, STATE_SIZE, batch_decisions
from burgundy.ai.network import PolicyValueNet
from burgundy.ai.search import mcts_search_batch
from burgundy.ai.training_prefetch import CompactBatchPrefetcher, SharedCompactArena
from burgundy.ai.train import TrainConfig, GameSpec, assign_ppo_targets, collect_games, update_model
from burgundy.env import BurgundyEnv


OLD_BYTES_PER_GAME = 5.5 * 1024 * 1024


@pytest.fixture(autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _model_config(algorithm: str, **overrides) -> TrainConfig:
    values = dict(
        algorithm=algorithm,
        search_backend="native" if algorithm == "mcts" else "python",
        width=8,
        layers=1,
        heads=2,
        seed=11,
        board=1,
        games=1,
        active_games=1,
        simulations=1,
        epochs=2,
        batch_size=64,
        learning_rate=3e-4,
        checkpoint_every_steps=16,
        checkpoint_every_seconds=1000.0,
    )
    values.update(overrides)
    return TrainConfig(**values)


@pytest.fixture(scope="module")
def real_games():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = PolicyValueNet(8, layers=1, heads=2).eval()
    collected = {}
    for algorithm in ("ppo", "mcts"):
        config = _model_config(algorithm)
        spec = GameSpec(0, config.seed, config.board, 0)
        active = next(collect_games(
            model,
            config,
            torch.device("cpu"),
            [spec],
            defaultdict(float),
            record=False,
        ))
        assert active.compact_game is not None
        collected[algorithm] = (active.compact_game, config)
    return collected


def _new_model(config: TrainConfig) -> PolicyValueNet:
    torch.manual_seed(1234)
    return PolicyValueNet(config.width, layers=config.layers, heads=config.heads)


def _new_optimizer(model: PolicyValueNet, config: TrainConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=config.learning_rate)


def _template_position() -> np.ndarray:
    env = BurgundyEnv()
    env.reset(3, 1, 0, choose_starting_castles=True)
    return np.frombuffer(native.pack_public_position(env.state), dtype=np.uint8).copy()


def _synthetic_game(
    algorithm: str,
    *,
    steps: int = 4,
    candidate_counts: tuple[int, ...] = (2, 3, 1, 2),
    seed: int = 0,
) -> CompactGame:
    assert len(candidate_counts) == steps
    rng = np.random.default_rng(seed)
    positions = np.tile(_template_position(), (steps, 1))
    players = (np.arange(steps) + seed) % 2
    actions = rng.integers(0, np.asarray(candidate_counts), dtype=np.uint16)
    counts = np.asarray(candidate_counts, dtype=np.uint16)
    if algorithm == "mcts":
        offsets = np.zeros(steps + 1, dtype=np.int32)
        n_targets = 0
        for index, count in enumerate(candidate_counts):
            n_targets += count
            offsets[index + 1] = n_targets
        flat = np.empty(n_targets, dtype=np.float32)
        start = 0
        for count in candidate_counts:
            flat[start:start + count] = 1.0 / count
            start += count
    else:
        offsets = np.zeros(steps + 1, dtype=np.int32)
        flat = np.empty(0, dtype=np.float32)
    game = CompactGame(
        algorithm=algorithm,
        positions=positions,
        players=players.astype(np.uint8),
        actions=actions,
        candidate_counts=counts,
        old_values=rng.normal(size=steps).astype(np.float32),
        old_log_probs=rng.normal(size=steps).astype(np.float32),
        advantages=np.zeros(steps, dtype=np.float32),
        value_targets=np.zeros(steps, dtype=np.float32),
        policy_weights=np.ones(steps, dtype=np.float32),
        root_value_sums=np.zeros(steps, dtype=np.float32),
        root_visits=np.ones(steps, dtype=np.int32),
        simulations=np.ones(steps, dtype=np.int32),
        policy_target_offsets=offsets,
        policy_targets_flat=flat,
        rewards=(1.0, -1.0),
    )
    game.assign_targets((1.0, -1.0))
    return game


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat_path = Path(f"/proc/{pid}/stat")
    if not stat_path.is_file():
        return False
    fields = stat_path.read_text(encoding="ascii").rsplit(") ", 1)[-1].split()
    return bool(fields) and fields[0] != "Z"


def _assert_process_gone(pid: int) -> None:
    assert not _pid_exists(pid), f"prefetch process {pid} is still present"


def _drain_batches(
    dataset: CompactDataset,
    batches: list[np.ndarray],
    *,
    workers: int,
    max_inflight: int | None = None,
) -> tuple[list[dict[str, np.ndarray]], tuple[int, ...]]:
    output = []
    with CompactBatchPrefetcher(
        dataset,
        workers=workers,
        algorithm=dataset.algorithm,
        max_inflight=max_inflight,
    ) as prefetcher:
        pids = tuple(prefetcher.pids)
        iterator = iter(batches)
        for _ in range(min(prefetcher.max_inflight, len(batches))):
            prefetcher.submit(next(iterator))
        for _ in range(len(batches)):
            output.append(prefetcher.next_batch())
            try:
                prefetcher.submit(next(iterator))
            except StopIteration:
                pass
    return output, pids


def test_compact_game_nbytes_and_compression(real_games):
    array_names = (
        "positions", "players", "actions", "candidate_counts", "old_values",
        "old_log_probs", "advantages", "value_targets", "policy_weights",
        "root_value_sums", "root_visits", "simulations", "policy_target_offsets",
        "policy_targets_flat",
    )
    for algorithm in ("ppo", "mcts"):
        game, _config = real_games[algorithm]
        assert game.algorithm == algorithm
        assert game.positions.dtype == np.uint8
        assert game.positions.shape == (len(game.players), native.PUBLIC_POSITION_SIZE)
        assert len(game.players) >= 100
        assert game.nbytes == sum(getattr(game, name).nbytes for name in array_names)
        assert game.nbytes < 150_000
        assert OLD_BYTES_PER_GAME / game.nbytes > 50
        if algorithm == "ppo":
            assert game.policy_targets_flat.size == 0
            assert not np.any(game.policy_target_offsets)
        else:
            assert game.policy_targets_flat.size == int(game.policy_target_offsets[-1])
            assert np.all(np.diff(game.policy_target_offsets) == game.candidate_counts)


def test_compact_game_assign_targets_matches_list_semantics(real_games):
    source, _config = real_games["ppo"]
    arrays = {
        name: getattr(source, name).copy()
        for name in (
            "positions", "players", "actions", "candidate_counts", "old_values",
            "old_log_probs", "advantages", "value_targets", "policy_weights",
            "root_value_sums", "root_visits", "simulations", "policy_target_offsets",
            "policy_targets_flat",
        )
    }
    arrays["advantages"].fill(0.0)
    arrays["value_targets"].fill(0.0)
    game = CompactGame(algorithm="ppo", **arrays)
    examples = game.to_examples()
    rewards = source.rewards
    assert rewards is not None

    game.assign_targets(rewards, gae_lambda=0.8)
    assign_ppo_targets(examples, rewards, gae_lambda=0.8)
    np.testing.assert_allclose(
        game.advantages, [example.advantage for example in examples], rtol=0, atol=1e-6,
    )
    np.testing.assert_allclose(
        game.value_targets, [example.value_target for example in examples], rtol=0, atol=1e-6,
    )

    game.assign_targets(rewards, holdout=True)
    expected = np.asarray(rewards, dtype=np.float32)[game.players.astype(np.int64)]
    np.testing.assert_array_equal(game.value_targets, expected)


def test_compact_dataset_views_lazy_decode_and_batch_shapes(real_games):
    game, _config = real_games["mcts"]
    dataset = CompactDataset.from_games([game], "mcts")
    assert len(dataset) == len(game.players)
    assert dataset.num_games == 1
    assert dataset.nbytes == game.nbytes

    sample = dataset[0]
    assert isinstance(sample, CompactSample)
    assert sample._decision is None
    assert sample.player == int(game.players[0])
    assert sample.action == int(game.actions[0])
    assert sample.candidate_count == int(game.candidate_counts[0])
    assert sample.old_value == pytest.approx(float(game.old_values[0]))
    assert sample.old_log_prob == pytest.approx(float(game.old_log_probs[0]))
    assert sample.advantage == pytest.approx(float(game.advantages[0]))
    assert sample.value_target == pytest.approx(float(game.value_targets[0]))
    assert sample.policy_weight == pytest.approx(float(game.policy_weights[0]))
    assert sample.root_value_sum == pytest.approx(float(game.root_value_sums[0]))
    assert sample.root_visits == int(game.root_visits[0])
    assert sample.simulations == int(game.simulations[0])
    target = sample.policy_target
    assert target is not None
    start = int(game.policy_target_offsets[0])
    end = int(game.policy_target_offsets[1])
    np.testing.assert_array_equal(target.numpy(), game.policy_targets_flat[start:end])
    assert sample._decision is None
    assert sample.decision.state.shape == (STATE_SIZE,)
    assert sample.decision.actions.shape == (sample.candidate_count, ACTION_FEATURE_SIZE)
    assert sample._decision is not None

    small = np.argsort(dataset.candidate_counts)[:16].astype(np.int64)
    batch = dataset.collate_batch(small)
    expected_width = int(dataset.candidate_counts[small].max())
    assert batch["actions"].shape == (16, expected_width, ACTION_FEATURE_SIZE)
    assert batch["mask"].sum(axis=1).tolist() == dataset.candidate_counts[small].tolist()
    list_states, list_actions, list_mask = batch_decisions(
        [dataset[int(index)].decision for index in small], torch.device("cpu"),
    )
    np.testing.assert_array_equal(batch["states"], list_states.numpy())
    np.testing.assert_array_equal(batch["actions"], list_actions.numpy())
    np.testing.assert_array_equal(batch["mask"], list_mask.numpy())
    expected_targets = np.zeros((16, expected_width), dtype=np.float32)
    for row, index in enumerate(small):
        count = int(dataset.candidate_counts[index])
        target_start = int(dataset.policy_target_offsets[index])
        expected_targets[row, :count] = dataset.policy_targets_flat[
            target_start:target_start + count
        ]
    np.testing.assert_array_equal(batch["policy_targets"], expected_targets)

    states_out = np.empty((32, STATE_SIZE), dtype=np.float32)
    actions_out = np.empty((32, expected_width, ACTION_FEATURE_SIZE), dtype=np.float32)
    mask_out = np.empty((32, expected_width), dtype=np.bool_)
    reused = dataset.collate_batch(
        small, states_out=states_out, actions_out=actions_out, mask_out=mask_out,
    )
    np.testing.assert_array_equal(reused["states"], batch["states"])
    np.testing.assert_array_equal(reused["actions"], batch["actions"])
    np.testing.assert_array_equal(reused["mask"], batch["mask"])

    doubled = CompactDataset.from_games([game, game], "mcts")
    assert doubled.num_games == 2
    assert len(doubled) == 2 * len(game.players)
    assert doubled.nbytes == 2 * game.nbytes - np.dtype(np.int32).itemsize
    assert CompactDataset.concat([dataset, dataset]).nbytes == doubled.nbytes

    ppo_game, _ = real_games["ppo"]
    ppo_dataset = CompactDataset.from_games([ppo_game], "ppo")
    assert ppo_dataset[0].policy_target is None
    ppo_batch = ppo_dataset.collate_batch(np.arange(8, dtype=np.int64))
    assert "policy_targets" not in ppo_batch
    assert ppo_batch["actions_taken"].dtype == np.int64
    assert ppo_batch["advantages"].dtype == np.float32


def test_compact_game_cache_byte_budget_lru_and_errors():
    games = [_synthetic_game("ppo", seed=seed) for seed in range(3)]
    size = games[0].nbytes
    assert all(game.nbytes == size for game in games)
    max_bytes = 2 * size

    cache = CompactGameCache(max_bytes=max_bytes)
    cache.remember(Path("dir"), 0, games[0], {"algorithm": "ppo"})
    cache.remember(Path("dir"), 1, games[1], {"algorithm": "ppo"})
    assert cache.stats() == {
        "games_cached": 2,
        "current_bytes": max_bytes,
        "peak_bytes": max_bytes,
        "max_bytes": max_bytes,
        "hits": 0,
        "misses": 0,
        "evictions": 0,
        "avg_bytes_per_game": float(size),
    }

    assert cache.get(Path("dir"), 0, {"algorithm": "ppo"}) is games[0]
    assert cache.get(Path("dir"), 0, {"algorithm": "mcts"}) is None
    stats = cache.stats()
    assert (stats["hits"], stats["misses"]) == (1, 1)

    cache.remember(Path("dir"), 2, games[2], {"algorithm": "ppo"})
    stats = cache.stats()
    assert stats["games_cached"] == 2
    assert stats["current_bytes"] == max_bytes
    assert stats["peak_bytes"] == max_bytes
    assert stats["evictions"] == 1
    assert cache.get(Path("dir"), 0, {"algorithm": "ppo"}) is games[0]
    assert cache.get(Path("dir"), 1, {"algorithm": "ppo"}) is None
    assert cache.get(Path("dir"), 2, {"algorithm": "ppo"}) is games[2]

    too_small = CompactGameCache(max_bytes=size - 1)
    with pytest.raises(ValueError, match="max_bytes"):
        too_small.remember(Path("dir"), 0, games[0], {"algorithm": "ppo"})
    assert too_small.stats()["current_bytes"] == 0

    count_cache = experiment.GameCache(2)
    count_cache.remember(Path("dir"), 0, games[0], {"algorithm": "ppo"})
    count_cache.remember(Path("dir"), 1, games[1], {"algorithm": "ppo"})
    count_cache.remember(Path("dir"), 2, games[2], {"algorithm": "ppo"})
    assert count_cache.stats()["games_cached"] == 2
    assert count_cache.stats()["evictions"] == 1
    assert count_cache._cache.get(Path("dir"), 0) is None
    assert count_cache._cache.get(Path("dir"), 2) is games[2]


def test_shared_compact_arena_alignment_and_close(real_games):
    game, _config = real_games["mcts"]
    dataset = CompactDataset.from_games([game, game], "mcts")
    arena = SharedCompactArena(dataset)
    assert arena.descriptor >= 0
    assert arena.fd >= 0
    assert arena.used_bytes > 0
    nonempty_offsets = [
        offset for name, (offset, _shape, _dtype) in arena.layout.items()
        if getattr(dataset, name).nbytes > 0
    ]
    assert all(offset % 64 == 0 for offset in nonempty_offsets)
    assert arena.used_bytes <= arena.capacity

    path = arena.path
    descriptor = os.open(path, os.O_RDONLY)
    try:
        mapping = mmap.mmap(descriptor, arena.capacity, access=mmap.ACCESS_READ)
        try:
            for name, (offset, shape, dtype) in arena.layout.items():
                expected = getattr(dataset, name)
                actual = np.ndarray(
                    shape, dtype=np.dtype(dtype), buffer=mapping, offset=offset,
                )
                np.testing.assert_array_equal(actual, expected)
        finally:
            mapping.close()
    finally:
        os.close(descriptor)

    arena.close()
    arena.close()
    assert arena.closed
    assert arena.fd == -1
    assert not os.path.exists(path)


def test_compact_prefetcher_serial_matches_parallel_and_cleans_up(real_games):
    game, _config = real_games["mcts"]
    dataset = CompactDataset.from_games([game], "mcts")
    batches = [
        np.arange(start, min(start + 32, len(dataset)), dtype=np.int64)
        for start in range(0, min(len(dataset), 160), 32)
    ]
    assert len(batches) >= 3

    serial, serial_pids = _drain_batches(dataset, batches, workers=0)
    assert serial_pids == ()

    with CompactBatchPrefetcher(dataset, workers=2, algorithm="mcts") as probe:
        assert probe.max_inflight == 4
        pids = tuple(probe.pids)
        assert len(pids) == 2 and len(set(pids)) == 2
    for pid in pids:
        _assert_process_gone(pid)

    parallel, parallel_pids = _drain_batches(dataset, batches, workers=2)
    assert len(parallel_pids) == 2
    for pid in parallel_pids:
        _assert_process_gone(pid)
    for left, right in zip(serial, parallel, strict=True):
        assert left.keys() == right.keys()
        for name in left:
            np.testing.assert_array_equal(left[name], right[name])


def test_compact_prefetcher_close_discards_unconsumed_batches(real_games):
    game, _config = real_games["mcts"]
    dataset = CompactDataset.from_games([game], "mcts")
    prefetcher = CompactBatchPrefetcher(
        dataset, workers=2, algorithm="mcts", max_inflight=4,
    )
    pids = tuple(prefetcher.pids)
    for start in range(0, 4 * 16, 16):
        prefetcher.submit(np.arange(start, start + 16, dtype=np.int64))
    first = prefetcher.next_batch()
    assert first["states"].shape[0] == 16
    prefetcher.close()
    assert prefetcher.closed
    assert prefetcher.arena is not None and prefetcher.arena.closed
    for pid in pids:
        _assert_process_gone(pid)
    with pytest.raises(RuntimeError, match="closed"):
        prefetcher.next_batch()
    with pytest.raises(RuntimeError, match="closed"):
        prefetcher.submit(np.arange(4, dtype=np.int64))


def test_compact_prefetcher_reports_worker_failure_and_cleans_up(real_games):
    game, _config = real_games["mcts"]
    dataset = CompactDataset.from_games([game], "mcts")
    prefetcher = CompactBatchPrefetcher(dataset, workers=2, algorithm="mcts")
    pids = tuple(prefetcher.pids)
    try:
        prefetcher.submit(np.asarray([len(dataset) + 1000], dtype=np.int64))
        with pytest.raises(RuntimeError) as error:
            prefetcher.next_batch()
    finally:
        prefetcher.close(abort=True)
    message = str(error.value)
    assert "PID" in message
    assert "Traceback" in message
    assert "IndexError" in message
    assert any(str(pid) in message for pid in pids)
    assert prefetcher.closed
    assert prefetcher.arena is not None and prefetcher.arena.closed
    for pid in pids:
        _assert_process_gone(pid)


def test_mcts_search_batch_native_allows_missing_root_inputs():
    model = _new_model(_model_config("mcts"))
    device = torch.device("cpu")
    env = BurgundyEnv()
    request = env.reset(3, 1, 0, choose_starting_castles=True).request
    results = mcts_search_batch(
        [env.state], [request], None, model, device, [Random(17)],
        simulations=2, search_backend="native",
    )
    assert len(results) == 1
    assert sum(results[0].policy.tolist()) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="root_inputs"):
        mcts_search_batch(
            [env.state], [request], None, model, device, [Random(17)],
            simulations=2, search_backend="python",
        )
    with pytest.raises(ValueError, match="root_inputs"):
        mcts_search_batch(
            [env.state], [request], [], model, device, [Random(17)],
            simulations=2, search_backend="python",
        )
    with pytest.raises(ValueError, match="equal lengths"):
        mcts_search_batch(
            [env.state], [request], None, model, device, [],
            simulations=2, search_backend="native",
        )


def test_native_mcts_collection_skips_python_encode(monkeypatch):
    config = _model_config("mcts", seed=5)
    model = _new_model(config)

    def fail_encode(*args, **kwargs):
        raise AssertionError("native MCTS collection must not call python encode")

    monkeypatch.setattr(train, "encode", fail_encode)
    spec = GameSpec(0, config.seed, config.board, 0)
    active = next(collect_games(
        model, config, torch.device("cpu"), [spec], defaultdict(float), record=False,
    ))
    assert active.compact_game is not None
    assert active.compact_game.nbytes < 150_000
    examples = active.examples
    assert len(examples) == len(active.compact_game.players)
    assert all(example.policy_target is not None for example in examples)


@pytest.mark.parametrize("algorithm", ["ppo", "mcts"])
def test_validate_list_and_compact_equivalence(real_games, algorithm):
    game, config = real_games[algorithm]
    dataset = CompactDataset.from_games([game], algorithm)
    list_examples = dataset.to_examples()
    model = _new_model(config).eval()
    validation_config = replace(config, batch_size=49)
    device = torch.device("cpu")

    list_result = experiment.validate(model, list_examples, validation_config, device)
    compact_result = experiment.validate(model, dataset, validation_config, device)

    assert compact_result["positions"] == list_result["positions"]
    assert compact_result["policy_positions"] == list_result["policy_positions"]
    for name in ("policy_ce", "policy_kl", "value_mse"):
        if list_result[name] is None:
            assert compact_result[name] is None
        else:
            assert compact_result[name] == pytest.approx(
                list_result[name], rel=0, abs=1e-6,
            )
    assert len(compact_result["probes"]) == len(list_result["probes"]) > 0
    for left, right in zip(list_result["probes"], compact_result["probes"], strict=True):
        assert left["position"] == right["position"]
        assert left["predicted_action"] == right["predicted_action"]
        assert left["played_action"] == right["played_action"]
        assert left["value"] == pytest.approx(right["value"], rel=0, abs=1e-6)
        assert left["terminal_reward"] == pytest.approx(
            right["terminal_reward"], rel=0, abs=1e-6,
        )


class _Interrupted(Exception):
    pass


def _run_update_once(
    examples,
    config: TrainConfig,
    *,
    workers: int,
    resumed: bool,
) -> tuple[PolicyValueNet, torch.optim.Optimizer, dict[str, float]]:
    device = torch.device("cpu")
    worker_config = replace(config, training_workers=workers)
    model = _new_model(config)
    optimizer = _new_optimizer(model, config)
    progress = None
    if resumed:
        saved: dict = {}
        interrupt_config = replace(
            worker_config,
            checkpoint_every_steps=2,
            checkpoint_every_seconds=1000.0,
        )

        def capture(snapshot: dict) -> None:
            if snapshot["steps"] == 2:
                saved["model"] = copy.deepcopy(model.state_dict())
                saved["optimizer"] = copy.deepcopy(optimizer.state_dict())
                saved["progress"] = copy.deepcopy(snapshot)
                raise _Interrupted

        with pytest.raises(_Interrupted):
            update_model(
                model,
                optimizer,
                examples,
                interrupt_config,
                device,
                torch.Generator().manual_seed(7),
                on_progress=capture,
            )
        model = _new_model(config)
        optimizer = _new_optimizer(model, config)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        progress = saved["progress"]
    metrics = update_model(
        model,
        optimizer,
        examples,
        worker_config,
        device,
        torch.Generator().manual_seed(7),
        progress=progress,
    )
    return model, optimizer, metrics


def _assert_models_close(left: PolicyValueNet, right: PolicyValueNet, *, atol: float) -> None:
    left_state = left.state_dict()
    right_state = right.state_dict()
    assert left_state.keys() == right_state.keys()
    for name in left_state:
        torch.testing.assert_close(left_state[name], right_state[name], rtol=0, atol=atol)


def _assert_optimizers_close(
    left: torch.optim.Optimizer,
    right: torch.optim.Optimizer,
    *,
    atol: float,
) -> None:
    left_state = left.state_dict()
    right_state = right.state_dict()
    assert left_state["param_groups"] == right_state["param_groups"]
    assert left_state["state"].keys() == right_state["state"].keys()
    for key, state in left_state["state"].items():
        assert state.keys() == right_state["state"][key].keys()
        for name, value in state.items():
            other = right_state["state"][key][name]
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, other, rtol=0, atol=atol)
            else:
                assert value == other


@pytest.mark.parametrize("algorithm", ["ppo", "mcts"])
def test_update_model_list_serial_and_prefetch_equivalence(real_games, algorithm):
    game, config = real_games[algorithm]
    dataset = CompactDataset.from_games([game], algorithm)
    list_examples = dataset.to_examples()
    assert len(dataset) > 128

    runs = {}
    variants = (
        ("list", list_examples, 0),
        ("serial", dataset, 0),
        ("prefetch", dataset, 2),
    )
    for label, examples, workers in variants:
        for resumed in (False, True):
            runs[(label, resumed)] = _run_update_once(
                examples, config, workers=workers, resumed=resumed,
            )

    for resumed in (False, True):
        serial_model, serial_optimizer, serial_metrics = runs[("serial", resumed)]
        prefetch_model, prefetch_optimizer, prefetch_metrics = runs[("prefetch", resumed)]
        _assert_models_close(serial_model, prefetch_model, atol=0)
        _assert_optimizers_close(serial_optimizer, prefetch_optimizer, atol=0)
        assert serial_metrics == prefetch_metrics

        list_model, list_optimizer, list_metrics = runs[("list", resumed)]
        _assert_models_close(list_model, prefetch_model, atol=1e-6)
        _assert_optimizers_close(list_optimizer, prefetch_optimizer, atol=1e-6)
        for name in ("policy_loss", "value_loss", "entropy"):
            assert list_metrics[name] == pytest.approx(
                prefetch_metrics[name], rel=0, abs=1e-6,
            )

    for label in ("list", "serial", "prefetch"):
        continuous_model, continuous_optimizer, continuous_metrics = runs[(label, False)]
        resumed_model, resumed_optimizer, resumed_metrics = runs[(label, True)]
        _assert_models_close(continuous_model, resumed_model, atol=0)
        _assert_optimizers_close(continuous_optimizer, resumed_optimizer, atol=0)
        for name in ("policy_loss", "value_loss", "entropy"):
            assert continuous_metrics[name] == pytest.approx(
                resumed_metrics[name], rel=0, abs=1e-12,
            )


def _play_random_game(seed: int, algorithm: str):
    env = BurgundyEnv()
    timestep = env.reset(seed, 1, 1, choose_starting_castles=True)
    rng = Random(seed ^ 0xA11CE)
    records = []
    while not timestep.terminated:
        request = timestep.request
        index = rng.randrange(len(request.legal_actions))
        if algorithm == "mcts":
            target = torch.zeros(len(request.legal_actions), dtype=torch.float32)
            target[index] = 1.0
            extra = {}
            if len(request.legal_actions) > 1:
                extra = {
                    "simulations": 4,
                    "policy_weight": 0.75,
                    "root_value_sum": 0.5,
                    "root_visits": 2,
                }
            record = decision_record(request, index, policy_target=target, **extra)
        else:
            record = decision_record(
                request, index, old_value=0.25, old_log_prob=log(0.5),
            )
        records.append(record)
        timestep = env.step(request.legal_actions[index])
    return env, records


@pytest.mark.parametrize("algorithm", ["ppo", "mcts"])
def test_load_compact_game_matches_full_archive(tmp_path, algorithm):
    seed = 41 + int(algorithm == "mcts")
    env, records = _play_random_game(seed, algorithm)
    path = tmp_path / f"{algorithm}.json"
    write_game(
        path,
        algorithm=algorithm,
        game_index=7,
        seed=seed,
        board=1,
        first_player=1,
        behavior_sha256="b" * 64,
        decisions=records,
        result=env.state.result,
    )
    document = json.loads(path.read_text(encoding="utf-8"))
    full = load_game(path)
    compact = load_compact_game(path)
    from_document = load_compact_game_document(document, path=path)

    for candidate in (compact, from_document):
        assert candidate.algorithm == algorithm
        assert candidate.players.tolist() == [entry.player for entry in full.decisions]
        assert candidate.actions.tolist() == [entry.action for entry in full.decisions]
        assert candidate.candidate_counts.tolist() == [
            len(entry.decision.actions) for entry in full.decisions
        ]
        for index, entry in enumerate(full.decisions):
            assert float(candidate.old_values[index]) == pytest.approx(
                entry.old_value, rel=0, abs=1e-6,
            )
            assert float(candidate.old_log_probs[index]) == pytest.approx(
                entry.old_log_prob, rel=0, abs=1e-6,
            )
            assert float(candidate.policy_weights[index]) == pytest.approx(
                entry.policy_weight, rel=0, abs=1e-6,
            )
            assert float(candidate.root_value_sums[index]) == pytest.approx(
                entry.root_value_sum, rel=0, abs=1e-6,
            )
            assert int(candidate.root_visits[index]) == entry.root_visits
            assert int(candidate.simulations[index]) == entry.simulations
            start = int(candidate.policy_target_offsets[index])
            end = int(candidate.policy_target_offsets[index + 1])
            if algorithm == "mcts":
                assert entry.policy_target is not None
                torch.testing.assert_close(
                    torch.from_numpy(candidate.policy_targets_flat[start:end]),
                    entry.policy_target,
                    rtol=0,
                    atol=1e-6,
                )
            else:
                assert entry.policy_target is None
                assert start == end == 0
        assert candidate.rewards == tuple(float(value) for value in full.rewards)
        decoded = candidate.decode_decisions()
        for decision, archived in zip(decoded, full.decisions, strict=True):
            torch.testing.assert_close(
                decision.state, archived.decision.state, rtol=0, atol=1e-6,
            )
            torch.testing.assert_close(
                decision.actions, archived.decision.actions, rtol=0, atol=1e-6,
            )
        assert candidate.nbytes < 150_000


def test_load_compact_game_rejects_tampered_archives(tmp_path):
    seed = 59
    env, records = _play_random_game(seed, "ppo")
    document = game_document(
        algorithm="ppo",
        game_index=4,
        seed=seed,
        board=1,
        first_player=1,
        behavior_sha256="c" * 64,
        decisions=records,
        result=env.state.result,
    )
    path = tmp_path / "bad.json"
    assert load_compact_game_document(document, path=path).rewards == (
        float(env.state.result.payoffs[0]), float(env.state.result.payoffs[1]),
    )

    def reject(mutate) -> None:
        tampered = copy.deepcopy(document)
        mutate(tampered)
        with pytest.raises(ValueError):
            load_compact_game_document(tampered, path=path)

    reject(lambda doc: doc["decisions"][0].__setitem__(
        "player", 1 - doc["decisions"][0]["player"],
    ))
    reject(lambda doc: doc["decisions"][0].__setitem__(
        "candidate_count", doc["decisions"][0]["candidate_count"] + 1,
    ))
    reject(lambda doc: doc["result"]["scores"].__setitem__(
        0, doc["result"]["scores"][0] + 1,
    ))
    reject(lambda doc: doc["result"].__setitem__(
        "occupied", [doc["result"]["occupied"][0] + 1, doc["result"]["occupied"][1]],
    ))
    reject(lambda doc: doc["result"].__setitem__("winner", 1 - doc["result"]["winner"]))
    reject(lambda doc: doc["result"]["payoffs"].__setitem__(
        0, doc["result"]["payoffs"][0] + 1.0,
    ))
    reject(lambda doc: doc.__setitem__("rewards", [0.5, 0.5]))
    reject(lambda doc: doc.__setitem__("archive_schema", 1))
    reject(lambda doc: doc.__setitem__("encoding_version", "incompatible"))
    with pytest.raises(ValueError):
        load_compact_game_document(document, path=path, expected={"algorithm": "mcts"})


@pytest.mark.parametrize(
    "overrides",
    [
        {"cache_mib": 0},
        {"cache_mib": -1},
        {"cache_mib": 1.5},
        {"cache_mib": True},
        {"cache_mib": "64"},
        {"training_workers": -1},
        {"training_workers": 1.5},
        {"training_workers": True},
        {"training_workers": "2"},
    ],
)
def test_validate_config_rejects_invalid_execution_options(overrides):
    with pytest.raises(ValueError):
        experiment._validate_config(_model_config("mcts", **overrides))


@pytest.mark.parametrize(
    "arguments",
    [
        ["--cache-mib", "0"],
        ["--cache-mib", "-4"],
        ["--training-workers", "-1"],
    ],
)
def test_train_cli_rejects_invalid_execution_options(tmp_path, arguments):
    with pytest.raises(SystemExit) as error:
        train.main(["--output", str(tmp_path / "invalid.pt"), *arguments])
    assert error.value.code == 2


def test_resume_allows_changing_cache_and_training_workers(tmp_path, monkeypatch):
    def fake_collection(
        directory, model, config, device, specs, teacher_sha, cache, *, holdout=False,
    ):
        return CompactDataset.from_games([], config.algorithm), {
            "games": len(specs), "new_games": 0,
        }

    monkeypatch.setattr(experiment, "_collection", fake_collection)
    monkeypatch.setattr(
        experiment,
        "update_model",
        lambda *args, **kwargs: {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0},
    )
    output = tmp_path / "execution-options.pt"
    base = [
        "--output", str(output),
        "--algorithm", "mcts",
        "--search-backend", "native",
        "--width", "8",
        "--layers", "1",
        "--heads", "2",
        "--games", "1",
        "--holdout-games", "0",
        "--history-games", "0",
        "--eval-pairs", "0",
        "--cache-mib", "64",
        "--training-workers", "0",
    ]
    train.main(base)
    manifest_path = tmp_path / "execution-options.run" / "manifest.json"
    manifest = experiment.read_json(manifest_path)
    assert manifest["config"]["cache_mib"] == 64
    assert manifest["config"]["training_workers"] == 0

    train.main([
        "--output", str(output),
        "--resume",
        "--cache-mib", "128",
        "--training-workers", "2",
    ])
    assert (tmp_path / "execution-options.run/rounds/round-000002/summary.json").is_file()
    assert experiment.read_json(manifest_path)["config"]["cache_mib"] == 64

    with pytest.raises(SystemExit) as error:
        train.main(["--output", str(output), "--resume", "--width", "16"])
    assert error.value.code == 2
