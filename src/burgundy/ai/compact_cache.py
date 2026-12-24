"""Compact, byte-budgeted NumPy storage for self-play training games."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import native
from .encoding import ACTION_FEATURE_SIZE, STATE_SIZE, EncodedDecision


_ALGORITHMS = frozenset({"ppo", "mcts"})
_ARRAY_FIELDS = (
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
_ARRAY_DTYPES = {
    "positions": np.dtype(np.uint8),
    "players": np.dtype(np.uint8),
    "actions": np.dtype(np.uint16),
    "candidate_counts": np.dtype(np.uint16),
    "old_values": np.dtype(np.float32),
    "old_log_probs": np.dtype(np.float32),
    "advantages": np.dtype(np.float32),
    "value_targets": np.dtype(np.float32),
    "policy_weights": np.dtype(np.float32),
    "root_value_sums": np.dtype(np.float32),
    "root_visits": np.dtype(np.int32),
    "simulations": np.dtype(np.int32),
    "policy_target_offsets": np.dtype(np.int32),
    "policy_targets_flat": np.dtype(np.float32),
}


def _validate_algorithm(algorithm: str) -> str:
    if algorithm not in _ALGORITHMS:
        raise ValueError(f"algorithm must be one of {sorted(_ALGORITHMS)}")
    return algorithm


def _as_buffer_array(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _prepare_output(
    value: Any, shape: tuple[int, ...], dtype: np.dtype, name: str,
) -> np.ndarray:
    if value is None:
        return np.empty(shape, dtype=dtype)
    array = _as_buffer_array(value)
    if array.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype}")
    if array.shape == shape:
        if not array.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
        return array
    if (
        array.ndim == len(shape)
        and array.ndim > 0
        and array.shape[1:] == shape[1:]
        and array.shape[0] >= shape[0]
    ):
        view = array[: shape[0]]
        if not view.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
        return view
    required = int(np.prod(shape, dtype=np.int64))
    if array.ndim == 1 and array.size >= required:
        return array[:required].reshape(shape)
    raise ValueError(f"{name} must have shape {shape}")


def _offsets_from_counts(candidate_counts: np.ndarray) -> np.ndarray:
    offsets = np.zeros(len(candidate_counts) + 1, dtype=np.int64)
    if len(candidate_counts):
        np.cumsum(candidate_counts, dtype=np.int64, out=offsets[1:])
    if offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("policy target offsets exceed int32 range")
    return offsets.astype(np.int32, copy=False)


@dataclass(slots=True)
class CompactGame:
    """One complete game with packed public positions and flat labels."""

    algorithm: str
    positions: np.ndarray
    players: np.ndarray
    actions: np.ndarray
    candidate_counts: np.ndarray
    old_values: np.ndarray
    old_log_probs: np.ndarray
    advantages: np.ndarray
    value_targets: np.ndarray
    policy_weights: np.ndarray
    root_value_sums: np.ndarray
    root_visits: np.ndarray
    simulations: np.ndarray
    policy_target_offsets: np.ndarray
    policy_targets_flat: np.ndarray
    rewards: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _validate_algorithm(self.algorithm)
        for name in _ARRAY_FIELDS:
            value = getattr(self, name)
            if not isinstance(value, np.ndarray):
                value = np.asarray(value, dtype=_ARRAY_DTYPES[name])
            elif value.dtype != _ARRAY_DTYPES[name]:
                value = value.astype(_ARRAY_DTYPES[name], copy=False)
            setattr(self, name, np.ascontiguousarray(value, dtype=_ARRAY_DTYPES[name]))
        steps = int(self.positions.shape[0])
        if self.positions.ndim != 2 or self.positions.shape[1] != native.PUBLIC_POSITION_SIZE:
            raise ValueError("positions must have shape [T, PUBLIC_POSITION_SIZE]")
        if self.players.shape != (steps,) or self.actions.shape != (steps,):
            raise ValueError("players and actions must have shape [T]")
        if self.candidate_counts.shape != (steps,):
            raise ValueError("candidate_counts must have shape [T]")
        for name in (
            "old_values", "old_log_probs", "advantages", "value_targets",
            "policy_weights", "root_value_sums", "root_visits", "simulations",
        ):
            if getattr(self, name).shape != (steps,):
                raise ValueError(f"{name} must have shape [T]")
        if self.policy_target_offsets.shape != (steps + 1,):
            raise ValueError("policy_target_offsets must have shape [T + 1]")
        if self.policy_targets_flat.ndim != 1:
            raise ValueError("policy_targets_flat must be one-dimensional")
        if self.algorithm == "ppo":
            if self.policy_targets_flat.size:
                raise ValueError("PPO game policy_targets_flat must be empty")
            if np.any(self.policy_target_offsets):
                raise ValueError("PPO game policy_target_offsets must be all zero")
        else:
            expected_offsets = _offsets_from_counts(self.candidate_counts)
            if not np.array_equal(self.policy_target_offsets, expected_offsets):
                raise ValueError("MCTS game policy_target_offsets do not match candidate counts")
            if len(self.policy_targets_flat) != int(expected_offsets[-1]):
                raise ValueError("MCTS game policy_targets_flat length does not match offsets")

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in _ARRAY_FIELDS)

    def assign_targets(
        self,
        rewards: Sequence[float],
        *,
        holdout: bool = False,
        gae_lambda: float = 0.95,
    ) -> None:
        """Apply the same PPO/MCTS target semantics as the list-based trainer."""
        if len(rewards) != 2:
            raise ValueError("rewards must contain two entries")
        reward_pair = (float(rewards[0]), float(rewards[1]))
        self.rewards = reward_pair
        players = self.players.astype(np.int64, copy=False)
        reward_array = np.asarray(reward_pair, dtype=np.float32)
        if holdout or self.algorithm == "mcts":
            self.value_targets[:] = reward_array[players]
            return

        steps = len(players)
        advantages = np.empty(steps, dtype=np.float32)
        value_targets = np.empty(steps, dtype=np.float32)
        next_old_value = 0.0
        next_advantage = 0.0
        next_player = 0
        has_next = False
        for index in range(steps - 1, -1, -1):
            old_value = float(self.old_values[index])
            player = int(players[index])
            if not has_next:
                advantage = reward_pair[player] - old_value
            else:
                sign = 1.0 if player == next_player else -1.0
                advantage = (
                    sign * (next_old_value + gae_lambda * next_advantage)
                    - old_value
                )
            advantages[index] = advantage
            value_targets[index] = old_value + advantage
            next_old_value = old_value
            next_advantage = advantage
            next_player = player
            has_next = True
        self.advantages[:] = advantages
        self.value_targets[:] = value_targets

    def decode_decisions(self, indices: np.ndarray | None = None) -> list[EncodedDecision]:
        if indices is None:
            index_array = np.arange(len(self.players), dtype=np.int64)
        else:
            index_array = np.asarray(indices, dtype=np.int64)
        if len(index_array) == 0:
            return []
        positions = np.ascontiguousarray(self.positions[index_array])
        counts = self.candidate_counts[index_array]
        max_actions = int(counts.max())
        states = np.empty((len(index_array), STATE_SIZE), dtype=np.float32)
        actions = np.zeros(
            (len(index_array), max_actions, ACTION_FEATURE_SIZE), dtype=np.float32,
        )
        mask = np.zeros((len(index_array), max_actions), dtype=np.bool_)
        native.encode_public_positions_batch(positions, states, actions, mask)
        return [
            EncodedDecision(
                state=torch.from_numpy(states[row].copy()),
                actions=torch.from_numpy(actions[row, : int(counts[row])].copy()),
            )
            for row in range(len(index_array))
        ]

    def to_examples(self) -> list[Any]:
        from .train import Example

        decisions = self.decode_decisions()
        examples = []
        for index, decision in enumerate(decisions):
            target = None
            if self.algorithm == "mcts":
                start = int(self.policy_target_offsets[index])
                end = int(self.policy_target_offsets[index + 1])
                target = torch.from_numpy(self.policy_targets_flat[start:end].copy())
            examples.append(Example(
                decision,
                int(self.players[index]),
                int(self.actions[index]),
                float(self.old_values[index]),
                float(self.old_log_probs[index]),
                target,
                advantage=float(self.advantages[index]),
                value_target=float(self.value_targets[index]),
                policy_weight=float(self.policy_weights[index]),
                root_value_sum=float(self.root_value_sums[index]),
                root_visits=int(self.root_visits[index]),
                simulations=int(self.simulations[index]),
            ))
        return examples


class CompactSample:
    """Lightweight view over one position in a :class:`CompactDataset`."""

    __slots__ = ("_dataset", "index", "_decision")

    def __init__(self, dataset: CompactDataset, index: int):
        self._dataset = dataset
        self.index = index
        self._decision: EncodedDecision | None = None

    @property
    def player(self) -> int:
        return int(self._dataset.players[self.index])

    @property
    def action(self) -> int:
        return int(self._dataset.actions[self.index])

    @property
    def candidate_count(self) -> int:
        return int(self._dataset.candidate_counts[self.index])

    @property
    def old_value(self) -> float:
        return float(self._dataset.old_values[self.index])

    @property
    def old_log_prob(self) -> float:
        return float(self._dataset.old_log_probs[self.index])

    @property
    def advantage(self) -> float:
        return float(self._dataset.advantages[self.index])

    @property
    def value_target(self) -> float:
        return float(self._dataset.value_targets[self.index])

    @property
    def policy_weight(self) -> float:
        return float(self._dataset.policy_weights[self.index])

    @property
    def root_value_sum(self) -> float:
        return float(self._dataset.root_value_sums[self.index])

    @property
    def root_visits(self) -> int:
        return int(self._dataset.root_visits[self.index])

    @property
    def simulations(self) -> int:
        return int(self._dataset.simulations[self.index])

    @property
    def policy_target(self) -> torch.Tensor | None:
        if self._dataset.algorithm == "ppo":
            return None
        start = int(self._dataset.policy_target_offsets[self.index])
        end = int(self._dataset.policy_target_offsets[self.index + 1])
        return torch.from_numpy(self._dataset.policy_targets_flat[start:end].copy())

    @property
    def decision(self) -> EncodedDecision:
        if self._decision is None:
            index = np.asarray([self.index], dtype=np.int64)
            self._decision = self._dataset._decode_decisions(index)[0]
        return self._decision


class CompactDataset:
    """Contiguous compact arrays assembled from complete games."""

    algorithm: str
    positions: np.ndarray
    players: np.ndarray
    actions: np.ndarray
    candidate_counts: np.ndarray
    old_values: np.ndarray
    old_log_probs: np.ndarray
    advantages: np.ndarray
    value_targets: np.ndarray
    policy_weights: np.ndarray
    root_value_sums: np.ndarray
    root_visits: np.ndarray
    simulations: np.ndarray
    policy_target_offsets: np.ndarray
    policy_targets_flat: np.ndarray
    game_lengths: tuple[int, ...]

    @classmethod
    def _from_arrays(
        cls,
        arrays: dict[str, np.ndarray],
        algorithm: str,
        game_lengths: Sequence[int] | None = None,
    ) -> CompactDataset:
        dataset = object.__new__(cls)
        dataset.algorithm = _validate_algorithm(algorithm)
        for name in _ARRAY_FIELDS:
            if name not in arrays:
                raise ValueError(f"missing compact dataset array: {name}")
            setattr(
                dataset,
                name,
                np.ascontiguousarray(arrays[name], dtype=_ARRAY_DTYPES[name]),
            )
        steps = len(dataset.players)
        if dataset.positions.ndim != 2 or dataset.positions.shape[1] != native.PUBLIC_POSITION_SIZE:
            raise ValueError("positions must have shape [T, PUBLIC_POSITION_SIZE]")
        if dataset.positions.shape[0] != steps:
            raise ValueError("positions and players must have the same length")
        for name in (
            "players", "actions", "candidate_counts", "old_values", "old_log_probs",
            "advantages", "value_targets", "policy_weights", "root_value_sums",
            "root_visits", "simulations",
        ):
            if getattr(dataset, name).shape != (steps,):
                raise ValueError(f"{name} must have shape [T]")
        if dataset.policy_target_offsets.shape != (steps + 1,):
            raise ValueError("policy_target_offsets must have shape [T + 1]")
        if dataset.policy_targets_flat.ndim != 1:
            raise ValueError("policy_targets_flat must be one-dimensional")
        if dataset.algorithm == "ppo":
            if dataset.policy_targets_flat.size:
                raise ValueError("PPO dataset policy_targets_flat must be empty")
            if np.any(dataset.policy_target_offsets):
                raise ValueError("PPO dataset policy_target_offsets must be all zero")
        else:
            expected_offsets = _offsets_from_counts(dataset.candidate_counts)
            if not np.array_equal(dataset.policy_target_offsets, expected_offsets):
                raise ValueError("MCTS policy_target_offsets do not match candidate counts")
            if len(dataset.policy_targets_flat) != int(expected_offsets[-1]):
                raise ValueError("MCTS policy_targets_flat length does not match offsets")
        if game_lengths is None:
            dataset.game_lengths = (steps,) if steps else ()
        else:
            dataset.game_lengths = tuple(int(length) for length in game_lengths)
            if any(length < 1 for length in dataset.game_lengths):
                raise ValueError("game lengths must be positive")
            if sum(dataset.game_lengths) != steps:
                raise ValueError("game lengths do not match the number of positions")
        return dataset

    @classmethod
    def from_games(
        cls, games: Sequence[CompactGame], algorithm: str,
    ) -> CompactDataset:
        _validate_algorithm(algorithm)
        game_list = list(games)
        for game in game_list:
            if not isinstance(game, CompactGame):
                raise TypeError("games must contain CompactGame entries")
            if game.algorithm != algorithm:
                raise ValueError("all games must use the requested algorithm")

        game_lengths = tuple(len(game.players) for game in game_list)
        if game_list:
            if algorithm == "mcts":
                for game in game_list:
                    expected = _offsets_from_counts(game.candidate_counts)
                    if not np.array_equal(game.policy_target_offsets, expected):
                        raise ValueError("game policy_target_offsets do not match candidate counts")
                    if len(game.policy_targets_flat) != int(expected[-1]):
                        raise ValueError("game policy_targets_flat length does not match offsets")
            else:
                for game in game_list:
                    if game.policy_targets_flat.size or np.any(game.policy_target_offsets):
                        raise ValueError("PPO game must not contain policy targets")

            arrays = {
                "positions": np.concatenate([game.positions for game in game_list], axis=0),
                "players": np.concatenate([game.players for game in game_list]),
                "actions": np.concatenate([game.actions for game in game_list]),
                "candidate_counts": np.concatenate(
                    [game.candidate_counts for game in game_list],
                ),
                "old_values": np.concatenate([game.old_values for game in game_list]),
                "old_log_probs": np.concatenate([game.old_log_probs for game in game_list]),
                "advantages": np.concatenate([game.advantages for game in game_list]),
                "value_targets": np.concatenate([game.value_targets for game in game_list]),
                "policy_weights": np.concatenate([game.policy_weights for game in game_list]),
                "root_value_sums": np.concatenate(
                    [game.root_value_sums for game in game_list],
                ),
                "root_visits": np.concatenate([game.root_visits for game in game_list]),
                "simulations": np.concatenate([game.simulations for game in game_list]),
            }
        else:
            steps = 0
            arrays = {
                "positions": np.empty((0, native.PUBLIC_POSITION_SIZE), dtype=np.uint8),
                "players": np.empty(0, dtype=np.uint8),
                "actions": np.empty(0, dtype=np.uint16),
                "candidate_counts": np.empty(0, dtype=np.uint16),
                "old_values": np.empty(0, dtype=np.float32),
                "old_log_probs": np.empty(0, dtype=np.float32),
                "advantages": np.empty(0, dtype=np.float32),
                "value_targets": np.empty(0, dtype=np.float32),
                "policy_weights": np.empty(0, dtype=np.float32),
                "root_value_sums": np.empty(0, dtype=np.float32),
                "root_visits": np.empty(0, dtype=np.int32),
                "simulations": np.empty(0, dtype=np.int32),
            }
            del steps
        if algorithm == "mcts":
            arrays["policy_target_offsets"] = _offsets_from_counts(
                arrays["candidate_counts"],
            )
            arrays["policy_targets_flat"] = (
                np.concatenate([game.policy_targets_flat for game in game_list])
                if game_list else np.empty(0, dtype=np.float32)
            )
        else:
            arrays["policy_target_offsets"] = np.zeros(
                len(arrays["players"]) + 1, dtype=np.int32,
            )
            arrays["policy_targets_flat"] = np.empty(0, dtype=np.float32)
        return cls._from_arrays(arrays, algorithm, game_lengths)

    @classmethod
    def concat(
        cls, datasets: Sequence[CompactDataset], algorithm: str | None = None,
    ) -> CompactDataset:
        dataset_list = list(datasets)
        if not dataset_list:
            if algorithm is None:
                raise ValueError("algorithm is required when concatenating no datasets")
            return cls.from_games([], algorithm)
        if algorithm is None:
            algorithm = dataset_list[0].algorithm
        for dataset in dataset_list:
            if not isinstance(dataset, CompactDataset):
                raise TypeError("datasets must contain CompactDataset entries")
            if dataset.algorithm != algorithm:
                raise ValueError("all datasets must use the same algorithm")
        if len(dataset_list) == 1:
            return dataset_list[0]

        arrays = {
            name: np.concatenate(
                [getattr(dataset, name) for dataset in dataset_list], axis=0,
            )
            for name in (
                "positions", "players", "actions", "candidate_counts", "old_values",
                "old_log_probs", "advantages", "value_targets", "policy_weights",
                "root_value_sums", "root_visits", "simulations",
            )
        }
        if algorithm == "mcts":
            arrays["policy_target_offsets"] = _offsets_from_counts(
                arrays["candidate_counts"],
            )
            arrays["policy_targets_flat"] = np.concatenate(
                [dataset.policy_targets_flat for dataset in dataset_list],
            )
        else:
            arrays["policy_target_offsets"] = np.zeros(
                len(arrays["players"]) + 1, dtype=np.int32,
            )
            arrays["policy_targets_flat"] = np.empty(0, dtype=np.float32)
        game_lengths = tuple(
            length
            for dataset in dataset_list
            for length in dataset.game_lengths
        )
        return cls._from_arrays(arrays, algorithm, game_lengths)

    def with_advantages(self, advantages: np.ndarray) -> CompactDataset:
        values = np.ascontiguousarray(advantages, dtype=np.float32)
        if values.shape != self.advantages.shape:
            raise ValueError("advantages must have shape [T]")
        clone = object.__new__(CompactDataset)
        clone.algorithm = self.algorithm
        for name in _ARRAY_FIELDS:
            setattr(clone, name, values if name == "advantages" else getattr(self, name))
        clone.game_lengths = self.game_lengths
        return clone

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in _ARRAY_FIELDS)

    @property
    def num_games(self) -> int:
        return len(self.game_lengths)

    def __len__(self) -> int:
        return len(self.players)

    def __getitem__(self, index: int | slice) -> CompactSample | list[CompactSample]:
        if isinstance(index, slice):
            return [CompactSample(self, position) for position in range(*index.indices(len(self)))]
        position = int(index)
        if position < 0:
            position += len(self)
        if not 0 <= position < len(self):
            raise IndexError("compact dataset index out of range")
        return CompactSample(self, position)

    def __iter__(self) -> Iterator[CompactSample]:
        for position in range(len(self)):
            yield CompactSample(self, position)

    def _decode_decisions(self, indices: np.ndarray) -> list[EncodedDecision]:
        index_array = np.asarray(indices, dtype=np.int64)
        if len(index_array) == 0:
            return []
        positions = np.ascontiguousarray(self.positions[index_array])
        counts = self.candidate_counts[index_array].astype(np.int64, copy=False)
        max_actions = int(counts.max())
        states = np.empty((len(index_array), STATE_SIZE), dtype=np.float32)
        actions = np.zeros(
            (len(index_array), max_actions, ACTION_FEATURE_SIZE), dtype=np.float32,
        )
        mask = np.zeros((len(index_array), max_actions), dtype=np.bool_)
        native.encode_public_positions_batch(positions, states, actions, mask)
        return [
            EncodedDecision(
                state=torch.from_numpy(states[row].copy()),
                actions=torch.from_numpy(actions[row, : int(counts[row])].copy()),
            )
            for row in range(len(index_array))
        ]

    def to_examples(self) -> list[Any]:
        from .train import Example

        decisions = self._decode_decisions(np.arange(len(self), dtype=np.int64))
        examples = []
        for index, decision in enumerate(decisions):
            target = None
            if self.algorithm == "mcts":
                start = int(self.policy_target_offsets[index])
                end = int(self.policy_target_offsets[index + 1])
                target = torch.from_numpy(self.policy_targets_flat[start:end].copy())
            examples.append(Example(
                decision,
                int(self.players[index]),
                int(self.actions[index]),
                float(self.old_values[index]),
                float(self.old_log_probs[index]),
                target,
                advantage=float(self.advantages[index]),
                value_target=float(self.value_targets[index]),
                policy_weight=float(self.policy_weights[index]),
                root_value_sum=float(self.root_value_sums[index]),
                root_visits=int(self.root_visits[index]),
                simulations=int(self.simulations[index]),
            ))
        return examples

    def collate_batch(
        self,
        indices: np.ndarray,
        *,
        states_out: Any = None,
        actions_out: Any = None,
        mask_out: Any = None,
    ) -> dict[str, np.ndarray]:
        index_array = np.asarray(indices)
        if index_array.ndim != 1:
            raise ValueError("indices must be one-dimensional")
        index_array = index_array.astype(np.int64, copy=False)
        rows = len(index_array)
        counts = self.candidate_counts[index_array].astype(np.int64, copy=False)
        max_actions = int(counts.max()) if rows else 0
        positions = np.ascontiguousarray(self.positions[index_array])
        states = _prepare_output(
            states_out, (rows, STATE_SIZE), np.dtype(np.float32), "states_out",
        )
        actions = _prepare_output(
            actions_out,
            (rows, max_actions, ACTION_FEATURE_SIZE),
            np.dtype(np.float32),
            "actions_out",
        )
        mask = _prepare_output(
            mask_out, (rows, max_actions), np.dtype(np.bool_), "mask_out",
        )
        native.encode_public_positions_batch(positions, states, actions, mask)
        batch: dict[str, np.ndarray] = {
            "states": states,
            "actions": actions,
            "mask": mask,
            "value_targets": np.ascontiguousarray(
                self.value_targets[index_array], dtype=np.float32,
            ),
        }
        if self.algorithm == "ppo":
            batch["actions_taken"] = np.ascontiguousarray(
                self.actions[index_array], dtype=np.int64,
            )
            batch["old_log_probs"] = np.ascontiguousarray(
                self.old_log_probs[index_array], dtype=np.float32,
            )
            batch["advantages"] = np.ascontiguousarray(
                self.advantages[index_array], dtype=np.float32,
            )
            return batch

        policy_targets = np.zeros((rows, max_actions), dtype=np.float32)
        offsets = self.policy_target_offsets
        flat = self.policy_targets_flat
        for row in range(rows):
            position = int(index_array[row])
            count = int(counts[row])
            start = int(offsets[position])
            end = int(offsets[position + 1])
            if end - start != count:
                raise ValueError("policy target CSR offsets do not match candidate counts")
            if count:
                policy_targets[row, :count] = flat[start:end]
        batch["policy_targets"] = policy_targets
        batch["policy_weights"] = np.ascontiguousarray(
            self.policy_weights[index_array], dtype=np.float32,
        )
        return batch


@dataclass(slots=True)
class _CacheEntry:
    game: CompactGame
    identity: dict[str, Any]
    nbytes: int


class CompactGameCache:
    """LRU cache for compact games bounded by game count and/or bytes."""

    def __init__(
        self,
        capacity: int | None = None,
        *,
        max_bytes: int | None = None,
    ):
        if capacity is not None and (
            isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0
        ):
            raise ValueError("capacity must be a nonnegative integer or None")
        if max_bytes is not None and (
            isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0
        ):
            raise ValueError("max_bytes must be a positive integer or None")
        self.capacity = capacity
        self.max_bytes = max_bytes
        self.games: OrderedDict[tuple[Path, int], _CacheEntry] = OrderedDict()
        self.current_bytes = 0
        self.peak_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def remember(
        self,
        directory: Path,
        index: int,
        game: CompactGame,
        identity: dict[str, Any],
    ) -> None:
        if not isinstance(game, CompactGame):
            raise TypeError("game must be a CompactGame")
        size = int(game.nbytes)
        if self.max_bytes is not None and size > self.max_bytes:
            raise ValueError(
                f"compact game requires {size} bytes, exceeding cache max_bytes={self.max_bytes}"
            )
        key = (Path(directory), int(index))
        previous = self.games.pop(key, None)
        if previous is not None:
            self.current_bytes -= previous.nbytes
        if self.capacity == 0:
            return
        while self.games and (
            (self.capacity is not None and len(self.games) >= self.capacity)
            or (self.max_bytes is not None and self.current_bytes + size > self.max_bytes)
        ):
            _, entry = self.games.popitem(last=False)
            self.current_bytes -= entry.nbytes
            self.evictions += 1
        self.games[key] = _CacheEntry(game, dict(identity), size)
        self.current_bytes += size
        if self.current_bytes > self.peak_bytes:
            self.peak_bytes = self.current_bytes

    def _lookup(
        self, directory: Path, index: int, expected: dict[str, Any] | None,
    ) -> _CacheEntry | None:
        key = (Path(directory), int(index))
        entry = self.games.get(key)
        if entry is not None and (
            expected is None
            or all(entry.identity.get(name) == value for name, value in expected.items())
        ):
            self.games.move_to_end(key)
            self.hits += 1
            return entry
        self.misses += 1
        return None

    def get(
        self,
        directory: Path,
        index: int,
        expected: dict[str, Any] | None = None,
    ) -> CompactGame | None:
        entry = self._lookup(directory, index, expected)
        return None if entry is None else entry.game

    def stats(self) -> dict[str, int | float | None]:
        games_cached = len(self.games)
        return {
            "games_cached": games_cached,
            "current_bytes": self.current_bytes,
            "peak_bytes": self.peak_bytes,
            "max_bytes": self.max_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "avg_bytes_per_game": (
                self.current_bytes / games_cached if games_cached else 0.0
            ),
        }


__all__ = [
    "CompactDataset",
    "CompactGame",
    "CompactGameCache",
    "CompactSample",
]
