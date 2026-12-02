"""Canonical 2011 (first edition) Castles of Burgundy data.

Facts live in ``data/tiles.json`` and ``data/boards.json``.  This module only
loads and normalises them; it contains no game-flow logic.  The 37-space estate
shape is a slanted-axis hexagon.  Rows are horizontal, and every row is shifted
half a space left relative to the row above, so neighbours are derived from the
stored coordinates instead of being duplicated in the data file.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


_DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Tile:
    id: int
    kind: str
    subtype: str
    count: int
    black: bool


@dataclass(frozen=True)
class Space:
    id: int
    kind: str
    number: int
    region: int
    neighbors: tuple[int, ...]


@dataclass(frozen=True)
class Board:
    id: int
    spaces: tuple[Space, ...]


def _load(name: str) -> dict:
    with (_DATA_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)


_TILE_DATA = _load("tiles.json")
_BOARD_DATA = _load("boards.json")


TILES: tuple[Tile, ...] = tuple(
    Tile(
        id=index,
        kind=kind,
        subtype=subtype,
        count=count,
        black=black,
    )
    for index, (kind, subtype, count, black) in enumerate(_TILE_DATA["tiles"])
)

KNOWLEDGE_BUILDINGS: dict[int, str] = {
    int(number): building
    for number, building in _TILE_DATA["knowledge_buildings"].items()
}


_SPACE_COORDS: tuple[tuple[int, int], ...] = tuple(
    (int(x), int(y)) for x, y in _BOARD_DATA["space_coords"]
)


def _derive_neighbors(coords: tuple[tuple[int, int], ...]) -> tuple[tuple[int, ...], ...]:
    """Derive pointy-top, row-offset hexagon neighbours from (x, y) coordinates."""
    by_coord = {coord: space_id for space_id, coord in enumerate(coords)}
    offsets = ((-1, 0), (1, 0), (0, -1), (-1, -1), (0, 1), (1, 1))
    result = []
    for x, y in coords:
        adjacent = (
            by_coord[(x + dx, y + dy)]
            for dx, dy in offsets
            if (x + dx, y + dy) in by_coord
        )
        result.append(tuple(sorted(adjacent)))
    return tuple(result)


_SPACE_NEIGHBORS = _derive_neighbors(_SPACE_COORDS)


def _build_board(board_id: int, rows: list) -> Board:
    spaces = tuple(
        Space(
            id=space_id,
            kind=kind,
            number=int(number),
            region=int(region),
            neighbors=_SPACE_NEIGHBORS[space_id],
        )
        for space_id, (kind, number, region) in enumerate(rows)
    )
    return Board(id=board_id, spaces=spaces)


# Project key 2 holds the first-edition board 2 (BGA internal 10).
BOARDS: dict[int, Board] = {
    int(board_id): _build_board(int(board_id), rows)
    for board_id, rows in _BOARD_DATA["boards"].items()
}

DEPOT_KINDS: dict[int, tuple[str, ...]] = {
    int(depot): tuple(colors)
    for depot, colors in _BOARD_DATA["depot_kinds"].items()
}

BLACK_DRAW_COUNT: int = int(_BOARD_DATA["black_draw_count"])


def spaces_in_region(board: Board, region: int) -> tuple[int, ...]:
    """Return the space IDs of one region, in ascending order."""
    return tuple(space.id for space in board.spaces if space.region == region)


def _canonical_json() -> str:
    payload = {
        "black_draw_count": BLACK_DRAW_COUNT,
        "boards": [
            {
                "id": board.id,
                "spaces": [
                    [space.id, space.kind, space.number, space.region, list(space.neighbors)]
                    for space in board.spaces
                ],
            }
            for _, board in sorted(BOARDS.items())
        ],
        "depot_kinds": [[depot, list(colors)] for depot, colors in sorted(DEPOT_KINDS.items())],
        "knowledge_buildings": [[number, building] for number, building in sorted(KNOWLEDGE_BUILDINGS.items())],
        "tiles": [[tile.id, tile.kind, tile.subtype, tile.count, tile.black] for tile in TILES],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


DATA_FINGERPRINT: str = hashlib.sha256(_canonical_json().encode("utf-8")).hexdigest()


__all__ = [
    "BLACK_DRAW_COUNT",
    "BOARDS",
    "Board",
    "DATA_FINGERPRINT",
    "DEPOT_KINDS",
    "KNOWLEDGE_BUILDINGS",
    "Space",
    "TILES",
    "Tile",
    "spaces_in_region",
]
