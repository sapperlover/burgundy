from collections import Counter, defaultdict, deque
import hashlib
from random import Random

from burgundy import BurgundyEnv, catalog
from burgundy.catalog import (
    BLACK_DRAW_COUNT,
    BOARDS,
    DEPOT_KINDS,
    KNOWLEDGE_BUILDINGS,
    TILES,
    spaces_in_region,
)


KINDS = {"building", "animal", "knowledge", "castle", "mine", "ship"}
BUILDINGS = {
    "warehouse",
    "carpenter",
    "church",
    "market",
    "boardinghouse",
    "bank",
    "cityhall",
    "watchtower",
}
ANIMALS = {"chicken", "cow", "pig", "sheep"}
DEPOT_COLORS = {"yellow", "beige", "blue", "lgreen", "dgreen", "grey"}


def test_tile_inventory_is_164_components():
    assert len(TILES) == 164
    assert [tile.id for tile in TILES] == list(range(164))
    assert Counter(tile.kind for tile in TILES) == {
        "building": 56,
        "animal": 28,
        "knowledge": 26,
        "castle": 16,
        "mine": 12,
        "ship": 26,
    }
    assert sum(tile.black for tile in TILES) == 40
    assert sum(not tile.black for tile in TILES) == 124
    assert Counter(tile.kind for tile in TILES if tile.black) == {
        "building": 16,
        "animal": 8,
        "knowledge": 6,
        "castle": 2,
        "mine": 2,
        "ship": 6,
    }


def test_building_and_animal_tiles():
    buildings = [tile for tile in TILES if tile.kind == "building"]
    assert {tile.subtype for tile in buildings} == BUILDINGS
    for subtype in BUILDINGS:
        tiles = [tile for tile in buildings if tile.subtype == subtype]
        assert len(tiles) == 7
        assert sum(tile.black for tile in tiles) == 2
        assert all(tile.count == 0 for tile in tiles)

    animals = [tile for tile in TILES if tile.kind == "animal"]
    assert {tile.subtype for tile in animals} == ANIMALS
    for subtype in ANIMALS:
        tiles = [tile for tile in animals if tile.subtype == subtype]
        assert len(tiles) == 7
        assert sum(tile.black for tile in tiles) == 2
        assert Counter(tile.count for tile in tiles) == {2: 2, 3: 3, 4: 2}
        assert all(not tile.black for tile in tiles if tile.count == 2)


def test_knowledge_numbering_and_black_tiles():
    knowledge = [tile for tile in TILES if tile.kind == "knowledge"]
    assert len(knowledge) == 26
    assert {tile.subtype for tile in knowledge} == {str(number) for number in range(1, 27)}
    assert len({tile.subtype for tile in knowledge}) == 26
    assert all(tile.count == 0 for tile in knowledge)
    assert {int(tile.subtype) for tile in knowledge if tile.black} == {
        7,
        12,
        14,
        15,
        24,
        25,
    }


def test_non_knowledge_tile_counts():
    for kind in ("castle", "mine", "ship"):
        tiles = [tile for tile in TILES if tile.kind == kind]
        assert all(tile.count == 0 for tile in tiles)
        assert all(tile.subtype == "" for tile in tiles)


def test_knowledge_building_scoring_map():
    assert KNOWLEDGE_BUILDINGS == {
        16: "warehouse",
        17: "watchtower",
        18: "carpenter",
        19: "church",
        20: "market",
        21: "boardinghouse",
        22: "bank",
        23: "cityhall",
    }


def test_two_player_depots_and_black_depot():
    assert sorted(DEPOT_KINDS) == [1, 2, 3, 4, 5, 6]
    assert DEPOT_KINDS == {
        1: ("beige", "blue"),
        2: ("yellow", "dgreen"),
        3: ("lgreen", "beige"),
        4: ("blue", "beige"),
        5: ("grey", "yellow"),
        6: ("beige", "lgreen"),
    }
    for colors in DEPOT_KINDS.values():
        assert len(colors) == 2
        assert len(set(colors)) == 2
        assert set(colors) <= DEPOT_COLORS
    assert BLACK_DRAW_COUNT == 4
    assert sum(tile.black for tile in TILES) >= BLACK_DRAW_COUNT


def test_catalog_preserves_original_board_ids_and_validates_every_layout():
    assert set(BOARDS.keys()) == set(range(1, 11))
    expected_region_counts = {
        1: 13,
        2: 17,
        3: 16,
        4: 16,
        5: 19,
        6: 15,
        7: 16,
        8: 21,
        9: 16,
        10: 19,
    }
    for board_id, board in BOARDS.items():
        assert board.id == board_id
        assert len(board.spaces) == 37
        assert [space.id for space in board.spaces] == list(range(37))
        assert {space.kind for space in board.spaces} == KINDS
        assert all(1 <= space.number <= 6 for space in board.spaces)
        assert len({space.region for space in board.spaces}) == expected_region_counts[board_id]

    # First-edition board 2 is BGA's internal board 10, not the 2019 board 2.
    assert BOARDS[2].spaces[0].kind == "ship"
    assert len({space.region for space in BOARDS[2].spaces}) == 17

    board10 = BOARDS[10]
    assert board10.spaces[0].kind == "knowledge"
    assert len({space.region for space in board10.spaces}) == 19
    assert [space.id for space in board10.spaces if space.kind == "castle"] == [3, 15, 18, 36]


def test_neighbors_are_symmetric_and_hexagonal():
    for board in BOARDS.values():
        edges = 0
        for space in board.spaces:
            assert tuple(sorted(space.neighbors)) == space.neighbors
            assert len(set(space.neighbors)) == len(space.neighbors)
            assert space.id not in space.neighbors
            assert all(0 <= neighbor < 37 for neighbor in space.neighbors)
            assert 3 <= len(space.neighbors) <= 6
            edges += len(space.neighbors)
            for neighbor in space.neighbors:
                assert space.id in board.spaces[neighbor].neighbors
        assert edges == 2 * 90


def _same_kind_components(board):
    components = set()
    seen = set()
    for start in range(37):
        if start in seen:
            continue
        kind = board.spaces[start].kind
        queue = deque([start])
        seen.add(start)
        component = set()
        while queue:
            current = queue.popleft()
            component.add(current)
            for neighbor in board.spaces[current].neighbors:
                if neighbor not in seen and board.spaces[neighbor].kind == kind:
                    seen.add(neighbor)
                    queue.append(neighbor)
        components.add(frozenset(component))
    return components


def test_regions_match_same_kind_connected_components():
    for board in BOARDS.values():
        by_region = defaultdict(set)
        for space in board.spaces:
            by_region[space.region].add(space.id)
        region_sets = {frozenset(ids) for ids in by_region.values()}

        for region, ids in by_region.items():
            kinds = {board.spaces[space_id].kind for space_id in ids}
            assert len(kinds) == 1
            assert spaces_in_region(board, region) == tuple(sorted(ids))

        assert region_sets == _same_kind_components(board)


def test_data_fingerprint_matches_canonical_json():
    expected = hashlib.sha256(catalog._canonical_json().encode("utf-8")).hexdigest()
    assert catalog.DATA_FINGERPRINT == expected
    assert len(catalog.DATA_FINGERPRINT) == 64
    assert all(character in "0123456789abcdef" for character in catalog.DATA_FINGERPRINT)


def test_board10_completes_a_full_arena_opening_game():
    env = BurgundyEnv()
    timestep = env.reset(seed=73, board_ids=10, choose_starting_castles=True)
    rng = Random(73)
    opening_players = []
    decisions = 0
    while not timestep.terminated:
        assert decisions < 1000
        request = timestep.request
        if request.player not in opening_players and request.legal_actions[0].kind == "choose_starting_castle":
            opening_players.append(request.player)
        action = rng.choice(request.legal_actions)
        timestep = env.step(action)
        decisions += 1

    assert opening_players == [0, 1]
    assert env.state.players[0].board_id == 10
    assert env.state.players[1].board_id == 10
    assert env.state.result is not None
    assert decisions >= 100
