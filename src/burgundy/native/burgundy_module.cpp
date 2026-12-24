#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "burgundy_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using burgundy::ActionKind;
using burgundy::BoardInfo;
using burgundy::BuildingId;
using burgundy::Catalog;
using burgundy::MctsDecision;
using burgundy::MctsResult;
using burgundy::NativeAction;
using burgundy::NativeMctsBatch;
using burgundy::NativePlayer;
using burgundy::NativeState;
using burgundy::PendingKind;
using burgundy::SearchConfig;
using burgundy::SpaceInfo;
using burgundy::SplitMix64;
using burgundy::TileInfo;
using burgundy::TileKind;

struct PyRaised {};

[[noreturn]] void py_raise(PyObject* type, const std::string& message) {
    PyErr_SetString(type, message.c_str());
    throw PyRaised{};
}

struct PyRef {
    PyObject* ptr = nullptr;

    PyRef() = default;
    explicit PyRef(PyObject* value) : ptr(value) {}
    ~PyRef() { Py_XDECREF(ptr); }
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
    PyRef(PyRef&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
    PyRef& operator=(PyRef&& other) noexcept {
        if (this != &other) {
            Py_XDECREF(ptr);
            ptr = other.ptr;
            other.ptr = nullptr;
        }
        return *this;
    }
    PyObject* get() const noexcept { return ptr; }
    PyObject* release() noexcept {
        PyObject* value = ptr;
        ptr = nullptr;
        return value;
    }
    explicit operator bool() const noexcept { return ptr != nullptr; }
};

PyObject* get_field(PyObject* object, const char* name) {
    PyObject* value = PyObject_GetAttrString(object, name);
    if (value != nullptr) return value;
    if (!PyErr_ExceptionMatches(PyExc_AttributeError)) return nullptr;
    PyErr_Clear();
    if (!PyMapping_Check(object) || PyUnicode_Check(object)) return nullptr;
    value = PyMapping_GetItemString(object, name);
    if (value == nullptr) {
        if (PyErr_ExceptionMatches(PyExc_KeyError) ||
            PyErr_ExceptionMatches(PyExc_IndexError) ||
            PyErr_ExceptionMatches(PyExc_TypeError)) {
            PyErr_Clear();
        }
    }
    return value;
}

PyObject* get_field_required(PyObject* object, const char* name) {
    PyObject* value = get_field(object, name);
    if (value == nullptr) {
        if (!PyErr_Occurred()) {
            py_raise(PyExc_ValueError, std::string("missing field: ") + name);
        }
    }
    return value;
}

long long as_longlong(PyObject* value, const char* name) {
    PyObject* index = PyNumber_Index(value);
    if (index == nullptr) {
        PyErr_Clear();
        index = PyNumber_Long(value);
    }
    if (index == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, std::string(name) + " must be an integer");
    }
    long long result = PyLong_AsLongLong(index);
    Py_DECREF(index);
    if (result == -1 && PyErr_Occurred()) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, std::string(name) + " is outside integer range");
    }
    return result;
}

int as_int(PyObject* value, const char* name) {
    long long result = as_longlong(value, name);
    if (result < std::numeric_limits<int>::min() || result > std::numeric_limits<int>::max()) {
        py_raise(PyExc_ValueError, std::string(name) + " is outside integer range");
    }
    return static_cast<int>(result);
}

int as_bool(PyObject* value, const char* name) {
    int result = PyObject_IsTrue(value);
    if (result < 0) PyErr_Clear();
    if (result < 0) py_raise(PyExc_ValueError, std::string(name) + " must be a boolean");
    return result;
}

double as_double(PyObject* value, const char* name) {
    double result = PyFloat_AsDouble(value);
    if (result == -1.0 && PyErr_Occurred()) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, std::string(name) + " must be a finite number");
    }
    if (!std::isfinite(result)) {
        py_raise(PyExc_ValueError, std::string(name) + " must be finite");
    }
    return result;
}

uint64_t as_u64_mask(PyObject* value, const char* name) {
    PyObject* index = PyNumber_Index(value);
    if (index == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, std::string(name) + " must be an integer");
    }
    unsigned long long result = PyLong_AsUnsignedLongLongMask(index);
    Py_DECREF(index);
    if (result == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, std::string(name) + " must be an integer");
    }
    return static_cast<uint64_t>(result);
}

std::vector<long long> long_sequence(PyObject* value, const char* name) {
    if (!PyList_Check(value) && !PyTuple_Check(value)) {
        PyObject* converted = PySequence_Fast(value, name);
        if (converted == nullptr) {
            PyErr_Clear();
            py_raise(PyExc_ValueError, std::string(name) + " must be a sequence");
        }
        PyRef guard(converted);
        std::vector<long long> result;
        Py_ssize_t size = PySequence_Fast_GET_SIZE(guard.get());
        result.reserve(static_cast<std::size_t>(size));
        for (Py_ssize_t i = 0; i < size; ++i) {
            result.push_back(as_longlong(PySequence_Fast_GET_ITEM(guard.get(), i), name));
        }
        return result;
    }
    Py_ssize_t size = PySequence_Fast_GET_SIZE(value);
    std::vector<long long> result;
    result.reserve(static_cast<std::size_t>(size));
    for (Py_ssize_t i = 0; i < size; ++i) {
        result.push_back(as_longlong(PySequence_Fast_GET_ITEM(value, i), name));
    }
    return result;
}

PyObject* mapping_item_int(PyObject* mapping, int key) {
    PyObject* key_obj = PyLong_FromLong(key);
    if (key_obj == nullptr) throw PyRaised{};
    PyObject* value = PyObject_GetItem(mapping, key_obj);
    Py_DECREF(key_obj);
    if (value == nullptr) {
        if (PyErr_ExceptionMatches(PyExc_KeyError) ||
            PyErr_ExceptionMatches(PyExc_IndexError) ||
            PyErr_ExceptionMatches(PyExc_TypeError)) {
            PyErr_Clear();
        }
    }
    return value;
}

PyObject* mapping_item_string(PyObject* mapping, const char* key) {
    PyObject* value = PyMapping_GetItemString(mapping, key);
    if (value == nullptr) {
        if (PyErr_ExceptionMatches(PyExc_KeyError) ||
            PyErr_ExceptionMatches(PyExc_IndexError) ||
            PyErr_ExceptionMatches(PyExc_TypeError)) {
            PyErr_Clear();
        }
    }
    return value;
}

std::string as_string(PyObject* value, const char* name) {
    if (!PyUnicode_Check(value)) {
        py_raise(PyExc_ValueError, std::string(name) + " must be a string");
    }
    const char* text = PyUnicode_AsUTF8(value);
    if (text == nullptr) throw PyRaised{};
    return std::string(text);
}

TileKind tile_kind_from_name(const std::string& name) {
    if (name == "building") return TileKind::Building;
    if (name == "animal") return TileKind::Animal;
    if (name == "knowledge") return TileKind::Knowledge;
    if (name == "castle") return TileKind::Castle;
    if (name == "mine") return TileKind::Mine;
    if (name == "ship") return TileKind::Ship;
    py_raise(PyExc_ValueError, "unknown tile kind: " + name);
}

PendingKind pending_kind_from_name(const std::string& name) {
    if (name == "castle") return PendingKind::Castle;
    if (name == "warehouse") return PendingKind::Warehouse;
    if (name == "carpenter") return PendingKind::Carpenter;
    if (name == "church") return PendingKind::Church;
    if (name == "market") return PendingKind::Market;
    if (name == "cityhall") return PendingKind::Cityhall;
    if (name == "ship_collect") return PendingKind::ShipCollect;
    py_raise(PyExc_ValueError, "unknown pending kind: " + name);
}

const char* pending_kind_name(PendingKind kind) {
    switch (kind) {
        case PendingKind::Castle: return "castle";
        case PendingKind::Warehouse: return "warehouse";
        case PendingKind::Carpenter: return "carpenter";
        case PendingKind::Church: return "church";
        case PendingKind::Market: return "market";
        case PendingKind::Cityhall: return "cityhall";
        case PendingKind::ShipCollect: return "ship_collect";
    }
    return "castle";
}

ActionKind action_kind_from_name(const std::string& name) {
    if (name == "buy") return ActionKind::Buy;
    if (name == "choose_starting_castle") return ActionKind::ChooseStartingCastle;
    if (name == "collect") return ActionKind::Collect;
    if (name == "end_turn") return ActionKind::EndTurn;
    if (name == "place") return ActionKind::Place;
    if (name == "sell") return ActionKind::Sell;
    if (name == "skip") return ActionKind::Skip;
    if (name == "take") return ActionKind::Take;
    if (name == "workers") return ActionKind::Workers;
    py_raise(PyExc_ValueError, "unknown action kind: " + name);
}

const char* action_kind_name(ActionKind kind) {
    switch (kind) {
        case ActionKind::Buy: return "buy";
        case ActionKind::ChooseStartingCastle: return "choose_starting_castle";
        case ActionKind::Collect: return "collect";
        case ActionKind::EndTurn: return "end_turn";
        case ActionKind::Place: return "place";
        case ActionKind::Sell: return "sell";
        case ActionKind::Skip: return "skip";
        case ActionKind::Take: return "take";
        case ActionKind::Workers: return "workers";
    }
    return "buy";
}

const char* engine_action_names[9] = {
    "buy", "choose_starting_castle", "collect", "end_turn", "place",
    "sell", "skip", "take", "workers",
};

const char* engine_tile_kind_names[6] = {
    "building", "animal", "knowledge", "castle", "mine", "ship",
};

const char* engine_pending_names[7] = {
    "castle", "warehouse", "carpenter", "church", "market", "cityhall", "ship_collect",
};

const char* engine_building_names[8] = {
    "warehouse", "carpenter", "church", "market", "boardinghouse", "bank", "cityhall",
    "watchtower",
};

const char* engine_animal_names[4] = {"chicken", "cow", "pig", "sheep"};

int find_string(const std::vector<std::string>& values, const std::string& needle) {
    for (int i = 0; i < static_cast<int>(values.size()); ++i) {
        if (values[static_cast<std::size_t>(i)] == needle) return i;
    }
    return -1;
}

std::vector<std::string> string_list(PyObject* value, const char* name) {
    PyObject* fast = PySequence_Fast(value, name);
    if (fast == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, std::string(name) + " must be a sequence");
    }
    PyRef guard(fast);
    Py_ssize_t size = PySequence_Fast_GET_SIZE(fast);
    std::vector<std::string> result;
    result.reserve(static_cast<std::size_t>(size));
    for (Py_ssize_t i = 0; i < size; ++i) {
        result.push_back(as_string(PySequence_Fast_GET_ITEM(fast, i), name));
    }
    return result;
}

void validate_order(
    const std::vector<std::string>& values,
    const char* const* expected,
    int count,
    const char* name
) {
    if (static_cast<int>(values.size()) != count) {
        py_raise(PyExc_ValueError, std::string(name) + " has an unexpected size");
    }
    for (int i = 0; i < count; ++i) {
        if (values[static_cast<std::size_t>(i)] != expected[i]) {
            py_raise(PyExc_ValueError, std::string(name) + " is not in canonical order");
        }
    }
}

void configure_catalog(PyObject* payload) {
    if (!PyDict_Check(payload)) py_raise(PyExc_TypeError, "configure payload must be a dict");
    auto required = [&](const char* key) -> PyObject* {
        PyObject* value = PyDict_GetItemString(payload, key);
        if (value == nullptr) py_raise(PyExc_ValueError, std::string("missing configure key: ") + key);
        return value;
    };

    burgundy::reset_catalog();
    Catalog& c = burgundy::catalog();

    std::vector<std::string> tile_kinds = string_list(required("tile_kinds"), "tile_kinds");
    validate_order(tile_kinds, engine_tile_kind_names, 6, "tile_kinds");
    std::vector<std::string> building_subtypes = string_list(required("building_subtypes"), "building_subtypes");
    validate_order(building_subtypes, engine_building_names, 8, "building_subtypes");
    std::vector<std::string> animal_subtypes = string_list(required("animal_subtypes"), "animal_subtypes");
    validate_order(animal_subtypes, engine_animal_names, 4, "animal_subtypes");
    std::vector<std::string> knowledge_subtypes = string_list(required("knowledge_subtypes"), "knowledge_subtypes");
    if (knowledge_subtypes.size() != 26) py_raise(PyExc_ValueError, "knowledge_subtypes must have 26 entries");
    for (int i = 0; i < 26; ++i) {
        if (knowledge_subtypes[static_cast<std::size_t>(i)] != std::to_string(i + 1)) {
            py_raise(PyExc_ValueError, "knowledge_subtypes is not in canonical order");
        }
    }
    std::vector<std::string> tile_subtypes = string_list(required("tile_subtypes"), "tile_subtypes");
    if (static_cast<int>(tile_subtypes.size()) != burgundy::TILE_SUBTYPE_COUNT) {
        py_raise(PyExc_ValueError, "tile_subtypes has an unexpected size");
    }
    std::vector<std::string> action_kinds = string_list(required("action_kinds"), "action_kinds");
    if (action_kinds.size() != 9) py_raise(PyExc_ValueError, "action_kinds has an unexpected size");
    std::vector<std::string> pending_kinds = string_list(required("pending_kinds"), "pending_kinds");
    validate_order(pending_kinds, engine_pending_names, 7, "pending_kinds");
    for (int i = 0; i < 6; ++i) c.kind_names[static_cast<std::size_t>(i)] = tile_kinds[static_cast<std::size_t>(i)];
    for (int i = 0; i < 9; ++i) c.action_kind_names[static_cast<std::size_t>(i)] = engine_action_names[i];
    for (int i = 0; i < 7; ++i) c.pending_kind_names[static_cast<std::size_t>(i)] = pending_kinds[static_cast<std::size_t>(i)];
    for (int i = 0; i < 8; ++i) c.building_subtype_names[static_cast<std::size_t>(i)] = building_subtypes[static_cast<std::size_t>(i)];
    for (int i = 0; i < 4; ++i) c.animal_subtype_names[static_cast<std::size_t>(i)] = animal_subtypes[static_cast<std::size_t>(i)];
    for (int i = 0; i < burgundy::TILE_SUBTYPE_COUNT; ++i) c.tile_subtype_names[static_cast<std::size_t>(i)] = tile_subtypes[static_cast<std::size_t>(i)];

    PyObject* tiles_obj = required("tiles");
    PyObject* tiles_fast = PySequence_Fast(tiles_obj, "tiles");
    if (tiles_fast == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, "tiles must be a sequence");
    }
    PyRef tiles_guard(tiles_fast);
    Py_ssize_t tile_count = PySequence_Fast_GET_SIZE(tiles_fast);
    if (tile_count > burgundy::MAX_TILES) py_raise(PyExc_ValueError, "too many tiles");
    c.n_tiles = static_cast<int>(tile_count);
    for (Py_ssize_t i = 0; i < tile_count; ++i) {
        PyObject* raw = PySequence_Fast_GET_ITEM(tiles_fast, i);
        if (!PyTuple_Check(raw) && !PyList_Check(raw)) py_raise(PyExc_ValueError, "tile entries must be sequences");
        Py_ssize_t length = PySequence_Fast_GET_SIZE(raw);
        if (length != 5) py_raise(PyExc_ValueError, "tile entries must have five fields");
        int id = as_int(PySequence_Fast_GET_ITEM(raw, 0), "tile id");
        if (id != static_cast<int>(i)) py_raise(PyExc_ValueError, "tile ids must be contiguous");
        std::string kind_name = as_string(PySequence_Fast_GET_ITEM(raw, 1), "tile kind");
        std::string subtype = as_string(PySequence_Fast_GET_ITEM(raw, 2), "tile subtype");
        int count = as_int(PySequence_Fast_GET_ITEM(raw, 3), "tile count");
        bool black = as_bool(PySequence_Fast_GET_ITEM(raw, 4), "tile black") != 0;
        TileKind kind = tile_kind_from_name(kind_name);
        TileInfo info;
        info.id = id;
        info.kind = kind;
        info.kind_index = static_cast<int>(kind);
        info.subtype_index = find_string(tile_subtypes, subtype);
        info.knowledge_num = 0;
        if (kind == TileKind::Knowledge) info.knowledge_num = std::stoi(subtype);
        info.building = BuildingId::None;
        if (kind == TileKind::Building) {
            int building_index = find_string(building_subtypes, subtype);
            if (building_index >= 0 && building_index < 8) {
                info.building = static_cast<BuildingId>(building_index);
            }
        }
        info.count = count;
        info.black = black;
        c.tiles[static_cast<std::size_t>(id)] = info;
    }

    PyObject* boards_obj = required("boards");
    PyObject* boards_fast = PySequence_Fast(boards_obj, "boards");
    if (boards_fast == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, "boards must be a sequence");
    }
    PyRef boards_guard(boards_fast);
    Py_ssize_t board_count = PySequence_Fast_GET_SIZE(boards_fast);
    if (board_count > burgundy::MAX_BOARDS) py_raise(PyExc_ValueError, "too many boards");
    c.n_boards = static_cast<int>(board_count);
    PyObject* coords_obj = required("space_coords");
    PyObject* coords_fast = PySequence_Fast(coords_obj, "space_coords");
    if (coords_fast == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, "space_coords must be a sequence");
    }
    PyRef coords_guard(coords_fast);
    for (Py_ssize_t b = 0; b < board_count; ++b) {
        PyObject* raw_board = PySequence_Fast_GET_ITEM(boards_fast, b);
        if (!PyTuple_Check(raw_board) && !PyList_Check(raw_board)) py_raise(PyExc_ValueError, "board entries must be sequences");
        if (PySequence_Fast_GET_SIZE(raw_board) != 2) py_raise(PyExc_ValueError, "board entries must have two fields");
        int board_id = as_int(PySequence_Fast_GET_ITEM(raw_board, 0), "board id");
        PyObject* spaces_obj = PySequence_Fast_GET_ITEM(raw_board, 1);
        PyObject* spaces_fast = PySequence_Fast(spaces_obj, "board spaces");
        if (spaces_fast == nullptr) {
            PyErr_Clear();
            py_raise(PyExc_ValueError, "board spaces must be a sequence");
        }
        PyRef spaces_guard(spaces_fast);
        Py_ssize_t space_count = PySequence_Fast_GET_SIZE(spaces_fast);
        if (space_count > burgundy::MAX_SPACES) py_raise(PyExc_ValueError, "too many spaces");
        BoardInfo board;
        board.id = board_id;
        board.n_spaces = static_cast<int>(space_count);
        for (Py_ssize_t s = 0; s < space_count; ++s) {
            PyObject* raw_space = PySequence_Fast_GET_ITEM(spaces_fast, s);
            if (!PyTuple_Check(raw_space) && !PyList_Check(raw_space)) py_raise(PyExc_ValueError, "space entries must be sequences");
            if (PySequence_Fast_GET_SIZE(raw_space) != 5) py_raise(PyExc_ValueError, "space entries must have five fields");
            int space_id = as_int(PySequence_Fast_GET_ITEM(raw_space, 0), "space id");
            if (space_id < 0 || space_id >= burgundy::MAX_SPACES) py_raise(PyExc_ValueError, "space id out of range");
            SpaceInfo space;
            space.id = space_id;
            space.kind = tile_kind_from_name(as_string(PySequence_Fast_GET_ITEM(raw_space, 1), "space kind"));
            space.number = as_int(PySequence_Fast_GET_ITEM(raw_space, 2), "space number");
            space.region = as_int(PySequence_Fast_GET_ITEM(raw_space, 3), "space region");
            PyObject* neighbors_obj = PySequence_Fast_GET_ITEM(raw_space, 4);
            PyObject* neighbors_fast = PySequence_Fast(neighbors_obj, "space neighbors");
            if (neighbors_fast == nullptr) {
                PyErr_Clear();
                py_raise(PyExc_ValueError, "space neighbors must be a sequence");
            }
            PyRef neighbors_guard(neighbors_fast);
            Py_ssize_t neighbor_count = PySequence_Fast_GET_SIZE(neighbors_fast);
            if (neighbor_count > burgundy::MAX_GOODS) py_raise(PyExc_ValueError, "too many neighbors");
            space.neighbor_count = static_cast<int>(neighbor_count);
            for (Py_ssize_t n = 0; n < neighbor_count; ++n) {
                space.neighbors[static_cast<std::size_t>(n)] = as_int(
                    PySequence_Fast_GET_ITEM(neighbors_fast, n), "space neighbor");
            }
            board.spaces[static_cast<std::size_t>(space_id)] = space;
            if (space_id < PySequence_Fast_GET_SIZE(coords_fast)) {
                PyObject* coord = PySequence_Fast_GET_ITEM(coords_fast, space_id);
                if (!PyTuple_Check(coord) && !PyList_Check(coord)) py_raise(PyExc_ValueError, "space coords must be pairs");
                if (PySequence_Fast_GET_SIZE(coord) != 2) py_raise(PyExc_ValueError, "space coords must be pairs");
                board.coords[static_cast<std::size_t>(space_id)][0] = as_int(PySequence_Fast_GET_ITEM(coord, 0), "space x");
                board.coords[static_cast<std::size_t>(space_id)][1] = as_int(PySequence_Fast_GET_ITEM(coord, 1), "space y");
            }
        }
        c.boards[static_cast<std::size_t>(b)] = board;
    }

    PyObject* depots_obj = required("depot_kinds");
    PyObject* depots_fast = PySequence_Fast(depots_obj, "depot_kinds");
    if (depots_fast == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, "depot_kinds must be a sequence");
    }
    PyRef depots_guard(depots_fast);
    if (PySequence_Fast_GET_SIZE(depots_fast) > burgundy::MAX_DEPOTS) py_raise(PyExc_ValueError, "too many depots");
    for (Py_ssize_t d = 0; d < PySequence_Fast_GET_SIZE(depots_fast); ++d) {
        PyObject* raw = PySequence_Fast_GET_ITEM(depots_fast, d);
        PyObject* fast = PySequence_Fast(raw, "depot kinds");
        if (fast == nullptr) {
            PyErr_Clear();
            py_raise(PyExc_ValueError, "depot kinds must be sequences");
        }
        PyRef guard(fast);
        Py_ssize_t count = PySequence_Fast_GET_SIZE(fast);
        if (count > burgundy::MAX_GOODS) py_raise(PyExc_ValueError, "too many depot tiles");
        c.depot_kind_count[static_cast<std::size_t>(d)] = static_cast<int>(count);
        for (Py_ssize_t i = 0; i < count; ++i) {
            TileKind kind = tile_kind_from_name(as_string(PySequence_Fast_GET_ITEM(fast, i), "depot kind"));
            c.depot_kinds[static_cast<std::size_t>(d)][static_cast<std::size_t>(i)] = static_cast<int>(kind);
        }
    }

    PyObject* knowledge_obj = required("knowledge_buildings");
    if (!PyMapping_Check(knowledge_obj)) py_raise(PyExc_ValueError, "knowledge_buildings must be a mapping");
    for (int subtype = 1; subtype <= 26; ++subtype) {
        PyObject* value = mapping_item_int(knowledge_obj, subtype);
        if (value == nullptr) continue;
        PyRef guard(value);
        if (value == Py_None) continue;
        std::string building_name = as_string(value, "knowledge building");
        int index = find_string(building_subtypes, building_name);
        if (index < 0 || index >= 8) py_raise(PyExc_ValueError, "unknown knowledge building: " + building_name);
        c.knowledge_buildings[static_cast<std::size_t>(subtype)] = static_cast<BuildingId>(index);
    }

    c.black_draw_count = as_int(required("black_draw_count"), "black_draw_count");
    if (c.black_draw_count < 0 || c.black_draw_count > burgundy::MAX_BLACK_TILES) {
        py_raise(PyExc_ValueError, "black_draw_count out of range");
    }

    PyObject* board_ids_obj = required("board_ids");
    PyObject* board_ids_fast = PySequence_Fast(board_ids_obj, "board_ids");
    if (board_ids_fast == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_ValueError, "board_ids must be a sequence");
    }
    PyRef board_ids_guard(board_ids_fast);
    if (PySequence_Fast_GET_SIZE(board_ids_fast) > burgundy::MAX_BOARDS) py_raise(PyExc_ValueError, "too many board ids");
    c.n_board_ids = static_cast<int>(PySequence_Fast_GET_SIZE(board_ids_fast));
    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(board_ids_fast); ++i) {
        c.board_ids[static_cast<std::size_t>(i)] = as_int(PySequence_Fast_GET_ITEM(board_ids_fast, i), "board id");
    }

    for (int enum_index = 0; enum_index < 9; ++enum_index) {
        int feature_index = find_string(action_kinds, engine_action_names[enum_index]);
        if (feature_index < 0) py_raise(PyExc_ValueError, "action kind missing from encoding table");
        c.action_kind_feature_index[static_cast<std::size_t>(enum_index)] = feature_index;
    }

    // Build the canonical tile-signature ordering from the injected catalog.
    using Signature = std::tuple<int, int, int, bool>;
    std::vector<Signature> signatures;
    for (int i = 0; i < c.n_tiles; ++i) {
        const TileInfo& tile = c.tiles[static_cast<std::size_t>(i)];
        int subtype_key = tile.subtype_index >= 0 ? tile.subtype_index : burgundy::TILE_SUBTYPE_COUNT;
        signatures.emplace_back(tile.kind_index, subtype_key, tile.count, tile.black);
    }
    std::sort(signatures.begin(), signatures.end());
    signatures.erase(std::unique(signatures.begin(), signatures.end()), signatures.end());
    c.tile_signature_count = static_cast<int>(signatures.size());
    if (c.tile_signature_count > burgundy::MAX_TILES) py_raise(PyExc_ValueError, "too many tile signatures");
    c.tile_signature_id.fill(-1);
    for (int i = 0; i < c.n_tiles; ++i) {
        const TileInfo& tile = c.tiles[static_cast<std::size_t>(i)];
        int subtype_key = tile.subtype_index >= 0 ? tile.subtype_index : burgundy::TILE_SUBTYPE_COUNT;
        Signature signature(tile.kind_index, subtype_key, tile.count, tile.black);
        auto it = std::lower_bound(signatures.begin(), signatures.end(), signature);
        if (it == signatures.end() || *it != signature) py_raise(PyExc_RuntimeError, "signature lookup failed");
        c.tile_signature_id[static_cast<std::size_t>(i)] = static_cast<int>(it - signatures.begin());
    }
    c.initialized = true;
}

// ---------------------------------------------------------------------------
// Python state conversion
// ---------------------------------------------------------------------------

NativeState read_python_state(PyObject* object) {
    NativeState state{};
    burgundy::reset_state(state);

    auto optional_value = [&](const char* name) -> PyRef { return PyRef(get_field(object, name)); };

    {
        PyRef value = optional_value("phase");
        state.phase = value ? as_int(value.get(), "phase") : 0;
    }
    {
        PyRef value = optional_value("round");
        state.round = value ? as_int(value.get(), "round") : 0;
    }
    {
        PyRef value = optional_value("current_player");
        state.current_player = value ? as_int(value.get(), "current_player") : 0;
    }
    {
        PyRef value = optional_value("round_order");
        if (value) {
            std::vector<long long> values = long_sequence(value.get(), "round_order");
            if (values.size() != 2) py_raise(PyExc_ValueError, "round_order must contain two players");
            state.round_order = {{static_cast<int>(values[0]), static_cast<int>(values[1])}};
        }
    }
    {
        PyRef value = optional_value("turn_pos");
        state.turn_pos = value ? as_int(value.get(), "turn_pos") : 0;
    }
    {
        PyRef value = optional_value("dice");
        if (value) {
            PyObject* fast = PySequence_Fast(value.get(), "dice");
            if (fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "dice must be a sequence"); }
            PyRef guard(fast);
            if (PySequence_Fast_GET_SIZE(fast) != 2) py_raise(PyExc_ValueError, "dice must contain two players");
            for (int p = 0; p < 2; ++p) {
                PyObject* pair = PySequence_Fast_GET_ITEM(fast, p);
                PyObject* pair_fast = PySequence_Fast(pair, "dice player");
                if (pair_fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "dice player must be a sequence"); }
                PyRef pair_guard(pair_fast);
                if (PySequence_Fast_GET_SIZE(pair_fast) != 2) py_raise(PyExc_ValueError, "dice player must contain two dice");
                state.dice[static_cast<std::size_t>(p)][0] = static_cast<int8_t>(as_int(PySequence_Fast_GET_ITEM(pair_fast, 0), "die"));
                state.dice[static_cast<std::size_t>(p)][1] = static_cast<int8_t>(as_int(PySequence_Fast_GET_ITEM(pair_fast, 1), "die"));
            }
        }
    }
    {
        PyRef value = optional_value("dice_used");
        if (value) {
            PyObject* fast = PySequence_Fast(value.get(), "dice_used");
            if (fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "dice_used must be a sequence"); }
            PyRef guard(fast);
            if (PySequence_Fast_GET_SIZE(fast) != 2) py_raise(PyExc_ValueError, "dice_used must contain two players");
            for (int p = 0; p < 2; ++p) {
                PyObject* pair = PySequence_Fast_GET_ITEM(fast, p);
                PyObject* pair_fast = PySequence_Fast(pair, "dice_used player");
                if (pair_fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "dice_used player must be a sequence"); }
                PyRef pair_guard(pair_fast);
                if (PySequence_Fast_GET_SIZE(pair_fast) != 2) py_raise(PyExc_ValueError, "dice_used player must contain two entries");
                state.dice_used[static_cast<std::size_t>(p)][0] = static_cast<uint8_t>(as_bool(PySequence_Fast_GET_ITEM(pair_fast, 0), "dice_used") != 0);
                state.dice_used[static_cast<std::size_t>(p)][1] = static_cast<uint8_t>(as_bool(PySequence_Fast_GET_ITEM(pair_fast, 1), "dice_used") != 0);
            }
        }
    }
    {
        PyRef value = optional_value("bought");
        if (value) {
            std::vector<long long> values = long_sequence(value.get(), "bought");
            if (values.size() != 2) py_raise(PyExc_ValueError, "bought must contain two players");
            state.bought[0] = static_cast<uint8_t>(values[0] != 0);
            state.bought[1] = static_cast<uint8_t>(values[1] != 0);
        }
    }
    {
        PyRef value = optional_value("white_die");
        if (value && value.get() != Py_None) state.white_die = static_cast<int8_t>(as_int(value.get(), "white_die"));
    }
    {
        PyRef value = optional_value("pending");
        if (value && value.get() != Py_None) {
            PyObject* fast = PySequence_Fast(value.get(), "pending");
            if (fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "pending must be a sequence"); }
            PyRef guard(fast);
            Py_ssize_t size = PySequence_Fast_GET_SIZE(fast);
            if (size > burgundy::MAX_PENDING) py_raise(PyExc_ValueError, "pending stack overflow");
            state.pending_len = static_cast<int>(size);
            for (Py_ssize_t i = 0; i < size; ++i) {
                PyObject* entry = PySequence_Fast_GET_ITEM(fast, i);
                PyRef kind_value(get_field_required(entry, "kind"));
                std::string kind = as_string(kind_value.get(), "pending kind");
                state.pending[static_cast<std::size_t>(i)] = static_cast<uint8_t>(pending_kind_from_name(kind));
            }
        }
    }
    {
        PyRef depots = optional_value("depots");
        if (depots && depots.get() != Py_None) {
            Py_ssize_t length = PyObject_Length(depots.get());
            if (length < 0) { PyErr_Clear(); py_raise(PyExc_ValueError, "depots must be a mapping"); }
            state.depots_present = length > 0;
            for (int depot = 1; depot <= burgundy::MAX_DEPOTS; ++depot) {
                PyRef tiles(mapping_item_int(depots.get(), depot));
                if (!tiles) continue;
                std::vector<long long> values = long_sequence(tiles.get(), "depot tiles");
                if (values.size() > burgundy::MAX_DEPOT_TILES) py_raise(PyExc_ValueError, "depot overflow");
                state.depot_len[static_cast<std::size_t>(depot - 1)] = static_cast<int>(values.size());
                for (std::size_t i = 0; i < values.size(); ++i) {
                    state.depots[static_cast<std::size_t>(depot - 1)][i] = static_cast<int16_t>(values[i]);
                }
            }
        }
    }
    {
        PyRef value = optional_value("black_depot");
        if (value && value.get() != Py_None) {
            std::vector<long long> values = long_sequence(value.get(), "black_depot");
            if (values.size() > burgundy::MAX_BLACK_TILES) py_raise(PyExc_ValueError, "black depot overflow");
            state.black_depot_len = static_cast<int>(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                state.black_depot[i] = static_cast<int16_t>(values[i]);
            }
        }
    }
    {
        PyRef value = optional_value("goods_depots");
        if (value && value.get() != Py_None) {
            for (int depot = 1; depot <= burgundy::MAX_DEPOTS; ++depot) {
                PyRef items(mapping_item_int(value.get(), depot));
                if (!items) continue;
                std::vector<long long> colors = long_sequence(items.get(), "goods depot");
                if (colors.size() > burgundy::MAX_GOODS_BAG) py_raise(PyExc_ValueError, "goods depot overflow");
                state.goods_depot_len[static_cast<std::size_t>(depot - 1)] = static_cast<int>(colors.size());
                for (std::size_t i = 0; i < colors.size(); ++i) {
                    state.goods_depots[static_cast<std::size_t>(depot - 1)][i] = static_cast<uint8_t>(colors[i]);
                }
            }
        }
    }
    {
        PyRef value = optional_value("round_goods");
        if (value && value.get() != Py_None) {
            std::vector<long long> values = long_sequence(value.get(), "round_goods");
            if (values.size() > burgundy::MAX_ROUND_GOODS) py_raise(PyExc_ValueError, "round_goods overflow");
            state.round_goods_len = static_cast<int>(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                state.round_goods[i] = static_cast<uint8_t>(values[i]);
            }
        }
    }
    {
        PyRef value = optional_value("goods_bag");
        if (value && value.get() != Py_None) {
            std::vector<long long> values = long_sequence(value.get(), "goods_bag");
            if (values.size() > burgundy::MAX_GOODS_BAG) py_raise(PyExc_ValueError, "goods_bag overflow");
            state.goods_bag_len = static_cast<int>(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                state.goods_bag[i] = static_cast<uint8_t>(values[i]);
            }
        }
    }
    {
        PyRef tile_bags = optional_value("tile_bags");
        if (tile_bags && tile_bags.get() != Py_None) {
            for (int kind = 0; kind < burgundy::TILE_KIND_COUNT; ++kind) {
                PyRef tiles(mapping_item_string(tile_bags.get(), engine_tile_kind_names[kind]));
                if (!tiles) continue;
                std::vector<long long> values = long_sequence(tiles.get(), "tile bag");
                if (values.size() > burgundy::MAX_TILES) py_raise(PyExc_ValueError, "tile bag overflow");
                state.tile_bag_len[static_cast<std::size_t>(kind)] = static_cast<int>(values.size());
                for (std::size_t i = 0; i < values.size(); ++i) {
                    state.tile_bags[static_cast<std::size_t>(kind)][i] = static_cast<int16_t>(values[i]);
                }
            }
        }
    }
    {
        PyRef value = optional_value("black_bag");
        if (value && value.get() != Py_None) {
            std::vector<long long> values = long_sequence(value.get(), "black_bag");
            if (values.size() > burgundy::MAX_TILES) py_raise(PyExc_ValueError, "black_bag overflow");
            state.black_bag_len = static_cast<int>(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                state.black_bag[i] = static_cast<int16_t>(values[i]);
            }
        }
    }
    {
        PyRef value = optional_value("discarded_tiles");
        if (value && value.get() != Py_None) {
            std::vector<long long> values = long_sequence(value.get(), "discarded_tiles");
            if (values.size() > burgundy::MAX_DISCARDED) py_raise(PyExc_ValueError, "discarded_tiles overflow");
            state.discarded_len = static_cast<int>(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                state.discarded_tiles[i] = static_cast<int16_t>(values[i]);
            }
        }
    }
    {
        PyRef players = optional_value("players");
        if (!players || players.get() == Py_None) py_raise(PyExc_ValueError, "players are required");
        PyObject* fast = PySequence_Fast(players.get(), "players");
        if (fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "players must be a sequence"); }
        PyRef guard(fast);
        if (PySequence_Fast_GET_SIZE(fast) != 2) py_raise(PyExc_ValueError, "players must contain two entries");
        for (int p = 0; p < 2; ++p) {
            PyObject* raw_player = PySequence_Fast_GET_ITEM(fast, p);
            NativePlayer& player = state.players[static_cast<std::size_t>(p)];
            PyRef board_value(get_field_required(raw_player, "board_id"));
            player.board_id = as_int(board_value.get(), "player board_id");
            PyRef estate_value(get_field_required(raw_player, "estate"));
            if (estate_value && estate_value.get() != Py_None) {
                PyObject* items = PyMapping_Items(estate_value.get());
                if (items == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "estate must be a mapping"); }
                PyRef items_guard(items);
                PyObject* items_fast = PySequence_Fast(items, "estate items");
                if (items_fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "estate must be a mapping"); }
                PyRef items_fast_guard(items_fast);
                for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(items_fast); ++i) {
                    PyObject* pair = PySequence_Fast_GET_ITEM(items_fast, i);
                    Py_ssize_t pair_len = PySequence_Fast_GET_SIZE(pair);
                    if (pair_len != 2) py_raise(PyExc_ValueError, "estate entries must be pairs");
                    int space = as_int(PySequence_Fast_GET_ITEM(pair, 0), "estate space");
                    int tile = as_int(PySequence_Fast_GET_ITEM(pair, 1), "estate tile");
                    if (space < 0 || space >= burgundy::MAX_SPACES) py_raise(PyExc_ValueError, "estate space out of range");
                    player.estate[static_cast<std::size_t>(space)] = static_cast<int16_t>(tile);
                }
            }
            {
                PyRef value(get_field(raw_player, "storage"));
                if (value && value.get() != Py_None) {
                    std::vector<long long> values = long_sequence(value.get(), "storage");
                    if (values.size() > burgundy::MAX_STORAGE) py_raise(PyExc_ValueError, "storage overflow");
                    player.storage_len = static_cast<int>(values.size());
                    for (std::size_t i = 0; i < values.size(); ++i) player.storage[i] = static_cast<int16_t>(values[i]);
                }
            }
            auto parse_goods_map = [&](const char* field_name, std::array<int64_t, burgundy::MAX_GOODS + 1>& target) {
                PyRef value(get_field(raw_player, field_name));
                if (!value || value.get() == Py_None) return;
                PyObject* items = PyMapping_Items(value.get());
                if (items == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, std::string(field_name) + " must be a mapping"); }
                PyRef items_guard(items);
                PyObject* items_fast = PySequence_Fast(items, field_name);
                if (items_fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, std::string(field_name) + " must be a mapping"); }
                PyRef items_fast_guard(items_fast);
                for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(items_fast); ++i) {
                    PyObject* pair = PySequence_Fast_GET_ITEM(items_fast, i);
                    if (PySequence_Fast_GET_SIZE(pair) != 2) py_raise(PyExc_ValueError, "goods entries must be pairs");
                    int color = as_int(PySequence_Fast_GET_ITEM(pair, 0), "goods color");
                    long long count = as_longlong(PySequence_Fast_GET_ITEM(pair, 1), "goods count");
                    if (color >= 1 && color <= burgundy::MAX_GOODS) target[static_cast<std::size_t>(color)] = count;
                }
            };
            parse_goods_map("goods", player.goods);
            parse_goods_map("sold_goods", player.sold_goods);
            {
                PyRef value(get_field(raw_player, "bonus_tiles"));
                if (value && value.get() != Py_None) {
                    PyObject* items = PyMapping_Items(value.get());
                    if (items == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "bonus_tiles must be a mapping"); }
                    PyRef items_guard(items);
                    PyObject* items_fast = PySequence_Fast(items, "bonus_tiles");
                    if (items_fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "bonus_tiles must be a mapping"); }
                    PyRef items_fast_guard(items_fast);
                    for (Py_ssize_t i = 0; i < PySequence_Fast_GET_SIZE(items_fast); ++i) {
                        PyObject* pair = PySequence_Fast_GET_ITEM(items_fast, i);
                        if (PySequence_Fast_GET_SIZE(pair) != 2) py_raise(PyExc_ValueError, "bonus_tiles entries must be pairs");
                        std::string kind_name = as_string(PySequence_Fast_GET_ITEM(pair, 0), "bonus tile kind");
                        PyObject* size_raw = PySequence_Fast_GET_ITEM(pair, 1);
                        int kind = static_cast<int>(tile_kind_from_name(kind_name));
                        if (size_raw == Py_None) {
                            player.bonus_tiles[static_cast<std::size_t>(kind)] = 0;
                        } else {
                            std::string size = as_string(size_raw, "bonus tile size");
                            if (size == "large") player.bonus_tiles[static_cast<std::size_t>(kind)] = 2;
                            else if (size == "small") player.bonus_tiles[static_cast<std::size_t>(kind)] = 1;
                            else py_raise(PyExc_ValueError, "unknown bonus tile size: " + size);
                        }
                    }
                }
            }
            {
                PyRef value(get_field(raw_player, "workers"));
                player.workers = value ? as_longlong(value.get(), "workers") : 0;
            }
            {
                PyRef value(get_field(raw_player, "silver"));
                player.silver = value ? as_longlong(value.get(), "silver") : 0;
            }
            {
                PyRef value(get_field(raw_player, "points"));
                player.points = value ? as_longlong(value.get(), "points") : 0;
            }
        }
    }
    {
        PyRef value = optional_value("ship_positions");
        if (value && value.get() != Py_None) {
            std::vector<long long> values = long_sequence(value.get(), "ship_positions");
            if (values.size() != 2) py_raise(PyExc_ValueError, "ship_positions must contain two entries");
            state.ship_positions = {{static_cast<int>(values[0]), static_cast<int>(values[1])}};
        }
    }
    {
        PyRef value = optional_value("ship_levels");
        if (value && value.get() != Py_None) {
            std::vector<long long> values = long_sequence(value.get(), "ship_levels");
            if (values.size() != 2) py_raise(PyExc_ValueError, "ship_levels must contain two entries");
            state.ship_levels = {{static_cast<int>(values[0]), static_cast<int>(values[1])}};
        }
    }
    {
        PyRef value = optional_value("shipping_order");
        if (value && value.get() != Py_None) {
            std::vector<long long> values = long_sequence(value.get(), "shipping_order");
            if (values.size() != 2) py_raise(PyExc_ValueError, "shipping_order must contain two entries");
            state.shipping_order = {{static_cast<int>(values[0]), static_cast<int>(values[1])}};
        }
    }
    {
        PyRef value = optional_value("bonus_claims");
        if (value && value.get() != Py_None) {
            for (int kind = 0; kind < burgundy::TILE_KIND_COUNT; ++kind) {
                PyRef owners(mapping_item_string(value.get(), engine_tile_kind_names[kind]));
                if (!owners) continue;
                std::vector<long long> values = long_sequence(owners.get(), "bonus claim");
                if (values.size() > 2) py_raise(PyExc_ValueError, "bonus claim overflow");
                state.bonus_claim_len[static_cast<std::size_t>(kind)] = static_cast<uint8_t>(values.size());
                for (std::size_t i = 0; i < values.size(); ++i) {
                    state.bonus_claims[static_cast<std::size_t>(kind)][i] = static_cast<int8_t>(values[i]);
                }
            }
        }
    }
    {
        PyRef value = optional_value("rng");
        if (value && value.get() != Py_None) {
            PyRef state_value;
            if (PyObject_HasAttrString(value.get(), "state")) {
                state_value = PyRef(PyObject_GetAttrString(value.get(), "state"));
            } else if (PyMapping_Check(value.get())) {
                state_value = PyRef(mapping_item_string(value.get(), "state"));
            }
            if (state_value) state.rng.state = as_u64_mask(state_value.get(), "rng state");
            else if (PyLong_Check(value.get())) state.rng.state = as_u64_mask(value.get(), "rng state");
        }
    }
    {
        PyRef value = optional_value("result");
        if (value && value.get() != Py_None) {
            state.result_present = true;
            auto read_pair = [&](const char* field_name, std::array<int64_t, 2>& target, const char* label) {
                PyRef pair(get_field_required(value.get(), field_name));
                std::vector<long long> values = long_sequence(pair.get(), label);
                if (values.size() != 2) py_raise(PyExc_ValueError, std::string(label) + " must contain two entries");
                target = {{values[0], values[1]}};
            };
            read_pair("scores", state.result_scores, "result scores");
            read_pair("occupied", state.result_occupied, "result occupied");
            read_pair("payoffs", state.result_payoffs, "result payoffs");
            PyRef winner(get_field_required(value.get(), "winner"));
            state.result_winner = as_int(winner.get(), "result winner");
        }
    }
    {
        PyRef value = optional_value("game_over");
        state.game_over = value ? (as_bool(value.get(), "game_over") != 0) : false;
    }
    {
        PyRef value = optional_value("starting_castles");
        if (value && value.get() != Py_None) {
            PyObject* fast = PySequence_Fast(value.get(), "starting_castles");
            if (fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "starting_castles must be a sequence"); }
            PyRef guard(fast);
            if (PySequence_Fast_GET_SIZE(fast) != 2) py_raise(PyExc_ValueError, "starting_castles must contain two entries");
            state.starting_castles_active = true;
            for (int i = 0; i < 2; ++i) {
                PyObject* entry = PySequence_Fast_GET_ITEM(fast, i);
                state.starting_castles[static_cast<std::size_t>(i)] = entry == Py_None
                    ? -1 : static_cast<int8_t>(as_int(entry, "starting castle"));
            }
        } else {
            state.starting_castles_active = false;
            state.starting_castles = {{-1, -1}};
        }
    }
    return state;
}

void set_dict_int(PyObject* dict, const char* key, long long value) {
    PyRef number(PyLong_FromLongLong(value));
    if (!number || PyDict_SetItemString(dict, key, number.get()) < 0) throw PyRaised{};
}

void set_dict_uint(PyObject* dict, const char* key, uint64_t value) {
    PyRef number(PyLong_FromUnsignedLongLong(value));
    if (!number || PyDict_SetItemString(dict, key, number.get()) < 0) throw PyRaised{};
}

void set_dict_bool(PyObject* dict, const char* key, bool value) {
    if (PyDict_SetItemString(dict, key, value ? Py_True : Py_False) < 0) throw PyRaised{};
}

void set_dict_string(PyObject* dict, const char* key, const std::string& value) {
    PyRef text(PyUnicode_FromString(value.c_str()));
    if (!text || PyDict_SetItemString(dict, key, text.get()) < 0) throw PyRaised{};
}

void set_dict_obj(PyObject* dict, const char* key, PyObject* value) {
    if (PyDict_SetItemString(dict, key, value) < 0) throw PyRaised{};
}

PyObject* make_int_list(const std::vector<long long>& values) {
    PyObject* list = PyList_New(static_cast<Py_ssize_t>(values.size()));
    if (list == nullptr) throw PyRaised{};
    for (std::size_t i = 0; i < values.size(); ++i) {
        PyObject* value = PyLong_FromLongLong(values[i]);
        if (value == nullptr) { Py_DECREF(list); throw PyRaised{}; }
        PyList_SET_ITEM(list, static_cast<Py_ssize_t>(i), value);
    }
    return list;
}

PyObject* make_int_tuple(const std::vector<long long>& values) {
    PyObject* tuple = PyTuple_New(static_cast<Py_ssize_t>(values.size()));
    if (tuple == nullptr) throw PyRaised{};
    for (std::size_t i = 0; i < values.size(); ++i) {
        PyObject* value = PyLong_FromLongLong(values[i]);
        if (value == nullptr) { Py_DECREF(tuple); throw PyRaised{}; }
        PyTuple_SET_ITEM(tuple, static_cast<Py_ssize_t>(i), value);
    }
    return tuple;
}

PyObject* state_to_dict(const NativeState& state) {
    PyRef result(PyDict_New());
    if (!result) throw PyRaised{};
    PyObject* dict = result.get();
    set_dict_int(dict, "phase", state.phase);
    set_dict_int(dict, "round", state.round);
    set_dict_int(dict, "current_player", state.current_player);
    set_dict_obj(dict, "round_order", make_int_tuple({state.round_order[0], state.round_order[1]}));
    set_dict_int(dict, "turn_pos", state.turn_pos);
    {
        PyRef dice(PyList_New(2));
        if (!dice) throw PyRaised{};
        for (int p = 0; p < 2; ++p) {
            PyRef pair(make_int_list({state.dice[p][0], state.dice[p][1]}));
            PyList_SET_ITEM(dice.get(), p, pair.release());
        }
        set_dict_obj(dict, "dice", dice.get());
    }
    {
        PyRef used(PyList_New(2));
        if (!used) throw PyRaised{};
        for (int p = 0; p < 2; ++p) {
            PyRef pair(PyList_New(2));
            if (!pair) throw PyRaised{};
            PyList_SET_ITEM(pair.get(), 0, PyBool_FromLong(state.dice_used[p][0] != 0));
            PyList_SET_ITEM(pair.get(), 1, PyBool_FromLong(state.dice_used[p][1] != 0));
            PyList_SET_ITEM(used.get(), p, pair.release());
        }
        set_dict_obj(dict, "dice_used", used.get());
    }
    {
        PyRef bought(PyList_New(2));
        if (!bought) throw PyRaised{};
        PyList_SET_ITEM(bought.get(), 0, PyBool_FromLong(state.bought[0] != 0));
        PyList_SET_ITEM(bought.get(), 1, PyBool_FromLong(state.bought[1] != 0));
        set_dict_obj(dict, "bought", bought.get());
    }
    if (state.white_die < 0) {
        set_dict_obj(dict, "white_die", Py_None);
    } else {
        set_dict_int(dict, "white_die", state.white_die);
    }
    {
        PyRef pending(PyList_New(state.pending_len));
        if (!pending) throw PyRaised{};
        for (int i = 0; i < state.pending_len; ++i) {
            PyRef entry(PyDict_New());
            if (!entry) throw PyRaised{};
            set_dict_string(entry.get(), "kind", pending_kind_name(static_cast<PendingKind>(state.pending[i])));
            PyRef data(PyDict_New());
            set_dict_obj(entry.get(), "data", data.get());
            PyList_SET_ITEM(pending.get(), i, entry.release());
        }
        set_dict_obj(dict, "pending", pending.get());
    }
    {
        PyRef depots(PyDict_New());
        if (!depots) throw PyRaised{};
        if (state.depots_present) {
            for (int depot = 1; depot <= burgundy::MAX_DEPOTS; ++depot) {
                std::vector<long long> values;
                for (int i = 0; i < state.depot_len[depot - 1]; ++i) values.push_back(state.depots[depot - 1][i]);
                PyRef list(make_int_list(values));
                PyRef key(PyLong_FromLong(depot));
                if (PyDict_SetItem(depots.get(), key.get(), list.get()) < 0) throw PyRaised{};
            }
        }
        set_dict_obj(dict, "depots", depots.get());
    }
    {
        std::vector<long long> values;
        for (int i = 0; i < state.black_depot_len; ++i) values.push_back(state.black_depot[i]);
        set_dict_obj(dict, "black_depot", make_int_list(values));
    }
    {
        PyRef goods_depots(PyDict_New());
        if (!goods_depots) throw PyRaised{};
        for (int depot = 1; depot <= burgundy::MAX_DEPOTS; ++depot) {
            std::vector<long long> values;
            for (int i = 0; i < state.goods_depot_len[depot - 1]; ++i) values.push_back(state.goods_depots[depot - 1][i]);
            PyRef list(make_int_list(values));
            PyRef key(PyLong_FromLong(depot));
            if (PyDict_SetItem(goods_depots.get(), key.get(), list.get()) < 0) throw PyRaised{};
        }
        set_dict_obj(dict, "goods_depots", goods_depots.get());
    }
    {
        std::vector<long long> values;
        for (int i = 0; i < state.round_goods_len; ++i) values.push_back(state.round_goods[i]);
        set_dict_obj(dict, "round_goods", make_int_list(values));
    }
    {
        std::vector<long long> values;
        for (int i = 0; i < state.goods_bag_len; ++i) values.push_back(state.goods_bag[i]);
        set_dict_obj(dict, "goods_bag", make_int_list(values));
    }
    {
        PyRef tile_bags(PyDict_New());
        if (!tile_bags) throw PyRaised{};
        for (int kind = 0; kind < burgundy::TILE_KIND_COUNT; ++kind) {
            std::vector<long long> values;
            for (int i = 0; i < state.tile_bag_len[kind]; ++i) values.push_back(state.tile_bags[kind][i]);
            set_dict_obj(tile_bags.get(), engine_tile_kind_names[kind], make_int_list(values));
        }
        set_dict_obj(dict, "tile_bags", tile_bags.get());
    }
    {
        std::vector<long long> values;
        for (int i = 0; i < state.black_bag_len; ++i) values.push_back(state.black_bag[i]);
        set_dict_obj(dict, "black_bag", make_int_list(values));
    }
    {
        std::vector<long long> values;
        for (int i = 0; i < state.discarded_len; ++i) values.push_back(state.discarded_tiles[i]);
        set_dict_obj(dict, "discarded_tiles", make_int_list(values));
    }
    {
        PyRef players(PyList_New(2));
        if (!players) throw PyRaised{};
        for (int p = 0; p < 2; ++p) {
            const NativePlayer& player = state.players[p];
            PyRef item(PyDict_New());
            if (!item) throw PyRaised{};
            set_dict_int(item.get(), "board_id", player.board_id);
            PyRef estate(PyDict_New());
            if (!estate) throw PyRaised{};
            for (int space = 0; space < burgundy::MAX_SPACES; ++space) {
                if (player.estate[space] < 0) continue;
                PyRef key(PyLong_FromLong(space));
                PyRef tile(PyLong_FromLong(player.estate[space]));
                if (PyDict_SetItem(estate.get(), key.get(), tile.get()) < 0) throw PyRaised{};
            }
            set_dict_obj(item.get(), "estate", estate.get());
            std::vector<long long> storage;
            for (int i = 0; i < player.storage_len; ++i) storage.push_back(player.storage[i]);
            set_dict_obj(item.get(), "storage", make_int_list(storage));
            auto set_goods = [&](const char* key, const std::array<int64_t, burgundy::MAX_GOODS + 1>& counts) {
                PyRef map(PyDict_New());
                if (!map) throw PyRaised{};
                for (int color = 1; color <= burgundy::MAX_GOODS; ++color) {
                    if (counts[color] <= 0) continue;
                    PyRef k(PyLong_FromLong(color));
                    PyRef v(PyLong_FromLongLong(counts[color]));
                    if (PyDict_SetItem(map.get(), k.get(), v.get()) < 0) throw PyRaised{};
                }
                set_dict_obj(item.get(), key, map.get());
            };
            set_goods("goods", player.goods);
            set_goods("sold_goods", player.sold_goods);
            PyRef bonus(PyDict_New());
            if (!bonus) throw PyRaised{};
            for (int kind = 0; kind < burgundy::TILE_KIND_COUNT; ++kind) {
                uint8_t size = player.bonus_tiles[static_cast<std::size_t>(kind)];
                if (size != 0) {
                    set_dict_string(
                        bonus.get(),
                        engine_tile_kind_names[kind],
                        size == 2 ? "large" : "small"
                    );
                }
            }
            set_dict_obj(item.get(), "bonus_tiles", bonus.get());
            set_dict_int(item.get(), "workers", player.workers);
            set_dict_int(item.get(), "silver", player.silver);
            set_dict_int(item.get(), "points", player.points);
            PyList_SET_ITEM(players.get(), p, item.release());
        }
        set_dict_obj(dict, "players", players.get());
    }
    set_dict_obj(dict, "ship_positions", make_int_list({state.ship_positions[0], state.ship_positions[1]}));
    set_dict_obj(dict, "ship_levels", make_int_list({state.ship_levels[0], state.ship_levels[1]}));
    set_dict_obj(dict, "shipping_order", make_int_tuple({state.shipping_order[0], state.shipping_order[1]}));
    {
        PyRef claims(PyDict_New());
        if (!claims) throw PyRaised{};
        for (int kind = 0; kind < burgundy::TILE_KIND_COUNT; ++kind) {
            int len = state.bonus_claim_len[kind];
            if (len <= 0) continue;
            std::vector<long long> values;
            for (int i = 0; i < len; ++i) values.push_back(state.bonus_claims[kind][i]);
            set_dict_obj(claims.get(), engine_tile_kind_names[kind], make_int_list(values));
        }
        set_dict_obj(dict, "bonus_claims", claims.get());
    }
    {
        PyRef rng(PyDict_New());
        if (!rng) throw PyRaised{};
        set_dict_uint(rng.get(), "state", state.rng.state);
        set_dict_obj(dict, "rng", rng.get());
    }
    if (state.result_present) {
        PyRef result_obj(PyDict_New());
        if (!result_obj) throw PyRaised{};
        set_dict_obj(result_obj.get(), "scores", make_int_tuple({state.result_scores[0], state.result_scores[1]}));
        set_dict_obj(result_obj.get(), "occupied", make_int_tuple({state.result_occupied[0], state.result_occupied[1]}));
        set_dict_int(result_obj.get(), "winner", state.result_winner);
        set_dict_obj(result_obj.get(), "payoffs", make_int_tuple({state.result_payoffs[0], state.result_payoffs[1]}));
        set_dict_obj(dict, "result", result_obj.get());
    } else {
        set_dict_obj(dict, "result", Py_None);
    }
    set_dict_bool(dict, "game_over", state.game_over);
    if (state.starting_castles_active) {
        PyRef castles(PyList_New(2));
        if (!castles) throw PyRaised{};
        for (int i = 0; i < 2; ++i) {
            PyList_SET_ITEM(castles.get(), i, state.starting_castles[i] < 0
                ? Py_NewRef(Py_None) : PyLong_FromLong(state.starting_castles[i]));
        }
        set_dict_obj(dict, "starting_castles", castles.get());
    } else {
        set_dict_obj(dict, "starting_castles", Py_None);
    }
    {
        PyRef empty_events(PyTuple_New(0));
        set_dict_obj(dict, "last_events", empty_events.get());
    }
    return result.release();
}

// ---------------------------------------------------------------------------
// Buffer protocol helpers
// ---------------------------------------------------------------------------

struct BufferGuard {
    Py_buffer view{};
    PyRef temporary;
    bool acquired = false;

    BufferGuard() = default;
    BufferGuard(const BufferGuard&) = delete;
    BufferGuard& operator=(const BufferGuard&) = delete;
    ~BufferGuard() { release(); }

    void release() noexcept {
        if (acquired) {
            PyBuffer_Release(&view);
            acquired = false;
        }
    }

    bool acquire(PyObject* object, int flags) {
        if (PyObject_GetBuffer(object, &view, flags) == 0) {
            acquired = true;
            return true;
        }
        PyErr_Clear();
        // CPU torch tensors expose .detach().numpy() sharing the same storage.
        if (PyObject_HasAttrString(object, "detach") && PyObject_HasAttrString(object, "numpy")) {
            PyObject* detached = PyObject_CallMethod(object, "detach", nullptr);
            if (detached == nullptr) {
                PyErr_Clear();
                return false;
            }
            PyRef detached_ref(detached);
            PyObject* numpy_obj = PyObject_CallMethod(detached_ref.get(), "numpy", nullptr);
            if (numpy_obj == nullptr) {
                PyErr_Clear();
                return false;
            }
            temporary = PyRef(numpy_obj);
            if (PyObject_GetBuffer(numpy_obj, &view, flags) == 0) {
                acquired = true;
                return true;
            }
            PyErr_Clear();
        }
        return false;
    }
};

Py_ssize_t buffer_float_capacity(BufferGuard& buffer, const char* name) {
    if (buffer.view.len < 0 || buffer.view.len % static_cast<Py_ssize_t>(sizeof(float)) != 0) {
        py_raise(PyExc_ValueError, std::string(name) + " must contain complete float32 values");
    }
    return buffer.view.len / static_cast<Py_ssize_t>(sizeof(float));
}

// ---------------------------------------------------------------------------
// NativeState Python type
// ---------------------------------------------------------------------------

struct PyNativeStateObject {
    PyObject_HEAD
    NativeState state;
};

struct PyMctsBatchObject {
    PyObject_HEAD
    NativeMctsBatch* batch;
};

static PyTypeObject NativeStateType;
static PyTypeObject MctsBatchType;

PyObject* make_native_state(const NativeState& state) {
    PyObject* object = PyObject_CallNoArgs(reinterpret_cast<PyObject*>(&NativeStateType));
    if (object == nullptr) return nullptr;
    reinterpret_cast<PyNativeStateObject*>(object)->state = state;
    return object;
}

bool is_native_state(PyObject* object) {
    return PyObject_TypeCheck(object, &NativeStateType) != 0;
}

NativeState extract_state(PyObject* object) {
    if (is_native_state(object)) {
        return reinterpret_cast<PyNativeStateObject*>(object)->state;
    }
    return read_python_state(object);
}

NativeAction action_from_python(PyObject* object) {
    NativeAction action{};
    PyObject* kind_obj = nullptr;
    PyRef kind_guard;
    if (PyTuple_Check(object) && PyTuple_GET_SIZE(object) == 8) {
        kind_obj = PyTuple_GET_ITEM(object, 0);
    } else {
        PyRef value(get_field_required(object, "kind"));
        kind_guard = std::move(value);
        kind_obj = kind_guard.get();
    }
    action.kind = action_kind_from_name(as_string(kind_obj, "action kind"));
    auto get_int = [&](const char* name, int fallback) -> int {
        PyRef value(get_field(object, name));
        if (!value || value.get() == Py_None) return fallback;
        return as_int(value.get(), name);
    };
    if (PyTuple_Check(object) && PyTuple_GET_SIZE(object) == 8) {
        action.die = as_int(PyTuple_GET_ITEM(object, 1), "action die");
        action.tile = as_int(PyTuple_GET_ITEM(object, 2), "action tile");
        action.space = as_int(PyTuple_GET_ITEM(object, 3), "action space");
        action.depot = as_int(PyTuple_GET_ITEM(object, 4), "action depot");
        action.discard = as_int(PyTuple_GET_ITEM(object, 5), "action discard");
        PyObject* goods = PyTuple_GET_ITEM(object, 6);
        PyObject* depots = PyTuple_GET_ITEM(object, 7);
        std::vector<long long> goods_values = long_sequence(goods, "action goods");
        std::vector<long long> depot_values = long_sequence(depots, "action depots");
        if (goods_values.size() > burgundy::MAX_GOODS || depot_values.size() > burgundy::MAX_DEPOTS) {
            py_raise(PyExc_ValueError, "action tuple is too long");
        }
        action.goods_len = static_cast<int>(goods_values.size());
        action.depots_len = static_cast<int>(depot_values.size());
        for (std::size_t i = 0; i < goods_values.size(); ++i) action.goods[i] = static_cast<int>(goods_values[i]);
        for (std::size_t i = 0; i < depot_values.size(); ++i) action.depots[i] = static_cast<int>(depot_values[i]);
        return action;
    }
    action.die = get_int("die", -1);
    action.tile = get_int("tile", -1);
    action.space = get_int("space", -1);
    action.depot = get_int("depot", -1);
    action.discard = get_int("discard", -1);
    auto read_tuple = [&](const char* name, std::array<int, burgundy::MAX_GOODS>& target, int& length) {
        PyRef value(get_field(object, name));
        if (!value || value.get() == Py_None) return;
        std::vector<long long> values = long_sequence(value.get(), name);
        if (values.size() > burgundy::MAX_GOODS) py_raise(PyExc_ValueError, std::string(name) + " is too long");
        length = static_cast<int>(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) target[i] = static_cast<int>(values[i]);
    };
    read_tuple("goods", action.goods, action.goods_len);
    read_tuple("depots", action.depots, action.depots_len);
    return action;
}

PyObject* action_to_python(const NativeAction& action) {
    PyRef tuple(PyTuple_New(2));
    if (!tuple) return nullptr;
    PyRef goods(PyTuple_New(action.goods_len));
    if (!goods) return nullptr;
    for (int i = 0; i < action.goods_len; ++i) {
        PyObject* value = PyLong_FromLong(action.goods[i]);
        if (value == nullptr) return nullptr;
        PyTuple_SET_ITEM(goods.get(), i, value);
    }
    PyRef depots(PyTuple_New(action.depots_len));
    if (!depots) return nullptr;
    for (int i = 0; i < action.depots_len; ++i) {
        PyObject* value = PyLong_FromLong(action.depots[i]);
        if (value == nullptr) return nullptr;
        PyTuple_SET_ITEM(depots.get(), i, value);
    }
    (void)tuple;
    PyObject* model = PyImport_ImportModule("burgundy.model");
    if (model == nullptr) return nullptr;
    PyRef model_guard(model);
    PyObject* cls = PyObject_GetAttrString(model, "Action");
    if (cls == nullptr) return nullptr;
    PyRef cls_guard(cls);
    PyRef args(PyTuple_New(8));
    if (!args) return nullptr;
    PyRef kind(PyUnicode_FromString(action_kind_name(action.kind)));
    if (!kind) return nullptr;
    PyTuple_SET_ITEM(args.get(), 0, kind.release());
    PyTuple_SET_ITEM(args.get(), 1, PyLong_FromLong(action.die));
    PyTuple_SET_ITEM(args.get(), 2, PyLong_FromLong(action.tile));
    PyTuple_SET_ITEM(args.get(), 3, PyLong_FromLong(action.space));
    PyTuple_SET_ITEM(args.get(), 4, PyLong_FromLong(action.depot));
    PyTuple_SET_ITEM(args.get(), 5, PyLong_FromLong(action.discard));
    PyTuple_SET_ITEM(args.get(), 6, goods.release());
    PyTuple_SET_ITEM(args.get(), 7, depots.release());
    return PyObject_CallObject(cls_guard.get(), args.get());
}

PyObject* native_state_new(PyTypeObject* type, PyObject*, PyObject*) {
    PyNativeStateObject* self = reinterpret_cast<PyNativeStateObject*>(type->tp_alloc(type, 0));
    if (self == nullptr) return nullptr;
    new (&self->state) NativeState();
    self->state = NativeState{};
    return reinterpret_cast<PyObject*>(self);
}

void native_state_dealloc(PyObject* object) {
    PyNativeStateObject* self = reinterpret_cast<PyNativeStateObject*>(object);
    self->state.~NativeState();
    Py_TYPE(object)->tp_free(object);
}

PyObject* native_state_clone(PyObject* self, PyObject*) {
    try {
        NativeState copy = burgundy::clone_state(reinterpret_cast<PyNativeStateObject*>(self)->state);
        return make_native_state(copy);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* native_state_resample(PyObject* self, PyObject* args) {
    try {
        PyObject* seed_obj = nullptr;
        if (!PyArg_ParseTuple(args, "O", &seed_obj)) return nullptr;
        uint64_t seed = as_u64_mask(seed_obj, "seed");
        NativeState copy = burgundy::resample_future_state(reinterpret_cast<PyNativeStateObject*>(self)->state, seed);
        return make_native_state(copy);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* native_state_legal_actions(PyObject* self, PyObject*) {
    try {
        std::vector<NativeAction> actions = burgundy::legal_actions(reinterpret_cast<PyNativeStateObject*>(self)->state);
        PyRef tuple(PyTuple_New(static_cast<Py_ssize_t>(actions.size())));
        if (!tuple) return nullptr;
        for (std::size_t i = 0; i < actions.size(); ++i) {
            PyObject* item = action_to_python(actions[i]);
            if (item == nullptr) return nullptr;
            PyTuple_SET_ITEM(tuple.get(), static_cast<Py_ssize_t>(i), item);
        }
        return tuple.release();
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::out_of_range& error) { PyErr_SetString(PyExc_IndexError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* native_state_step(PyObject* self, PyObject* args) {
    try {
        PyObject* action_obj = nullptr;
        if (!PyArg_ParseTuple(args, "O", &action_obj)) return nullptr;
        NativeAction action = action_from_python(action_obj);
        burgundy::step_state(reinterpret_cast<PyNativeStateObject*>(self)->state, action);
        return Py_NewRef(self);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::out_of_range& error) { PyErr_SetString(PyExc_IndexError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* native_state_step_index(PyObject* self, PyObject* args) {
    try {
        PyObject* index_obj = nullptr;
        if (!PyArg_ParseTuple(args, "O", &index_obj)) return nullptr;
        int index = as_int(index_obj, "index");
        burgundy::step_state_index(reinterpret_cast<PyNativeStateObject*>(self)->state, index);
        return Py_NewRef(self);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::out_of_range& error) { PyErr_SetString(PyExc_IndexError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* native_state_apply_round_roll(PyObject* self, PyObject* args, PyObject* kwargs) {
    try {
        Py_ssize_t count = PyTuple_GET_SIZE(args);
        int d0a = 0, d0b = 0, d1a = 0, d1b = 0, white = 0;
        if (count == 5) {
            PyObject* a = nullptr; PyObject* b = nullptr; PyObject* c = nullptr; PyObject* d = nullptr; PyObject* w = nullptr;
            if (!PyArg_ParseTuple(args, "OOOOO", &a, &b, &c, &d, &w)) return nullptr;
            d0a = as_int(a, "d0a"); d0b = as_int(b, "d0b");
            d1a = as_int(c, "d1a"); d1b = as_int(d, "d1b"); white = as_int(w, "white_die");
        } else if (count == 3) {
            PyObject* d0_obj = nullptr; PyObject* d1_obj = nullptr; PyObject* w = nullptr;
            if (!PyArg_ParseTuple(args, "OOO", &d0_obj, &d1_obj, &w)) return nullptr;
            std::vector<long long> d0 = long_sequence(d0_obj, "d0");
            std::vector<long long> d1 = long_sequence(d1_obj, "d1");
            if (d0.size() != 2 || d1.size() != 2) py_raise(PyExc_ValueError, "dice must contain two faces");
            d0a = static_cast<int>(d0[0]); d0b = static_cast<int>(d0[1]);
            d1a = static_cast<int>(d1[0]); d1b = static_cast<int>(d1[1]);
            white = as_int(w, "white_die");
        } else {
            // Support keywords as well as the two positional forms.
            PyObject* d0_obj = kwargs ? PyDict_GetItemString(kwargs, "d0") : nullptr;
            PyObject* d1_obj = kwargs ? PyDict_GetItemString(kwargs, "d1") : nullptr;
            PyObject* w_obj = kwargs ? PyDict_GetItemString(kwargs, "white_die") : nullptr;
            if (d0_obj == nullptr || d1_obj == nullptr || w_obj == nullptr) {
                py_raise(PyExc_TypeError, "apply_round_roll expects d0, d1, white_die or five integers");
            }
            std::vector<long long> d0 = long_sequence(d0_obj, "d0");
            std::vector<long long> d1 = long_sequence(d1_obj, "d1");
            if (d0.size() != 2 || d1.size() != 2) py_raise(PyExc_ValueError, "dice must contain two faces");
            d0a = static_cast<int>(d0[0]); d0b = static_cast<int>(d0[1]);
            d1a = static_cast<int>(d1[0]); d1b = static_cast<int>(d1[1]);
            white = as_int(w_obj, "white_die");
        }
        burgundy::apply_round_roll(reinterpret_cast<PyNativeStateObject*>(self)->state,
                                   d0a, d0b, d1a, d1b, white);
        return Py_NewRef(self);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* native_state_to_state_dict(PyObject* self, PyObject*) {
    try {
        return state_to_dict(reinterpret_cast<PyNativeStateObject*>(self)->state);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* native_state_get_phase(PyObject* self, void*) {
    return PyLong_FromLong(reinterpret_cast<PyNativeStateObject*>(self)->state.phase);
}

PyObject* native_state_get_round(PyObject* self, void*) {
    return PyLong_FromLong(reinterpret_cast<PyNativeStateObject*>(self)->state.round);
}

PyObject* native_state_get_current_player(PyObject* self, void*) {
    return PyLong_FromLong(reinterpret_cast<PyNativeStateObject*>(self)->state.current_player);
}

PyObject* native_state_get_game_over(PyObject* self, void*) {
    return PyBool_FromLong(reinterpret_cast<PyNativeStateObject*>(self)->state.game_over ? 1 : 0);
}

PyGetSetDef native_state_getset[] = {
    {"phase", native_state_get_phase, nullptr, nullptr, nullptr},
    {"round", native_state_get_round, nullptr, nullptr, nullptr},
    {"current_player", native_state_get_current_player, nullptr, nullptr, nullptr},
    {"game_over", native_state_get_game_over, nullptr, nullptr, nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr},
};

PyObject* native_state_new_game(PyObject* cls, PyObject* args, PyObject* kwargs) {
    try {
        PyObject* seed_obj = nullptr;
        PyObject* board_ids_obj = nullptr;
        PyObject* first_player_obj = nullptr;
        PyObject* starting_castles_obj = nullptr;
        PyObject* choose_obj = nullptr;
        static char* kwlist[] = {
            const_cast<char*>("seed"), const_cast<char*>("board_ids"),
            const_cast<char*>("first_player"), const_cast<char*>("starting_castles"),
            const_cast<char*>("choose_starting_castles"), nullptr,
        };
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|OOOOO", kwlist,
                                         &seed_obj, &board_ids_obj, &first_player_obj,
                                         &starting_castles_obj, &choose_obj)) return nullptr;
        uint64_t seed = seed_obj ? as_u64_mask(seed_obj, "seed") : 0;
        int first_player = first_player_obj ? as_int(first_player_obj, "first_player") : 0;
        if (first_player != 0 && first_player != 1) py_raise(PyExc_ValueError, "first_player must be 0 or 1");
        bool choose = choose_obj ? (as_bool(choose_obj, "choose_starting_castles") != 0) : false;
        if (choose && starting_castles_obj != nullptr && starting_castles_obj != Py_None) {
            py_raise(PyExc_ValueError, "cannot set starting_castles when players choose their own");
        }
        const Catalog& c = burgundy::catalog();
        if (!c.initialized) py_raise(PyExc_RuntimeError, "catalog is not initialized");
        std::vector<int> board_ids;
        for (int i = 0; i < c.n_boards; ++i) board_ids.push_back(c.boards[static_cast<std::size_t>(i)].id);
        std::sort(board_ids.begin(), board_ids.end());
        int board_id = 0;
        if (board_ids_obj == nullptr || board_ids_obj == Py_None) {
            SplitMix64 board_rng;
            board_rng.state = seed ^ burgundy::BOARD_SEED_SALT;
            if (board_ids.empty()) py_raise(PyExc_RuntimeError, "no boards configured");
            board_id = board_ids[static_cast<std::size_t>(board_rng.randbelow(board_ids.size()))];
        } else if (PyLong_Check(board_ids_obj)) {
            board_id = as_int(board_ids_obj, "board_ids");
        } else {
            std::vector<long long> values = long_sequence(board_ids_obj, "board_ids");
            if (values.size() != 2) py_raise(PyExc_ValueError, "board_ids must contain two board numbers");
            if (values[0] != values[1]) py_raise(PyExc_ValueError, "both players must use the same board");
            board_id = static_cast<int>(values[0]);
        }
        if (std::find(board_ids.begin(), board_ids.end(), board_id) == board_ids.end()) {
            py_raise(PyExc_ValueError, "unknown board id: " + std::to_string(board_id));
        }
        bool has_starting = starting_castles_obj != nullptr && starting_castles_obj != Py_None;
        int castle0 = -1;
        int castle1 = -1;
        if (has_starting) {
            if (PyLong_Check(starting_castles_obj)) {
                castle0 = castle1 = as_int(starting_castles_obj, "starting_castles");
            } else {
                PyObject* fast = PySequence_Fast(starting_castles_obj, "starting_castles");
                if (fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "starting_castles must be an integer or pair"); }
                PyRef guard(fast);
                if (PySequence_Fast_GET_SIZE(fast) != 2) py_raise(PyExc_ValueError, "starting_castles must contain two entries");
                PyObject* first = PySequence_Fast_GET_ITEM(fast, 0);
                PyObject* second = PySequence_Fast_GET_ITEM(fast, 1);
                castle0 = first == Py_None ? -1 : as_int(first, "starting castle");
                castle1 = second == Py_None ? -1 : as_int(second, "starting castle");
            }
        }
        NativeState state = burgundy::new_game_state(seed, board_id, first_player, choose,
                                                      has_starting, castle0, castle1);
        PyObject* object = PyObject_CallNoArgs(cls != nullptr ? cls : reinterpret_cast<PyObject*>(&NativeStateType));
        if (object == nullptr) return nullptr;
        reinterpret_cast<PyNativeStateObject*>(object)->state = state;
        return object;
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* native_state_from_python(PyObject*, PyObject* args) {
    try {
        PyObject* object = nullptr;
        if (!PyArg_ParseTuple(args, "O", &object)) return nullptr;
        NativeState state = extract_state(object);
        return make_native_state(state);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyMethodDef native_state_methods[] = {
    {"clone", native_state_clone, METH_NOARGS, nullptr},
    {"resample_future", native_state_resample, METH_VARARGS, nullptr},
    {"legal_actions", native_state_legal_actions, METH_NOARGS, nullptr},
    {"step", native_state_step, METH_VARARGS, nullptr},
    {"step_index", native_state_step_index, METH_VARARGS, nullptr},
    {"apply_round_roll", reinterpret_cast<PyCFunction>(native_state_apply_round_roll),
     METH_VARARGS | METH_KEYWORDS, nullptr},
    {"to_state_dict", native_state_to_state_dict, METH_NOARGS, nullptr},
    {"new_game", reinterpret_cast<PyCFunction>(native_state_new_game),
     METH_VARARGS | METH_KEYWORDS | METH_CLASS, nullptr},
    {"from_python_state", native_state_from_python, METH_VARARGS | METH_CLASS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

// ---------------------------------------------------------------------------
// Encoding and MCTS module functions/types
// ---------------------------------------------------------------------------

PyObject* module_new_game(PyObject*, PyObject* args, PyObject* kwargs) {
    return native_state_new_game(reinterpret_cast<PyObject*>(&NativeStateType), args, kwargs);
}

PyObject* module_from_python_state(PyObject*, PyObject* args) {
    return native_state_from_python(nullptr, args);
}

PyObject* module_encode_state_and_actions(PyObject*, PyObject* args, PyObject* kwargs) {
    try {
        PyObject* state_obj = nullptr;
        PyObject* viewer_obj = nullptr;
        PyObject* state_buf_obj = nullptr;
        PyObject* actions_buf_obj = nullptr;
        PyObject* current_obj = nullptr;
        static char* kwlist[] = {
            const_cast<char*>("state"), const_cast<char*>("viewer"),
            const_cast<char*>("state_out"), const_cast<char*>("actions_out"),
            const_cast<char*>("current_player"), nullptr,
        };
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOOO|O", kwlist,
                                         &state_obj, &viewer_obj, &state_buf_obj,
                                         &actions_buf_obj, &current_obj)) return nullptr;
        NativeState state = extract_state(state_obj);
        int viewer = as_int(viewer_obj, "viewer");
        if (viewer != 0 && viewer != 1) py_raise(PyExc_ValueError, "viewer must be 0 or 1");
        int current_player = state.current_player;
        if (current_obj != nullptr && current_obj != Py_None) {
            current_player = as_int(current_obj, "current_player");
        }
        if (current_player != 0 && current_player != 1) py_raise(PyExc_ValueError, "current_player must be 0 or 1");
        BufferGuard state_buffer;
        BufferGuard action_buffer;
        if (!state_buffer.acquire(state_buf_obj, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
            py_raise(PyExc_TypeError, "state_out must support the writable buffer protocol");
        }
        if (!action_buffer.acquire(actions_buf_obj, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
            py_raise(PyExc_TypeError, "actions_out must support the writable buffer protocol");
        }
        Py_ssize_t state_capacity = buffer_float_capacity(state_buffer, "state_out");
        if (state_capacity < burgundy::STATE_SIZE) py_raise(PyExc_ValueError, "state_out is too small");
        Py_ssize_t action_capacity_values = buffer_float_capacity(action_buffer, "actions_out");
        std::vector<NativeAction> actions = burgundy::legal_actions(state);
        if (action_capacity_values / burgundy::ACTION_FEATURE_SIZE < static_cast<Py_ssize_t>(actions.size())) {
            py_raise(PyExc_ValueError, "actions_out is too small");
        }
        float* state_ptr = static_cast<float*>(state_buffer.view.buf);
        float* actions_ptr = static_cast<float*>(action_buffer.view.buf);
        burgundy::encode_state(state, viewer, current_player, state_ptr);
        for (std::size_t i = 0; i < actions.size(); ++i) {
            burgundy::encode_action(state, viewer, current_player, actions[i],
                                    actions_ptr + i * burgundy::ACTION_FEATURE_SIZE);
        }
        return PyLong_FromSsize_t(static_cast<Py_ssize_t>(actions.size()));
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* module_encode_state(PyObject*, PyObject* args, PyObject* kwargs) {
    try {
        PyObject* state_obj = nullptr; PyObject* viewer_obj = nullptr; PyObject* out_obj = nullptr; PyObject* current_obj = nullptr;
        static char* kwlist[] = {const_cast<char*>("state"), const_cast<char*>("viewer"),
                                 const_cast<char*>("out"), const_cast<char*>("current_player"), nullptr};
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOO|O", kwlist,
                                         &state_obj, &viewer_obj, &out_obj, &current_obj)) return nullptr;
        NativeState state = extract_state(state_obj);
        int viewer = as_int(viewer_obj, "viewer");
        int current_player = current_obj && current_obj != Py_None ? as_int(current_obj, "current_player") : state.current_player;
        BufferGuard buffer;
        if (!buffer.acquire(out_obj, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
            py_raise(PyExc_TypeError, "out must support the writable buffer protocol");
        }
        if (buffer_float_capacity(buffer, "out") < burgundy::STATE_SIZE) py_raise(PyExc_ValueError, "out is too small");
        burgundy::encode_state(state, viewer, current_player, static_cast<float*>(buffer.view.buf));
        Py_RETURN_NONE;
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

SearchConfig parse_search_config(PyObject* kwargs, PyObject* search_config_obj) {
    SearchConfig config;
    if (search_config_obj != nullptr && search_config_obj != Py_None) {
        auto read = [&](const char* name, double fallback) {
            PyRef value(get_field(search_config_obj, name));
            return value ? as_double(value.get(), name) : fallback;
        };
        config.cpuct = read("cpuct", config.cpuct);
        PyRef fpu(get_field(search_config_obj, "fpu_reduction"));
        if (fpu) {
            if (fpu.get() == Py_None) config.fpu_reduction = std::nullopt;
            else config.fpu_reduction = as_double(fpu.get(), "fpu_reduction");
        }
        PyRef crossings(get_field(search_config_obj, "max_round_crossings"));
        if (crossings) config.max_round_crossings = as_int(crossings.get(), "max_round_crossings");
        config.cpw_k = read("cpw_k", config.cpw_k);
        config.cpw_alpha = read("cpw_alpha", config.cpw_alpha);
        return config;
    }
    if (kwargs != nullptr) {
        if (PyObject* value = PyDict_GetItemString(kwargs, "cpuct")) config.cpuct = as_double(value, "cpuct");
        if (PyObject* value = PyDict_GetItemString(kwargs, "fpu_reduction")) {
            if (value == Py_None) config.fpu_reduction = std::nullopt;
            else config.fpu_reduction = as_double(value, "fpu_reduction");
        }
        if (PyObject* value = PyDict_GetItemString(kwargs, "max_round_crossings")) config.max_round_crossings = as_int(value, "max_round_crossings");
        if (PyObject* value = PyDict_GetItemString(kwargs, "cpw_k")) config.cpw_k = as_double(value, "cpw_k");
        if (PyObject* value = PyDict_GetItemString(kwargs, "cpw_alpha")) config.cpw_alpha = as_double(value, "cpw_alpha");
    }
    return config;
}

PyObject* mcts_batch_new(PyTypeObject* type, PyObject* args, PyObject* kwargs) {
    try {
        PyObject* states_obj = nullptr;
        PyObject* seeds_obj = nullptr;
        PyObject* simulations_obj = nullptr;
        PyObject* explore_obj = nullptr;
        PyObject* search_config_obj = nullptr;
        PyObject* cpuct_obj = nullptr;
        PyObject* fpu_obj = nullptr;
        PyObject* crossings_obj = nullptr;
        PyObject* cpw_k_obj = nullptr;
        PyObject* cpw_alpha_obj = nullptr;
        static char* kwlist[] = {
            const_cast<char*>("states"), const_cast<char*>("seeds"),
            const_cast<char*>("simulations"), const_cast<char*>("explore"),
            const_cast<char*>("search_config"), const_cast<char*>("cpuct"),
            const_cast<char*>("fpu_reduction"), const_cast<char*>("max_round_crossings"),
            const_cast<char*>("cpw_k"), const_cast<char*>("cpw_alpha"), nullptr,
        };
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|OOOOOOOO", kwlist,
                                         &states_obj, &seeds_obj, &simulations_obj,
                                         &explore_obj, &search_config_obj,
                                         &cpuct_obj, &fpu_obj, &crossings_obj,
                                         &cpw_k_obj, &cpw_alpha_obj)) {
            return nullptr;
        }
        // Parse the named options explicitly from kwargs because PyArg_ParseTupleAndKeywords
        // above only needs to validate the positional prefix.
        int simulations = simulations_obj ? as_int(simulations_obj, "simulations") : 1;
        bool explore = explore_obj ? (as_bool(explore_obj, "explore") != 0) : false;
        SearchConfig config;
        if (search_config_obj != nullptr && search_config_obj != Py_None) {
            config = parse_search_config(nullptr, search_config_obj);
        } else {
            if (cpuct_obj != nullptr) config.cpuct = as_double(cpuct_obj, "cpuct");
            if (fpu_obj != nullptr) {
                if (fpu_obj == Py_None) config.fpu_reduction = std::nullopt;
                else config.fpu_reduction = as_double(fpu_obj, "fpu_reduction");
            }
            if (crossings_obj != nullptr) config.max_round_crossings = as_int(crossings_obj, "max_round_crossings");
            if (cpw_k_obj != nullptr) config.cpw_k = as_double(cpw_k_obj, "cpw_k");
            if (cpw_alpha_obj != nullptr) config.cpw_alpha = as_double(cpw_alpha_obj, "cpw_alpha");
        }
        PyObject* states_fast = PySequence_Fast(states_obj, "states");
        if (states_fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "states must be a sequence"); }
        PyRef states_guard(states_fast);
        PyObject* seeds_fast = PySequence_Fast(seeds_obj, "seeds");
        if (seeds_fast == nullptr) { PyErr_Clear(); py_raise(PyExc_ValueError, "seeds must be a sequence"); }
        PyRef seeds_guard(seeds_fast);
        Py_ssize_t count = PySequence_Fast_GET_SIZE(states_fast);
        if (PySequence_Fast_GET_SIZE(seeds_fast) != count) py_raise(PyExc_ValueError, "states and seeds must have equal lengths");
        std::vector<NativeState> states;
        std::vector<uint64_t> seeds;
        states.reserve(static_cast<std::size_t>(count));
        seeds.reserve(static_cast<std::size_t>(count));
        for (Py_ssize_t i = 0; i < count; ++i) {
            states.push_back(extract_state(PySequence_Fast_GET_ITEM(states_fast, i)));
            seeds.push_back(as_u64_mask(PySequence_Fast_GET_ITEM(seeds_fast, i), "seed"));
        }
        std::unique_ptr<NativeMctsBatch> batch(
            new NativeMctsBatch(std::move(states), std::move(seeds), simulations, explore, config));
        batch->prepare_wave();
        PyObject* object = type->tp_alloc(type, 0);
        if (object == nullptr) return nullptr;
        reinterpret_cast<PyMctsBatchObject*>(object)->batch = batch.release();
        return object;
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

void mcts_batch_dealloc(PyObject* object) {
    PyMctsBatchObject* self = reinterpret_cast<PyMctsBatchObject*>(object);
    delete self->batch;
    self->batch = nullptr;
    Py_TYPE(object)->tp_free(object);
}

PyObject* mcts_batch_prepare_wave(PyObject* self, PyObject*) {
    try {
        PyMctsBatchObject* object = reinterpret_cast<PyMctsBatchObject*>(self);
        object->batch->prepare_wave();
        PyRef result(PyTuple_New(2));
        if (!result) return nullptr;
        PyTuple_SET_ITEM(result.get(), 0, PyLong_FromLong(object->batch->wave_size()));
        PyTuple_SET_ITEM(result.get(), 1, PyLong_FromLong(object->batch->wave_max_actions()));
        return result.release();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject* mcts_batch_wave_shape(PyObject* self, PyObject*) {
    PyMctsBatchObject* object = reinterpret_cast<PyMctsBatchObject*>(self);
    PyRef result(PyTuple_New(2));
    if (!result) return nullptr;
    PyTuple_SET_ITEM(result.get(), 0, PyLong_FromLong(object->batch->wave_size()));
    PyTuple_SET_ITEM(result.get(), 1, PyLong_FromLong(object->batch->wave_max_actions()));
    return result.release();
}

PyObject* encode_prepared_wave(PyMctsBatchObject* self, PyObject* states_buf, PyObject* actions_buf, PyObject* mask_buf) {
    int rows = self->batch->wave_size();
    int max_actions = self->batch->wave_max_actions();
    if (rows == 0) {
        // No inference is needed (all roots were forced single-candidate roots).
        BufferGuard states_guard; BufferGuard actions_guard; BufferGuard mask_guard;
        (void)states_guard.acquire(states_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS);
        (void)actions_guard.acquire(actions_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS);
        (void)mask_guard.acquire(mask_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS);
        PyRef result(PyTuple_New(2));
        if (!result) return nullptr;
        PyTuple_SET_ITEM(result.get(), 0, PyLong_FromLong(0));
        PyTuple_SET_ITEM(result.get(), 1, PyLong_FromLong(0));
        return result.release();
    }
    BufferGuard states_guard;
    BufferGuard actions_guard;
    BufferGuard mask_guard;
    if (!states_guard.acquire(states_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        py_raise(PyExc_TypeError, "states buffer must be writable");
    }
    if (!actions_guard.acquire(actions_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        py_raise(PyExc_TypeError, "actions buffer must be writable");
    }
    if (!mask_guard.acquire(mask_buf, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS)) {
        py_raise(PyExc_TypeError, "mask buffer must be writable");
    }
    Py_ssize_t state_values = buffer_float_capacity(states_guard, "states buffer");
    Py_ssize_t action_values = buffer_float_capacity(actions_guard, "actions buffer");
    if (state_values < static_cast<Py_ssize_t>(rows) * burgundy::STATE_SIZE) py_raise(PyExc_ValueError, "states buffer is too small");
    if (action_values < static_cast<Py_ssize_t>(rows) * max_actions * burgundy::ACTION_FEATURE_SIZE) {
        py_raise(PyExc_ValueError, "actions buffer is too small");
    }
    if (mask_guard.view.len < static_cast<Py_ssize_t>(rows) * max_actions) {
        py_raise(PyExc_ValueError, "mask buffer is too small");
    }
    float* states_ptr = static_cast<float*>(states_guard.view.buf);
    float* actions_ptr = static_cast<float*>(actions_guard.view.buf);
    unsigned char* mask_ptr = static_cast<unsigned char*>(mask_guard.view.buf);
    std::memset(actions_ptr, 0, static_cast<std::size_t>(rows) * max_actions * burgundy::ACTION_FEATURE_SIZE * sizeof(float));
    std::memset(mask_ptr, 0, static_cast<std::size_t>(rows) * max_actions);
    const std::vector<MctsDecision>& decisions = self->batch->wave_decisions();
    for (int row = 0; row < rows; ++row) {
        const MctsDecision& decision = decisions[static_cast<std::size_t>(row)];
        burgundy::encode_state(decision.state, decision.viewer, decision.current_player,
                               states_ptr + static_cast<std::size_t>(row) * burgundy::STATE_SIZE);
        for (std::size_t i = 0; i < decision.actions.size(); ++i) {
            burgundy::encode_action(decision.state, decision.viewer, decision.current_player,
                                    decision.actions[i],
                                    actions_ptr + (static_cast<std::size_t>(row) * max_actions + i) *
                                                      burgundy::ACTION_FEATURE_SIZE);
            mask_ptr[static_cast<std::size_t>(row) * max_actions + i] = 1;
        }
    }
    PyRef result(PyTuple_New(2));
    if (!result) return nullptr;
    PyTuple_SET_ITEM(result.get(), 0, PyLong_FromLong(rows));
    PyTuple_SET_ITEM(result.get(), 1, PyLong_FromLong(max_actions));
    return result.release();
}

PyObject* mcts_batch_encode_wave(PyObject* self, PyObject* args) {
    try {
        PyObject* states_buf = nullptr; PyObject* actions_buf = nullptr; PyObject* mask_buf = nullptr;
        if (!PyArg_ParseTuple(args, "OOO", &states_buf, &actions_buf, &mask_buf)) return nullptr;
        return encode_prepared_wave(reinterpret_cast<PyMctsBatchObject*>(self), states_buf, actions_buf, mask_buf);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* mcts_batch_step_wave(PyObject* self, PyObject* args) {
    try {
        PyObject* states_buf = nullptr; PyObject* actions_buf = nullptr; PyObject* mask_buf = nullptr;
        if (!PyArg_ParseTuple(args, "OOO", &states_buf, &actions_buf, &mask_buf)) return nullptr;
        PyMctsBatchObject* object = reinterpret_cast<PyMctsBatchObject*>(self);
        object->batch->prepare_wave();
        return encode_prepared_wave(object, states_buf, actions_buf, mask_buf);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* mcts_batch_feed_predictions(PyObject* self, PyObject* args) {
    try {
        PyObject* probs_obj = nullptr;
        PyObject* values_obj = nullptr;
        if (!PyArg_ParseTuple(args, "OO", &probs_obj, &values_obj)) return nullptr;
        PyMctsBatchObject* object = reinterpret_cast<PyMctsBatchObject*>(self);
        int rows = object->batch->wave_size();
        int max_actions = object->batch->wave_max_actions();
        if (!object->batch->wave_prepared() || rows <= 0) {
            py_raise(PyExc_RuntimeError, "no prepared wave is awaiting predictions");
        }
        BufferGuard probs_guard;
        BufferGuard values_guard;
        if (!probs_guard.acquire(probs_obj, PyBUF_C_CONTIGUOUS)) {
            py_raise(PyExc_TypeError, "probs must support the buffer protocol");
        }
        if (!values_guard.acquire(values_obj, PyBUF_C_CONTIGUOUS)) {
            py_raise(PyExc_TypeError, "values must support the buffer protocol");
        }
        Py_ssize_t prob_values = buffer_float_capacity(probs_guard, "probs");
        if (prob_values < static_cast<Py_ssize_t>(rows) * max_actions) py_raise(PyExc_ValueError, "probs buffer is too small");
        if (buffer_float_capacity(values_guard, "values") < rows) py_raise(PyExc_ValueError, "values buffer is too small");
        const float* probs = static_cast<const float*>(probs_guard.view.buf);
        const float* values = static_cast<const float*>(values_guard.view.buf);
        std::vector<double> probs_double(static_cast<std::size_t>(rows) * max_actions);
        std::vector<double> values_double(static_cast<std::size_t>(rows));
        for (int i = 0; i < rows * max_actions; ++i) probs_double[static_cast<std::size_t>(i)] = static_cast<double>(probs[i]);
        for (int i = 0; i < rows; ++i) values_double[static_cast<std::size_t>(i)] = static_cast<double>(values[i]);
        object->batch->feed_predictions(probs_double.data(), max_actions, values_double.data(), rows);
        Py_RETURN_NONE;
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* mcts_batch_all_done(PyObject* self, PyObject*) {
    return PyBool_FromLong(reinterpret_cast<PyMctsBatchObject*>(self)->batch->all_done() ? 1 : 0);
}

PyObject* mcts_batch_results(PyObject* self, PyObject*) {
    try {
        const std::vector<MctsResult>& results = reinterpret_cast<PyMctsBatchObject*>(self)->batch->results();
        PyRef list(PyList_New(static_cast<Py_ssize_t>(results.size())));
        if (!list) return nullptr;
        for (std::size_t i = 0; i < results.size(); ++i) {
            const MctsResult& result = results[i];
            PyRef policy(PyList_New(static_cast<Py_ssize_t>(result.policy.size())));
            if (!policy) return nullptr;
            for (std::size_t j = 0; j < result.policy.size(); ++j) {
                PyObject* value = PyFloat_FromDouble(result.policy[j]);
                if (value == nullptr) return nullptr;
                PyList_SET_ITEM(policy.get(), static_cast<Py_ssize_t>(j), value);
            }
            PyRef tuple(PyTuple_New(4));
            if (!tuple) return nullptr;
            PyTuple_SET_ITEM(tuple.get(), 0, policy.release());
            PyTuple_SET_ITEM(tuple.get(), 1, PyFloat_FromDouble(result.root_value_sum));
            PyTuple_SET_ITEM(tuple.get(), 2, PyLong_FromLongLong(result.root_visits));
            PyTuple_SET_ITEM(tuple.get(), 3, PyLong_FromLong(result.simulations));
            PyList_SET_ITEM(list.get(), static_cast<Py_ssize_t>(i), tuple.release());
        }
        return list.release();
    } catch (const std::exception& error) {
        PyErr_SetString(PyExc_RuntimeError, error.what());
        return nullptr;
    }
}

PyObject* module_configure(PyObject*, PyObject* args) {
    try {
        PyObject* payload = nullptr;
        if (!PyArg_ParseTuple(args, "O", &payload)) return nullptr;
        configure_catalog(payload);
        Py_RETURN_NONE;
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

std::string buffer_format_code(const Py_buffer& view) {
    if (view.format == nullptr) return {};
    const char* format = view.format;
    while (*format == '@' || *format == '=' || *format == '<' || *format == '>' || *format == '!') {
        ++format;
    }
    return std::string(format);
}

bool format_is_empty_or_code(const std::string& format, char code) {
    return format.empty() || format[0] == code;
}

int acquire_positions_u8(BufferGuard& guard, PyObject* object, const uint8_t** data) {
    if (!guard.acquire(object, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
        py_raise(PyExc_TypeError, "positions_u8 must support the buffer protocol");
    }
    std::string format = buffer_format_code(guard.view);
    if (guard.view.itemsize != 1 || !format_is_empty_or_code(format, 'B')) {
        py_raise(PyExc_ValueError, "positions_u8 must be a uint8 buffer");
    }
    int rows = 0;
    if (guard.view.ndim == 1) {
        if (guard.view.len < 0 ||
            guard.view.len % static_cast<Py_ssize_t>(burgundy::PUBLIC_POSITION_SIZE) != 0) {
            py_raise(PyExc_ValueError, "positions_u8 length must be a multiple of PUBLIC_POSITION_SIZE");
        }
        rows = static_cast<int>(guard.view.len /
                                static_cast<Py_ssize_t>(burgundy::PUBLIC_POSITION_SIZE));
    } else if (guard.view.ndim == 2) {
        if (guard.view.shape[0] < 0 || guard.view.shape[0] > std::numeric_limits<int>::max() ||
            guard.view.shape[1] != burgundy::PUBLIC_POSITION_SIZE) {
            py_raise(PyExc_ValueError,
                     "positions_u8 must have shape [B, PUBLIC_POSITION_SIZE]");
        }
        rows = static_cast<int>(guard.view.shape[0]);
        Py_ssize_t required = static_cast<Py_ssize_t>(rows) * burgundy::PUBLIC_POSITION_SIZE;
        if (guard.view.len < required) {
            py_raise(PyExc_ValueError, "positions_u8 buffer is too small");
        }
    } else {
        py_raise(PyExc_ValueError, "positions_u8 must be a 1D or 2D buffer");
    }
    *data = static_cast<const uint8_t*>(guard.view.buf);
    return rows;
}

void acquire_float32_output(
    BufferGuard& guard,
    PyObject* object,
    const char* name,
    float** data
) {
    if (!guard.acquire(object, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
        py_raise(PyExc_TypeError, std::string(name) + " must support the writable buffer protocol");
    }
    std::string format = buffer_format_code(guard.view);
    if (guard.view.itemsize != static_cast<Py_ssize_t>(sizeof(float)) ||
        !format_is_empty_or_code(format, 'f')) {
        py_raise(PyExc_ValueError, std::string(name) + " must be float32");
    }
    *data = static_cast<float*>(guard.view.buf);
}

void prepare_states_output(BufferGuard& guard, PyObject* object, int rows, float** data) {
    acquire_float32_output(guard, object, "states_out_f32", data);
    Py_ssize_t required = static_cast<Py_ssize_t>(rows) * burgundy::STATE_SIZE *
                          static_cast<Py_ssize_t>(sizeof(float));
    if (guard.view.ndim == 2) {
        if (guard.view.shape[0] != rows || guard.view.shape[1] != burgundy::STATE_SIZE) {
            py_raise(PyExc_ValueError, "states_out_f32 must have shape [B, STATE_SIZE]");
        }
    } else if (guard.view.ndim != 1) {
        py_raise(PyExc_ValueError, "states_out_f32 must be a 1D or 2D buffer");
    }
    if (guard.view.len < required) {
        py_raise(PyExc_ValueError, "states_out_f32 buffer is too small");
    }
}

int prepare_actions_output(BufferGuard& guard, PyObject* object, int rows, float** data) {
    acquire_float32_output(guard, object, "actions_out_f32", data);
    int max_actions = 0;
    if (guard.view.ndim == 3) {
        if (guard.view.shape[0] != rows ||
            guard.view.shape[2] != burgundy::ACTION_FEATURE_SIZE ||
            guard.view.shape[1] < 0 || guard.view.shape[1] > std::numeric_limits<int>::max()) {
            py_raise(PyExc_ValueError,
                     "actions_out_f32 must have shape [B, max_actions, ACTION_FEATURE_SIZE]");
        }
        max_actions = static_cast<int>(guard.view.shape[1]);
    } else if (guard.view.ndim == 1) {
        Py_ssize_t row_bytes = static_cast<Py_ssize_t>(rows) *
                               burgundy::ACTION_FEATURE_SIZE *
                               static_cast<Py_ssize_t>(sizeof(float));
        if (row_bytes <= 0 || guard.view.len < 0 || guard.view.len % row_bytes != 0) {
            py_raise(PyExc_ValueError,
                     "actions_out_f32 must contain [B, max_actions, ACTION_FEATURE_SIZE]");
        }
        Py_ssize_t inferred = guard.view.len / row_bytes;
        if (inferred > std::numeric_limits<int>::max()) {
            py_raise(PyExc_ValueError, "actions_out_f32 max_actions is too large");
        }
        max_actions = static_cast<int>(inferred);
    } else {
        py_raise(PyExc_ValueError, "actions_out_f32 must be a 1D or 3D buffer");
    }
    Py_ssize_t required = static_cast<Py_ssize_t>(rows) * max_actions *
                          burgundy::ACTION_FEATURE_SIZE *
                          static_cast<Py_ssize_t>(sizeof(float));
    if (guard.view.len < required) {
        py_raise(PyExc_ValueError, "actions_out_f32 buffer is too small");
    }
    return max_actions;
}

int prepare_mask_output(BufferGuard& guard, PyObject* object, int rows, uint8_t** data) {
    if (!guard.acquire(object, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
        py_raise(PyExc_TypeError, "mask_out_bool must support the writable buffer protocol");
    }
    std::string format = buffer_format_code(guard.view);
    if (guard.view.itemsize != 1 || !(format.empty() || format[0] == '?' || format[0] == 'B')) {
        py_raise(PyExc_ValueError, "mask_out_bool must be a bool or uint8 buffer");
    }
    int max_actions = 0;
    if (guard.view.ndim == 2) {
        if (guard.view.shape[0] != rows || guard.view.shape[1] < 0 ||
            guard.view.shape[1] > std::numeric_limits<int>::max()) {
            py_raise(PyExc_ValueError, "mask_out_bool must have shape [B, max_actions]");
        }
        max_actions = static_cast<int>(guard.view.shape[1]);
    } else if (guard.view.ndim == 1) {
        if (rows <= 0 || guard.view.len % rows != 0) {
            py_raise(PyExc_ValueError, "mask_out_bool must have shape [B, max_actions]");
        }
        Py_ssize_t inferred = guard.view.len / rows;
        if (inferred > std::numeric_limits<int>::max()) {
            py_raise(PyExc_ValueError, "mask_out_bool max_actions is too large");
        }
        max_actions = static_cast<int>(inferred);
    } else {
        py_raise(PyExc_ValueError, "mask_out_bool must be a 1D or 2D buffer");
    }
    Py_ssize_t required = static_cast<Py_ssize_t>(rows) * max_actions;
    if (guard.view.len < required) {
        py_raise(PyExc_ValueError, "mask_out_bool buffer is too small");
    }
    *data = static_cast<uint8_t*>(guard.view.buf);
    return max_actions;
}

PyObject* module_pack_public_position(PyObject*, PyObject* args, PyObject* kwargs) {
    try {
        PyObject* state_obj = nullptr;
        PyObject* out_obj = nullptr;
        static char* kwlist[] = {const_cast<char*>("state"), const_cast<char*>("out_u8"), nullptr};
        if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|O", kwlist, &state_obj, &out_obj)) {
            return nullptr;
        }
        NativeState state = extract_state(state_obj);
        burgundy::PublicPosition position = burgundy::pack_public_position(state);
        if (out_obj == nullptr || out_obj == Py_None) {
            return PyBytes_FromStringAndSize(
                reinterpret_cast<const char*>(&position), sizeof(position));
        }
        BufferGuard guard;
        if (!guard.acquire(out_obj, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
            py_raise(PyExc_TypeError, "out_u8 must support the writable buffer protocol");
        }
        std::string format = buffer_format_code(guard.view);
        if (guard.view.itemsize != 1 || !format_is_empty_or_code(format, 'B')) {
            py_raise(PyExc_ValueError, "out_u8 must be a uint8 buffer");
        }
        if (guard.view.len < burgundy::PUBLIC_POSITION_SIZE) {
            py_raise(PyExc_ValueError, "out_u8 is too small for PublicPosition");
        }
        std::memcpy(guard.view.buf, &position, burgundy::PUBLIC_POSITION_SIZE);
        Py_RETURN_NONE;
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::out_of_range& error) { PyErr_SetString(PyExc_IndexError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* module_public_positions_max_actions(PyObject*, PyObject* args) {
    try {
        PyObject* positions_obj = nullptr;
        if (!PyArg_ParseTuple(args, "O", &positions_obj)) return nullptr;
        BufferGuard guard;
        const uint8_t* positions = nullptr;
        int rows = acquire_positions_u8(guard, positions_obj, &positions);
        int result = burgundy::public_positions_max_actions(positions, rows);
        return PyLong_FromLong(result);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::out_of_range& error) { PyErr_SetString(PyExc_IndexError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyObject* module_encode_public_positions_batch(PyObject*, PyObject* args) {
    try {
        PyObject* positions_obj = nullptr;
        PyObject* states_obj = nullptr;
        PyObject* actions_obj = nullptr;
        PyObject* mask_obj = nullptr;
        if (!PyArg_ParseTuple(args, "OOOO", &positions_obj, &states_obj, &actions_obj, &mask_obj)) {
            return nullptr;
        }
        BufferGuard positions_guard;
        const uint8_t* positions = nullptr;
        int rows = acquire_positions_u8(positions_guard, positions_obj, &positions);
        if (rows == 0) {
            return Py_BuildValue("(ii)", 0, 0);
        }
        BufferGuard states_guard;
        BufferGuard actions_guard;
        BufferGuard mask_guard;
        float* states_out = nullptr;
        float* actions_out = nullptr;
        uint8_t* mask_out = nullptr;
        prepare_states_output(states_guard, states_obj, rows, &states_out);
        int action_stride = prepare_actions_output(actions_guard, actions_obj, rows, &actions_out);
        int mask_stride = prepare_mask_output(mask_guard, mask_obj, rows, &mask_out);
        if (mask_stride != action_stride) {
            py_raise(PyExc_ValueError,
                     "actions_out_f32 and mask_out_bool must use the same max_actions dimension");
        }
        int actual = burgundy::encode_public_positions_batch(
            positions, rows, states_out, actions_out, action_stride, mask_out);
        return Py_BuildValue("(ii)", rows, actual);
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::out_of_range& error) { PyErr_SetString(PyExc_IndexError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

std::vector<long long> read_action_indices(PyObject* object) {
    std::vector<long long> result;
    BufferGuard guard;
    bool acquired = guard.acquire(object, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT);
    if (!acquired && PyObject_CheckBuffer(object)) {
        py_raise(PyExc_ValueError, "action_indices buffer must be C-contiguous");
    }
    if (acquired) {
        if (guard.view.ndim != 1) {
            py_raise(PyExc_ValueError, "action_indices must be one-dimensional");
        }
        Py_ssize_t itemsize = guard.view.itemsize;
        std::string format = buffer_format_code(guard.view);
        bool signed_values = false;
        if (itemsize == 2) {
            if (!format.empty() && format[0] == 'h') signed_values = true;
            else if (!format.empty() && format[0] != 'H') {
                py_raise(PyExc_ValueError, "action_indices must use uint16 or int32");
            }
        } else if (itemsize == 4) {
            if (!format.empty() && format[0] == 'i') signed_values = true;
            else if (!format.empty() && format[0] != 'I') {
                py_raise(PyExc_ValueError, "action_indices must use uint16 or int32");
            }
        } else {
            py_raise(PyExc_ValueError, "action_indices must use uint16 or int32");
        }
        if (guard.view.len < 0 || guard.view.len % itemsize != 0) {
            py_raise(PyExc_ValueError, "action_indices buffer length is invalid");
        }
        Py_ssize_t count = guard.view.len / itemsize;
        result.reserve(static_cast<std::size_t>(count));
        const uint8_t* data = static_cast<const uint8_t*>(guard.view.buf);
        for (Py_ssize_t i = 0; i < count; ++i) {
            if (itemsize == 2) {
                uint16_t raw = 0;
                std::memcpy(&raw, data + static_cast<std::size_t>(i) * 2, 2);
                result.push_back(signed_values ? static_cast<long long>(static_cast<int16_t>(raw))
                                               : static_cast<long long>(raw));
            } else {
                uint32_t raw = 0;
                std::memcpy(&raw, data + static_cast<std::size_t>(i) * 4, 4);
                result.push_back(signed_values ? static_cast<long long>(static_cast<int32_t>(raw))
                                               : static_cast<long long>(raw));
            }
        }
        return result;
    }
    PyObject* fast = PySequence_Fast(object, "action_indices must be a sequence or integer buffer");
    if (fast == nullptr) {
        PyErr_Clear();
        py_raise(PyExc_TypeError, "action_indices must be a sequence or integer buffer");
    }
    PyRef guard_ref(fast);
    Py_ssize_t count = PySequence_Fast_GET_SIZE(fast);
    result.reserve(static_cast<std::size_t>(count));
    for (Py_ssize_t i = 0; i < count; ++i) {
        result.push_back(as_longlong(PySequence_Fast_GET_ITEM(fast, i), "action index"));
    }
    return result;
}

PyObject* module_replay_archive_to_public_positions(PyObject*, PyObject* args) {
    try {
        PyObject* seed_obj = nullptr;
        PyObject* board_obj = nullptr;
        PyObject* first_player_obj = nullptr;
        PyObject* indices_obj = nullptr;
        PyObject* positions_obj = nullptr;
        PyObject* counts_obj = nullptr;
        PyObject* players_obj = nullptr;
        if (!PyArg_ParseTuple(args, "OOOOOOO", &seed_obj, &board_obj, &first_player_obj,
                              &indices_obj, &positions_obj, &counts_obj, &players_obj)) {
            return nullptr;
        }
        uint64_t seed = as_u64_mask(seed_obj, "seed");
        int board = as_int(board_obj, "board");
        int first_player = as_int(first_player_obj, "first_player");
        if (first_player != 0 && first_player != 1) {
            py_raise(PyExc_ValueError, "first_player must be 0 or 1");
        }
        std::vector<long long> action_indices = read_action_indices(indices_obj);
        const std::size_t step_count = action_indices.size();

        BufferGuard positions_guard;
        if (!positions_guard.acquire(positions_obj,
                                     PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
            py_raise(PyExc_TypeError, "positions_out_u8 must support the writable buffer protocol");
        }
        std::string positions_format = buffer_format_code(positions_guard.view);
        if (positions_guard.view.itemsize != 1 ||
            !format_is_empty_or_code(positions_format, 'B')) {
            py_raise(PyExc_ValueError, "positions_out_u8 must be a uint8 buffer");
        }
        if (positions_guard.view.ndim == 2) {
            if (positions_guard.view.shape[1] != burgundy::PUBLIC_POSITION_SIZE) {
                py_raise(PyExc_ValueError,
                         "positions_out_u8 must have shape [max_steps, PUBLIC_POSITION_SIZE]");
            }
        } else if (positions_guard.view.ndim != 1) {
            py_raise(PyExc_ValueError, "positions_out_u8 must be a 1D or 2D buffer");
        }
        Py_ssize_t positions_required = static_cast<Py_ssize_t>(step_count) *
                                        burgundy::PUBLIC_POSITION_SIZE;
        if (positions_guard.view.len < positions_required) {
            py_raise(PyExc_ValueError, "positions_out_u8 is too small");
        }

        BufferGuard counts_guard;
        if (!counts_guard.acquire(counts_obj,
                                  PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
            py_raise(PyExc_TypeError,
                     "candidate_counts_out_u16 must support the writable buffer protocol");
        }
        std::string counts_format = buffer_format_code(counts_guard.view);
        bool counts_u16 = counts_guard.view.itemsize == 2 &&
                          (counts_format.empty() || counts_format[0] == 'H');
        if (!counts_u16) {
            py_raise(PyExc_ValueError,
                     "candidate_counts_out_u16 must be a uint16 buffer");
        }
        Py_ssize_t counts_required = static_cast<Py_ssize_t>(step_count) * 2;
        if (counts_guard.view.len < counts_required) {
            py_raise(PyExc_ValueError, "candidate_counts_out_u16 is too small");
        }

        BufferGuard players_guard;
        if (!players_guard.acquire(players_obj,
                                   PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT)) {
            py_raise(PyExc_TypeError, "players_out_u8 must support the writable buffer protocol");
        }
        std::string players_format = buffer_format_code(players_guard.view);
        if (players_guard.view.itemsize != 1 ||
            !format_is_empty_or_code(players_format, 'B')) {
            py_raise(PyExc_ValueError, "players_out_u8 must be a uint8 buffer");
        }
        if (players_guard.view.len < static_cast<Py_ssize_t>(step_count)) {
            py_raise(PyExc_ValueError, "players_out_u8 is too small");
        }

        NativeState state = burgundy::new_game_state(seed, board, first_player, true, false, -1, -1);
        uint8_t* positions_out = static_cast<uint8_t*>(positions_guard.view.buf);
        uint8_t* counts_out = static_cast<uint8_t*>(counts_guard.view.buf);
        uint8_t* players_out = static_cast<uint8_t*>(players_guard.view.buf);
        for (std::size_t step = 0; step < step_count; ++step) {
            if (state.game_over) {
                throw std::invalid_argument("action list continues after the terminal state");
            }
            burgundy::PublicPosition position = burgundy::pack_public_position(state);
            std::vector<NativeAction> actions = burgundy::legal_actions(state);
            if (actions.size() > 65535) {
                throw std::runtime_error("candidate count exceeds uint16 range");
            }
            std::memcpy(positions_out + step * burgundy::PUBLIC_POSITION_SIZE,
                        &position, burgundy::PUBLIC_POSITION_SIZE);
            uint16_t candidate_count = static_cast<uint16_t>(actions.size());
            std::memcpy(counts_out + step * 2, &candidate_count, 2);
            players_out[step] = static_cast<uint8_t>(state.current_player);
            long long action_index = action_indices[step];
            if (action_index < 0 || action_index >= static_cast<long long>(actions.size())) {
                throw std::out_of_range("action index out of range during replay");
            }
            burgundy::step_state(state, actions[static_cast<std::size_t>(action_index)]);
        }
        if (!state.game_over || !state.result_present) {
            throw std::invalid_argument("replay did not reach a terminal state");
        }
        return Py_BuildValue(
            "((LL)(LL)i(dd))",
            static_cast<long long>(state.result_scores[0]),
            static_cast<long long>(state.result_scores[1]),
            static_cast<long long>(state.result_occupied[0]),
            static_cast<long long>(state.result_occupied[1]),
            state.result_winner,
            static_cast<double>(state.result_payoffs[0]),
            static_cast<double>(state.result_payoffs[1]));
    } catch (PyRaised&) { return nullptr; }
    catch (const std::invalid_argument& error) { PyErr_SetString(PyExc_ValueError, error.what()); return nullptr; }
    catch (const std::out_of_range& error) { PyErr_SetString(PyExc_IndexError, error.what()); return nullptr; }
    catch (const std::exception& error) { PyErr_SetString(PyExc_RuntimeError, error.what()); return nullptr; }
}

PyMethodDef mcts_batch_methods[] = {
    {"prepare_wave", mcts_batch_prepare_wave, METH_NOARGS, nullptr},
    {"wave_shape", mcts_batch_wave_shape, METH_NOARGS, nullptr},
    {"encode_wave", mcts_batch_encode_wave, METH_VARARGS, nullptr},
    {"step_wave", mcts_batch_step_wave, METH_VARARGS, nullptr},
    {"feed_predictions", mcts_batch_feed_predictions, METH_VARARGS, nullptr},
    {"all_done", mcts_batch_all_done, METH_NOARGS, nullptr},
    {"results", mcts_batch_results, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyMethodDef module_methods[] = {
    {"_configure", module_configure, METH_VARARGS, nullptr},
    {"new_game", reinterpret_cast<PyCFunction>(module_new_game), METH_VARARGS | METH_KEYWORDS, nullptr},
    {"from_python_state", module_from_python_state, METH_VARARGS, nullptr},
    {"pack_public_position", reinterpret_cast<PyCFunction>(module_pack_public_position),
     METH_VARARGS | METH_KEYWORDS, nullptr},
    {"public_positions_max_actions", module_public_positions_max_actions, METH_VARARGS, nullptr},
    {"encode_public_positions_batch", module_encode_public_positions_batch, METH_VARARGS, nullptr},
    {"replay_archive_to_public_positions", module_replay_archive_to_public_positions,
     METH_VARARGS, nullptr},
    {"encode_state_and_actions", reinterpret_cast<PyCFunction>(module_encode_state_and_actions),
     METH_VARARGS | METH_KEYWORDS, nullptr},
    {"encode_state", reinterpret_cast<PyCFunction>(module_encode_state),
     METH_VARARGS | METH_KEYWORDS, nullptr},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module_definition = {
    PyModuleDef_HEAD_INIT,
    "burgundy._native",
    "Pure C++17 Burgundy engine, encoder, and wave-batched MCTS.",
    -1,
    module_methods,
};

}  // namespace

PyMODINIT_FUNC PyInit__native(void) {
    NativeStateType.tp_name = "burgundy._native.NativeState";
    NativeStateType.tp_basicsize = sizeof(PyNativeStateObject);
    NativeStateType.tp_flags = Py_TPFLAGS_DEFAULT;
    NativeStateType.tp_new = native_state_new;
    NativeStateType.tp_dealloc = native_state_dealloc;
    NativeStateType.tp_methods = native_state_methods;
    NativeStateType.tp_getset = native_state_getset;
    if (PyType_Ready(&NativeStateType) < 0) return nullptr;

    MctsBatchType.tp_name = "burgundy._native.NativeMctsBatch";
    MctsBatchType.tp_basicsize = sizeof(PyMctsBatchObject);
    MctsBatchType.tp_flags = Py_TPFLAGS_DEFAULT;
    MctsBatchType.tp_new = mcts_batch_new;
    MctsBatchType.tp_dealloc = mcts_batch_dealloc;
    MctsBatchType.tp_methods = mcts_batch_methods;
    if (PyType_Ready(&MctsBatchType) < 0) return nullptr;

    PyObject* module = PyModule_Create(&module_definition);
    if (module == nullptr) return nullptr;
    if (PyModule_AddObject(module, "NativeState", (Py_INCREF(&NativeStateType), reinterpret_cast<PyObject*>(&NativeStateType))) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    if (PyModule_AddObject(module, "NativeMctsBatch", (Py_INCREF(&MctsBatchType), reinterpret_cast<PyObject*>(&MctsBatchType))) < 0) {
        Py_DECREF(module);
        return nullptr;
    }
    PyModule_AddIntConstant(module, "STATE_SIZE", burgundy::STATE_SIZE);
    PyModule_AddIntConstant(module, "ACTION_FEATURE_SIZE", burgundy::ACTION_FEATURE_SIZE);
    PyModule_AddIntConstant(module, "PUBLIC_POSITION_SIZE", burgundy::PUBLIC_POSITION_SIZE);
    return module;
}
