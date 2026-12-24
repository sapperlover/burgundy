#include "burgundy_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

namespace burgundy {

namespace {

template <typename T>
void remove_at(std::array<T, MAX_TILES>& bag, int& len, int index) {
    for (int i = index; i + 1 < len; ++i) {
        bag[i] = bag[i + 1];
    }
    --len;
}

template <std::size_t N, typename T>
void remove_at_small(std::array<T, N>& bag, int& len, int index) {
    for (int i = index; i + 1 < len; ++i) {
        bag[i] = bag[i + 1];
    }
    --len;
}

inline int popcount6(unsigned mask) {
    return __builtin_popcount(mask & 0x3Fu);
}

inline int goods_bit(int color) {
    return 1 << (color - 1);
}

inline int tile_index_from_kind(TileKind kind) {
    return static_cast<int>(kind);
}

struct PublicViewPlayer {
    int board_id = 0;
    std::array<int16_t, MAX_SPACES> estate{};
    std::array<int16_t, MAX_STORAGE> storage{};
    int storage_len = 0;
    std::array<int64_t, MAX_GOODS + 1> goods{};
    std::array<int64_t, MAX_GOODS + 1> sold_goods{};
    std::array<uint8_t, TILE_KIND_COUNT> bonus_tiles{};
    int64_t workers = 0;
    int64_t silver = 0;
    int64_t points = 0;
};

struct PublicStateView {
    int phase = 0;
    int round = 0;
    int current_player = 0;
    std::array<int, 2> round_order{{0, 1}};
    int turn_pos = 0;
    std::array<std::array<int8_t, 2>, 2> dice{};
    std::array<std::array<uint8_t, 2>, 2> dice_used{};
    std::array<uint8_t, 2> bought{};
    int8_t white_die = -1;
    std::array<uint8_t, MAX_PENDING> pending{};
    int pending_len = 0;
    std::array<std::array<int16_t, MAX_DEPOT_TILES>, MAX_DEPOTS> depots{};
    std::array<int, MAX_DEPOTS> depot_len{};
    std::array<int16_t, MAX_BLACK_TILES> black_depot{};
    int black_depot_len = 0;
    std::array<std::array<uint8_t, MAX_GOODS_BAG>, MAX_DEPOTS> goods_depots{};
    std::array<int, MAX_DEPOTS> goods_depot_len{};
    std::array<uint8_t, MAX_ROUND_GOODS> round_goods{};
    int round_goods_len = 0;
    std::array<uint8_t, 8> supply_counts{};
    std::array<std::array<int8_t, 2>, TILE_KIND_COUNT> bonus_claims{};
    std::array<uint8_t, TILE_KIND_COUNT> bonus_claim_len{};
    std::array<uint8_t, PUBLIC_SIGNATURE_COUNT> discarded_sig_counts{};
    std::array<PublicViewPlayer, 2> players{};
    std::array<int, 2> ship_positions{};
    std::array<int, 2> ship_levels{};
    std::array<int, 2> shipping_order{{0, 1}};
    bool game_over = false;
};

inline int supply_count(const NativeState& state, int index) {
    if (index >= 0 && index < TILE_KIND_COUNT) {
        return state.tile_bag_len[static_cast<std::size_t>(index)];
    }
    if (index == TILE_KIND_COUNT) return state.black_bag_len;
    if (index == TILE_KIND_COUNT + 1) return state.goods_bag_len;
    throw std::out_of_range("supply count index out of range");
}

inline int supply_count(const PublicStateView& state, int index) {
    if (index < 0 || index >= static_cast<int>(state.supply_counts.size())) {
        throw std::out_of_range("supply count index out of range");
    }
    return state.supply_counts[static_cast<std::size_t>(index)];
}

inline void fill_discarded_signature_counts(
    const NativeState& state,
    std::array<int, PUBLIC_SIGNATURE_COUNT>& out
) {
    out.fill(0);
    const Catalog& c = catalog();
    for (int i = 0; i < state.discarded_len; ++i) {
        int tile_id = state.discarded_tiles[i];
        if (tile_id < 0 || tile_id >= c.n_tiles) continue;
        int signature = c.tile_signature_id[tile_id];
        if (signature < 0 || signature >= PUBLIC_SIGNATURE_COUNT) continue;
        out[static_cast<std::size_t>(signature)] += 1;
    }
}

inline void fill_discarded_signature_counts(
    const PublicStateView& state,
    std::array<int, PUBLIC_SIGNATURE_COUNT>& out
) {
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = state.discarded_sig_counts[i];
    }
}

template <typename State>
inline uint32_t knowledge_mask(const State& state, int player_index) {
    uint32_t mask = 0;
    const auto& player = state.players[player_index];
    for (int space = 0; space < MAX_SPACES; ++space) {
        int tile_id = player.estate[space];
        if (tile_id < 0) {
            continue;
        }
        const TileInfo& tile = catalog().tiles[tile_id];
        if (tile.kind == TileKind::Knowledge && tile.knowledge_num >= 1 && tile.knowledge_num <= 26) {
            mask |= (1u << (tile.knowledge_num - 1));
        }
    }
    return mask;
}

inline bool has_knowledge(uint32_t mask, int subtype) {
    return subtype >= 1 && subtype <= 26 && ((mask >> (subtype - 1)) & 1u) != 0;
}

inline int worker_adjustment_step(uint32_t knowledge) {
    return has_knowledge(knowledge, 8) ? 2 : 1;
}

inline bool take_free_step(uint32_t knowledge) {
    return has_knowledge(knowledge, 12);
}

inline bool placement_free_step(TileKind kind, uint32_t knowledge) {
    switch (kind) {
        case TileKind::Building:
            return has_knowledge(knowledge, 9);
        case TileKind::Ship:
        case TileKind::Animal:
            return has_knowledge(knowledge, 10);
        case TileKind::Castle:
        case TileKind::Mine:
        case TileKind::Knowledge:
            return has_knowledge(knowledge, 11);
    }
    return false;
}

inline int circular_distance(int die, int target) {
    int raw = std::abs(die - target);
    return std::min(raw, 6 - raw);
}

inline int minimum_workers(
    int die,
    int target,
    bool free_step,
    int per_worker
) {
    int distance = circular_distance(die, target);
    if (free_step) {
        distance = std::max(0, distance - 1);
    }
    return (distance + per_worker - 1) / per_worker;
}

template <typename State>
inline int primary_workers(
    const State& state,
    int player_index,
    int die,
    int target,
    bool free_step
) {
    uint32_t knowledge = knowledge_mask(state, player_index);
    return minimum_workers(die, target, free_step, worker_adjustment_step(knowledge));
}

inline int goods_types_mask(const std::array<int64_t, MAX_GOODS + 1>& goods) {
    int mask = 0;
    for (int color = 1; color <= MAX_GOODS; ++color) {
        if (goods[color] > 0) {
            mask |= goods_bit(color);
        }
    }
    return mask;
}

inline int sort_key_subtype(const TileInfo& tile) {
    return tile.subtype_index >= 0 ? tile.subtype_index : TILE_SUBTYPE_COUNT;
}

inline bool tile_sort_less(const TileInfo& a, const TileInfo& b) {
    if (a.kind_index != b.kind_index) return a.kind_index < b.kind_index;
    int sa = sort_key_subtype(a);
    int sb = sort_key_subtype(b);
    if (sa != sb) return sa < sb;
    if (a.count != b.count) return a.count < b.count;
    if (a.black != b.black) return a.black < b.black;
    return a.id < b.id;
}

inline int default_castle_space(const BoardInfo& board) {
    int best = -1;
    int best_number_key = 2;
    int best_distance = 0;
    for (int i = 0; i < board.n_spaces; ++i) {
        const SpaceInfo& space = board.spaces[i];
        if (space.kind != TileKind::Castle) {
            continue;
        }
        int number_key = space.number == 6 ? 0 : 1;
        int distance = std::abs(space.id - 18);
        if (best < 0 || number_key < best_number_key ||
            (number_key == best_number_key && distance < best_distance) ||
            (number_key == best_number_key && distance == best_distance && space.id < best)) {
            best = space.id;
            best_number_key = number_key;
            best_distance = distance;
        }
    }
    if (best < 0) {
        throw std::invalid_argument("board has no castle spaces");
    }
    return best;
}

inline void validate_starting_castle(const BoardInfo& board, int space_id) {
    if (space_id < 0 || space_id >= board.n_spaces) {
        throw std::invalid_argument("starting castle space id must be between 0 and 36");
    }
    if (board.spaces[space_id].kind != TileKind::Castle) {
        throw std::invalid_argument("starting castle must be on a castle space");
    }
}

inline int draw_tile_bag(NativeState& state, int kind_index) {
    int& len = state.tile_bag_len[kind_index];
    if (len <= 0) {
        throw std::runtime_error("tile bag is empty");
    }
    int index = static_cast<int>(state.rng.randbelow(static_cast<uint64_t>(len)));
    int tile_id = state.tile_bags[kind_index][index];
    remove_at(state.tile_bags[kind_index], len, index);
    return tile_id;
}

inline int draw_black_bag(NativeState& state) {
    int& len = state.black_bag_len;
    if (len <= 0) {
        throw std::runtime_error("black bag is empty");
    }
    int index = static_cast<int>(state.rng.randbelow(static_cast<uint64_t>(len)));
    int tile_id = state.black_bag[index];
    remove_at(state.black_bag, len, index);
    return tile_id;
}

inline int draw_goods_bag(NativeState& state) {
    int& len = state.goods_bag_len;
    if (len <= 0) {
        throw std::runtime_error("goods bag is empty");
    }
    int index = static_cast<int>(state.rng.randbelow(static_cast<uint64_t>(len)));
    int color = state.goods_bag[index];
    remove_at_small(state.goods_bag, len, index);
    return color;
}

inline void push_pending(NativeState& state, PendingKind kind) {
    if (state.pending_len >= MAX_PENDING) {
        throw std::runtime_error("pending stack overflow");
    }
    state.pending[state.pending_len++] = static_cast<uint8_t>(kind);
}

inline PendingKind pop_pending(NativeState& state) {
    if (state.pending_len <= 0) {
        throw std::runtime_error("pending stack is empty");
    }
    return static_cast<PendingKind>(state.pending[--state.pending_len]);
}

template <typename Player>
inline int find_storage_index(const Player& player, int tile_id) {
    for (int i = 0; i < player.storage_len; ++i) {
        if (player.storage[i] == tile_id) {
            return i;
        }
    }
    return -1;
}

template <typename State>
inline bool in_depot(const State& state, int depot_index, int tile_id) {
    for (int i = 0; i < state.depot_len[depot_index]; ++i) {
        if (state.depots[depot_index][i] == tile_id) {
            return true;
        }
    }
    return false;
}

template <typename State>
inline bool in_black_depot(const State& state, int tile_id) {
    for (int i = 0; i < state.black_depot_len; ++i) {
        if (state.black_depot[i] == tile_id) {
            return true;
        }
    }
    return false;
}

template <typename State>
inline int numbered_depot(const State& state, int tile_id) {
    for (int depot = 1; depot <= MAX_DEPOTS; ++depot) {
        if (in_depot(state, depot - 1, tile_id)) {
            return depot;
        }
    }
    return 0;
}

inline void append_goods(NativeAction& action, int color) {
    if (action.goods_len >= MAX_GOODS) {
        throw std::runtime_error("goods tuple overflow");
    }
    action.goods[action.goods_len++] = color;
}

inline void append_depot(NativeAction& action, int depot) {
    if (action.depots_len >= MAX_GOODS) {
        throw std::runtime_error("depots tuple overflow");
    }
    action.depots[action.depots_len++] = depot;
}

template <typename Player>
inline void append_discard_choices(
    const Player& player,
    std::vector<int>& out
) {
    if (player.storage_len >= 3) {
        for (int i = 0; i < 3; ++i) {
            out.push_back(player.storage[i]);
        }
    } else {
        out.push_back(-1);
    }
}

struct Placement {
    int space_id;
    int cost;
};

template <typename State>
std::vector<Placement> valid_placements(
    const State& state,
    int player_index,
    int tile_id,
    std::optional<int> die
) {
    const auto& player = state.players[player_index];
    const BoardInfo& board = board_info(player.board_id);
    const TileInfo& tile = tile_info(tile_id);
    uint32_t knowledge = knowledge_mask(state, player_index);
    std::vector<Placement> results;
    for (int space_id = 0; space_id < board.n_spaces; ++space_id) {
        const SpaceInfo& space = board.spaces[space_id];
        if (player.estate[space_id] >= 0) {
            continue;
        }
        bool adjacent = false;
        for (int n = 0; n < space.neighbor_count; ++n) {
            int neighbor = space.neighbors[n];
            if (neighbor >= 0 && neighbor < board.n_spaces && player.estate[neighbor] >= 0) {
                adjacent = true;
                break;
            }
        }
        if (!adjacent) {
            continue;
        }
        if (tile.kind != space.kind) {
            continue;
        }
        if (tile.kind == TileKind::Building && !has_knowledge(knowledge, 1)) {
            bool duplicate = false;
            for (int other_space = 0; other_space < board.n_spaces; ++other_space) {
                int other_tile_id = player.estate[other_space];
                if (other_tile_id < 0) continue;
                if (board.spaces[other_space].region != space.region) continue;
                const TileInfo& other = tile_info(other_tile_id);
                if (other.kind == TileKind::Building && other.subtype_index == tile.subtype_index) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) {
                continue;
            }
        }
        int cost = 0;
        if (die.has_value()) {
            bool free_step = placement_free_step(tile.kind, knowledge);
            cost = primary_workers(state, player_index, *die, space.number, free_step);
            if (cost > player.workers) {
                continue;
            }
        }
        results.push_back({space_id, cost});
    }
    return results;
}

template <typename State>
std::vector<NativeAction> die_actions(const State& state, int die_slot) {
    int player_index = state.current_player;
    const auto& player = state.players[player_index];
    int die = state.dice[player_index][die_slot];
    std::vector<NativeAction> actions;

    NativeAction workers;
    workers.kind = ActionKind::Workers;
    workers.die = die_slot;
    actions.push_back(workers);

    for (int depot = 1; depot <= MAX_DEPOTS; ++depot) {
        int depot_index = depot - 1;
        for (int i = 0; i < state.depot_len[depot_index]; ++i) {
            int tile_id = state.depots[depot_index][i];
            uint32_t knowledge = knowledge_mask(state, player_index);
            int cost = primary_workers(state, player_index, die, depot, take_free_step(knowledge));
            if (cost > player.workers) {
                continue;
            }
            std::vector<int> discards;
            append_discard_choices(player, discards);
            for (int discard : discards) {
                NativeAction action;
                action.kind = ActionKind::Take;
                action.die = die_slot;
                action.tile = tile_id;
                action.discard = discard;
                actions.push_back(action);
            }
        }
    }

    for (int color = 1; color <= MAX_GOODS; ++color) {
        if (player.goods[color] <= 0) {
            continue;
        }
        int cost = primary_workers(state, player_index, die, color, false);
        if (cost <= player.workers) {
            NativeAction action;
            action.kind = ActionKind::Sell;
            action.die = die_slot;
            append_goods(action, color);
            actions.push_back(action);
        }
    }

    for (int i = 0; i < player.storage_len; ++i) {
        int tile_id = player.storage[i];
        for (const Placement& placement : valid_placements(state, player_index, tile_id, die)) {
            NativeAction action;
            action.kind = ActionKind::Place;
            action.die = die_slot;
            action.tile = tile_id;
            action.space = placement.space_id;
            actions.push_back(action);
        }
    }
    return actions;
}

template <typename State>
std::vector<NativeAction> buy_actions(const State& state) {
    int player_index = state.current_player;
    const auto& player = state.players[player_index];
    if (state.bought[player_index] || player.silver < 2) {
        return {};
    }
    std::vector<int> candidates;
    for (int i = 0; i < state.black_depot_len; ++i) {
        candidates.push_back(state.black_depot[i]);
    }
    if (has_knowledge(knowledge_mask(state, player_index), 6)) {
        for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
            for (int i = 0; i < state.depot_len[depot]; ++i) {
                candidates.push_back(state.depots[depot][i]);
            }
        }
    }
    std::vector<int> discards;
    append_discard_choices(player, discards);
    std::vector<NativeAction> actions;
    for (int tile_id : candidates) {
        for (int discard : discards) {
            NativeAction action;
            action.kind = ActionKind::Buy;
            action.tile = tile_id;
            action.discard = discard;
            actions.push_back(action);
        }
    }
    return actions;
}

bool kind_mask_allows(unsigned mask, TileKind kind) {
    return ((mask >> static_cast<int>(kind)) & 1u) != 0;
}

template <typename State>
void append_free_take_actions(
    const State& state,
    unsigned kind_mask,
    bool filter_kinds,
    std::vector<NativeAction>& actions
) {
    const auto& player = state.players[state.current_player];
    std::vector<int> discards;
    append_discard_choices(player, discards);
    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        for (int i = 0; i < state.depot_len[depot]; ++i) {
            int tile_id = state.depots[depot][i];
            const TileInfo& tile = tile_info(tile_id);
            if (filter_kinds && !kind_mask_allows(kind_mask, tile.kind)) {
                continue;
            }
            for (int discard : discards) {
                NativeAction action;
                action.kind = ActionKind::Take;
                action.tile = tile_id;
                action.discard = discard;
                actions.push_back(action);
            }
        }
    }
}

template <typename State>
void append_free_place_actions(const State& state, std::vector<NativeAction>& actions) {
    int player_index = state.current_player;
    const auto& player = state.players[player_index];
    for (int i = 0; i < player.storage_len; ++i) {
        int tile_id = player.storage[i];
        for (const Placement& placement : valid_placements(state, player_index, tile_id, std::nullopt)) {
            NativeAction action;
            action.kind = ActionKind::Place;
            action.tile = tile_id;
            action.space = placement.space_id;
            actions.push_back(action);
        }
    }
}

template <typename State>
void append_free_sell_actions(const State& state, std::vector<NativeAction>& actions) {
    const auto& player = state.players[state.current_player];
    for (int color = 1; color <= MAX_GOODS; ++color) {
        if (player.goods[color] > 0) {
            NativeAction action;
            action.kind = ActionKind::Sell;
            append_goods(action, color);
            actions.push_back(action);
        }
    }
}

template <typename State>
std::vector<std::array<int, 2>> depot_selections(const State& state) {
    std::vector<std::array<int, 2>> selections;
    for (int depot = 1; depot <= MAX_DEPOTS; ++depot) {
        selections.push_back({depot, 0});
    }
    if (has_knowledge(knowledge_mask(state, state.current_player), 5)) {
        for (int left = 1; left <= MAX_DEPOTS; ++left) {
            for (int right = left + 1; right <= MAX_DEPOTS; ++right) {
                if (std::abs(left - right) == 1 || (left == 1 && right == 6)) {
                    selections.push_back({left, right});
                }
            }
        }
    }
    return selections;
}

void enumerate_combinations(
    const std::vector<int>& values,
    int choose,
    int start,
    unsigned mask,
    std::vector<unsigned>& out
) {
    if (choose == 0) {
        out.push_back(mask);
        return;
    }
    for (int i = start; i <= static_cast<int>(values.size()) - choose; ++i) {
        enumerate_combinations(values, choose - 1, i + 1, mask | goods_bit(values[i]), out);
    }
}

template <typename State>
std::vector<NativeAction> collect_actions(const State& state) {
    const auto& player = state.players[state.current_player];
    int existing = goods_types_mask(player.goods);
    int free_slots = std::max(0, 3 - popcount6(existing));
    std::vector<NativeAction> actions;
    for (const auto& selection : depot_selections(state)) {
        unsigned available = 0;
        int count = selection[1] == 0 ? 1 : 2;
        for (int i = 0; i < count; ++i) {
            int depot = selection[i] - 1;
            for (int j = 0; j < state.goods_depot_len[depot]; ++j) {
                available |= static_cast<unsigned>(goods_bit(state.goods_depots[depot][j]));
            }
        }
        unsigned forced = static_cast<unsigned>(existing) & available;
        unsigned new_mask = available & ~static_cast<unsigned>(existing);
        std::vector<int> new_colors;
        for (int color = 1; color <= MAX_GOODS; ++color) {
            if (new_mask & static_cast<unsigned>(goods_bit(color))) {
                new_colors.push_back(color);
            }
        }
        std::vector<unsigned> chosen_masks;
        if (static_cast<int>(new_colors.size()) <= free_slots) {
            chosen_masks.push_back(new_mask);
        } else {
            enumerate_combinations(new_colors, free_slots, 0, 0, chosen_masks);
        }
        for (unsigned chosen : chosen_masks) {
            NativeAction action;
            action.kind = ActionKind::Collect;
            append_depot(action, selection[0]);
            if (count == 2) {
                append_depot(action, selection[1]);
            }
            unsigned actual = forced | chosen;
            for (int color = 1; color <= MAX_GOODS; ++color) {
                if (actual & static_cast<unsigned>(goods_bit(color))) {
                    append_goods(action, color);
                }
            }
            actions.push_back(action);
        }
    }
    return actions;
}

template <typename State>
bool has_storable_goods(const State& state, int player_index) {
    int existing = goods_types_mask(state.players[player_index].goods);
    bool full = popcount6(existing) >= 3;
    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        for (int i = 0; i < state.goods_depot_len[depot]; ++i) {
            int color = state.goods_depots[depot][i];
            if ((existing & goods_bit(color)) != 0 || !full) {
                return true;
            }
        }
    }
    return false;
}

template <typename State>
std::vector<NativeAction> pending_actions(const State& state) {
    PendingKind pending = static_cast<PendingKind>(state.pending[state.pending_len - 1]);
    std::vector<NativeAction> actions;
    switch (pending) {
        case PendingKind::Castle: {
            NativeAction workers;
            workers.kind = ActionKind::Workers;
            actions.push_back(workers);
            append_free_take_actions(state, 0, false, actions);
            append_free_sell_actions(state, actions);
            append_free_place_actions(state, actions);
            return actions;
        }
        case PendingKind::Warehouse: {
            append_free_sell_actions(state, actions);
            NativeAction skip;
            skip.kind = ActionKind::Skip;
            actions.push_back(skip);
            return actions;
        }
        case PendingKind::Carpenter: {
            unsigned mask = 1u << static_cast<int>(TileKind::Building);
            append_free_take_actions(state, mask, true, actions);
            NativeAction skip;
            skip.kind = ActionKind::Skip;
            actions.push_back(skip);
            return actions;
        }
        case PendingKind::Church: {
            unsigned mask = (1u << static_cast<int>(TileKind::Mine)) |
                            (1u << static_cast<int>(TileKind::Knowledge)) |
                            (1u << static_cast<int>(TileKind::Castle));
            append_free_take_actions(state, mask, true, actions);
            NativeAction skip;
            skip.kind = ActionKind::Skip;
            actions.push_back(skip);
            return actions;
        }
        case PendingKind::Market: {
            unsigned mask = (1u << static_cast<int>(TileKind::Ship)) |
                            (1u << static_cast<int>(TileKind::Animal));
            append_free_take_actions(state, mask, true, actions);
            NativeAction skip;
            skip.kind = ActionKind::Skip;
            actions.push_back(skip);
            return actions;
        }
        case PendingKind::Cityhall: {
            append_free_place_actions(state, actions);
            NativeAction skip;
            skip.kind = ActionKind::Skip;
            actions.push_back(skip);
            return actions;
        }
        case PendingKind::ShipCollect:
            return collect_actions(state);
    }
    throw std::runtime_error("unknown pending effect");
}

template <typename T>
int tuple_compare(const std::array<T, MAX_GOODS>& a, int alen,
                  const std::array<T, MAX_GOODS>& b, int blen) noexcept {
    int n = std::min(alen, blen);
    for (int i = 0; i < n; ++i) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }
    if (alen < blen) return -1;
    if (alen > blen) return 1;
    return 0;
}

inline bool fields_equal(const NativeAction& a, const NativeAction& b) {
    return a.kind == b.kind && a.die == b.die && a.tile == b.tile && a.space == b.space &&
           a.depot == b.depot && a.discard == b.discard && a.goods_len == b.goods_len &&
           a.depots_len == b.depots_len &&
           std::equal(a.goods.begin(), a.goods.begin() + a.goods_len, b.goods.begin()) &&
           std::equal(a.depots.begin(), a.depots.begin() + a.depots_len, b.depots.begin());
}

std::vector<NativeAction> sorted_actions(std::vector<NativeAction> actions) {
    std::sort(actions.begin(), actions.end(), [](const NativeAction& a, const NativeAction& b) {
        if (a.kind != b.kind) return static_cast<int>(a.kind) < static_cast<int>(b.kind);
        if (a.die != b.die) return a.die < b.die;
        if (a.tile != b.tile) return a.tile < b.tile;
        if (a.space != b.space) return a.space < b.space;
        if (a.depot != b.depot) return a.depot < b.depot;
        if (a.discard != b.discard) return a.discard < b.discard;
        int gc = tuple_compare(a.goods, a.goods_len, b.goods, b.goods_len);
        if (gc != 0) return gc < 0;
        return tuple_compare(a.depots, a.depots_len, b.depots, b.depots_len) < 0;
    });
    actions.erase(std::unique(actions.begin(), actions.end(), [](const NativeAction& a, const NativeAction& b) {
        return fields_equal(a, b);
    }), actions.end());
    return actions;
}

void take_tile_from_board(NativeState& state, int tile_id) {
    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        for (int i = 0; i < state.depot_len[depot]; ++i) {
            if (state.depots[depot][i] == tile_id) {
                remove_at_small(state.depots[depot], state.depot_len[depot], i);
                return;
            }
        }
    }
    for (int i = 0; i < state.black_depot_len; ++i) {
        if (state.black_depot[i] == tile_id) {
            remove_at_small(state.black_depot, state.black_depot_len, i);
            return;
        }
    }
    throw std::runtime_error("tile is not on the board");
}

void store_tile(NativeState& state, int player_index, int tile_id, int discard) {
    NativePlayer& player = state.players[player_index];
    if (player.storage_len >= MAX_STORAGE) {
        int discard_index = discard >= 0 ? find_storage_index(player, discard) : -1;
        if (discard_index >= 0) {
            if (state.discarded_len < MAX_DISCARDED) {
                state.discarded_tiles[state.discarded_len++] = static_cast<int16_t>(discard);
            }
            remove_at_small(player.storage, player.storage_len, discard_index);
        }
    }
    if (player.storage_len >= MAX_STORAGE) {
        throw std::runtime_error("player storage overflow");
    }
    player.storage[player.storage_len++] = static_cast<int16_t>(tile_id);
}

void move_ship(NativeState& state, int player_index) {
    int old_position = state.ship_positions[player_index];
    int old_level = state.ship_levels[player_index];
    int new_position = old_position + 1;
    for (int other = 0; other < 2; ++other) {
        if (other != player_index && state.ship_positions[other] == old_position) {
            if (state.ship_levels[other] > old_level) {
                state.ship_levels[other] -= 1;
            }
        }
    }
    int max_occupied_level = 0;
    for (int other = 0; other < 2; ++other) {
        if (other != player_index && state.ship_positions[other] == new_position) {
            max_occupied_level = std::max(max_occupied_level, state.ship_levels[other]);
        }
    }
    state.ship_positions[player_index] = new_position;
    state.ship_levels[player_index] = max_occupied_level + 1;
    std::array<int, 2> order{{0, 1}};
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        std::pair<int, int> ka{state.ship_positions[a], state.ship_levels[a]};
        std::pair<int, int> kb{state.ship_positions[b], state.ship_levels[b]};
        if (ka != kb) {
            return ka > kb;
        }
        return a < b;
    });
    state.shipping_order = order;
}

int64_t score_animals(
    const NativeState& state,
    int player_index,
    int space_id,
    int tile_id
) {
    const NativePlayer& player = state.players[player_index];
    const TileInfo& tile = tile_info(tile_id);
    if (tile.kind != TileKind::Animal) {
        return 0;
    }
    const BoardInfo& board = board_info(player.board_id);
    int region = board.spaces[space_id].region;
    int64_t scored_tiles = 0;
    int64_t points = 0;
    for (int other_space = 0; other_space < board.n_spaces; ++other_space) {
        int other_tile_id = player.estate[other_space];
        if (other_tile_id < 0) continue;
        if (board.spaces[other_space].region != region) continue;
        const TileInfo& other = tile_info(other_tile_id);
        if (other.kind == TileKind::Animal && other.subtype_index == tile.subtype_index) {
            ++scored_tiles;
            points += other.count;
        }
    }
    if (has_knowledge(knowledge_mask(state, player_index), 7)) {
        points += scored_tiles;
    }
    return points;
}

void score_region_and_color(
    NativeState& state,
    int player_index,
    int space_id
) {
    NativePlayer& player = state.players[player_index];
    const BoardInfo& board = board_info(player.board_id);
    const SpaceInfo& placed_space = board.spaces[space_id];
    int region_size = 0;
    bool region_complete = true;
    for (int i = 0; i < board.n_spaces; ++i) {
        if (board.spaces[i].region != placed_space.region) continue;
        ++region_size;
        if (player.estate[i] < 0) region_complete = false;
    }
    if (region_complete) {
        static constexpr int PHASE_BONUS[6] = {0, 10, 8, 6, 4, 2};
        int64_t points = static_cast<int64_t>(region_size) * (region_size + 1) / 2;
        if (state.phase >= 1 && state.phase <= 5) {
            points += PHASE_BONUS[state.phase];
        }
        player.points += points;
    }

    bool kind_complete = true;
    int kind_index = static_cast<int>(placed_space.kind);
    for (int i = 0; i < board.n_spaces; ++i) {
        if (board.spaces[i].kind != placed_space.kind) continue;
        if (player.estate[i] < 0) {
            kind_complete = false;
            break;
        }
    }
    if (!kind_complete) {
        return;
    }
    int len = state.bonus_claim_len[kind_index];
    if (len >= 2) {
        return;
    }
    for (int i = 0; i < len; ++i) {
        if (state.bonus_claims[kind_index][i] == player_index) {
            return;
        }
    }
    uint8_t size = len == 0 ? 2 : 1;
    int64_t points = len == 0 ? 5 : 2;
    state.bonus_claims[kind_index][len] = static_cast<int8_t>(player_index);
    state.bonus_claim_len[kind_index] = static_cast<uint8_t>(len + 1);
    player.bonus_tiles[kind_index] = size;
    player.points += points;
}

void apply_placed_tile_effect(
    NativeState& state,
    int player_index,
    int space_id,
    int tile_id
) {
    (void)space_id;
    NativePlayer& player = state.players[player_index];
    const TileInfo& tile = tile_info(tile_id);
    if (tile.kind == TileKind::Castle) {
        push_pending(state, PendingKind::Castle);
    } else if (tile.kind == TileKind::Ship) {
        move_ship(state, player_index);
        if (has_storable_goods(state, player_index)) {
            push_pending(state, PendingKind::ShipCollect);
        }
    } else if (tile.kind == TileKind::Building) {
        switch (tile.building) {
            case BuildingId::Warehouse:
                push_pending(state, PendingKind::Warehouse);
                break;
            case BuildingId::Carpenter:
                push_pending(state, PendingKind::Carpenter);
                break;
            case BuildingId::Church:
                push_pending(state, PendingKind::Church);
                break;
            case BuildingId::Market:
                push_pending(state, PendingKind::Market);
                break;
            case BuildingId::Boardinghouse:
                player.workers += 4;
                break;
            case BuildingId::Bank:
                player.silver += 2;
                break;
            case BuildingId::Cityhall:
                push_pending(state, PendingKind::Cityhall);
                break;
            case BuildingId::Watchtower:
                player.points += 4;
                break;
            case BuildingId::None:
                break;
        }
    }
}

void apply_take(NativeState& state, const NativeAction& action) {
    int player_index = state.current_player;
    NativePlayer& player = state.players[player_index];
    bool free = action.die < 0;
    int cost = 0;
    if (!free) {
        if (action.die < 0 || action.die > 1) throw std::invalid_argument("die slot out of range");
        state.dice_used[player_index][action.die] = 1;
        int depot = numbered_depot(state, action.tile);
        if (depot == 0) throw std::runtime_error("take tile not in numbered depot");
        uint32_t knowledge = knowledge_mask(state, player_index);
        cost = primary_workers(state, player_index, state.dice[player_index][action.die], depot,
                               take_free_step(knowledge));
        player.workers -= cost;
    } else {
        pop_pending(state);
    }
    take_tile_from_board(state, action.tile);
    store_tile(state, player_index, action.tile, action.discard);
}

void apply_place(NativeState& state, const NativeAction& action) {
    int player_index = state.current_player;
    NativePlayer& player = state.players[player_index];
    bool free = action.die < 0;
    int cost = 0;
    if (free) {
        pop_pending(state);
    } else {
        if (action.die < 0 || action.die > 1) throw std::invalid_argument("die slot out of range");
        state.dice_used[player_index][action.die] = 1;
        uint32_t knowledge = knowledge_mask(state, player_index);
        const TileInfo& tile = tile_info(action.tile);
        bool free_step = placement_free_step(tile.kind, knowledge);
        int target = board_info(player.board_id).spaces[action.space].number;
        cost = primary_workers(state, player_index, state.dice[player_index][action.die], target,
                               free_step);
        player.workers -= cost;
    }
    int storage_index = find_storage_index(player, action.tile);
    if (storage_index < 0) throw std::runtime_error("place tile not in storage");
    remove_at_small(player.storage, player.storage_len, storage_index);
    player.estate[action.space] = static_cast<int16_t>(action.tile);
    int64_t animal_points = score_animals(state, player_index, action.space, action.tile);
    if (animal_points) {
        player.points += animal_points;
    }
    score_region_and_color(state, player_index, action.space);
    apply_placed_tile_effect(state, player_index, action.space, action.tile);
}

void apply_sell(NativeState& state, const NativeAction& action) {
    int player_index = state.current_player;
    NativePlayer& player = state.players[player_index];
    if (action.goods_len < 1) throw std::invalid_argument("sell requires a goods type");
    int color = action.goods[0];
    if (color < 1 || color > MAX_GOODS) throw std::invalid_argument("goods type out of range");
    bool free = action.die < 0;
    int cost = 0;
    if (free) {
        pop_pending(state);
    } else {
        if (action.die < 0 || action.die > 1) throw std::invalid_argument("die slot out of range");
        state.dice_used[player_index][action.die] = 1;
        cost = primary_workers(state, player_index, state.dice[player_index][action.die], color, false);
        player.workers -= cost;
    }
    int64_t count = player.goods[color];
    if (count <= 0) throw std::runtime_error("cannot sell absent goods");
    player.goods[color] = 0;
    player.sold_goods[color] += count;
    uint32_t knowledge = knowledge_mask(state, player_index);
    int64_t silver = has_knowledge(knowledge, 3) ? 2 : 1;
    int64_t points = 2 * count;
    int64_t worker_bonus = has_knowledge(knowledge, 4) ? 1 : 0;
    player.silver += silver;
    player.points += points;
    player.workers += worker_bonus;
}

void apply_workers(NativeState& state, const NativeAction& action) {
    int player_index = state.current_player;
    NativePlayer& player = state.players[player_index];
    if (action.die >= 0) {
        if (action.die > 1) throw std::invalid_argument("die slot out of range");
        state.dice_used[player_index][action.die] = 1;
    } else {
        pop_pending(state);
    }
    uint32_t knowledge = knowledge_mask(state, player_index);
    int64_t count = has_knowledge(knowledge, 14) ? 4 : 2;
    int64_t silver = has_knowledge(knowledge, 13) ? 1 : 0;
    player.workers += count;
    player.silver += silver;
}

void apply_buy(NativeState& state, const NativeAction& action) {
    int player_index = state.current_player;
    NativePlayer& player = state.players[player_index];
    player.silver -= 2;
    state.bought[player_index] = 1;
    take_tile_from_board(state, action.tile);
    store_tile(state, player_index, action.tile, action.discard);
}

void apply_collect(NativeState& state, const NativeAction& action) {
    int player_index = state.current_player;
    NativePlayer& player = state.players[player_index];
    pop_pending(state);
    unsigned selected = 0;
    for (int i = 0; i < action.goods_len; ++i) {
        int color = action.goods[i];
        if (color >= 1 && color <= MAX_GOODS) {
            selected |= static_cast<unsigned>(goods_bit(color));
        }
    }
    std::array<int64_t, MAX_GOODS + 1> taken{};
    for (int d = 0; d < action.depots_len; ++d) {
        int depot = action.depots[d] - 1;
        if (depot < 0 || depot >= MAX_DEPOTS) continue;
        int write = 0;
        for (int i = 0; i < state.goods_depot_len[depot]; ++i) {
            int color = state.goods_depots[depot][i];
            if (selected & static_cast<unsigned>(goods_bit(color))) {
                taken[color] += 1;
            } else {
                state.goods_depots[depot][write++] = static_cast<uint8_t>(color);
            }
        }
        state.goods_depot_len[depot] = write;
    }
    for (int color = 1; color <= MAX_GOODS; ++color) {
        player.goods[color] += taken[color];
    }
}

void mine_income(NativeState& state) {
    for (int player_index = 0; player_index < 2; ++player_index) {
        NativePlayer& player = state.players[player_index];
        int64_t mines = 0;
        for (int space = 0; space < MAX_SPACES; ++space) {
            int tile_id = player.estate[space];
            if (tile_id >= 0 && tile_info(tile_id).kind == TileKind::Mine) {
                ++mines;
            }
        }
        if (!mines) continue;
        int64_t workers = has_knowledge(knowledge_mask(state, player_index), 2) ? mines : 0;
        player.silver += mines;
        player.workers += workers;
    }
}

void final_score(NativeState& state) {
    for (int player_index = 0; player_index < 2; ++player_index) {
        NativePlayer& player = state.players[player_index];
        uint32_t knowledge = knowledge_mask(state, player_index);
        std::array<int64_t, BUILDING_SUBTYPE_COUNT> building_counts{};
        std::array<bool, ANIMAL_SUBTYPE_COUNT> animal_types{};
        for (int space = 0; space < MAX_SPACES; ++space) {
            int tile_id = player.estate[space];
            if (tile_id < 0) continue;
            const TileInfo& tile = tile_info(tile_id);
            if (tile.kind == TileKind::Building && tile.subtype_index >= 0 &&
                tile.subtype_index < BUILDING_SUBTYPE_COUNT) {
                building_counts[tile.subtype_index] += 1;
            } else if (tile.kind == TileKind::Animal && tile.subtype_index >= 0) {
                int animal_index = tile.subtype_index - BUILDING_SUBTYPE_COUNT;
                if (animal_index >= 0 && animal_index < ANIMAL_SUBTYPE_COUNT) {
                    animal_types[animal_index] = true;
                }
            }
        }

        int sold_types = 0;
        int64_t sold_tiles = 0;
        for (int color = 1; color <= MAX_GOODS; ++color) {
            if (player.sold_goods[color] > 0) ++sold_types;
            sold_tiles += player.sold_goods[color];
        }
        int animal_type_count = 0;
        for (bool present : animal_types) {
            if (present) ++animal_type_count;
        }
        int bonus_count = 0;
        for (int kind = 0; kind < TILE_KIND_COUNT; ++kind) {
            if (player.bonus_tiles[kind] != 0) ++bonus_count;
        }

        int64_t knowledge_points = 0;
        for (int space = 0; space < MAX_SPACES; ++space) {
            int tile_id = player.estate[space];
            if (tile_id < 0) continue;
            const TileInfo& tile = tile_info(tile_id);
            if (tile.kind != TileKind::Knowledge) continue;
            int subtype = tile.knowledge_num;
            int64_t points = 0;
            if (subtype == 15) {
                points = 3 * sold_types;
            } else if (subtype >= 16 && subtype <= 23) {
                BuildingId building = catalog().knowledge_buildings[subtype];
                if (building != BuildingId::None &&
                    static_cast<int>(building) < BUILDING_SUBTYPE_COUNT) {
                    points = 4 * building_counts[static_cast<int>(building)];
                }
            } else if (subtype == 24) {
                points = 4 * animal_type_count;
            } else if (subtype == 25) {
                points = sold_tiles;
            } else if (subtype == 26) {
                points = 2 * bonus_count;
            }
            (void)knowledge;
            knowledge_points += points;
        }
        int64_t unsold_goods = 0;
        for (int color = 1; color <= MAX_GOODS; ++color) {
            unsold_goods += player.goods[color];
        }
        int64_t worker_points = player.workers / 2;
        player.points += knowledge_points + unsold_goods + player.silver + worker_points;
        (void)knowledge;
    }

    std::array<int64_t, 2> scores{{state.players[0].points, state.players[1].points}};
    std::array<int64_t, 2> occupied{{0, 0}};
    for (int player_index = 0; player_index < 2; ++player_index) {
        int64_t count = 0;
        for (int space = 0; space < MAX_SPACES; ++space) {
            if (state.players[player_index].estate[space] >= 0) ++count;
        }
        occupied[player_index] = count;
    }
    int rank0 = state.shipping_order[0] == 0 ? 0 : 1;
    int rank1 = state.shipping_order[0] == 1 ? 0 : 1;
    auto key_better_or_equal = [&](int a, int b) {
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        if (occupied[a] != occupied[b]) return occupied[a] < occupied[b];
        int rank_a = a == 0 ? rank0 : rank1;
        int rank_b = b == 0 ? rank0 : rank1;
        return rank_a > rank_b;
    };
    int winner = key_better_or_equal(1, 0) ? 1 : 0;
    state.result_present = true;
    state.result_scores = scores;
    state.result_occupied = occupied;
    state.result_winner = winner;
    state.result_payoffs = winner == 0 ? std::array<int64_t, 2>{{1, -1}}
                                        : std::array<int64_t, 2>{{-1, 1}};
    state.game_over = true;
}

void setup_phase(NativeState& state) {
    if (state.phase > 1) {
        for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
            for (int i = 0; i < state.depot_len[depot]; ++i) {
                if (state.discarded_len < MAX_DISCARDED) {
                    state.discarded_tiles[state.discarded_len++] = state.depots[depot][i];
                }
            }
        }
        for (int i = 0; i < state.black_depot_len; ++i) {
            if (state.discarded_len < MAX_DISCARDED) {
                state.discarded_tiles[state.discarded_len++] = state.black_depot[i];
            }
        }
    }
    state.depots_present = true;
    state.depot_len.fill(0);
    const Catalog& c = catalog();
    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        for (int slot = 0; slot < c.depot_kind_count[depot]; ++slot) {
            int kind_index = c.depot_kinds[depot][slot];
            int tile_id = draw_tile_bag(state, kind_index);
            state.depots[depot][state.depot_len[depot]++] = static_cast<int16_t>(tile_id);
        }
    }
    state.black_depot_len = 0;
    for (int i = 0; i < c.black_draw_count; ++i) {
        int tile_id = draw_black_bag(state);
        state.black_depot[state.black_depot_len++] = static_cast<int16_t>(tile_id);
    }
    state.round_goods_len = 0;
    for (int i = 0; i < MAX_ROUND_GOODS; ++i) {
        state.round_goods[state.round_goods_len++] = static_cast<uint8_t>(draw_goods_bag(state));
    }
}

void roll_dice(NativeState& state) {
    for (int player = 0; player < 2; ++player) {
        state.dice[player][0] = static_cast<int8_t>(state.rng.randint(1, 6));
        state.dice[player][1] = static_cast<int8_t>(state.rng.randint(1, 6));
        state.dice_used[player][0] = 0;
        state.dice_used[player][1] = 0;
        state.bought[player] = 0;
    }
}

void start_round(NativeState& state) {
    state.round_order = state.shipping_order;
    state.turn_pos = 0;
    state.current_player = state.round_order[0];
    roll_dice(state);
    state.white_die = static_cast<int8_t>(state.rng.randint(1, 6));
    if (state.round < 1 || state.round > MAX_ROUND_GOODS) {
        throw std::runtime_error("round out of range");
    }
    int goods = state.round_goods[state.round - 1];
    int depot = state.white_die - 1;
    if (state.goods_depot_len[depot] >= MAX_GOODS_BAG) {
        throw std::runtime_error("goods depot overflow");
    }
    state.goods_depots[depot][state.goods_depot_len[depot]++] = static_cast<uint8_t>(goods);
}

void start_game_with_castles(NativeState& state, int castle0, int castle1) {
    const BoardInfo& board = board_info(state.players[0].board_id);
    int spaces[2] = {castle0, castle1};
    for (int player = 0; player < 2; ++player) {
        if (spaces[player] < 0) {
            spaces[player] = default_castle_space(board);
        }
        validate_starting_castle(board, spaces[player]);
    }
    for (int player = 0; player < 2; ++player) {
        int tile_id = draw_tile_bag(state, static_cast<int>(TileKind::Castle));
        state.players[player].estate[spaces[player]] = static_cast<int16_t>(tile_id);
    }
    state.starting_castles_active = false;
    state.starting_castles = {{-1, -1}};
    state.phase = 1;
    state.round = 1;
    setup_phase(state);
    start_round(state);
}

void choose_starting_castle(NativeState& state, const NativeAction& action) {
    int player = state.current_player;
    const BoardInfo& board = board_info(state.players[player].board_id);
    validate_starting_castle(board, action.space);
    if (!state.starting_castles_active) {
        throw std::runtime_error("starting castle selection is not active");
    }
    state.starting_castles[player] = static_cast<int8_t>(action.space);
    if (state.starting_castles[1 - player] < 0) {
        state.current_player = 1 - player;
    } else {
        start_game_with_castles(state, state.starting_castles[0], state.starting_castles[1]);
    }
}

void end_phase(NativeState& state) {
    mine_income(state);
    if (state.phase == 5) {
        final_score(state);
        return;
    }
    state.phase += 1;
    state.round = 1;
    setup_phase(state);
    start_round(state);
}

void finish_turn(NativeState& state) {
    if (state.turn_pos + 1 < 2) {
        state.turn_pos += 1;
        state.current_player = state.round_order[state.turn_pos];
        return;
    }
    if (state.round < 5) {
        state.round += 1;
        start_round(state);
        return;
    }
    end_phase(state);
}

template <typename State>
std::vector<NativeAction> legal_actions_impl(const State& state) {
    if (state.game_over) {
        return {};
    }
    if (state.phase == 0) {
        const BoardInfo& board = board_info(state.players[state.current_player].board_id);
        std::vector<NativeAction> actions;
        for (int space_id = 0; space_id < board.n_spaces; ++space_id) {
            if (board.spaces[space_id].kind == TileKind::Castle) {
                NativeAction action;
                action.kind = ActionKind::ChooseStartingCastle;
                action.space = space_id;
                actions.push_back(action);
            }
        }
        return actions;
    }
    if (state.pending_len > 0) {
        return sorted_actions(pending_actions(state));
    }
    int player = state.current_player;
    std::vector<NativeAction> actions;
    for (int die_slot = 0; die_slot < 2; ++die_slot) {
        if (!state.dice_used[player][die_slot]) {
            auto slot_actions = die_actions(state, die_slot);
            actions.insert(actions.end(), slot_actions.begin(), slot_actions.end());
        }
    }
    auto buys = buy_actions(state);
    actions.insert(actions.end(), buys.begin(), buys.end());
    if (state.dice_used[player][0] && state.dice_used[player][1]) {
        NativeAction end;
        end.kind = ActionKind::EndTurn;
        actions.push_back(end);
    }
    return sorted_actions(std::move(actions));
}

uint8_t checked_u8(int64_t value, const char* name) {
    if (value < 0 || value > 255) {
        throw std::invalid_argument(std::string(name) + " outside uint8 range");
    }
    return static_cast<uint8_t>(value);
}

int8_t checked_i8(int64_t value, const char* name) {
    if (value < -128 || value > 127) {
        throw std::invalid_argument(std::string(name) + " outside int8 range");
    }
    return static_cast<int8_t>(value);
}

int16_t checked_i16(int64_t value, const char* name) {
    if (value < -32768 || value > 32767) {
        throw std::invalid_argument(std::string(name) + " outside int16 range");
    }
    return static_cast<int16_t>(value);
}

uint8_t checked_tile_id(int64_t tile_id, const char* name) {
    const int n_tiles = catalog().n_tiles;
    if (tile_id < 0 || tile_id >= n_tiles || tile_id > 254) {
        throw std::invalid_argument(std::string(name) + " tile id outside catalog");
    }
    return static_cast<uint8_t>(tile_id);
}

PublicStateView make_public_view(const PublicPosition& position) {
    PublicStateView view{};
    const Catalog& c = catalog();
    view.phase = position.phase;
    view.round = position.round;
    view.current_player = position.current_player;
    if (view.current_player != 0 && view.current_player != 1) {
        throw std::invalid_argument("public position current_player must be 0 or 1");
    }
    for (int i = 0; i < 2; ++i) {
        view.round_order[i] = position.round_order[i];
        view.shipping_order[i] = position.shipping_order[i];
        view.ship_positions[i] = position.ship_positions[i];
        view.ship_levels[i] = position.ship_levels[i];
    }
    view.turn_pos = position.turn_pos;
    view.white_die = position.white_die;
    view.dice = position.dice;
    view.dice_used = position.dice_used;
    view.bought = position.bought;
    view.round_goods_len = position.round_goods_len;
    if (view.round_goods_len > MAX_ROUND_GOODS) {
        throw std::invalid_argument("public position round_goods_len out of range");
    }
    for (int i = 0; i < view.round_goods_len; ++i) {
        view.round_goods[i] = position.round_goods[i];
    }
    view.supply_counts = position.supply_counts;

    for (int kind = 0; kind < TILE_KIND_COUNT; ++kind) {
        int length = position.bonus_claims_len[kind];
        if (length > MAX_DEPOT_TILES) {
            throw std::invalid_argument("public position bonus_claims_len out of range");
        }
        view.bonus_claim_len[kind] = static_cast<uint8_t>(length);
        for (int i = 0; i < length; ++i) {
            view.bonus_claims[kind][i] = position.bonus_claims[kind][i];
        }
    }

    view.pending_len = position.pending_len;
    if (view.pending_len > MAX_PENDING) {
        throw std::invalid_argument("public position pending_len out of range");
    }
    for (int i = 0; i < view.pending_len; ++i) {
        view.pending[i] = position.pending[i];
    }

    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        int length = position.depots_len[depot];
        if (length > MAX_DEPOT_TILES) {
            throw std::invalid_argument("public position depots_len out of range");
        }
        view.depot_len[depot] = length;
        for (int i = 0; i < length; ++i) {
            uint8_t tile_id = position.depots[depot][i];
            if (tile_id >= c.n_tiles || tile_id == 255) {
                throw std::invalid_argument("public position depot tile id out of catalog");
            }
            view.depots[depot][i] = static_cast<int16_t>(tile_id);
        }
    }

    view.black_depot_len = position.black_depot_len;
    if (view.black_depot_len > MAX_BLACK_TILES) {
        throw std::invalid_argument("public position black_depot_len out of range");
    }
    for (int i = 0; i < view.black_depot_len; ++i) {
        uint8_t tile_id = position.black_depot[i];
        if (tile_id >= c.n_tiles || tile_id == 255) {
            throw std::invalid_argument("public position black depot tile id out of catalog");
        }
        view.black_depot[i] = static_cast<int16_t>(tile_id);
    }

    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        int total = 0;
        for (int color = 0; color < MAX_GOODS; ++color) {
            int count = position.goods_depots[depot][color];
            total += count;
            if (total > MAX_GOODS_BAG) {
                throw std::invalid_argument("public position goods depot overflow");
            }
            for (int i = 0; i < count; ++i) {
                view.goods_depots[depot][view.goods_depot_len[depot]++] =
                    static_cast<uint8_t>(color + 1);
            }
        }
    }
    view.discarded_sig_counts = position.discarded_sig_counts;

    for (int player_index = 0; player_index < 2; ++player_index) {
        auto& player = view.players[player_index];
        player.board_id = position.board_id;
        for (int space = 0; space < MAX_SPACES; ++space) {
            uint8_t tile_id = position.estate[player_index][space];
            if (tile_id == 255) {
                player.estate[space] = -1;
            } else {
                if (tile_id >= c.n_tiles) {
                    throw std::invalid_argument("public position estate tile id out of catalog");
                }
                player.estate[space] = static_cast<int16_t>(tile_id);
            }
        }
        player.storage_len = position.storage_len[player_index];
        if (player.storage_len > MAX_STORAGE) {
            throw std::invalid_argument("public position storage_len out of range");
        }
        for (int i = 0; i < player.storage_len; ++i) {
            uint8_t tile_id = position.storage[player_index][i];
            if (tile_id >= c.n_tiles) {
                throw std::invalid_argument("public position storage tile id out of catalog");
            }
            player.storage[i] = static_cast<int16_t>(tile_id);
        }
        for (int color = 0; color < MAX_GOODS; ++color) {
            player.goods[color + 1] = position.goods[player_index][color];
            player.sold_goods[color + 1] = position.sold_goods[player_index][color];
        }
        for (int kind = 0; kind < TILE_KIND_COUNT; ++kind) {
            player.bonus_tiles[kind] = position.bonus_tiles[player_index][kind];
        }
        player.workers = position.workers[player_index];
        player.silver = position.silver[player_index];
        player.points = position.points[player_index];
    }
    return view;
}

}  // namespace

Catalog& catalog() {
    static Catalog instance;
    return instance;
}

void reset_catalog() noexcept {
    Catalog& instance = catalog();
    instance = Catalog{};
    instance.knowledge_buildings.fill(BuildingId::None);
    instance.tile_signature_id.fill(-1);
    instance.action_kind_feature_index.fill(-1);
}

uint64_t SplitMix64::next_u64() noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t SplitMix64::randbelow(uint64_t n) noexcept {
    unsigned __int128 limit = ((static_cast<unsigned __int128>(1) << 64) / n) * n;
    while (true) {
        uint64_t value = next_u64();
        if (static_cast<unsigned __int128>(value) < limit) {
            return value % n;
        }
    }
}

int SplitMix64::randint(int low, int high) noexcept {
    return low + static_cast<int>(randbelow(static_cast<uint64_t>(high - low + 1)));
}

void reset_state(NativeState& state) noexcept {
    state = NativeState{};
    state.rng.state = 0;
    state.white_die = -1;
    state.starting_castles = {{-1, -1}};
    state.round_order = {{0, 1}};
    state.shipping_order = {{0, 1}};
    for (int p = 0; p < 2; ++p) {
        state.players[p].board_id = 0;
        state.players[p].estate.fill(-1);
        state.players[p].storage.fill(-1);
        state.players[p].goods.fill(0);
        state.players[p].sold_goods.fill(0);
        state.players[p].bonus_tiles.fill(0);
    }
    for (int kind = 0; kind < TILE_KIND_COUNT; ++kind) {
        state.tile_bags[kind].fill(-1);
        state.tile_bag_len[kind] = 0;
        state.bonus_claims[kind].fill(-1);
        state.bonus_claim_len[kind] = 0;
    }
    state.black_bag.fill(-1);
    state.discarded_tiles.fill(-1);
    state.black_depot.fill(-1);
    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        state.depots[depot].fill(-1);
        state.depot_len[depot] = 0;
        state.goods_depots[depot].fill(0);
        state.goods_depot_len[depot] = 0;
    }
    state.round_goods.fill(0);
    state.goods_bag.fill(0);
}

bool action_before(const NativeAction& a, const NativeAction& b) noexcept {
    if (a.kind != b.kind) return static_cast<int>(a.kind) < static_cast<int>(b.kind);
    if (a.die != b.die) return a.die < b.die;
    if (a.tile != b.tile) return a.tile < b.tile;
    if (a.space != b.space) return a.space < b.space;
    if (a.depot != b.depot) return a.depot < b.depot;
    if (a.discard != b.discard) return a.discard < b.discard;
    int gc = tuple_compare(a.goods, a.goods_len, b.goods, b.goods_len);
    if (gc != 0) return gc < 0;
    return tuple_compare(a.depots, a.depots_len, b.depots, b.depots_len) < 0;
}

bool action_equal(const NativeAction& a, const NativeAction& b) noexcept {
    return fields_equal(a, b);
}

const BoardInfo& board_info(int board_id) {
    const Catalog& c = catalog();
    for (int i = 0; i < c.n_boards; ++i) {
        if (c.boards[i].id == board_id) return c.boards[i];
    }
    throw std::invalid_argument("unknown board id");
}

const TileInfo& tile_info(int tile_id) {
    const Catalog& c = catalog();
    if (tile_id < 0 || tile_id >= c.n_tiles) {
        throw std::invalid_argument("tile id outside catalog");
    }
    return c.tiles[tile_id];
}

NativeState new_game_state(
    uint64_t seed,
    int board_id,
    int first_player,
    bool choose_starting_castles,
    bool has_starting_castles,
    int starting_castle_0,
    int starting_castle_1
) {
    const Catalog& c = catalog();
    if (!c.initialized) {
        throw std::runtime_error("catalog is not initialized");
    }
    if (first_player != 0 && first_player != 1) {
        throw std::invalid_argument("first_player must be 0 or 1");
    }
    if (choose_starting_castles && has_starting_castles) {
        throw std::invalid_argument("cannot set starting_castles when players choose their own");
    }
    const BoardInfo& board = board_info(board_id);
    (void)board;

    NativeState state;
    reset_state(state);
    state.rng.state = seed;
    for (int player = 0; player < 2; ++player) {
        state.players[player].board_id = board_id;
        state.players[player].silver = 1;
    }
    for (int tile_id = 0; tile_id < c.n_tiles; ++tile_id) {
        const TileInfo& tile = c.tiles[tile_id];
        if (tile.black) {
            state.black_bag[state.black_bag_len++] = static_cast<int16_t>(tile_id);
        } else {
            int kind = tile.kind_index;
            state.tile_bags[kind][state.tile_bag_len[kind]++] = static_cast<int16_t>(tile_id);
        }
    }
    for (int color = 1; color <= MAX_GOODS; ++color) {
        for (int i = 0; i < 7; ++i) {
            state.goods_bag[state.goods_bag_len++] = static_cast<uint8_t>(color);
        }
    }
    for (int player = 0; player < 2; ++player) {
        for (int i = 0; i < 3; ++i) {
            int color = draw_goods_bag(state);
            state.players[player].goods[color] += 1;
        }
    }
    std::array<int, 2> order{{first_player, 1 - first_player}};
    state.round_order = order;
    state.shipping_order = order;
    for (int rank = 0; rank < 2; ++rank) {
        int player = order[rank];
        state.players[player].workers = rank + 1;
        state.ship_levels[player] = 2 - rank;
    }
    state.phase = 0;
    state.round = 0;
    state.current_player = order[0];
    state.turn_pos = 0;
    state.white_die = -1;
    state.game_over = false;
    state.result_present = false;
    if (choose_starting_castles) {
        state.starting_castles_active = true;
        state.starting_castles = {{-1, -1}};
        return state;
    }
    int castle0 = has_starting_castles ? starting_castle_0 : -1;
    int castle1 = has_starting_castles ? starting_castle_1 : -1;
    start_game_with_castles(state, castle0, castle1);
    return state;
}

NativeState clone_state(const NativeState& state) noexcept {
    return state;
}

NativeState resample_future_state(const NativeState& state, uint64_t seed) noexcept {
    NativeState result = state;
    result.rng.state = seed;
    return result;
}

PublicPosition pack_public_position(const NativeState& state) {
    PublicPosition result{};
    const Catalog& c = catalog();
    if (state.players[0].board_id != state.players[1].board_id) {
        throw std::invalid_argument("both players must use the same board");
    }
    result.board_id = checked_u8(state.players[0].board_id, "board_id");
    result.phase = checked_u8(state.phase, "phase");
    result.round = checked_u8(state.round, "round");
    result.current_player = checked_u8(state.current_player, "current_player");
    for (int i = 0; i < 2; ++i) {
        result.round_order[i] = checked_u8(state.round_order[i], "round_order");
        result.shipping_order[i] = checked_u8(state.shipping_order[i], "shipping_order");
        result.ship_positions[i] = checked_u8(state.ship_positions[i], "ship_positions");
        result.ship_levels[i] = checked_u8(state.ship_levels[i], "ship_levels");
    }
    result.turn_pos = checked_u8(state.turn_pos, "turn_pos");
    result.white_die = checked_i8(state.white_die, "white_die");
    for (int player_index = 0; player_index < 2; ++player_index) {
        for (int slot = 0; slot < 2; ++slot) {
            result.dice[player_index][slot] = checked_i8(
                state.dice[player_index][slot], "dice");
            result.dice_used[player_index][slot] = checked_u8(
                state.dice_used[player_index][slot], "dice_used");
        }
        result.bought[player_index] = checked_u8(state.bought[player_index], "bought");
    }
    result.round_goods_len = checked_u8(state.round_goods_len, "round_goods_len");
    if (result.round_goods_len > MAX_ROUND_GOODS) {
        throw std::invalid_argument("round_goods_len out of range");
    }
    for (int i = 0; i < result.round_goods_len; ++i) {
        result.round_goods[i] = checked_u8(state.round_goods[i], "round_goods");
    }
    for (int index = 0; index < 8; ++index) {
        result.supply_counts[index] = checked_u8(
            supply_count(state, index), "supply_counts");
    }
    for (int kind = 0; kind < TILE_KIND_COUNT; ++kind) {
        int length = state.bonus_claim_len[kind];
        if (length < 0 || length > MAX_DEPOT_TILES) {
            throw std::invalid_argument("bonus_claims_len out of range");
        }
        result.bonus_claims_len[kind] = static_cast<uint8_t>(length);
        for (int i = 0; i < length; ++i) {
            result.bonus_claims[kind][i] = checked_i8(
                state.bonus_claims[kind][i], "bonus_claims");
        }
    }
    result.pending_len = checked_u8(state.pending_len, "pending_len");
    if (result.pending_len > MAX_PENDING) {
        throw std::invalid_argument("pending_len out of range");
    }
    for (int i = 0; i < result.pending_len; ++i) {
        result.pending[i] = checked_u8(state.pending[i], "pending");
    }
    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        int length = state.depot_len[depot];
        if (length < 0 || length > MAX_DEPOT_TILES) {
            throw std::invalid_argument("depot length out of range");
        }
        result.depots_len[depot] = static_cast<uint8_t>(length);
        for (int i = 0; i < length; ++i) {
            result.depots[depot][i] = checked_tile_id(
                state.depots[depot][i], "depot");
        }
    }
    result.black_depot_len = checked_u8(state.black_depot_len, "black_depot_len");
    if (result.black_depot_len > MAX_BLACK_TILES) {
        throw std::invalid_argument("black_depot_len out of range");
    }
    for (int i = 0; i < result.black_depot_len; ++i) {
        result.black_depot[i] = checked_tile_id(state.black_depot[i], "black_depot");
    }
    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        int length = state.goods_depot_len[depot];
        if (length < 0 || length > MAX_GOODS_BAG) {
            throw std::invalid_argument("goods depot length out of range");
        }
        for (int i = 0; i < length; ++i) {
            int color = state.goods_depots[depot][i];
            if (color < 1 || color > MAX_GOODS) {
                throw std::invalid_argument("goods depot color out of range");
            }
            int count = result.goods_depots[depot][color - 1];
            if (count >= 255) {
                throw std::invalid_argument("goods depot count overflow");
            }
            result.goods_depots[depot][color - 1] = static_cast<uint8_t>(count + 1);
        }
    }
    if (state.discarded_len < 0 || state.discarded_len > MAX_DISCARDED) {
        throw std::invalid_argument("discarded_len out of range");
    }
    for (int i = 0; i < state.discarded_len; ++i) {
        uint8_t tile_id = checked_tile_id(state.discarded_tiles[i], "discarded_tile");
        int signature = c.tile_signature_id[tile_id];
        if (signature < 0 || signature >= PUBLIC_SIGNATURE_COUNT) {
            throw std::invalid_argument("discarded tile signature outside catalog");
        }
        int count = result.discarded_sig_counts[signature];
        if (count >= 255) {
            throw std::invalid_argument("discarded signature count overflow");
        }
        result.discarded_sig_counts[signature] = static_cast<uint8_t>(count + 1);
    }
    for (int player_index = 0; player_index < 2; ++player_index) {
        const NativePlayer& player = state.players[player_index];
        for (int space = 0; space < MAX_SPACES; ++space) {
            if (state.phase == 0) {
                result.estate[player_index][space] = 255;
                continue;
            }
            int tile_id = player.estate[space];
            if (tile_id < 0) {
                result.estate[player_index][space] = 255;
            } else {
                result.estate[player_index][space] = checked_tile_id(tile_id, "estate");
            }
        }
        int storage_len = player.storage_len;
        if (storage_len < 0 || storage_len > MAX_STORAGE) {
            throw std::invalid_argument("storage_len out of range");
        }
        result.storage_len[player_index] = static_cast<uint8_t>(storage_len);
        for (int i = 0; i < storage_len; ++i) {
            result.storage[player_index][i] = checked_tile_id(
                player.storage[i], "storage");
        }
        for (int color = 1; color <= MAX_GOODS; ++color) {
            result.goods[player_index][color - 1] = checked_u8(
                player.goods[color], "goods");
            result.sold_goods[player_index][color - 1] = checked_u8(
                player.sold_goods[color], "sold_goods");
        }
        for (int kind = 0; kind < TILE_KIND_COUNT; ++kind) {
            result.bonus_tiles[player_index][kind] = checked_u8(
                player.bonus_tiles[kind], "bonus_tiles");
        }
        result.workers[player_index] = checked_i16(player.workers, "workers");
        result.silver[player_index] = checked_i16(player.silver, "silver");
        result.points[player_index] = checked_i16(player.points, "points");
    }
    return result;
}

std::vector<NativeAction> legal_actions(const NativeState& state) {
    return legal_actions_impl(state);
}

std::vector<NativeAction> legal_actions_from_public(const PublicPosition& position) {
    PublicStateView view = make_public_view(position);
    return legal_actions_impl(view);
}

void step_state(NativeState& state, const NativeAction& action) {
    if (state.phase == 0) {
        if (action.kind != ActionKind::ChooseStartingCastle) {
            throw std::invalid_argument("players must choose starting castles before the first round");
        }
        choose_starting_castle(state, action);
        return;
    }
    switch (action.kind) {
        case ActionKind::Take:
            apply_take(state, action);
            break;
        case ActionKind::Place:
            apply_place(state, action);
            break;
        case ActionKind::Sell:
            apply_sell(state, action);
            break;
        case ActionKind::Workers:
            apply_workers(state, action);
            break;
        case ActionKind::Buy:
            apply_buy(state, action);
            break;
        case ActionKind::Collect:
            apply_collect(state, action);
            break;
        case ActionKind::Skip:
            pop_pending(state);
            break;
        case ActionKind::EndTurn:
            finish_turn(state);
            break;
        case ActionKind::ChooseStartingCastle:
            throw std::invalid_argument("cannot choose starting castle after setup");
    }
}

void step_state_index(NativeState& state, int index) {
    std::vector<NativeAction> actions = legal_actions(state);
    if (index < 0 || index >= static_cast<int>(actions.size())) {
        throw std::out_of_range("legal action index out of range");
    }
    step_state(state, actions[static_cast<std::size_t>(index)]);
}

void apply_round_roll(
    NativeState& state,
    int d0a,
    int d0b,
    int d1a,
    int d1b,
    int white_die
) {
    if (state.white_die < 0) {
        throw std::invalid_argument("cannot apply a round roll before the white die is set");
    }
    if (state.round < 1 || state.round > MAX_ROUND_GOODS) {
        throw std::invalid_argument("round out of range");
    }
    int goods = state.round_goods[state.round - 1];
    int old_index = state.white_die - 1;
    if (state.goods_depot_len[old_index] <= 0 ||
        state.goods_depots[old_index][state.goods_depot_len[old_index] - 1] != goods) {
        throw std::invalid_argument("fresh round goods are missing from the old white-die depot");
    }
    --state.goods_depot_len[old_index];
    state.dice[0][0] = static_cast<int8_t>(d0a);
    state.dice[0][1] = static_cast<int8_t>(d0b);
    state.dice[1][0] = static_cast<int8_t>(d1a);
    state.dice[1][1] = static_cast<int8_t>(d1b);
    state.white_die = static_cast<int8_t>(white_die);
    int new_index = white_die - 1;
    if (new_index < 0 || new_index >= MAX_DEPOTS) {
        throw std::invalid_argument("white die outside 1..6");
    }
    if (state.goods_depot_len[new_index] >= MAX_GOODS_BAG) {
        throw std::runtime_error("goods depot overflow");
    }
    state.goods_depots[new_index][state.goods_depot_len[new_index]++] = static_cast<uint8_t>(goods);
}

namespace {

inline void emit_float(float*& out, double value) {
    *out++ = static_cast<float>(value);
}

inline void emit_one_hot_zero(int value, int count, float*& out) {
    for (int i = 0; i < count; ++i) {
        emit_float(out, value == i ? 1.0 : 0.0);
    }
}

inline void emit_one_hot_range(int value, int low, int count, float*& out) {
    for (int i = 0; i < count; ++i) {
        emit_float(out, value == low + i ? 1.0 : 0.0);
    }
}

inline double signed_log1p(double value) {
    if (value == 0.0) return 0.0;
    return std::copysign(std::log1p(std::fabs(value)), value);
}

inline bool tile_field_less(const TileInfo& a, const TileInfo& b) noexcept {
    if (a.kind_index != b.kind_index) return a.kind_index < b.kind_index;
    int sa = sort_key_subtype(a);
    int sb = sort_key_subtype(b);
    if (sa != sb) return sa < sb;
    if (a.count != b.count) return a.count < b.count;
    return a.black < b.black;
}

template <typename State>
inline int unused_faces(const State& state, int player_index,
                        std::array<int, 2>& faces) {
    int count = 0;
    if (state.phase == 0) return 0;
    for (int slot = 0; slot < 2; ++slot) {
        if (!state.dice_used[player_index][slot]) {
            int face = state.dice[player_index][slot];
            if (face >= 1 && face <= 6) {
                faces[count++] = face;
            }
        }
    }
    return count;
}

template <typename State>
inline void die_affordability(
    const State& state,
    int player_index,
    int target,
    bool free_step,
    double& can_afford,
    bool& has_cost,
    double& min_cost
) {
    std::array<int, 2> faces{};
    int face_count = unused_faces(state, player_index, faces);
    if (face_count == 0) {
        can_afford = 0.0;
        has_cost = false;
        min_cost = 0.0;
        return;
    }
    uint32_t knowledge = knowledge_mask(state, player_index);
    int step = worker_adjustment_step(knowledge);
    int best = std::numeric_limits<int>::max();
    for (int i = 0; i < face_count; ++i) {
        int cost = minimum_workers(faces[i], target, free_step, step);
        if (cost < best) best = cost;
    }
    can_afford = static_cast<double>(best) <= static_cast<double>(state.players[player_index].workers)
                     ? 1.0
                     : 0.0;
    has_cost = true;
    min_cost = static_cast<double>(best);
}

inline void emit_tile_semantics(int tile_id, float*& out) {
    if (tile_id < 0) {
        for (int i = 0; i < TILE_SEMANTIC_SIZE; ++i) emit_float(out, 0.0);
        return;
    }
    const TileInfo& tile = tile_info(tile_id);
    emit_one_hot_zero(tile.kind_index, TILE_KIND_COUNT, out);
    if (tile.subtype_index >= 0 && tile.subtype_index < TILE_SUBTYPE_COUNT) {
        emit_one_hot_zero(tile.subtype_index, TILE_SUBTYPE_COUNT, out);
    } else {
        for (int i = 0; i < TILE_SUBTYPE_COUNT; ++i) emit_float(out, 0.0);
    }
    emit_float(out, static_cast<double>(tile.count) / 4.0);
    emit_float(out, tile.black ? 1.0 : 0.0);
}

inline void emit_space_static(const BoardInfo& board, int space_id, float*& out) {
    if (space_id < 0 || space_id >= board.n_spaces) {
        for (int i = 0; i < 17; ++i) emit_float(out, 0.0);
        return;
    }
    const SpaceInfo& space = board.spaces[space_id];
    emit_one_hot_zero(static_cast<int>(space.kind), TILE_KIND_COUNT, out);
    emit_one_hot_range(space.number, 1, 6, out);
    emit_float(out, static_cast<double>(space.number) / 6.0);
    int region_size = 0;
    for (int i = 0; i < board.n_spaces; ++i) {
        if (board.spaces[i].region == space.region) ++region_size;
    }
    emit_float(out, static_cast<double>(region_size) / 8.0);
    emit_float(out, static_cast<double>(space.neighbor_count) / 6.0);
    emit_float(out, static_cast<double>(board.coords[space_id][0]) / 6.0);
    emit_float(out, static_cast<double>(board.coords[space_id][1]) / 6.0);
}

template <typename State>
inline std::vector<int> adjacent_empty_spaces(const State& state,
                                              const BoardInfo& layout_board,
                                              int player_index) {
    std::vector<int> result;
    const auto& player = state.players[player_index];
    for (int space_id = 0; space_id < layout_board.n_spaces; ++space_id) {
        if (player.estate[space_id] >= 0) continue;
        const SpaceInfo& space = layout_board.spaces[space_id];
        bool adjacent = false;
        for (int n = 0; n < space.neighbor_count; ++n) {
            int neighbor = space.neighbors[n];
            if (neighbor >= 0 && neighbor < layout_board.n_spaces &&
                player.estate[neighbor] >= 0) {
                adjacent = true;
                break;
            }
        }
        if (adjacent) result.push_back(space_id);
    }
    return result;
}

template <typename Player>
inline int estate_count(const Player& player) {
    int count = 0;
    for (int space = 0; space < MAX_SPACES; ++space) {
        if (player.estate[space] >= 0) ++count;
    }
    return count;
}

template <typename Player>
inline bool estate_contains_tile(const Player& player, int tile_id) {
    for (int space = 0; space < MAX_SPACES; ++space) {
        if (player.estate[space] == tile_id) return true;
    }
    return false;
}

template <typename Player>
inline bool storage_contains_tile(const Player& player, int tile_id) {
    for (int i = 0; i < player.storage_len; ++i) {
        if (player.storage[i] == tile_id) return true;
    }
    return false;
}

template <typename State>
void emit_space_placement_capacity(
    const State& state,
    const BoardInfo& layout_board,
    int player_index,
    const SpaceInfo& space,
    bool occupied,
    float*& out
) {
    double can_place = 0.0;
    double min_cost = 0.0;
    if (state.phase != 0 && !occupied) {
        std::array<int, 2> faces{};
        int face_count = unused_faces(state, player_index, faces);
        if (face_count > 0) {
            (void)layout_board;
            uint32_t knowledge = knowledge_mask(state, player_index);
            bool free_step = placement_free_step(space.kind, knowledge);
            int step = worker_adjustment_step(knowledge);
            int best = std::numeric_limits<int>::max();
            for (int i = 0; i < face_count; ++i) {
                int cost = minimum_workers(faces[i], space.number, free_step, step);
                if (cost < best) best = cost;
            }
            can_place = static_cast<double>(best) <= static_cast<double>(state.players[player_index].workers)
                            ? 1.0
                            : 0.0;
            min_cost = static_cast<double>(best);
        }
    }
    emit_float(out, can_place);
    emit_float(out, min_cost / 3.0);
}

template <typename State>
void emit_global_state(
    const State& state,
    int viewer,
    int current_player,
    const BoardInfo& layout_board,
    float*& out
) {
    const Catalog& c = catalog();
    int board_id = state.players[viewer].board_id;
    for (int i = 0; i < c.n_board_ids; ++i) {
        emit_float(out, board_id == c.board_ids[i] ? 1.0 : 0.0);
    }
    emit_one_hot_zero(state.phase, 6, out);
    emit_float(out, static_cast<double>(state.phase) / 5.0);
    emit_one_hot_zero(state.round, 6, out);
    emit_float(out, static_cast<double>(state.round) / 5.0);

    int current_relative = current_player == viewer ? 0 : 1;
    emit_one_hot_zero(current_relative, 2, out);
    for (int i = 0; i < 2; ++i) {
        int rel = state.round_order[i] == viewer ? 0 : 1;
        emit_one_hot_zero(rel, 2, out);
    }
    emit_one_hot_zero(state.turn_pos, 2, out);
    emit_float(out, static_cast<double>(state.turn_pos));

    int white_value = state.white_die < 0 ? 0 : state.white_die;
    emit_one_hot_zero(white_value, 7, out);
    emit_float(out, state.white_die < 0 ? 0.0 : 1.0);

    for (int i = 0; i < 2; ++i) {
        int rel = state.shipping_order[i] == viewer ? 0 : 1;
        emit_one_hot_zero(rel, 2, out);
    }

    for (int index = 0; index < MAX_ROUND_GOODS; ++index) {
        int goods = index < state.round_goods_len ? state.round_goods[index] : 0;
        emit_one_hot_zero(goods, 7, out);
    }
    emit_float(out, static_cast<double>(state.round_goods_len) / MAX_ROUND_GOODS);

    for (int index = 0; index < 8; ++index) {
        emit_float(out, signed_log1p(static_cast<double>(supply_count(state, index))));
    }

    for (int kind = 0; kind < TILE_KIND_COUNT; ++kind) {
        int len = state.bonus_claim_len[kind];
        int first = len > 0 ? (state.bonus_claims[kind][0] == viewer ? 1 : 2) : 0;
        int second = len > 1 ? (state.bonus_claims[kind][1] == viewer ? 1 : 2) : 0;
        emit_one_hot_zero(first, 3, out);
        emit_one_hot_zero(second, 3, out);
    }

    for (int index = 0; index < MAX_PENDING; ++index) {
        if (index < state.pending_len) {
            emit_one_hot_zero(state.pending[index], 7, out);
        } else {
            for (int k = 0; k < 7; ++k) emit_float(out, 0.0);
        }
    }

    std::array<int, PUBLIC_SIGNATURE_COUNT> signature_counts{};
    fill_discarded_signature_counts(state, signature_counts);
    for (int count : signature_counts) {
        emit_float(out, std::log1p(static_cast<double>(count)));
    }
    (void)layout_board;
}

template <typename State>
void emit_player_state(const State& state, int player_index, float*& out) {
    const auto& player = state.players[player_index];
    const auto& other = state.players[1 - player_index];
    emit_float(out, std::log1p(static_cast<double>(player.workers)));
    emit_float(out, std::log1p(static_cast<double>(player.silver)));
    emit_float(out, std::log1p(static_cast<double>(player.points)));
    emit_float(out, static_cast<double>(player.points - other.points) / 100.0);
    emit_float(out, static_cast<double>(estate_count(player)) / MAX_SPACES);
    emit_float(out, static_cast<double>(player.storage_len) / MAX_STORAGE);
    emit_float(out, std::log1p(static_cast<double>(state.ship_positions[player_index])));
    emit_float(out, std::log1p(static_cast<double>(state.ship_levels[player_index])));
    emit_float(out, state.bought[player_index] ? 1.0 : 0.0);

    for (int slot = 0; slot < 2; ++slot) {
        int face = state.dice[player_index][slot];
        emit_one_hot_zero(face, 7, out);
        emit_float(out, static_cast<double>(face) / 6.0);
        emit_float(out, state.dice_used[player_index][slot] ? 1.0 : 0.0);
    }

    for (int color = 1; color <= MAX_GOODS; ++color) {
        emit_float(out, std::log1p(static_cast<double>(player.goods[color])));
    }
    int64_t goods_total = 0;
    for (int color = 1; color <= MAX_GOODS; ++color) goods_total += player.goods[color];
    emit_float(out, std::log1p(static_cast<double>(goods_total)));
    emit_float(out, static_cast<double>(popcount6(goods_types_mask(player.goods))) / 3.0);

    for (int color = 1; color <= MAX_GOODS; ++color) {
        emit_float(out, std::log1p(static_cast<double>(player.sold_goods[color])));
    }
    int64_t sold_total = 0;
    for (int color = 1; color <= MAX_GOODS; ++color) sold_total += player.sold_goods[color];
    emit_float(out, std::log1p(static_cast<double>(sold_total)));
    emit_float(out, static_cast<double>(popcount6(goods_types_mask(player.sold_goods))) / 6.0);

    for (int kind = 0; kind < TILE_KIND_COUNT; ++kind) {
        uint8_t size = player.bonus_tiles[kind];
        emit_float(out, size == 0 ? 1.0 : 0.0);
        emit_float(out, size == 1 ? 1.0 : 0.0);
        emit_float(out, size == 2 ? 1.0 : 0.0);
    }

    uint32_t knowledge = knowledge_mask(state, player_index);
    for (int subtype = 1; subtype <= KNOWLEDGE_SUBTYPE_COUNT; ++subtype) {
        emit_float(out, has_knowledge(knowledge, subtype) ? 1.0 : 0.0);
    }

    std::array<int, BUILDING_SUBTYPE_COUNT> building_counts{};
    std::array<bool, ANIMAL_SUBTYPE_COUNT> animal_types{};
    int mine_count = 0;
    for (int space = 0; space < MAX_SPACES; ++space) {
        int tile_id = player.estate[space];
        if (tile_id < 0) continue;
        const TileInfo& tile = tile_info(tile_id);
        if (tile.kind == TileKind::Building && tile.subtype_index >= 0 &&
            tile.subtype_index < BUILDING_SUBTYPE_COUNT) {
            building_counts[tile.subtype_index] += 1;
        } else if (tile.kind == TileKind::Animal) {
            int animal_index = tile.subtype_index - BUILDING_SUBTYPE_COUNT;
            if (animal_index >= 0 && animal_index < ANIMAL_SUBTYPE_COUNT) {
                animal_types[animal_index] = true;
            }
        } else if (tile.kind == TileKind::Mine) {
            ++mine_count;
        }
    }
    for (int subtype = 0; subtype < BUILDING_SUBTYPE_COUNT; ++subtype) {
        emit_float(out, static_cast<double>(building_counts[subtype]) / 4.0);
    }
    for (bool present : animal_types) {
        emit_float(out, present ? 1.0 : 0.0);
    }
    emit_float(out, static_cast<double>(mine_count) / 4.0);
}

template <typename State>
void emit_space_state(
    const State& state,
    int viewer,
    const BoardInfo& layout_board,
    int space_id,
    float*& out
) {
    emit_space_static(layout_board, space_id, out);
    if (space_id >= layout_board.n_spaces) {
        for (int i = 0; i < 2 * 52; ++i) emit_float(out, 0.0);
        return;
    }
    const SpaceInfo& space = layout_board.spaces[space_id];
    int region_size = 0;
    for (int i = 0; i < layout_board.n_spaces; ++i) {
        if (layout_board.spaces[i].region == space.region) ++region_size;
    }
    for (int offset = 0; offset < 2; ++offset) {
        int player_index = offset == 0 ? viewer : 1 - viewer;
        const auto& player = state.players[player_index];
        int tile_id = player.estate[space_id];
        bool occupied = tile_id >= 0;
        emit_float(out, occupied ? 1.0 : 0.0);
        emit_tile_semantics(tile_id, out);
        bool adjacent_open = false;
        if (!occupied) {
            for (int n = 0; n < space.neighbor_count; ++n) {
                int neighbor = space.neighbors[n];
                if (neighbor >= 0 && neighbor < layout_board.n_spaces &&
                    player.estate[neighbor] >= 0) {
                    adjacent_open = true;
                    break;
                }
            }
        }
        emit_float(out, adjacent_open ? 1.0 : 0.0);
        int remaining = 0;
        for (int i = 0; i < layout_board.n_spaces; ++i) {
            if (layout_board.spaces[i].region == space.region && player.estate[i] < 0) {
                ++remaining;
            }
        }
        emit_float(out, region_size ? static_cast<double>(remaining) / region_size : 0.0);
        emit_float(out, remaining == 0 ? 1.0 : 0.0);
        emit_space_placement_capacity(state, layout_board, player_index, space, occupied, out);
    }
}

template <typename State>
void emit_depot_state(
    const State& state,
    int viewer,
    const BoardInfo& layout_board,
    const std::vector<int>& adjacent_empty_0,
    const std::vector<int>& adjacent_empty_1,
    int depot_index,
    float*& out
) {
    int depot_num = depot_index + 1;
    emit_one_hot_range(depot_num, 1, 6, out);
    emit_float(out, static_cast<double>(depot_num) / 6.0);

    std::vector<int> tile_ids;
    for (int i = 0; i < state.depot_len[depot_index]; ++i) {
        tile_ids.push_back(state.depots[depot_index][i]);
    }
    std::stable_sort(tile_ids.begin(), tile_ids.end(), [](int a, int b) {
        return tile_field_less(tile_info(a), tile_info(b));
    });
    for (int slot = 0; slot < MAX_DEPOT_TILES; ++slot) {
        if (slot < static_cast<int>(tile_ids.size())) {
            emit_float(out, 1.0);
            emit_tile_semantics(tile_ids[slot], out);
        } else {
            emit_float(out, 0.0);
            emit_tile_semantics(-1, out);
        }
    }

    std::array<int, MAX_GOODS + 1> present_counts{};
    for (int i = 0; i < state.goods_depot_len[depot_index]; ++i) {
        int color = state.goods_depots[depot_index][i];
        if (color >= 1 && color <= MAX_GOODS) present_counts[color] += 1;
    }
    int present_total = 0;
    for (int color = 1; color <= MAX_GOODS; ++color) {
        present_total += present_counts[color];
        emit_float(out, std::log1p(static_cast<double>(present_counts[color])));
    }
    emit_float(out, std::log1p(static_cast<double>(present_total)));

    for (int offset = 0; offset < 2; ++offset) {
        int player_index = offset == 0 ? viewer : 1 - viewer;
        int existing = goods_types_mask(state.players[player_index].goods);
        int free_slots = std::max(0, MAX_STORAGE - popcount6(existing));
        int forced = 0;
        for (int color = 1; color <= MAX_GOODS; ++color) {
            if ((existing & goods_bit(color)) != 0) forced += present_counts[color];
        }
        std::vector<int> new_counts;
        for (int color = 1; color <= MAX_GOODS; ++color) {
            if ((existing & goods_bit(color)) == 0 && present_counts[color] > 0) {
                new_counts.push_back(present_counts[color]);
            }
        }
        std::sort(new_counts.begin(), new_counts.end(), std::greater<int>());
        int collectable = forced;
        for (int i = 0; i < free_slots && i < static_cast<int>(new_counts.size()); ++i) {
            collectable += new_counts[i];
        }
        emit_float(out, static_cast<double>(collectable));
    }

    bool has_tiles = !tile_ids.empty();
    for (int offset = 0; offset < 2; ++offset) {
        int player_index = offset == 0 ? viewer : 1 - viewer;
        double can_afford = 0.0;
        bool has_cost = false;
        double min_cost = 0.0;
        die_affordability(state, player_index, depot_num,
                          take_free_step(knowledge_mask(state, player_index)),
                          can_afford, has_cost, min_cost);
        emit_float(out, has_tiles ? can_afford : 0.0);
        emit_float(out, has_cost ? min_cost / 3.0 : 0.0);
    }

    for (int offset = 0; offset < 2; ++offset) {
        int player_index = offset == 0 ? viewer : 1 - viewer;
        double can_afford = 0.0;
        bool has_cost = false;
        double min_cost = 0.0;
        die_affordability(state, player_index, depot_num, false, can_afford, has_cost, min_cost);
        int64_t held = state.players[player_index].goods[depot_num];
        emit_float(out, can_afford);
        emit_float(out, has_cost ? min_cost / 3.0 : 0.0);
        emit_float(out, held > 0 ? 1.0 : 0.0);
        emit_float(out, std::log1p(static_cast<double>(held)));
    }

    for (int offset = 0; offset < 2; ++offset) {
        const std::vector<int>& adjacent = offset == 0 ? adjacent_empty_0 : adjacent_empty_1;
        int count = 0;
        for (int space_id : adjacent) {
            if (layout_board.spaces[space_id].number == depot_num) ++count;
        }
        emit_float(out, static_cast<double>(count) / 6.0);
    }
}

template <typename State>
void emit_black_depot_state(
    const State& state,
    int viewer,
    const BoardInfo& layout_board,
    const std::vector<int>& adjacent_empty_0,
    const std::vector<int>& adjacent_empty_1,
    float*& out
) {
    std::vector<int> tile_ids;
    for (int i = 0; i < state.black_depot_len; ++i) tile_ids.push_back(state.black_depot[i]);
    std::stable_sort(tile_ids.begin(), tile_ids.end(), [](int a, int b) {
        return tile_field_less(tile_info(a), tile_info(b));
    });
    auto can_buy = [&](int player_index) -> double {
        if (state.phase == 0) return 0.0;
        const auto& player = state.players[player_index];
        return (!state.bought[player_index] && player.silver >= 2) ? 1.0 : 0.0;
    };
    for (int slot = 0; slot < MAX_BLACK_TILES; ++slot) {
        int tile_id = slot < static_cast<int>(tile_ids.size()) ? tile_ids[slot] : -1;
        std::array<double, 4> relation{{0.0, 0.0, 0.0, 0.0}};
        if (tile_id >= 0) {
            const TileInfo& tile = tile_info(tile_id);
            int self_adjacent = 0;
            for (int space_id : adjacent_empty_0) {
                if (layout_board.spaces[space_id].kind == tile.kind) ++self_adjacent;
            }
            int opp_adjacent = 0;
            for (int space_id : adjacent_empty_1) {
                if (layout_board.spaces[space_id].kind == tile.kind) ++opp_adjacent;
            }
            relation = {{can_buy(viewer), can_buy(1 - viewer),
                         static_cast<double>(self_adjacent) / 6.0,
                         static_cast<double>(opp_adjacent) / 6.0}};
        }
        emit_float(out, tile_id >= 0 ? 1.0 : 0.0);
        emit_tile_semantics(tile_id, out);
        emit_float(out, 1.0);
        emit_float(out, 0.0);
        emit_float(out, 0.0);
        for (double value : relation) emit_float(out, value);
    }
}

template <typename State>
void emit_storage_state(
    const State& state,
    int viewer,
    const BoardInfo& layout_board,
    const std::vector<int>& adjacent_empty_0,
    const std::vector<int>& adjacent_empty_1,
    float*& out
) {
    for (int owner_offset = 0; owner_offset < 2; ++owner_offset) {
        int owner = owner_offset == 0 ? viewer : 1 - viewer;
        const std::vector<int>& adjacent = owner_offset == 0 ? adjacent_empty_0 : adjacent_empty_1;
        std::vector<int> tile_ids;
        for (int i = 0; i < state.players[owner].storage_len; ++i) {
            tile_ids.push_back(state.players[owner].storage[i]);
        }
        std::stable_sort(tile_ids.begin(), tile_ids.end(), [](int a, int b) {
            return tile_field_less(tile_info(a), tile_info(b));
        });
        for (int slot = 0; slot < MAX_STORAGE; ++slot) {
            int tile_id = slot < static_cast<int>(tile_ids.size()) ? tile_ids[slot] : -1;
            std::array<double, 4> relation{{0.0, 0.0, 0.0, 0.0}};
            if (tile_id >= 0) {
                const TileInfo& tile = tile_info(tile_id);
                int matching = 0;
                for (int space_id : adjacent) {
                    if (layout_board.spaces[space_id].kind == tile.kind) ++matching;
                }
                double can_place = 0.0;
                bool has_cost = false;
                double min_cost = 0.0;
                if (state.phase != 0) {
                    std::array<int, 2> faces{};
                    int face_count = unused_faces(state, owner, faces);
                    if (face_count > 0) {
                        uint32_t knowledge = knowledge_mask(state, owner);
                        bool free_step = placement_free_step(tile.kind, knowledge);
                        int step = worker_adjustment_step(knowledge);
                        int best = std::numeric_limits<int>::max();
                        for (int space_id : adjacent) {
                            const SpaceInfo& space = layout_board.spaces[space_id];
                            if (space.kind != tile.kind) continue;
                            if (tile.kind == TileKind::Building && !has_knowledge(knowledge, 1)) {
                                bool duplicate = false;
                                for (int other_space = 0; other_space < layout_board.n_spaces; ++other_space) {
                                    int other_tile_id = state.players[owner].estate[other_space];
                                    if (other_tile_id < 0) continue;
                                    if (layout_board.spaces[other_space].region != space.region) continue;
                                    const TileInfo& other = tile_info(other_tile_id);
                                    if (other.kind == TileKind::Building &&
                                        other.subtype_index == tile.subtype_index) {
                                        duplicate = true;
                                        break;
                                    }
                                }
                                if (duplicate) continue;
                            }
                            int space_cost = std::numeric_limits<int>::max();
                            for (int i = 0; i < face_count; ++i) {
                                space_cost = std::min(space_cost,
                                    minimum_workers(faces[i], space.number, free_step, step));
                            }
                            if (space_cost < best) best = space_cost;
                            if (space_cost <= state.players[owner].workers) can_place = 1.0;
                        }
                        if (best != std::numeric_limits<int>::max()) {
                            has_cost = true;
                            min_cost = static_cast<double>(best);
                        }
                    }
                }
                relation = {{can_place, has_cost ? min_cost / 3.0 : 0.0,
                             static_cast<double>(matching) / 6.0, 0.0}};
            }
            emit_float(out, tile_id >= 0 ? 1.0 : 0.0);
            emit_tile_semantics(tile_id, out);
            emit_float(out, 0.0);
            emit_float(out, owner == viewer ? 1.0 : 0.0);
            emit_float(out, owner != viewer ? 1.0 : 0.0);
            for (double value : relation) emit_float(out, value);
        }
    }
}

}  // namespace

template <typename State>
void encode_state_impl(
    const State& state,
    int viewer,
    int current_player,
    float* out
) {
    if (viewer != 0 && viewer != 1) throw std::invalid_argument("viewer must be 0 or 1");
    if (current_player != 0 && current_player != 1) {
        throw std::invalid_argument("current_player must be 0 or 1");
    }
    float* start = out;
    const BoardInfo& layout_board = board_info(state.players[viewer].board_id);
    std::vector<int> adjacent0 = adjacent_empty_spaces(state, layout_board, viewer);
    std::vector<int> adjacent1 = adjacent_empty_spaces(state, layout_board, 1 - viewer);
    emit_global_state(state, viewer, current_player, layout_board, out);
    emit_player_state(state, viewer, out);
    emit_player_state(state, 1 - viewer, out);
    for (int space_id = 0; space_id < MAX_SPACES; ++space_id) {
        emit_space_state(state, viewer, layout_board, space_id, out);
    }
    for (int depot = 0; depot < MAX_DEPOTS; ++depot) {
        emit_depot_state(state, viewer, layout_board, adjacent0, adjacent1, depot, out);
    }
    emit_black_depot_state(state, viewer, layout_board, adjacent0, adjacent1, out);
    emit_storage_state(state, viewer, layout_board, adjacent0, adjacent1, out);
    if (out - start != STATE_SIZE) {
        throw std::runtime_error("state encoder produced an unexpected feature count");
    }
}

void encode_state(
    const NativeState& state,
    int viewer,
    int current_player,
    float* out
) {
    encode_state_impl(state, viewer, current_player, out);
}

template <typename State>
void encode_action_impl(
    const State& state,
    int viewer,
    int current_player,
    const NativeAction& action,
    float* out
) {
    if (viewer != 0 && viewer != 1) throw std::invalid_argument("viewer must be 0 or 1");
    if (current_player != 0 && current_player != 1) {
        throw std::invalid_argument("current_player must be 0 or 1");
    }
    if (action.die < -1 || action.die > 1) {
        throw std::invalid_argument("action die slot outside -1, 0, 1");
    }
    if (action.tile < -1 || action.tile >= catalog().n_tiles) {
        throw std::invalid_argument("action tile outside -1 and catalog");
    }
    if (action.space < -1) {
        throw std::invalid_argument("action space outside -1 and board");
    }
    if (action.discard < -1 || action.discard >= catalog().n_tiles) {
        throw std::invalid_argument("action discard outside -1 and catalog");
    }
    if (action.depot != -1 && (action.depot < 1 || action.depot > MAX_DEPOTS)) {
        throw std::invalid_argument("action depot outside -1 and 1..6");
    }
    const BoardInfo& action_board = board_info(state.players[current_player].board_id);
    float* start = out;
    int action_kind_index = catalog().action_kind_feature_index[static_cast<int>(action.kind)];
    if (action_kind_index < 0) throw std::invalid_argument("unknown action kind");
    emit_one_hot_zero(action_kind_index, 9, out);

    emit_float(out, action.die == -1 ? 1.0 : 0.0);
    emit_float(out, action.die == 0 ? 1.0 : 0.0);
    emit_float(out, action.die == 1 ? 1.0 : 0.0);
    int face = 0;
    bool used = false;
    if (action.die >= 0) {
        face = state.dice[current_player][action.die];
        used = state.dice_used[current_player][action.die] != 0;
    }
    if (face < 0 || face > 6) throw std::invalid_argument("die face outside 0..6");
    emit_one_hot_zero(face, 7, out);
    emit_float(out, static_cast<double>(face) / 6.0);
    emit_float(out, used ? 1.0 : 0.0);
    emit_float(out, action.die < 0 ? 1.0 : (used ? 0.0 : 1.0));

    double worker_cost = 0.0;
    if (action.die >= 0 && (action.kind == ActionKind::Take ||
                            action.kind == ActionKind::Place ||
                            action.kind == ActionKind::Sell)) {
        uint32_t knowledge = knowledge_mask(state, current_player);
        int step = worker_adjustment_step(knowledge);
        if (action.kind == ActionKind::Take) {
            int depot = numbered_depot(state, action.tile);
            if (depot != 0) {
                worker_cost = static_cast<double>(minimum_workers(
                    face, depot, take_free_step(knowledge), step));
            }
        } else if (action.kind == ActionKind::Place) {
            if (action.tile >= 0 && action.space >= 0 && action.space < action_board.n_spaces) {
                const TileInfo& tile = tile_info(action.tile);
                int target = action_board.spaces[action.space].number;
                bool free_step = placement_free_step(tile.kind, knowledge);
                worker_cost = static_cast<double>(minimum_workers(face, target, free_step, step));
            }
        } else if (action.kind == ActionKind::Sell && action.goods_len > 0) {
            int color = action.goods[0];
            if (color >= 1 && color <= MAX_GOODS) {
                worker_cost = static_cast<double>(minimum_workers(face, color, false, step));
            }
        }
    }
    emit_float(out, worker_cost / 3.0);

    emit_float(out, action.tile >= 0 ? 1.0 : 0.0);
    emit_tile_semantics(action.tile >= 0 ? action.tile : -1, out);
    int numbered = action.tile >= 0 ? numbered_depot(state, action.tile) : 0;
    emit_one_hot_zero(numbered, 7, out);
    bool black = action.tile >= 0 && in_black_depot(state, action.tile);
    bool in_self_storage = action.tile >= 0 && storage_contains_tile(state.players[viewer], action.tile);
    bool in_opp_storage = action.tile >= 0 && storage_contains_tile(state.players[1 - viewer], action.tile);
    bool in_self_estate = action.tile >= 0 && estate_contains_tile(state.players[viewer], action.tile);
    bool in_opp_estate = action.tile >= 0 && estate_contains_tile(state.players[1 - viewer], action.tile);
    emit_float(out, black ? 1.0 : 0.0);
    emit_float(out, in_self_storage ? 1.0 : 0.0);
    emit_float(out, in_opp_storage ? 1.0 : 0.0);
    emit_float(out, in_self_estate ? 1.0 : 0.0);
    emit_float(out, in_opp_estate ? 1.0 : 0.0);

    emit_float(out, action.space >= 0 ? 1.0 : 0.0);
    if (action.space >= 0) {
        if (action.space >= action_board.n_spaces) {
            throw std::invalid_argument("action space outside board");
        }
        const SpaceInfo& space = action_board.spaces[action.space];
        emit_space_static(action_board, action.space, out);
        const auto& self_player = state.players[viewer];
        const auto& opp_player = state.players[1 - viewer];
        bool occupied = self_player.estate[action.space] >= 0;
        emit_float(out, occupied ? 1.0 : 0.0);
        emit_float(out, opp_player.estate[action.space] >= 0 ? 1.0 : 0.0);
        int self_neighbors = 0;
        int opp_neighbors = 0;
        for (int n = 0; n < space.neighbor_count; ++n) {
            int neighbor = space.neighbors[n];
            if (neighbor >= 0 && neighbor < action_board.n_spaces &&
                self_player.estate[neighbor] >= 0) ++self_neighbors;
            if (neighbor >= 0 && neighbor < action_board.n_spaces &&
                opp_player.estate[neighbor] >= 0) ++opp_neighbors;
        }
        emit_float(out, static_cast<double>(self_neighbors) / 6.0);
        emit_float(out, static_cast<double>(opp_neighbors) / 6.0);
        bool completes_region = false;
        if (action.kind == ActionKind::Place && !occupied) {
            completes_region = true;
            for (int member = 0; member < action_board.n_spaces; ++member) {
                if (action_board.spaces[member].region != space.region) continue;
                if (member != action.space && self_player.estate[member] < 0) {
                    completes_region = false;
                    break;
                }
            }
        }
        emit_float(out, completes_region ? 1.0 : 0.0);
        bool completes_bonus = false;
        const int space_kind = static_cast<int>(space.kind);
        int claims_len = state.bonus_claim_len[space_kind];
        bool viewer_claimed = false;
        for (int i = 0; i < claims_len; ++i) {
            if (state.bonus_claims[space_kind][i] == viewer) viewer_claimed = true;
        }
        if (action.kind == ActionKind::Place && !occupied && !viewer_claimed && claims_len < 2) {
            completes_bonus = true;
            for (int member = 0; member < action_board.n_spaces; ++member) {
                if (action_board.spaces[member].kind != space.kind) continue;
                if (member != action.space && self_player.estate[member] < 0) {
                    completes_bonus = false;
                    break;
                }
            }
        }
        emit_float(out, completes_bonus ? 1.0 : 0.0);
    } else {
        for (int i = 0; i < 23; ++i) emit_float(out, 0.0);
    }

    emit_float(out, action.discard >= 0 ? 1.0 : 0.0);
    emit_tile_semantics(action.discard >= 0 ? action.discard : -1, out);
    if (action.discard >= 0) {
        emit_float(out, storage_contains_tile(state.players[viewer], action.discard) ? 1.0 : 0.0);
        emit_float(out, storage_contains_tile(state.players[1 - viewer], action.discard) ? 1.0 : 0.0);
    } else {
        emit_float(out, 0.0);
        emit_float(out, 0.0);
    }

    for (int color = 1; color <= MAX_GOODS; ++color) {
        bool present = false;
        for (int i = 0; i < action.goods_len; ++i) {
            if (action.goods[i] == color) {
                present = true;
                break;
            }
        }
        emit_float(out, present ? 1.0 : 0.0);
    }
    emit_float(out, static_cast<double>(action.goods_len) / 3.0);

    for (int depot = 1; depot <= MAX_DEPOTS; ++depot) {
        bool present = false;
        for (int i = 0; i < action.depots_len; ++i) {
            if (action.depots[i] == depot) {
                present = true;
                break;
            }
        }
        emit_float(out, present ? 1.0 : 0.0);
    }
    emit_float(out, static_cast<double>(action.depots_len) / 6.0);

    emit_float(out, action.depot == -1 ? 1.0 : 0.0);
    for (int choice = 1; choice <= MAX_DEPOTS; ++choice) {
        emit_float(out, action.depot == choice ? 1.0 : 0.0);
    }
    if (out - start != ACTION_FEATURE_SIZE) {
        throw std::runtime_error("action encoder produced an unexpected feature count");
    }
}

void encode_action(
    const NativeState& state,
    int viewer,
    int current_player,
    const NativeAction& action,
    float* out
) {
    encode_action_impl(state, viewer, current_player, action, out);
}

int encode_state_and_actions(
    const NativeState& state,
    int viewer,
    float* state_out,
    float* actions_out,
    int actions_capacity
) {
    std::vector<NativeAction> actions = legal_actions(state);
    if (actions_capacity >= 0 && static_cast<int>(actions.size()) > actions_capacity) {
        throw std::invalid_argument("actions buffer is too small");
    }
    encode_state(state, viewer, state.current_player, state_out);
    for (std::size_t i = 0; i < actions.size(); ++i) {
        encode_action(state, viewer, state.current_player, actions[i],
                      actions_out + i * ACTION_FEATURE_SIZE);
    }
    return static_cast<int>(actions.size());
}

int encode_public_position(
    const PublicPosition& position,
    int viewer,
    int current_player,
    float* state_out,
    float* actions_out,
    int actions_capacity
) {
    PublicStateView view = make_public_view(position);
    std::vector<NativeAction> actions = legal_actions_impl(view);
    if (actions_capacity >= 0 && static_cast<int>(actions.size()) > actions_capacity) {
        throw std::invalid_argument("actions buffer is too small");
    }
    encode_state_impl(view, viewer, current_player, state_out);
    for (std::size_t i = 0; i < actions.size(); ++i) {
        encode_action_impl(view, viewer, current_player, actions[i],
                           actions_out + i * ACTION_FEATURE_SIZE);
    }
    return static_cast<int>(actions.size());
}

int public_positions_max_actions(const uint8_t* positions, int count) {
    if (count < 0) throw std::invalid_argument("position count must be non-negative");
    int actual_max = 0;
    for (int row = 0; row < count; ++row) {
        PublicPosition position{};
        std::memcpy(&position, positions + static_cast<std::size_t>(row) * PUBLIC_POSITION_SIZE,
                    PUBLIC_POSITION_SIZE);
        PublicStateView view = make_public_view(position);
        int count_for_row = static_cast<int>(legal_actions_impl(view).size());
        if (count_for_row > actual_max) actual_max = count_for_row;
    }
    return actual_max;
}

int encode_public_positions_batch(
    const uint8_t* positions,
    int count,
    float* states_out,
    float* actions_out,
    int max_actions,
    uint8_t* mask_out
) {
    if (count < 0) throw std::invalid_argument("position count must be non-negative");
    if (max_actions < 0) throw std::invalid_argument("max_actions must be non-negative");
    if (count == 0) return 0;
    std::vector<PublicStateView> views;
    std::vector<std::vector<NativeAction>> all_actions;
    views.reserve(static_cast<std::size_t>(count));
    all_actions.reserve(static_cast<std::size_t>(count));
    int actual_max = 0;
    for (int row = 0; row < count; ++row) {
        PublicPosition position{};
        std::memcpy(&position, positions + static_cast<std::size_t>(row) * PUBLIC_POSITION_SIZE,
                    PUBLIC_POSITION_SIZE);
        PublicStateView view = make_public_view(position);
        std::vector<NativeAction> actions = legal_actions_impl(view);
        int size = static_cast<int>(actions.size());
        if (size > actual_max) actual_max = size;
        views.push_back(view);
        all_actions.push_back(std::move(actions));
    }
    if (actual_max > max_actions) {
        throw std::invalid_argument("actions buffer is too small");
    }
    const std::size_t action_values = static_cast<std::size_t>(count) *
                                      static_cast<std::size_t>(max_actions) *
                                      ACTION_FEATURE_SIZE;
    std::memset(actions_out, 0, action_values * sizeof(float));
    std::memset(mask_out, 0, static_cast<std::size_t>(count) *
                              static_cast<std::size_t>(max_actions));
    for (int row = 0; row < count; ++row) {
        const PublicStateView& view = views[static_cast<std::size_t>(row)];
        int viewer = view.current_player;
        encode_state_impl(view, viewer, viewer,
                          states_out + static_cast<std::size_t>(row) * STATE_SIZE);
        const std::vector<NativeAction>& actions = all_actions[static_cast<std::size_t>(row)];
        for (std::size_t i = 0; i < actions.size(); ++i) {
            std::size_t action_slot = static_cast<std::size_t>(row) *
                                      static_cast<std::size_t>(max_actions) + i;
            encode_action_impl(view, viewer, viewer, actions[i],
                               actions_out + action_slot * ACTION_FEATURE_SIZE);
            mask_out[action_slot] = 1;
        }
    }
    return actual_max;
}

namespace {

constexpr int DICE_LAYER_LENGTHS[6] = {6, 3, 3, 3, 3, 3};
constexpr int DICE_STRATA[6][6][2] = {
    {{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}, {6, 6}},
    {{1, 4}, {2, 5}, {3, 6}, {0, 0}, {0, 0}, {0, 0}},
    {{1, 2}, {2, 3}, {3, 4}, {0, 0}, {0, 0}, {0, 0}},
    {{4, 5}, {5, 6}, {1, 6}, {0, 0}, {0, 0}, {0, 0}},
    {{1, 3}, {2, 4}, {3, 5}, {0, 0}, {0, 0}, {0, 0}},
    {{4, 6}, {1, 5}, {2, 6}, {0, 0}, {0, 0}, {0, 0}},
};

struct PyRandom {
    static constexpr int N = 624;
    static constexpr int M = 397;
    static constexpr uint32_t MATRIX_A = 0x9908b0dfU;
    static constexpr uint32_t UPPER_MASK = 0x80000000U;
    static constexpr uint32_t LOWER_MASK = 0x7fffffffU;

    std::array<uint32_t, N> mt{};
    int index = N;

    explicit PyRandom(uint64_t seed) { initialize(seed); }

    void init_genrand(uint32_t seed) noexcept {
        mt[0] = seed;
        for (int i = 1; i < N; ++i) {
            mt[static_cast<std::size_t>(i)] =
                1812433253U * (mt[static_cast<std::size_t>(i - 1)] ^
                               (mt[static_cast<std::size_t>(i - 1)] >> 30)) +
                static_cast<uint32_t>(i);
        }
        index = N;
    }

    void init_by_array(const uint32_t* key, int key_length) noexcept {
        init_genrand(19650218U);
        int i = 1;
        int j = 0;
        int k = N > key_length ? N : key_length;
        for (; k > 0; --k) {
            mt[static_cast<std::size_t>(i)] =
                (mt[static_cast<std::size_t>(i)] ^
                 ((mt[static_cast<std::size_t>(i - 1)] ^
                   (mt[static_cast<std::size_t>(i - 1)] >> 30)) * 1664525U)) +
                key[j] + static_cast<uint32_t>(j);
            ++i;
            ++j;
            if (i >= N) {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if (j >= key_length) j = 0;
        }
        for (k = N - 1; k > 0; --k) {
            mt[static_cast<std::size_t>(i)] =
                (mt[static_cast<std::size_t>(i)] ^
                 ((mt[static_cast<std::size_t>(i - 1)] ^
                   (mt[static_cast<std::size_t>(i - 1)] >> 30)) * 1566083941U)) -
                static_cast<uint32_t>(i);
            ++i;
            if (i >= N) {
                mt[0] = mt[N - 1];
                i = 1;
            }
        }
        mt[0] = 0x80000000U;
    }

    void initialize(uint64_t seed) noexcept {
        std::array<uint32_t, 2> key{};
        int key_length = 1;
        key[0] = static_cast<uint32_t>(seed & 0xffffffffULL);
        if (seed > 0xffffffffULL) {
            key[1] = static_cast<uint32_t>(seed >> 32);
            key_length = 2;
        }
        init_by_array(key.data(), key_length);
    }

    uint32_t genrand_uint32() noexcept {
        if (index >= N) {
            for (int i = 0; i < N; ++i) {
                uint32_t y = (mt[static_cast<std::size_t>(i)] & UPPER_MASK) |
                             (mt[static_cast<std::size_t>((i + 1) % N)] & LOWER_MASK);
                mt[static_cast<std::size_t>(i)] =
                    mt[static_cast<std::size_t>((i + M) % N)] ^ (y >> 1) ^
                    ((y & 1U) != 0U ? MATRIX_A : 0U);
            }
            index = 0;
        }
        uint32_t y = mt[static_cast<std::size_t>(index++)];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680U;
        y ^= (y << 15) & 0xefc60000U;
        y ^= (y >> 18);
        return y;
    }

    uint64_t getrandbits(int k) noexcept {
        uint64_t result = 0;
        int shift = 0;
        while (k > 0) {
            uint32_t word = genrand_uint32();
            int take = k < 32 ? k : 32;
            if (take < 32) word >>= (32 - take);
            result |= static_cast<uint64_t>(word) << shift;
            shift += 32;
            k -= take;
        }
        return result;
    }

    uint64_t getrandbits64() noexcept { return getrandbits(64); }

    double random() noexcept {
        uint32_t a = genrand_uint32() >> 5;
        uint32_t b = genrand_uint32() >> 6;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) *
               (1.0 / 9007199254740992.0);
    }

    int randbelow(int n) {
        if (n <= 0) throw std::invalid_argument("n must be positive");
        int k = 0;
        for (int value = n; value > 0; value >>= 1) ++k;
        while (true) {
            uint64_t r = getrandbits(k);
            if (r < static_cast<uint64_t>(n)) return static_cast<int>(r);
        }
    }

    int choice(int n) { return randbelow(n); }

    void shuffle(std::array<int, 6>& values) {
        for (int i = 5; i > 0; --i) {
            int j = randbelow(i + 1);
            std::swap(values[static_cast<std::size_t>(i)], values[static_cast<std::size_t>(j)]);
        }
    }

    double gamma_03() {
        constexpr double alpha = 0.3;
        constexpr double e = 2.71828182845904523536;
        const double b = (e + alpha) / e;
        while (true) {
            double u = random();
            double p = b * u;
            double x;
            if (p <= 1.0) {
                x = std::pow(p, 1.0 / alpha);
            } else {
                x = -std::log((b - p) / alpha);
            }
            double u1 = random();
            if (p > 1.0) {
                if (u1 <= std::pow(x, alpha - 1.0)) return x;
            } else if (u1 <= std::exp(-x)) {
                return x;
            }
        }
    }

    int choices_weighted(const std::vector<double>& weights) {
        if (weights.empty()) throw std::runtime_error("cannot choose from an empty sequence");
        std::vector<double> cumulative;
        cumulative.reserve(weights.size());
        double total = 0.0;
        for (double weight : weights) {
            total += weight;
            cumulative.push_back(total);
        }
        if (!(total > 0.0) || !std::isfinite(total)) {
            throw std::runtime_error("total of weights must be finite and positive");
        }
        double target = random() * total;
        int lo = 0;
        int hi = static_cast<int>(weights.size()) - 1;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (target < cumulative[static_cast<std::size_t>(mid)]) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        return lo;
    }
};

struct SearchRng {
    PyRandom random;
    explicit SearchRng(uint64_t seed) : random(seed) {}

    uint64_t next_u64() { return random.getrandbits64(); }
    int uniform_int(int n) { return random.randbelow(n); }
    double uniform_double() { return random.random(); }
    double gamma_03() { return random.gamma_03(); }

    int weighted_choice(const std::vector<double>& weights) {
        return random.choices_weighted(weights);
    }
};

struct MctsNode;

struct ChanceChild {
    std::array<int, 2> d0{{1, 1}};
    std::array<int, 2> d1{{1, 1}};
    int white_die = 1;
    std::unique_ptr<MctsNode> node;
    int visits = 1;
};

struct MctsEdge {
    double prior = 0.0;
    int visits = 0;
    double value_sum = 0.0;
    std::unique_ptr<MctsNode> deterministic_child;
    std::vector<ChanceChild> chance_children;
    bool permutations_initialized = false;
    int chance_index = 0;
    std::array<int, 6> perm_p0{{0, 1, 2, 3, 4, 5}};
    std::array<int, 6> perm_p1{{0, 1, 2, 3, 4, 5}};
    std::array<int, 6> perm_white{{0, 1, 2, 3, 4, 5}};
};

struct MctsNode {
    int player = 0;
    std::vector<NativeAction> actions;
    std::vector<MctsEdge> edges;
    double value = 0.0;

    int select(double cpuct, const std::optional<double>& fpu_reduction) const {
        if (edges.empty()) throw std::runtime_error("cannot select from empty node");
        int total_visits = 0;
        double total_value = 0.0;
        for (const MctsEdge& edge : edges) {
            total_visits += edge.visits;
            total_value += edge.value_sum;
        }
        double scale = cpuct * std::sqrt(1.0 + static_cast<double>(total_visits));
        bool has_parent_q = fpu_reduction.has_value();
        double parent_q = 0.0;
        if (has_parent_q) {
            parent_q = total_visits > 0 ? total_value / static_cast<double>(total_visits) : value;
        }
        int best_index = 0;
        double best_score = -std::numeric_limits<double>::infinity();
        for (int index = 0; index < static_cast<int>(edges.size()); ++index) {
            const MctsEdge& edge = edges[index];
            double q;
            if (edge.visits > 0) {
                q = edge.value_sum / static_cast<double>(edge.visits);
            } else if (!has_parent_q) {
                q = 0.0;
            } else {
                q = parent_q - *fpu_reduction;
            }
            double score = q + scale * edge.prior / (1.0 + static_cast<double>(edge.visits));
            if (index == 0 || score > best_score) {
                best_score = score;
                best_index = index;
            }
        }
        return best_index;
    }
};

std::unique_ptr<MctsNode> make_node(
    int player,
    const std::vector<NativeAction>& actions,
    const double* priors,
    int prior_count,
    double value
) {
    if (prior_count != static_cast<int>(actions.size())) {
        throw std::invalid_argument("prior count does not match candidate count");
    }
    auto node = std::make_unique<MctsNode>();
    node->player = player;
    node->actions = actions;
    node->value = value;
    node->edges.reserve(actions.size());
    for (int i = 0; i < prior_count; ++i) {
        if (!std::isfinite(priors[i])) {
            throw std::runtime_error("nonfinite policy prior");
        }
        MctsEdge edge;
        edge.prior = priors[i];
        node->edges.push_back(std::move(edge));
    }
    return node;
}

int cpw_child_limit(int visits, const SearchConfig& config) {
    double value = config.cpw_k * std::pow(static_cast<double>(visits + 1), config.cpw_alpha);
    int limit = static_cast<int>(std::ceil(value));
    return std::max(1, limit);
}

void shuffle_permutation(std::array<int, 6>& values, SearchRng& rng) {
    rng.random.shuffle(values);
}

void sample_stratified_roll(
    MctsEdge& edge,
    SearchRng& rng,
    std::array<int, 2>& d0,
    std::array<int, 2>& d1,
    int& white_die
) {
    if (!edge.permutations_initialized || edge.chance_index >= 6) {
        for (int i = 0; i < 6; ++i) {
            edge.perm_p0[i] = i;
            edge.perm_p1[i] = i;
            edge.perm_white[i] = i;
        }
        shuffle_permutation(edge.perm_p0, rng);
        shuffle_permutation(edge.perm_p1, rng);
        shuffle_permutation(edge.perm_white, rng);
        edge.permutations_initialized = true;
        edge.chance_index = 0;
    }
    int index = edge.chance_index;
    int layer0 = edge.perm_p0[index];
    int layer1 = edge.perm_p1[index];
    int p0 = rng.uniform_int(DICE_LAYER_LENGTHS[layer0]);
    int p1 = rng.uniform_int(DICE_LAYER_LENGTHS[layer1]);
    d0 = {{DICE_STRATA[layer0][p0][0], DICE_STRATA[layer0][p0][1]}};
    d1 = {{DICE_STRATA[layer1][p1][0], DICE_STRATA[layer1][p1][1]}};
    white_die = edge.perm_white[index] + 1;
    edge.chance_index = index + 1;
}

struct PathEntry {
    int player;
    MctsEdge* edge;
};

struct MctsTask {
    NativeState root_state;
    int root_player = 0;
    std::vector<NativeAction> root_actions;
    int simulations = 1;
    bool explore = false;
    SearchConfig config;
    SearchRng rng;
    std::unique_ptr<MctsNode> root;
    std::optional<std::vector<double>> opening_weights;
    int sim_index = 0;
    NativeState world;
    int round_crossings = 0;
    MctsNode* current = nullptr;
    std::vector<PathEntry> path;
    NativeAction opposing_castle;

    enum class Stage {
        Start,
        WaitRoot,
        AfterRoot,
        WaitOpening,
        AfterOpening,
        SimReady,
        Traversing,
        WaitChild,
        Done,
    };
    Stage stage = Stage::Start;

    enum class Pending {
        None,
        Deterministic,
        NewChance,
        Boundary,
        Truncated,
    };
    Pending pending = Pending::None;
    MctsEdge* pending_edge = nullptr;
    std::array<int, 2> pending_d0{{1, 1}};
    std::array<int, 2> pending_d1{{1, 1}};
    int pending_white_die = 1;
    int pending_value_player = 0;
    std::vector<NativeAction> pending_actions;
    MctsResult result;

    MctsTask(NativeState state, uint64_t seed, int sims, bool explore_flag, SearchConfig cfg)
        : root_state(state),
          root_player(state.current_player),
          simulations(sims),
          explore(explore_flag),
          config(cfg),
          rng(seed) {}

    bool done() const noexcept { return stage == Stage::Done; }

    void finalize() {
        result.policy.resize(root->edges.size());
        result.root_value_sum = 0.0;
        result.root_visits = 0;
        for (std::size_t i = 0; i < root->edges.size(); ++i) {
            const MctsEdge& edge = root->edges[i];
            result.policy[i] = static_cast<double>(
                static_cast<float>(static_cast<double>(edge.visits) /
                                   static_cast<double>(simulations)));
            result.root_value_sum += edge.value_sum;
            result.root_visits += edge.visits;
        }
        result.simulations = simulations;
        stage = Stage::Done;
    }

    void finish_simulation(double value, int value_player) {
        for (const PathEntry& entry : path) {
            entry.edge->visits += 1;
            entry.edge->value_sum += (entry.player == value_player ? value : -value);
        }
        path.clear();
        sim_index += 1;
        if (sim_index >= simulations) {
            finalize();
        } else {
            stage = Stage::SimReady;
        }
    }

    void make_decision(
        const NativeState& decision_state,
        int viewer,
        int current_player,
        std::vector<MctsDecision>& wave,
        int task_index
    ) const {
        MctsDecision decision;
        decision.state = decision_state;
        decision.viewer = viewer;
        decision.current_player = current_player;
        decision.actions = legal_actions(decision_state);
        wave.push_back(std::move(decision));
        (void)task_index;
    }

    void advance(std::vector<MctsDecision>& wave, std::vector<int>& wave_tasks, int task_index) {
        while (!done()) {
            if (stage == Stage::Start) {
                root_actions = legal_actions(root_state);
                if (root_actions.size() == 1) {
                    result.policy = {1.0};
                    result.root_value_sum = 0.0;
                    result.root_visits = 0;
                    result.simulations = 0;
                    stage = Stage::Done;
                    return;
                }
                if (root_actions.empty()) {
                    throw std::runtime_error("MCTS root has no legal actions");
                }
                stage = Stage::WaitRoot;
                MctsDecision decision;
                decision.state = root_state;
                decision.viewer = root_player;
                decision.current_player = root_player;
                decision.actions = root_actions;
                wave.push_back(std::move(decision));
                wave_tasks.push_back(task_index);
                return;
            }
            if (stage == Stage::AfterRoot) {
                if (root_state.phase == 0) {
                    stage = Stage::WaitOpening;
                    MctsDecision decision;
                    decision.state = root_state;
                    decision.viewer = 1 - root_player;
                    decision.current_player = 1 - root_player;
                    decision.actions = root_actions;
                    wave.push_back(std::move(decision));
                    wave_tasks.push_back(task_index);
                    return;
                }
                stage = Stage::SimReady;
                continue;
            }
            if (stage == Stage::AfterOpening) {
                stage = Stage::SimReady;
                continue;
            }
            if (stage == Stage::SimReady) {
                if (sim_index >= simulations) {
                    finalize();
                    return;
                }
                world = resample_future_state(root_state, rng.next_u64());
                round_crossings = 0;
                current = root.get();
                path.clear();
                if (opening_weights.has_value()) {
                    int chosen = rng.weighted_choice(*opening_weights);
                    opposing_castle = root_actions[static_cast<std::size_t>(chosen)];
                    if (root_player != world.round_order[0]) {
                        world.starting_castles[1 - root_player] = static_cast<int8_t>(opposing_castle.space);
                    }
                }
                stage = Stage::Traversing;
            }
            if (stage == Stage::Traversing) {
                int index = current->select(config.cpuct, config.fpu_reduction);
                MctsEdge* edge = &current->edges[static_cast<std::size_t>(index)];
                path.push_back({current->player, edge});
                int previous_phase = world.phase;
                int previous_round = world.round;
                step_state(world, current->actions[static_cast<std::size_t>(index)]);
                if (previous_phase == 0 && world.phase == 0) {
                    step_state(world, opposing_castle);
                }
                int value_player = world.current_player;
                if (world.result_present) {
                    double value = static_cast<double>(world.result_payoffs[value_player]);
                    finish_simulation(value, value_player);
                    continue;
                }
                if (previous_phase != world.phase) {
                    pending = Pending::Boundary;
                    pending_value_player = value_player;
                    pending_actions = legal_actions(world);
                    stage = Stage::WaitChild;
                    MctsDecision decision;
                    decision.state = world;
                    decision.viewer = world.current_player;
                    decision.current_player = world.current_player;
                    decision.actions = pending_actions;
                    wave.push_back(std::move(decision));
                    wave_tasks.push_back(task_index);
                    return;
                }
                if (previous_round == world.round) {
                    if (!edge->deterministic_child) {
                        pending = Pending::Deterministic;
                        pending_edge = edge;
                        pending_value_player = value_player;
                        pending_actions = legal_actions(world);
                        stage = Stage::WaitChild;
                        MctsDecision decision;
                        decision.state = world;
                        decision.viewer = world.current_player;
                        decision.current_player = world.current_player;
                        decision.actions = pending_actions;
                        wave.push_back(std::move(decision));
                        wave_tasks.push_back(task_index);
                        return;
                    }
                    current = edge->deterministic_child.get();
                    continue;
                }
                round_crossings += 1;
                if (round_crossings > config.max_round_crossings) {
                    pending = Pending::Truncated;
                    pending_value_player = value_player;
                    pending_actions = legal_actions(world);
                    stage = Stage::WaitChild;
                    MctsDecision decision;
                    decision.state = world;
                    decision.viewer = world.current_player;
                    decision.current_player = world.current_player;
                    decision.actions = pending_actions;
                    wave.push_back(std::move(decision));
                    wave_tasks.push_back(task_index);
                    return;
                }
                int allowed = cpw_child_limit(edge->visits, config);
                if (static_cast<int>(edge->chance_children.size()) < allowed) {
                    std::array<int, 2> d0;
                    std::array<int, 2> d1;
                    int white = 1;
                    sample_stratified_roll(*edge, rng, d0, d1, white);
                    apply_round_roll(world, d0[0], d0[1], d1[0], d1[1], white);
                    int existing_index = -1;
                    for (int i = 0; i < static_cast<int>(edge->chance_children.size()); ++i) {
                        const ChanceChild& child = edge->chance_children[static_cast<std::size_t>(i)];
                        if (child.d0 == d0 && child.d1 == d1 && child.white_die == white) {
                            existing_index = i;
                            break;
                        }
                    }
                    if (existing_index >= 0) {
                        ChanceChild& child = edge->chance_children[static_cast<std::size_t>(existing_index)];
                        child.visits += 1;
                        current = child.node.get();
                        continue;
                    }
                    pending = Pending::NewChance;
                    pending_edge = edge;
                    pending_d0 = d0;
                    pending_d1 = d1;
                    pending_white_die = white;
                    pending_value_player = value_player;
                    pending_actions = legal_actions(world);
                    stage = Stage::WaitChild;
                    MctsDecision decision;
                    decision.state = world;
                    decision.viewer = world.current_player;
                    decision.current_player = world.current_player;
                    decision.actions = pending_actions;
                    wave.push_back(std::move(decision));
                    wave_tasks.push_back(task_index);
                    return;
                }
                int minimum = std::numeric_limits<int>::max();
                for (const ChanceChild& child : edge->chance_children) {
                    minimum = std::min(minimum, child.visits);
                }
                std::vector<int> candidates;
                for (int i = 0; i < static_cast<int>(edge->chance_children.size()); ++i) {
                    if (edge->chance_children[static_cast<std::size_t>(i)].visits == minimum) {
                        candidates.push_back(i);
                    }
                }
                int chosen = candidates[0];
                if (candidates.size() > 1) {
                    chosen = candidates[static_cast<std::size_t>(rng.uniform_int(
                        static_cast<int>(candidates.size())))];
                }
                ChanceChild& child = edge->chance_children[static_cast<std::size_t>(chosen)];
                child.visits += 1;
                apply_round_roll(world, child.d0[0], child.d0[1], child.d1[0], child.d1[1], child.white_die);
                current = child.node.get();
                continue;
            }
            break;
        }
    }

    void apply_prediction(const double* priors, int prior_count, double value) {
        for (int i = 0; i < prior_count; ++i) {
            if (!std::isfinite(priors[i])) throw std::runtime_error("nonfinite policy prediction");
        }
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite value prediction");
        if (stage == Stage::WaitRoot) {
            std::vector<double> root_priors(static_cast<std::size_t>(prior_count));
            if (explore) {
                std::vector<float> noise(static_cast<std::size_t>(prior_count));
                float total = 0.0f;
                for (int i = 0; i < prior_count; ++i) {
                    noise[static_cast<std::size_t>(i)] =
                        static_cast<float>(rng.gamma_03());
                    total += noise[static_cast<std::size_t>(i)];
                }
                for (int i = 0; i < prior_count; ++i) {
                    float prior = static_cast<float>(priors[i]);
                    float noise_value = noise[static_cast<std::size_t>(i)];
                    float blended = 0.75f * prior + (0.25f * noise_value) / total;
                    root_priors[static_cast<std::size_t>(i)] = static_cast<double>(blended);
                }
            } else {
                for (int i = 0; i < prior_count; ++i) {
                    root_priors[static_cast<std::size_t>(i)] = priors[i];
                }
            }
            root = make_node(root_player, root_actions, root_priors.data(), prior_count, value);
            stage = Stage::AfterRoot;
            return;
        }
        if (stage == Stage::WaitOpening) {
            std::vector<double> weights(static_cast<std::size_t>(prior_count));
            for (int i = 0; i < prior_count; ++i) weights[static_cast<std::size_t>(i)] = priors[i];
            opening_weights = std::move(weights);
            stage = Stage::AfterOpening;
            return;
        }
        if (stage == Stage::WaitChild) {
            if (pending == Pending::Deterministic) {
                auto child = make_node(pending_value_player, pending_actions, priors, prior_count, value);
                pending_edge->deterministic_child = std::move(child);
            } else if (pending == Pending::NewChance) {
                auto child = make_node(pending_value_player, pending_actions, priors, prior_count, value);
                ChanceChild chance;
                chance.d0 = pending_d0;
                chance.d1 = pending_d1;
                chance.white_die = pending_white_die;
                chance.node = std::move(child);
                chance.visits = 1;
                pending_edge->chance_children.push_back(std::move(chance));
            }
            Pending pending_kind = pending;
            int value_player = pending_value_player;
            pending = Pending::None;
            pending_edge = nullptr;
            pending_actions.clear();
            if (pending_kind == Pending::Deterministic || pending_kind == Pending::NewChance ||
                pending_kind == Pending::Boundary || pending_kind == Pending::Truncated) {
                finish_simulation(value, value_player);
            }
            return;
        }
        throw std::runtime_error("prediction supplied when task is not waiting");
    }
};

}  // namespace

struct NativeMctsBatch::Impl {
    std::vector<std::unique_ptr<MctsTask>> tasks;
    std::vector<MctsDecision> wave;
    std::vector<int> wave_tasks;
    int wave_max_actions = 0;
    bool wave_open = false;
    int simulations = 1;
    bool explore = false;
    SearchConfig config;

    void prepare_wave() {
        if (wave_open) return;
        wave.clear();
        wave_tasks.clear();
        wave_max_actions = 0;
        for (int i = 0; i < static_cast<int>(tasks.size()); ++i) {
            MctsTask& task = *tasks[static_cast<std::size_t>(i)];
            if (task.done()) continue;
            task.advance(wave, wave_tasks, i);
        }
        for (const MctsDecision& decision : wave) {
            wave_max_actions = std::max(wave_max_actions, static_cast<int>(decision.actions.size()));
        }
        wave_open = !wave.empty();
    }
};

NativeMctsBatch::NativeMctsBatch(
    std::vector<NativeState> states,
    std::vector<uint64_t> seeds,
    int simulations,
    bool explore,
    SearchConfig config
) : impl_(std::make_unique<Impl>()) {
    if (simulations < 1) throw std::invalid_argument("simulations must be a positive integer");
    if (states.size() != seeds.size()) {
        throw std::invalid_argument("states and seeds must have equal lengths");
    }
    if (!std::isfinite(config.cpuct) || config.cpuct <= 0.0) {
        throw std::invalid_argument("cpuct must be finite and positive");
    }
    if (config.fpu_reduction.has_value() &&
        (!std::isfinite(*config.fpu_reduction) || *config.fpu_reduction < 0.0)) {
        throw std::invalid_argument("fpu_reduction must be finite and nonnegative, or None");
    }
    if (config.max_round_crossings < 0) {
        throw std::invalid_argument("max_round_crossings must be a nonnegative integer");
    }
    if (!std::isfinite(config.cpw_k) || config.cpw_k <= 0.0) {
        throw std::invalid_argument("cpw_k must be finite and positive");
    }
    if (!std::isfinite(config.cpw_alpha) || config.cpw_alpha < 0.0 || config.cpw_alpha > 1.0) {
        throw std::invalid_argument("cpw_alpha must be finite and in [0, 1]");
    }
    impl_->simulations = simulations;
    impl_->explore = explore;
    impl_->config = config;
    impl_->tasks.reserve(states.size());
    for (std::size_t i = 0; i < states.size(); ++i) {
        impl_->tasks.push_back(std::make_unique<MctsTask>(
            states[i], seeds[i], simulations, explore, config));
    }
}

NativeMctsBatch::~NativeMctsBatch() = default;

void NativeMctsBatch::prepare_wave() {
    impl_->prepare_wave();
}

bool NativeMctsBatch::wave_prepared() const noexcept {
    return impl_->wave_open;
}

int NativeMctsBatch::wave_size() const noexcept {
    return static_cast<int>(impl_->wave.size());
}

int NativeMctsBatch::wave_max_actions() const noexcept {
    return impl_->wave_max_actions;
}

const std::vector<MctsDecision>& NativeMctsBatch::wave_decisions() const noexcept {
    return impl_->wave;
}

void NativeMctsBatch::feed_predictions(
    const double* probs,
    int row_stride,
    const double* values,
    int rows
) {
    if (!impl_->wave_open) {
        throw std::runtime_error("no prepared wave is awaiting predictions");
    }
    if (rows != static_cast<int>(impl_->wave.size())) {
        throw std::invalid_argument("prediction row count does not match wave size");
    }
    if (row_stride < impl_->wave_max_actions) {
        throw std::invalid_argument("prediction row stride is too small");
    }
    for (int row = 0; row < rows; ++row) {
        int task_index = impl_->wave_tasks[static_cast<std::size_t>(row)];
        MctsTask& task = *impl_->tasks[static_cast<std::size_t>(task_index)];
        int count = static_cast<int>(impl_->wave[static_cast<std::size_t>(row)].actions.size());
        task.apply_prediction(probs + static_cast<std::size_t>(row) * row_stride,
                              count, values[row]);
    }
    impl_->wave_open = false;
    impl_->wave.clear();
    impl_->wave_tasks.clear();
    impl_->wave_max_actions = 0;
}

bool NativeMctsBatch::all_done() const noexcept {
    for (const auto& task : impl_->tasks) {
        if (!task->done()) return false;
    }
    return true;
}

const std::vector<MctsResult>& NativeMctsBatch::results() const {
    if (!all_done()) {
        throw std::runtime_error("MCTS batch is not finished");
    }
    static thread_local std::vector<MctsResult> output;
    output.clear();
    output.reserve(impl_->tasks.size());
    for (const auto& task : impl_->tasks) {
        output.push_back(task->result);
    }
    return output;
}

}  // namespace burgundy


