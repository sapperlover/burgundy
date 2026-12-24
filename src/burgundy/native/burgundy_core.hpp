#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace burgundy {

inline constexpr int MAX_TILES = 256;
inline constexpr int MAX_BOARDS = 16;
inline constexpr int MAX_SPACES = 37;
inline constexpr int MAX_DEPOTS = 6;
inline constexpr int MAX_DEPOT_TILES = 2;
inline constexpr int MAX_BLACK_TILES = 4;
inline constexpr int MAX_GOODS = 6;
inline constexpr int MAX_GOODS_BAG = 42;
inline constexpr int MAX_ROUND_GOODS = 5;
inline constexpr int MAX_STORAGE = 3;
inline constexpr int MAX_PENDING = 8;
inline constexpr int MAX_DISCARDED = MAX_TILES;
inline constexpr int TILE_KIND_COUNT = 6;
inline constexpr int BUILDING_SUBTYPE_COUNT = 8;
inline constexpr int ANIMAL_SUBTYPE_COUNT = 4;
inline constexpr int KNOWLEDGE_SUBTYPE_COUNT = 26;
inline constexpr int TILE_SUBTYPE_COUNT = 38;
inline constexpr int TILE_SEMANTIC_SIZE = TILE_KIND_COUNT + TILE_SUBTYPE_COUNT + 2;
inline constexpr int TOKEN_COUNT = 56;
inline constexpr int STATE_SIZE = 6210;
inline constexpr int ACTION_FEATURE_SIZE = 176;
inline constexpr int PUBLIC_SIGNATURE_COUNT = 68;
inline constexpr uint64_t BOARD_SEED_SALT = 0x424F415244ULL;

enum class TileKind : int {
    Building = 0,
    Animal = 1,
    Knowledge = 2,
    Castle = 3,
    Mine = 4,
    Ship = 5,
};

enum class BuildingId : int {
    Warehouse = 0,
    Carpenter = 1,
    Church = 2,
    Market = 3,
    Boardinghouse = 4,
    Bank = 5,
    Cityhall = 6,
    Watchtower = 7,
    None = 8,
};

enum class PendingKind : int {
    Castle = 0,
    Warehouse = 1,
    Carpenter = 2,
    Church = 3,
    Market = 4,
    Cityhall = 5,
    ShipCollect = 6,
};

enum class ActionKind : int {
    Buy = 0,
    ChooseStartingCastle = 1,
    Collect = 2,
    EndTurn = 3,
    Place = 4,
    Sell = 5,
    Skip = 6,
    Take = 7,
    Workers = 8,
};

struct TileInfo {
    int id = 0;
    TileKind kind = TileKind::Building;
    int kind_index = 0;
    int subtype_index = -1;
    int knowledge_num = 0;
    BuildingId building = BuildingId::None;
    int count = 0;
    bool black = false;
};

struct SpaceInfo {
    int id = 0;
    TileKind kind = TileKind::Building;
    int number = 0;
    int region = 0;
    int neighbor_count = 0;
    std::array<int, MAX_GOODS> neighbors{};
};

struct BoardInfo {
    int id = 0;
    int n_spaces = 0;
    std::array<SpaceInfo, MAX_SPACES> spaces{};
    std::array<std::array<int, 2>, MAX_SPACES> coords{};
};

struct Catalog {
    bool initialized = false;
    int n_tiles = 0;
    std::array<TileInfo, MAX_TILES> tiles{};
    int n_boards = 0;
    std::array<BoardInfo, MAX_BOARDS> boards{};
    int black_draw_count = 0;
    std::array<std::array<int, MAX_GOODS>, MAX_DEPOTS> depot_kinds{};
    std::array<int, MAX_DEPOTS> depot_kind_count{};
    std::array<BuildingId, 27> knowledge_buildings{};
    std::array<std::string, TILE_KIND_COUNT> kind_names{};
    std::array<std::string, 9> action_kind_names{};
    std::array<std::string, 7> pending_kind_names{};
    std::array<std::string, BUILDING_SUBTYPE_COUNT> building_subtype_names{};
    std::array<std::string, ANIMAL_SUBTYPE_COUNT> animal_subtype_names{};
    std::array<std::string, TILE_SUBTYPE_COUNT> tile_subtype_names{};
    std::array<int, MAX_BOARDS> board_ids{};
    int n_board_ids = 0;
    int tile_signature_count = 0;
    std::array<int, MAX_TILES> tile_signature_id{};
    std::array<int, 9> action_kind_feature_index{};
};

Catalog& catalog();
void reset_catalog() noexcept;

struct SplitMix64 {
    uint64_t state = 0;

    uint64_t next_u64() noexcept;
    uint64_t randbelow(uint64_t n) noexcept;
    int randint(int low, int high) noexcept;
};

struct NativeAction {
    ActionKind kind = ActionKind::Buy;
    int die = -1;
    int tile = -1;
    int space = -1;
    int depot = -1;
    int discard = -1;
    std::array<int, MAX_GOODS> goods{};
    int goods_len = 0;
    std::array<int, MAX_GOODS> depots{};
    int depots_len = 0;
};

struct NativePlayer {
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

struct NativeState {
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
    bool depots_present = false;
    std::array<std::array<int16_t, MAX_DEPOT_TILES>, MAX_DEPOTS> depots{};
    std::array<int, MAX_DEPOTS> depot_len{};
    std::array<int16_t, MAX_BLACK_TILES> black_depot{};
    int black_depot_len = 0;
    std::array<std::array<uint8_t, MAX_GOODS_BAG>, MAX_DEPOTS> goods_depots{};
    std::array<int, MAX_DEPOTS> goods_depot_len{};
    std::array<uint8_t, MAX_ROUND_GOODS> round_goods{};
    int round_goods_len = 0;
    std::array<uint8_t, MAX_GOODS_BAG> goods_bag{};
    int goods_bag_len = 0;
    std::array<std::array<int16_t, MAX_TILES>, TILE_KIND_COUNT> tile_bags{};
    std::array<int, TILE_KIND_COUNT> tile_bag_len{};
    std::array<int16_t, MAX_TILES> black_bag{};
    int black_bag_len = 0;
    std::array<int16_t, MAX_DISCARDED> discarded_tiles{};
    int discarded_len = 0;
    std::array<NativePlayer, 2> players{};
    std::array<int, 2> ship_positions{};
    std::array<int, 2> ship_levels{};
    std::array<int, 2> shipping_order{{0, 1}};
    std::array<std::array<int8_t, 2>, TILE_KIND_COUNT> bonus_claims{};
    std::array<uint8_t, TILE_KIND_COUNT> bonus_claim_len{};
    SplitMix64 rng{};
    bool result_present = false;
    std::array<int64_t, 2> result_scores{};
    std::array<int64_t, 2> result_occupied{};
    int result_winner = 0;
    std::array<int64_t, 2> result_payoffs{};
    bool game_over = false;
    bool starting_castles_active = false;
    std::array<int8_t, 2> starting_castles{{-1, -1}};
};

static_assert(std::is_trivially_copyable<NativeState>::value, "NativeState must be flat and trivially copyable");

struct PublicPosition {
    std::array<int16_t, 2> workers;
    std::array<int16_t, 2> silver;
    std::array<int16_t, 2> points;
    uint8_t board_id;
    uint8_t phase;
    uint8_t round;
    uint8_t current_player;
    std::array<uint8_t, 2> round_order;
    uint8_t turn_pos;
    int8_t white_die;
    std::array<std::array<int8_t, 2>, 2> dice;
    std::array<std::array<uint8_t, 2>, 2> dice_used;
    std::array<uint8_t, 2> bought;
    std::array<uint8_t, 2> shipping_order;
    std::array<uint8_t, 2> ship_positions;
    std::array<uint8_t, 2> ship_levels;
    uint8_t round_goods_len;
    std::array<uint8_t, MAX_ROUND_GOODS> round_goods;
    std::array<uint8_t, 8> supply_counts;
    std::array<uint8_t, TILE_KIND_COUNT> bonus_claims_len;
    std::array<std::array<int8_t, 2>, TILE_KIND_COUNT> bonus_claims;
    uint8_t pending_len;
    std::array<uint8_t, MAX_PENDING> pending;
    std::array<uint8_t, MAX_DEPOTS> depots_len;
    std::array<std::array<uint8_t, MAX_DEPOT_TILES>, MAX_DEPOTS> depots;
    uint8_t black_depot_len;
    std::array<uint8_t, MAX_BLACK_TILES> black_depot;
    std::array<std::array<uint8_t, MAX_GOODS>, MAX_DEPOTS> goods_depots;
    std::array<uint8_t, PUBLIC_SIGNATURE_COUNT> discarded_sig_counts;
    std::array<std::array<uint8_t, MAX_SPACES>, 2> estate;
    std::array<uint8_t, 2> storage_len;
    std::array<std::array<uint8_t, MAX_STORAGE>, 2> storage;
    std::array<std::array<uint8_t, MAX_GOODS>, 2> goods;
    std::array<std::array<uint8_t, MAX_GOODS>, 2> sold_goods;
    std::array<std::array<uint8_t, TILE_KIND_COUNT>, 2> bonus_tiles;
};

inline constexpr int PUBLIC_POSITION_SIZE = sizeof(PublicPosition);

static_assert(std::is_standard_layout<PublicPosition>::value,
              "PublicPosition must be a standard-layout POD");
static_assert(std::is_trivially_copyable<PublicPosition>::value,
              "PublicPosition must be trivially copyable");
static_assert(sizeof(PublicPosition) == 322,
              "PublicPosition must remain a padding-free 322-byte record");

void reset_state(NativeState& state) noexcept;
bool action_before(const NativeAction& a, const NativeAction& b) noexcept;
bool action_equal(const NativeAction& a, const NativeAction& b) noexcept;

const BoardInfo& board_info(int board_id);
const TileInfo& tile_info(int tile_id);

NativeState new_game_state(
    uint64_t seed,
    int board_id,
    int first_player,
    bool choose_starting_castles,
    bool has_starting_castles,
    int starting_castle_0,
    int starting_castle_1
);

NativeState clone_state(const NativeState& state) noexcept;
NativeState resample_future_state(const NativeState& state, uint64_t seed) noexcept;

PublicPosition pack_public_position(const NativeState& state);
std::vector<NativeAction> legal_actions_from_public(const PublicPosition& position);
int encode_public_position(
    const PublicPosition& position,
    int viewer,
    int current_player,
    float* state_out,
    float* actions_out,
    int actions_capacity
);
int public_positions_max_actions(const uint8_t* positions, int count);
int encode_public_positions_batch(
    const uint8_t* positions,
    int count,
    float* states_out,
    float* actions_out,
    int max_actions,
    uint8_t* mask_out
);

std::vector<NativeAction> legal_actions(const NativeState& state);
void step_state(NativeState& state, const NativeAction& action);
void step_state_index(NativeState& state, int index);
void apply_round_roll(NativeState& state, int d0a, int d0b, int d1a, int d1b, int white_die);

void encode_state(
    const NativeState& state,
    int viewer,
    int current_player,
    float* out
);

void encode_action(
    const NativeState& state,
    int viewer,
    int current_player,
    const NativeAction& action,
    float* out
);

int encode_state_and_actions(
    const NativeState& state,
    int viewer,
    float* state_out,
    float* actions_out,
    int actions_capacity
);

struct SearchConfig {
    double cpuct = 1.0;
    std::optional<double> fpu_reduction = 0.3;
    int max_round_crossings = 1;
    double cpw_k = 1.0;
    double cpw_alpha = 0.5;
};

struct MctsDecision {
    NativeState state{};
    int viewer = 0;
    int current_player = 0;
    std::vector<NativeAction> actions;
};

struct MctsResult {
    std::vector<double> policy;
    double root_value_sum = 0.0;
    int64_t root_visits = 0;
    int simulations = 0;
};

class NativeMctsBatch {
public:
    NativeMctsBatch(
        std::vector<NativeState> states,
        std::vector<uint64_t> seeds,
        int simulations,
        bool explore,
        SearchConfig config
    );
    ~NativeMctsBatch();

    NativeMctsBatch(const NativeMctsBatch&) = delete;
    NativeMctsBatch& operator=(const NativeMctsBatch&) = delete;

    void prepare_wave();
    bool wave_prepared() const noexcept;
    int wave_size() const noexcept;
    int wave_max_actions() const noexcept;
    const std::vector<MctsDecision>& wave_decisions() const noexcept;
    void feed_predictions(const double* probs, int row_stride, const double* values, int rows);
    bool all_done() const noexcept;
    const std::vector<MctsResult>& results() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace burgundy
