#pragma once
#include <cstdint>
#include <cstdlib>
#include <string>

using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i8 = int8_t;
using i16 = int16_t;
using i32 = int32_t;
using i64 = int64_t;
using Bitboard = u64;

constexpr int MAX_PLY = 128;
constexpr int MAX_MOVES = 256;

constexpr int VALUE_DRAW = 0;
constexpr int VALUE_MATE = 32000;
constexpr int VALUE_INF = 32001;
constexpr int VALUE_NONE = 32002;
constexpr int VALUE_MATE_IN_MAX = VALUE_MATE - MAX_PLY;

constexpr int mateIn(int ply) { return VALUE_MATE - ply; }
constexpr int matedIn(int ply) { return -VALUE_MATE + ply; }
constexpr bool isMateScore(int v) { return v >= VALUE_MATE_IN_MAX || v <= -VALUE_MATE_IN_MAX; }

enum Color : int { WHITE, BLACK };
constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_TYPE };

// Piece = type + 6 * color
constexpr int NO_PIECE = 12;
constexpr int makePiece(int c, int pt) { return pt + 6 * c; }
constexpr int typeOf(int pc) { return pc == NO_PIECE ? int(NO_TYPE) : pc % 6; }
constexpr Color colorOf(int pc) { return Color(pc >= 6); }

// Squares: a1 = 0, b1 = 1, ..., h8 = 63
constexpr int NO_SQ = 64;
constexpr int fileOf(int s) { return s & 7; }
constexpr int rankOf(int s) { return s >> 3; }
constexpr int relRank(int c, int s) { return c == WHITE ? s >> 3 : 7 - (s >> 3); }
constexpr int pushDir(int c) { return c == WHITE ? 8 : -8; }

enum CastlingRight : int { WK = 1, WQ = 2, BK = 4, BQ = 8 };

// Move: from (6) | to (6) | flag (4)
enum MoveFlag : int {
    QUIET = 0, DOUBLE_PUSH = 1, CASTLE_K = 2, CASTLE_Q = 3,
    CAPTURE = 4, EN_PASSANT = 5,
    PROMO = 8,          // 8..11  = N, B, R, Q
    PROMO_CAPTURE = 12  // 12..15 = N, B, R, Q
};

struct Move {
    u16 data;
    constexpr Move() : data(0) {}
    constexpr explicit Move(u16 d) : data(d) {}
    constexpr Move(int from, int to, int flag) : data(u16(from | (to << 6) | (flag << 12))) {}
    constexpr int from() const { return data & 63; }
    constexpr int to() const { return (data >> 6) & 63; }
    constexpr int flag() const { return data >> 12; }
    constexpr int fromTo() const { return data & 4095; }
    constexpr bool isPromo() const { return flag() & 8; }
    constexpr int promoType() const { return KNIGHT + (flag() & 3); }
    constexpr bool isCapture() const { return flag() & 4; }
    constexpr bool isCastle() const { return flag() == CASTLE_K || flag() == CASTLE_Q; }
    constexpr bool isNoisy() const { return flag() >= 4; }  // captures and promotions
    constexpr explicit operator bool() const { return data != 0; }
    constexpr bool operator==(const Move& o) const { return data == o.data; }
    constexpr bool operator!=(const Move& o) const { return data != o.data; }
};
constexpr Move NO_MOVE{};

// Internal score at which Dokkaebi wins half of its own games. Reported as +1.00, as other engines do; display only.
constexpr int WIN_HALF = 250;
inline std::string squareName(int s) { return {char('a' + fileOf(s)), char('1' + rankOf(s))}; }
inline std::string moveToUci(Move m) {
    if (!m) return "0000";
    std::string s = squareName(m.from()) + squareName(m.to());
    if (m.isPromo()) s += "nbrq"[m.flag() & 3];
    return s;
}

struct Rng {  // splitmix64
    u64 s;
    explicit Rng(u64 seed) : s(seed) {}
    u64 next() {
        u64 z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};
