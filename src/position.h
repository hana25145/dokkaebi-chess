#pragma once
#include <string>
#include "bitboard.h"

// Pieces that changed on the last move, consumed by the NNUE accumulator.
struct DirtyPieces {
    struct Item { u8 pc, sq; };
    Item add[2], sub[2];
    int nAdd = 0, nSub = 0;
};

struct MoveList {
    union { Move moves[MAX_MOVES]; };  // the union skips zero initialisation
    int size = 0;
    MoveList() {}
    void add(Move m) { moves[size++] = m; }
    Move* begin() { return moves; }
    Move* end() { return moves + size; }
};

enum GenType { GEN_NOISY, GEN_QUIET, GEN_ALL };

extern const char* START_FEN;

// Copy-make board: a child node is a copy of the parent with a move applied.
struct Position {
    Bitboard byType[6];
    Bitboard byColor[2];
    u64 key, pawnKey, nonPawnKey[2];
    Bitboard checkers;  // enemy pieces giving check to the side to move
    Bitboard pinned;    // own pieces pinned to the own king
    Bitboard threats;   // squares attacked by the enemy (own king transparent)
    u8 board[64];
    Color stm;
    u8 castling, epSq, rule50;

    void setFen(const std::string& fen);
    std::string fen() const;

    Bitboard occ() const { return byColor[0] | byColor[1]; }
    Bitboard pieces(int c, int pt) const { return byColor[c] & byType[pt]; }
    int kingSq(int c) const { return lsb(pieces(c, KING)); }
    bool inCheck() const { return checkers; }
    bool opponentInCheck() const { return attackersTo(kingSq(~stm), occ()) & byColor[stm]; }
    bool hasNonPawns(int c) const { return byColor[c] & ~(byType[PAWN] | byType[KING]); }
    int capturedType(Move m) const { return m.flag() == EN_PASSANT ? int(PAWN) : typeOf(board[m.to()]); }

    void doMove(Move m, DirtyPieces& dp);
    void doNullMove();
    u64 keyAfter(Move m) const;  // approximate, for prefetching

    template <GenType T> void generate(MoveList& list) const;
    bool isLegal(Move m) const;  // full legality test for arbitrary 16-bit moves
    bool seeGE(Move m, int threshold) const;
    bool insufficientMaterial() const;
    Move parseUci(const std::string& s) const;

private:
    Bitboard attackersTo(int s, Bitboard occ) const;
    bool epLegal(int from) const;
    bool wrongBishop() const;
    void put(int pc, int s);
    void remove(int s);
    void updateState();
};

void initZobrist();
constexpr int SeeValue[7] = {100, 300, 320, 500, 950, 0, 0};
