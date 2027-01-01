#pragma once
#include <bit>
#include "types.h"
#if defined(__BMI2__)
#include <immintrin.h>
#endif

constexpr Bitboard FILE_A = 0x0101010101010101ULL;
constexpr Bitboard FILE_H = FILE_A << 7;
constexpr Bitboard RANK_1 = 0xFFULL;
constexpr Bitboard bit(int s) { return 1ULL << s; }
inline int lsb(Bitboard b) { return std::countr_zero(b); }
inline int popcount(Bitboard b) { return std::popcount(b); }
inline int popLsb(Bitboard& b) { int s = lsb(b); b &= b - 1; return s; }

struct Magic {
    Bitboard mask;
    Bitboard magic;
    Bitboard* attacks;
    int shift;
    unsigned index(Bitboard occ) const {
#if defined(__BMI2__)
        return unsigned(_pext_u64(occ, mask));
#else
        return unsigned(((occ & mask) * magic) >> shift);
#endif
    }
};

extern Magic BishopMagics[64], RookMagics[64];
extern Bitboard KnightAtt[64], KingAtt[64], PawnAtt[2][64];
extern Bitboard Between[64][64];  // exclusive squares strictly between, 0 when not aligned
extern Bitboard Line[64][64];     // full line through both squares, 0 when not aligned

void initBitboards();

inline Bitboard bishopAttacks(int s, Bitboard occ) { return BishopMagics[s].attacks[BishopMagics[s].index(occ)]; }
inline Bitboard rookAttacks(int s, Bitboard occ) { return RookMagics[s].attacks[RookMagics[s].index(occ)]; }
inline Bitboard queenAttacks(int s, Bitboard occ) { return bishopAttacks(s, occ) | rookAttacks(s, occ); }

inline Bitboard pieceAttacks(int pt, int s, Bitboard occ) {
    switch (pt) {
        case KNIGHT: return KnightAtt[s];
        case BISHOP: return bishopAttacks(s, occ);
        case ROOK: return rookAttacks(s, occ);
        case QUEEN: return queenAttacks(s, occ);
        case KING: return KingAtt[s];
        default: return 0;
    }
}
inline Bitboard pawnAttacksBB(int c, Bitboard p) {
    return c == WHITE ? ((p & ~FILE_A) << 7) | ((p & ~FILE_H) << 9)
                      : ((p & ~FILE_A) >> 9) | ((p & ~FILE_H) >> 7);
}
