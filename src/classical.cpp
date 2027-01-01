// Tiny hand-written evaluation. Its only job is to play the very first
// self-play games from which the first network is trained.
#include <algorithm>
#include "nnue.h"

int classicalEval(const Position& pos) {
    static const int Mat[2][6] = {{90, 330, 350, 480, 1000, 0}, {120, 300, 330, 550, 1000, 0}};
    static const int Mob[6] = {0, 5, 5, 3, 1, 0};
    static const int Phase[6] = {0, 1, 1, 2, 4, 0};
    static const int Passed[8] = {0, 5, 10, 25, 50, 90, 150, 0};
    const Bitboard occ = pos.occ();
    int mg = 0, eg = 0, phase = 0;
    for (int c = 0; c < 2; c++) {
        const int sign = c == WHITE ? 1 : -1;
        const Bitboard own = pos.pieces(c, PAWN), opp = pos.pieces(c ^ 1, PAWN);
        const Bitboard safe = ~pos.byColor[c] & ~pawnAttacksBB(c ^ 1, opp);
        const Bitboard ring = KingAtt[pos.kingSq(c ^ 1)];
        int m = 0, e = 0;
        for (Bitboard b = pos.byColor[c]; b;) {
            const int s = popLsb(b), pt = typeOf(pos.board[s]), f = fileOf(s), r = relRank(c, s);
            const int center = 6 - std::max(std::abs(2 * f - 7), std::abs(2 * r - 7));  // -1 .. 5
            m += Mat[0][pt];
            e += Mat[1][pt];
            phase += Phase[pt];
            if (pt == PAWN) {
                Bitboard files = FILE_A << f;
                if (f) files |= FILE_A << (f - 1);
                if (f < 7) files |= FILE_A << (f + 1);
                Bitboard ahead = c == WHITE ? ~0ULL << (8 * (r + 1)) : ~0ULL >> (8 * (r + 1));
                m += (f >= 2 && f <= 5) ? 6 * (r - 1) + (r >= 3 ? 8 : 0) : 0;
                e += 5 * (r - 1);
                if (!(files & ahead & opp)) { m += Passed[r] / 3; e += Passed[r]; }
                if (!(files & ~(FILE_A << f) & own)) { m -= 12; e -= 12; }
                if ((FILE_A << f) & ahead & own) { m -= 8; e -= 20; }
            } else if (pt == KING) {
                m += r == 0 ? ((f <= 2 || f >= 6) ? 30 : 0) : -30 * r;
                m += 12 * popcount(KingAtt[s] & own);
                e += 10 * center;
            } else {
                Bitboard att = pieceAttacks(pt, s, occ);
                int mob = popcount(att & safe);
                m += Mob[pt] * mob + 8 * popcount(att & ring) + (pt <= BISHOP ? 6 * center : 0);
                e += Mob[pt] * mob + 4 * center;
                if (pt == ROOK && !((FILE_A << f) & own)) m += ((FILE_A << f) & opp) ? 12 : 25;
            }
        }
        if (popcount(pos.pieces(c, BISHOP)) >= 2) { m += 30; e += 45; }
        mg += sign * m;
        eg += sign * e;
    }
    phase = std::min(phase, 24);
    int v = (mg * phase + eg * (24 - phase)) / 24;
    return (pos.stm == WHITE ? v : -v) + 12;
}
