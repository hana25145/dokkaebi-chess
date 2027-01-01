#include "bitboard.h"

Magic BishopMagics[64], RookMagics[64];
Bitboard KnightAtt[64], KingAtt[64], PawnAtt[2][64];
Bitboard Between[64][64], Line[64][64];

static Bitboard BishopTable[5248], RookTable[102400];

static Bitboard slide(int s, Bitboard occ, const int (*dirs)[2]) {
    Bitboard att = 0;
    for (int d = 0; d < 4; d++) {
        int f = fileOf(s) + dirs[d][0], r = rankOf(s) + dirs[d][1];
        for (; f >= 0 && f < 8 && r >= 0 && r < 8; f += dirs[d][0], r += dirs[d][1]) {
            att |= bit(r * 8 + f);
            if (occ & bit(r * 8 + f)) break;
        }
    }
    return att;
}

static const int BDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
static const int RDirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

static void initMagics(Magic* magics, Bitboard* table, const int (*dirs)[2]) {
    Rng rng(0x1234567);
    static Bitboard occs[4096], refs[4096];
    static int epoch[4096];
    for (int& e : epoch) e = 0;
    int attempt = 0;
    for (int s = 0; s < 64; s++) {
        Magic& m = magics[s];
        Bitboard edges = ((RANK_1 | RANK_1 << 56) & ~(RANK_1 << (8 * rankOf(s)))) |
                         ((FILE_A | FILE_H) & ~(FILE_A << fileOf(s)));
        m.mask = slide(s, 0, dirs) & ~edges;
        int bits = popcount(m.mask), size = 1 << bits;
        m.shift = 64 - bits;
        m.magic = 0;
        m.attacks = table;
        table += size;
        Bitboard b = 0;
        for (int i = 0; i < size; i++) {
            occs[i] = b;
            refs[i] = slide(s, b, dirs);
            b = (b - m.mask) & m.mask;
        }
#if defined(__BMI2__)
        (void)attempt;
        for (int i = 0; i < size; i++) m.attacks[m.index(occs[i])] = refs[i];
#else
        for (bool ok = false; !ok;) {
            m.magic = rng.next() & rng.next() & rng.next();
            if (popcount((m.magic * m.mask) >> 56) < 6) continue;
            ok = true;
            attempt++;
            for (int i = 0; i < size && ok; i++) {
                unsigned idx = m.index(occs[i]);
                if (epoch[idx] < attempt) {
                    epoch[idx] = attempt;
                    m.attacks[idx] = refs[i];
                } else if (m.attacks[idx] != refs[i]) {
                    ok = false;
                }
            }
        }
#endif
    }
}

void initBitboards() {
    initMagics(BishopMagics, BishopTable, BDirs);
    initMagics(RookMagics, RookTable, RDirs);
    static const int N[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
    for (int s = 0; s < 64; s++) {
        for (auto& d : N) {
            int f = fileOf(s) + d[0], r = rankOf(s) + d[1];
            if (f >= 0 && f < 8 && r >= 0 && r < 8) KnightAtt[s] |= bit(r * 8 + f);
        }
        for (int df = -1; df <= 1; df++)
            for (int dr = -1; dr <= 1; dr++) {
                int f = fileOf(s) + df, r = rankOf(s) + dr;
                if ((df || dr) && f >= 0 && f < 8 && r >= 0 && r < 8) KingAtt[s] |= bit(r * 8 + f);
            }
        PawnAtt[WHITE][s] = pawnAttacksBB(WHITE, bit(s));
        PawnAtt[BLACK][s] = pawnAttacksBB(BLACK, bit(s));
    }
    for (int a = 0; a < 64; a++)
        for (int b = 0; b < 64; b++) {
            if (a == b) continue;
            if (bishopAttacks(a, 0) & bit(b)) {
                Line[a][b] = (bishopAttacks(a, 0) & bishopAttacks(b, 0)) | bit(a) | bit(b);
                Between[a][b] = bishopAttacks(a, bit(b)) & bishopAttacks(b, bit(a));
            } else if (rookAttacks(a, 0) & bit(b)) {
                Line[a][b] = (rookAttacks(a, 0) & rookAttacks(b, 0)) | bit(a) | bit(b);
                Between[a][b] = rookAttacks(a, bit(b)) & rookAttacks(b, bit(a));
            }
        }
}
