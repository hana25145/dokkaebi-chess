#include "position.h"
#include <cstring>
#include <sstream>

const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

static u64 ZPiece[12][64], ZCastle[16], ZEp[8], ZStm;
static u8 CastleMask[64];

void initZobrist() {
    Rng rng(0xD0CCAEB1);
    for (auto& a : ZPiece) for (u64& k : a) k = rng.next();
    for (u64& k : ZCastle) k = rng.next();
    for (u64& k : ZEp) k = rng.next();
    ZStm = rng.next();
    std::memset(CastleMask, 15, sizeof CastleMask);
    CastleMask[0] &= ~WQ; CastleMask[7] &= ~WK; CastleMask[4] &= ~(WK | WQ);
    CastleMask[56] &= ~BQ; CastleMask[63] &= ~BK; CastleMask[60] &= ~(BK | BQ);
}

inline void Position::put(int pc, int s) {
    int pt = pc % 6, c = pc / 6;
    byType[pt] |= bit(s);
    byColor[c] |= bit(s);
    board[s] = u8(pc);
    key ^= ZPiece[pc][s];
    if (pt == PAWN) pawnKey ^= ZPiece[pc][s];
    else nonPawnKey[c] ^= ZPiece[pc][s];
}
inline void Position::remove(int s) {
    int pc = board[s], pt = pc % 6, c = pc / 6;
    byType[pt] ^= bit(s);
    byColor[c] ^= bit(s);
    board[s] = NO_PIECE;
    key ^= ZPiece[pc][s];
    if (pt == PAWN) pawnKey ^= ZPiece[pc][s];
    else nonPawnKey[c] ^= ZPiece[pc][s];
}

Bitboard Position::attackersTo(int s, Bitboard o) const {
    return (PawnAtt[BLACK][s] & pieces(WHITE, PAWN)) | (PawnAtt[WHITE][s] & pieces(BLACK, PAWN)) |
           (KnightAtt[s] & byType[KNIGHT]) | (KingAtt[s] & byType[KING]) |
           (bishopAttacks(s, o) & (byType[BISHOP] | byType[QUEEN])) |
           (rookAttacks(s, o) & (byType[ROOK] | byType[QUEEN]));
}

void Position::updateState() {
    const Color us = stm, them = ~us;
    const int ksq = kingSq(us);
    const Bitboard o = occ();
    Bitboard diag = byColor[them] & (byType[BISHOP] | byType[QUEEN]);
    Bitboard orth = byColor[them] & (byType[ROOK] | byType[QUEEN]);

    checkers = (PawnAtt[us][ksq] & pieces(them, PAWN)) | (KnightAtt[ksq] & pieces(them, KNIGHT));
    pinned = 0;
    Bitboard snipers = (bishopAttacks(ksq, 0) & diag) | (rookAttacks(ksq, 0) & orth);
    while (snipers) {
        int s = popLsb(snipers);
        Bitboard b = Between[ksq][s] & o;
        if (!b) checkers |= bit(s);
        else if (!(b & (b - 1))) pinned |= b & byColor[us];
    }

    const Bitboard o2 = o ^ bit(ksq);
    threats = pawnAttacksBB(them, pieces(them, PAWN)) | KingAtt[kingSq(them)];
    for (Bitboard b = pieces(them, KNIGHT); b;) threats |= KnightAtt[popLsb(b)];
    while (diag) threats |= bishopAttacks(popLsb(diag), o2);
    while (orth) threats |= rookAttacks(popLsb(orth), o2);
}

void Position::setFen(const std::string& f) {
    std::memset(this, 0, sizeof *this);
    std::memset(board, NO_PIECE, sizeof board);
    std::istringstream is(f);
    std::string pcs, side = "w", cr = "-", ep = "-";
    int r50 = 0;
    is >> pcs >> side >> cr >> ep >> r50;
    int r = 7, file = 0;
    for (char ch : pcs) {
        if (ch == '/') { r--; file = 0; }
        else if (ch >= '1' && ch <= '8') file += ch - '0';
        else {
            const char* p = std::strchr("PNBRQKpnbrqk", ch);
            if (p && *p && r >= 0 && file < 8) put(int(p - "PNBRQKpnbrqk") , r * 8 + file);
            file++;
        }
    }
    stm = side == "b" ? BLACK : WHITE;
    if (stm == BLACK) key ^= ZStm;
    auto has = [&](int pc, int s) { return board[s] == pc; };
    for (char ch : cr) {
        if (ch == 'K' && has(5, 4) && has(3, 7)) castling |= WK;
        if (ch == 'Q' && has(5, 4) && has(3, 0)) castling |= WQ;
        if (ch == 'k' && has(11, 60) && has(9, 63)) castling |= BK;
        if (ch == 'q' && has(11, 60) && has(9, 56)) castling |= BQ;
    }
    key ^= ZCastle[castling];
    epSq = NO_SQ;
    rule50 = u8(r50 < 0 ? 0 : r50 > 150 ? 150 : r50);
    if (!pieces(WHITE, KING) || !pieces(BLACK, KING)) return;  // rejected by the caller
    updateState();
    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h' && (ep[1] == '3' || ep[1] == '6')) {
        int s = (ep[1] - '1') * 8 + ep[0] - 'a';
        // Only keep the en-passant square when a capture is really possible.
        if (relRank(stm, s) == 5 && board[s] == NO_PIECE && board[s - pushDir(stm)] == makePiece(~stm, PAWN)) {
            epSq = u8(s);
            bool ok = false;
            for (Bitboard b = PawnAtt[~stm][s] & pieces(stm, PAWN); b;) ok |= epLegal(popLsb(b));
            if (ok) key ^= ZEp[fileOf(s)];
            else epSq = NO_SQ;
        }
    }
}

std::string Position::fen() const {
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            int pc = board[r * 8 + f];
            if (pc == NO_PIECE) { empty++; continue; }
            if (empty) s += char('0' + empty);
            empty = 0;
            s += "PNBRQKpnbrqk"[pc];
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += stm == WHITE ? " w " : " b ";
    if (!castling) s += '-';
    for (int i = 0; i < 4; i++) if (castling & (1 << i)) s += "KQkq"[i];
    s += ' ' + (epSq == NO_SQ ? std::string("-") : squareName(epSq));
    return s + ' ' + std::to_string(rule50) + " 1";
}

// En passant removes two pieces from a line at once, so test it by simulation.
bool Position::epLegal(int from) const {
    const int ksq = kingSq(stm), capSq = epSq - pushDir(stm);
    const Bitboard o = (occ() ^ bit(from) ^ bit(capSq)) | bit(epSq);
    const Bitboard enemy = byColor[~stm] & ~bit(capSq);
    return !(attackersTo(ksq, o) & enemy);
}

void Position::doMove(Move m, DirtyPieces& dp) {
    const int from = m.from(), to = m.to(), flag = m.flag();
    const int pc = board[from], us = stm;
    dp.nAdd = dp.nSub = 0;

    rule50++;
    if (epSq != NO_SQ) { key ^= ZEp[fileOf(epSq)]; epSq = NO_SQ; }

    if (m.isCapture()) {
        int capSq = flag == EN_PASSANT ? to - pushDir(us) : to;
        dp.sub[dp.nSub++] = {board[capSq], u8(capSq)};
        remove(capSq);
        rule50 = 0;
    }
    int placed = m.isPromo() ? makePiece(us, m.promoType()) : pc;
    dp.sub[dp.nSub++] = {u8(pc), u8(from)};
    dp.add[dp.nAdd++] = {u8(placed), u8(to)};
    remove(from);
    put(placed, to);
    if (typeOf(pc) == PAWN) rule50 = 0;

    if (m.isCastle()) {
        int rFrom = flag == CASTLE_K ? to + 1 : to - 2, rTo = flag == CASTLE_K ? to - 1 : to + 1;
        int rook = makePiece(us, ROOK);
        dp.sub[dp.nSub++] = {u8(rook), u8(rFrom)};
        dp.add[dp.nAdd++] = {u8(rook), u8(rTo)};
        remove(rFrom);
        put(rook, rTo);
    }

    u8 nc = castling & CastleMask[from] & CastleMask[to];
    if (nc != castling) { key ^= ZCastle[castling] ^ ZCastle[nc]; castling = nc; }

    stm = ~stm;
    key ^= ZStm;
    updateState();

    if (flag == DOUBLE_PUSH) {
        int ep = (from + to) / 2;
        Bitboard b = PawnAtt[us][ep] & pieces(stm, PAWN);
        if (b) {
            epSq = u8(ep);
            bool ok = false;
            while (b) ok |= epLegal(popLsb(b));
            if (ok) key ^= ZEp[fileOf(ep)];
            else epSq = NO_SQ;
        }
    }
}

void Position::doNullMove() {
    if (epSq != NO_SQ) { key ^= ZEp[fileOf(epSq)]; epSq = NO_SQ; }
    stm = ~stm;
    key ^= ZStm;
    rule50++;
    updateState();
}

u64 Position::keyAfter(Move m) const {
    int pc = board[m.from()], cap = board[m.to()];
    u64 k = key ^ ZStm ^ ZPiece[pc][m.from()] ^ ZPiece[pc][m.to()];
    if (cap != NO_PIECE) k ^= ZPiece[cap][m.to()];
    return k;
}

template <GenType T>
void Position::generate(MoveList& list) const {
    constexpr bool noisy = T != GEN_QUIET, quiet = T != GEN_NOISY;
    const Color us = stm, them = ~us;
    const int ksq = kingSq(us);
    const Bitboard o = occ(), enemy = byColor[them], empty = ~o;

    Bitboard kt = KingAtt[ksq] & ~byColor[us] & ~threats;
    if (noisy) for (Bitboard b = kt & enemy; b;) list.add(Move(ksq, popLsb(b), CAPTURE));
    if (quiet) for (Bitboard b = kt & empty; b;) list.add(Move(ksq, popLsb(b), QUIET));

    Bitboard target = ~0ULL;
    if (checkers) {
        if (checkers & (checkers - 1)) return;
        target = checkers | Between[ksq][lsb(checkers)];
    } else if (quiet) {
        int rights = us == WHITE ? castling : castling >> 2;
        if ((rights & WK) && !(o & (3ULL << (ksq + 1))) && !(threats & (3ULL << (ksq + 1))))
            list.add(Move(ksq, ksq + 2, CASTLE_K));
        if ((rights & WQ) && !(o & (7ULL << (ksq - 3))) && !(threats & (3ULL << (ksq - 2))))
            list.add(Move(ksq, ksq - 2, CASTLE_Q));
    }

    for (int pt = KNIGHT; pt <= QUEEN; pt++) {
        for (Bitboard b = pieces(us, pt); b;) {
            int s = popLsb(b);
            Bitboard att = pieceAttacks(pt, s, o) & target;
            if (pinned & bit(s)) att &= Line[ksq][s];
            if (noisy) for (Bitboard t = att & enemy; t;) list.add(Move(s, popLsb(t), CAPTURE));
            if (quiet) for (Bitboard t = att & empty; t;) list.add(Move(s, popLsb(t), QUIET));
        }
    }

    const int up = pushDir(us);
    for (Bitboard b = pieces(us, PAWN); b;) {
        int s = popLsb(b);
        Bitboard allowed = target;
        if (pinned & bit(s)) allowed &= Line[ksq][s];
        bool promo = relRank(us, s) == 6;
        if (noisy) {
            for (Bitboard t = PawnAtt[us][s] & enemy & allowed; t;) {
                int to = popLsb(t);
                if (promo) for (int i = 3; i >= 0; i--) list.add(Move(s, to, PROMO_CAPTURE + i));
                else list.add(Move(s, to, CAPTURE));
            }
            if (epSq != NO_SQ && (PawnAtt[us][s] & bit(epSq)) && epLegal(s)) list.add(Move(s, epSq, EN_PASSANT));
        }
        int to = s + up;
        if (!(o & bit(to))) {
            if (promo) {
                if (noisy && (allowed & bit(to))) for (int i = 3; i >= 0; i--) list.add(Move(s, to, PROMO + i));
            } else if (quiet) {
                if (allowed & bit(to)) list.add(Move(s, to, QUIET));
                if (relRank(us, s) == 1 && !(o & bit(to + up)) && (allowed & bit(to + up)))
                    list.add(Move(s, to + up, DOUBLE_PUSH));
            }
        }
    }
}
template void Position::generate<GEN_NOISY>(MoveList&) const;
template void Position::generate<GEN_QUIET>(MoveList&) const;
template void Position::generate<GEN_ALL>(MoveList&) const;

bool Position::isLegal(Move m) const {
    if (!m) return false;
    const int from = m.from(), to = m.to(), flag = m.flag();
    const Color us = stm;
    const int pc = board[from];
    if (pc == NO_PIECE || colorOf(pc) != us || (byColor[us] & bit(to))) return false;
    if (flag == 6 || flag == 7) return false;
    const int pt = typeOf(pc), ksq = kingSq(us);
    const Bitboard o = occ();
    const bool capt = o & bit(to);
    if (flag != EN_PASSANT && capt != m.isCapture()) return false;

    if (m.isCastle()) {
        if (pt != KING || checkers || from != (us == WHITE ? 4 : 60)) return false;
        int rights = us == WHITE ? castling : castling >> 2;
        if (flag == CASTLE_K)
            return to == ksq + 2 && (rights & WK) && !(o & (3ULL << (ksq + 1))) && !(threats & (3ULL << (ksq + 1)));
        return to == ksq - 2 && (rights & WQ) && !(o & (7ULL << (ksq - 3))) && !(threats & (3ULL << (ksq - 2)));
    }
    if (pt == KING) return (flag == QUIET || flag == CAPTURE) && (KingAtt[ksq] & ~threats & bit(to));
    if (checkers & (checkers - 1)) return false;
    if (flag == EN_PASSANT) return pt == PAWN && to == epSq && (PawnAtt[us][from] & bit(to)) && epLegal(from);

    Bitboard allowed = checkers ? checkers | Between[ksq][lsb(checkers)] : ~0ULL;
    if (pinned & bit(from)) allowed &= Line[ksq][from];
    if (!(allowed & bit(to))) return false;

    if (pt == PAWN) {
        if (m.isPromo() != (relRank(us, from) == 6)) return false;
        if (m.isCapture()) return PawnAtt[us][from] & bit(to);
        int up = pushDir(us);
        if (flag == DOUBLE_PUSH) return relRank(us, from) == 1 && to == from + 2 * up && !(o & bit(from + up));
        return to == from + up;
    }
    return (flag == QUIET || flag == CAPTURE) && (pieceAttacks(pt, from, o) & bit(to));
}

// Static exchange evaluation: does the exchange win at least `threshold`?
bool Position::seeGE(Move m, int threshold) const {
    if (m.isCastle()) return threshold <= 0;
    const int from = m.from(), to = m.to();
    int next = m.isPromo() ? m.promoType() : typeOf(board[from]);
    int bal = SeeValue[capturedType(m)] - threshold;
    if (m.isPromo()) bal += SeeValue[next] - SeeValue[PAWN];
    if (bal < 0) return false;
    bal -= SeeValue[next];
    if (bal >= 0) return true;

    Bitboard o = (occ() ^ bit(from)) | bit(to);
    if (m.flag() == EN_PASSANT) o ^= bit(to - pushDir(stm));
    Bitboard att = attackersTo(to, o) & o;
    const Bitboard diag = byType[BISHOP] | byType[QUEEN], orth = byType[ROOK] | byType[QUEEN];
    Color c = ~stm;
    while (true) {
        Bitboard mine = att & byColor[c];
        if (!mine) break;
        int pt = PAWN;
        while (!(mine & byType[pt])) pt++;
        o ^= bit(lsb(mine & byType[pt]));
        if (pt == PAWN || pt == BISHOP || pt == QUEEN) att |= bishopAttacks(to, o) & diag;
        if (pt == ROOK || pt == QUEEN) att |= rookAttacks(to, o) & orth;
        att &= o;
        c = ~c;
        bal = -bal - 1 - SeeValue[pt];
        if (bal >= 0) {
            // A king may not recapture on a defended square.
            if (pt == KING && (att & byColor[c])) c = ~c;
            break;
        }
    }
    return stm != c;
}

bool Position::insufficientMaterial() const {
    if (byType[ROOK] | byType[QUEEN]) return false;
    return byType[PAWN] ? wrongBishop() : popcount(occ()) <= 3;
}

// Bishops and pawns on one rook file against a bare king that stands on or next to the promotion corner, which
// the bishops do not cover. The king cannot be driven from the corner, so this is always a draw.
bool Position::wrongBishop() const {
    const Bitboard pawns = byType[PAWN];
    if ((pawns & ~FILE_A && pawns & ~FILE_H) || byType[KNIGHT]) return false;
    const int strong = byColor[WHITE] & pawns ? WHITE : BLACK, weak = strong ^ 1;
    if (popcount(byColor[weak]) != 1) return false;
    const int corner = (strong == WHITE ? 56 : 0) + (pawns & FILE_A ? 0 : 7), king = kingSq(weak);
    constexpr Bitboard LIGHT = 0x55AA55AA55AA55AAULL;
    const Bitboard covering = LIGHT >> corner & 1 ? LIGHT : ~LIGHT;
    return !(byType[BISHOP] & covering) && std::max(std::abs(king % 8 - corner % 8), std::abs(king / 8 - corner / 8)) <= 1;
}

Move Position::parseUci(const std::string& s) const {
    MoveList l;
    generate<GEN_ALL>(l);
    for (Move m : l) if (moveToUci(m) == s) return m;
    return NO_MOVE;
}
