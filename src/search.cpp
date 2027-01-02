#include "search.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

void Worker::setParams(const SearchParams& sp) {
    P = sp;
    for (int d = 0; d < 64; d++)
        for (int m = 0; m < 64; m++) {
            const double l = std::log(std::max(d, 1)) * std::log(std::max(m, 1));
            lmrTable[1][d][m] = int(P.lmrBaseQ + 1024 * l * 100 / P.lmrDivQ);
            lmrTable[0][d][m] = int(P.lmrBaseN + 1024 * l * 100 / P.lmrDivN);
        }
}

// ---------------------------------------------------------------- move picker

class MovePicker {
public:
    // Main search and quiescence share the same staged generator.
    MovePicker(const Position& p, const Histories& hist, const Stack* s, Move tt, Move killer, int seeMargin)
        : pos(p), h(hist), ss(s), ttMove(tt), killer(killer), margin(seeMargin) {
        stage = p.isLegal(tt) ? 0 : 1;
        if (stage) ttMove = NO_MOVE;
    }
    bool skipQuiets = false;
    int score = 0;  // ordering score of the move returned last

    Move next() {
        switch (stage) {
            case 0:
                stage++;
                return ttMove;
            case 1:
                pos.generate<GEN_NOISY>(list);
                scoreNoisy();
                stage++;
                [[fallthrough]];
            case 2:
                while (cur < list.size) {
                    Move m = pick();
                    if (m == ttMove) continue;
                    if (score < -(1 << 20) || !pos.seeGE(m, margin - score / 64)) {
                        bad[nBad++] = m;
                        continue;
                    }
                    return m;
                }
                stage++;
                [[fallthrough]];
            case 3:
                stage++;
                if (!skipQuiets && killer && killer != ttMove && !killer.isNoisy() && pos.isLegal(killer)) {
                    score = HIST_MAX;
                    return killer;
                }
                killer = NO_MOVE;
                [[fallthrough]];
            case 4:
                if (!skipQuiets) {
                    list.size = cur = 0;
                    pos.generate<GEN_QUIET>(list);
                    scoreQuiet();
                }
                stage++;
                [[fallthrough]];
            case 5:
                while (!skipQuiets && cur < list.size) {
                    Move m = pick();
                    if (m == ttMove || m == killer) continue;
                    return m;
                }
                stage++;
                [[fallthrough]];
            case 6:
                if (iBad < nBad) return bad[iBad++];
        }
        return NO_MOVE;
    }

private:
    Move pick() {
        int b = cur;
        for (int i = cur + 1; i < list.size; i++) if (scores[i] > scores[b]) b = i;
        std::swap(scores[b], scores[cur]);
        std::swap(list.moves[b], list.moves[cur]);
        score = scores[cur];
        return list.moves[cur++];
    }
    void scoreNoisy() {
        for (int i = 0; i < list.size; i++) {
            Move m = list.moves[i];
            int cap = pos.capturedType(m), s = h.capture[pos.board[m.from()]][m.to()][cap] / 8;
            s += SeeValue[cap] * 8;
            if (m.isPromo()) s = m.promoType() == QUEEN ? s + 7000 : -(1 << 21) + s;
            scores[i] = s;
        }
    }
    void scoreQuiet() {
        const auto& q = h.quiet[pos.stm];
        const auto& pawn = h.pawn[pos.pawnKey & 1023];
        const int king = pos.kingSq(~pos.stm);
        const Bitboard diag = bishopAttacks(king, pos.occ()), line = rookAttacks(king, pos.occ());
        const Bitboard knight = pieceAttacks(KNIGHT, king, 0);
        for (int i = 0; i < list.size; i++) {
            Move m = list.moves[i];
            int pc = pos.board[m.from()], to = m.to(), from = m.from();
            bool ft = pos.threats & bit(from), tt = pos.threats & bit(to);
            int s = q[ft][tt][m.fromTo()] + pawn[pc][to];
            s += (*(ss - 1)->cont)[pc][to] + (*(ss - 2)->cont)[pc][to] + (*(ss - 4)->cont)[pc][to] / 2;
            int pt = typeOf(pc);
            if (pt >= KNIGHT && pt <= QUEEN) {
                int v = pt == QUEEN ? 9000 : pt == ROOK ? 6000 : 3500;
                s += (ft ? v : 0) - (tt ? v : 0);
            }
            // Checks that do not lose material are tried early.
            const Bitboard checks = pt == KNIGHT ? knight : pt == BISHOP ? diag : pt == ROOK ? line : pt == QUEEN ? diag | line : 0;
            if ((checks & bit(to)) && pos.seeGE(m, -75)) s += 12000;
            scores[i] = s;
        }
    }

    const Position& pos;
    const Histories& h;
    const Stack* ss;
    Move ttMove, killer;
    int margin, stage, cur = 0, nBad = 0, iBad = 0;
    MoveList list;
    int scores[MAX_MOVES];
    union { Move bad[MAX_MOVES]; };
};

// --------------------------------------------------------------------- worker

void Worker::setPosition(const Position& p, const std::vector<u64>& gameKeys) {
    root = p;
    keys = gameKeys;  // excludes the root position itself
    keys.push_back(p.key);
    rootKeyCount = keys.size();
}

void Worker::makeMove(const Position& pos, Position& next, Stack* ss, Move m) {
    ss->move = m;
    ss->piece = pos.board[m.from()];
    ss->to = m.to();
    ss->cont = &h->cont[ss->piece][ss->to];
    ss->quietHist = &h->quiet[pos.stm][bool(pos.threats & bit(m.from()))][bool(pos.threats & bit(m.to()))][m.fromTo()];
    tt.prefetch(pos.keyAfter(m));
    next = pos;
    next.doMove(m, acc.push());
    acc.pushDone(next);
    keys.push_back(next.key);
    ply++;
    nodes.store(nodes.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
}

void Worker::makeNull(const Position& pos, Position& next, Stack* ss) {
    ss->move = NO_MOVE;
    ss->piece = NO_PIECE;
    ss->to = 0;
    ss->cont = &h->cont[NO_PIECE][0];
    next = pos;
    next.doNullMove();
    DirtyPieces& d = acc.push();
    d.nAdd = d.nSub = 0;
    acc.pushDone(next);
    keys.push_back(next.key);
    ply++;
    tt.prefetch(next.key);
}

bool Worker::isDraw(const Position& pos) const {
    if (pos.rule50 >= 100) {
        if (!pos.inCheck()) return true;
        MoveList l;
        pos.generate<GEN_ALL>(l);
        return l.size > 0;
    }
    if (pos.insufficientMaterial()) return true;
    const int n = int(keys.size()) - 1, end = std::max(0, n - pos.rule50);
    int seen = 0;
    for (int i = n - 4; i >= end; i -= 2)
        if (keys[size_t(i)] == pos.key) {
            if (i >= int(rootKeyCount) || ++seen == 2) return true;
        }
    return false;
}

void Worker::checkLimits() {
    if (id != 0) return;
    const u64 n = nodes.load(std::memory_order_relaxed);
    if (limits.hardNodes && n >= limits.hardNodes) { *stopFlag = true; return; }
    if ((n & 1023) == 0 && limits.hardMs && !(ponderFlag && *ponderFlag) && nowMs() - limits.start >= limits.hardMs)
        *stopFlag = true;
}

int Worker::evaluate(const Position& pos) {
    return nnue::available() ? acc.evaluate(pos) : classicalEval(pos);
}

int Worker::correction(const Position& pos, const Stack* ss) const {
    const int c = pos.stm;
    int v = 2 * h->corrPawn[c][pos.pawnKey % CORR_SIZE];
    v += h->corrNonPawn[c][WHITE][pos.nonPawnKey[WHITE] % CORR_SIZE];
    v += h->corrNonPawn[c][BLACK][pos.nonPawnKey[BLACK] % CORR_SIZE];
    v += h->corrCont[(ss - 1)->piece][(ss - 1)->to][(ss - 2)->piece][(ss - 2)->to];
    return v * P.corrWeight / 2048;
}

int Worker::correctedEval(int raw, const Position& pos, const Stack* ss) const {
    int v = raw * (220 - pos.rule50) / 220 + correction(pos, ss);
    return std::clamp(v, -VALUE_MATE_IN_MAX + 1, VALUE_MATE_IN_MAX - 1);
}

void Worker::updateCorrection(const Position& pos, Stack* ss, int bonus) {
    const int c = pos.stm;
    bonus = std::clamp(bonus, -CORR_MAX / 4, CORR_MAX / 4);
    h->corrPawn[c][pos.pawnKey % CORR_SIZE].update(bonus);
    h->corrNonPawn[c][WHITE][pos.nonPawnKey[WHITE] % CORR_SIZE].update(bonus);
    h->corrNonPawn[c][BLACK][pos.nonPawnKey[BLACK] % CORR_SIZE].update(bonus);
    h->corrCont[(ss - 1)->piece][(ss - 1)->to][(ss - 2)->piece][(ss - 2)->to].update(bonus);
}

void Worker::updateCont(Stack* ss, int pc, int to, int bonus) {
    (*(ss - 1)->cont)[pc][to].update(bonus);
    (*(ss - 2)->cont)[pc][to].update(bonus);
    (*(ss - 4)->cont)[pc][to].update(bonus / 2);
}

void Worker::updateQuiet(const Position& pos, Stack* ss, Move m, int bonus) {
    const int pc = pos.board[m.from()];
    const bool ft = pos.threats & bit(m.from()), tt = pos.threats & bit(m.to());
    h->quiet[pos.stm][ft][tt][m.fromTo()].update(bonus);
    h->pawn[pos.pawnKey & 1023][pc][m.to()].update(bonus);
    updateCont(ss, pc, m.to(), bonus);
}

template <bool PV>
int Worker::qsearch(const Position& pos, Stack* ss, int alpha, int beta) {
    checkLimits();
    if (*stopFlag) return 0;
    if (PV) { pvLen[ply] = 0; seldepth = std::max(seldepth, ply); }
    if (isDraw(pos)) return VALUE_DRAW;
    if (ply >= MAX_PLY - 1) return pos.inCheck() ? 0 : evaluate(pos);

    const TTData tte = tt.probe(pos.key, ply);
    if (!PV && tte.bound &&
        (tte.bound == BOUND_EXACT || (tte.bound == BOUND_LOWER ? tte.score >= beta : tte.score <= alpha)))
        return tte.score;

    const bool inCheck = pos.inCheck();
    // Only captures are tried below, so a stalemate has to be looked for. It nearly always needs a side without pieces.
    if (!inCheck && !pos.hasNonPawns(pos.stm)) {
        MoveList l;
        pos.generate<GEN_ALL>(l);
        if (l.size == 0) return VALUE_DRAW;
    }
    int best = matedIn(ply), raw = VALUE_NONE, futility = -VALUE_INF;
    const int alpha0 = alpha;
    if (inCheck) {
        ss->staticEval = VALUE_NONE;
    } else {
        raw = tte.hit && tte.eval != VALUE_NONE ? tte.eval : evaluate(pos);
        best = ss->staticEval = correctedEval(raw, pos, ss);
        if (tte.bound && !isMateScore(tte.score) &&
            (tte.bound & (tte.score > best ? BOUND_LOWER : BOUND_UPPER)))
            best = tte.score;
        if (best >= beta) {
            if (!tte.hit) tt.store(pos.key, ply, NO_MOVE, best, raw, 0, BOUND_LOWER, false);
            return isMateScore(best) ? best : (best + beta) / 2;
        }
        alpha = std::max(alpha, best);
        futility = ss->staticEval + P.qsFutility;
    }

    MovePicker mp(pos, *h, ss, inCheck || tte.move.isNoisy() ? tte.move : NO_MOVE, NO_MOVE, -40);
    mp.skipQuiets = !inCheck;
    Move bestMove;
    Position next;
    while (Move m = mp.next()) {
        if (best > -VALUE_MATE_IN_MAX) {
            if (inCheck) {
                mp.skipQuiets = true;
                if (!m.isNoisy()) continue;
            } else {
                if (futility <= alpha && !m.isPromo() && !pos.seeGE(m, 1)) {
                    best = std::max(best, futility);
                    continue;
                }
                if (!pos.seeGE(m, -30)) continue;
            }
        }
        makeMove(pos, next, ss, m);
        const int score = -qsearch<PV>(next, ss + 1, -beta, -alpha);
        unmake();
        if (*stopFlag) return 0;
        if (score > best) {
            best = score;
            if (score > alpha) {
                alpha = score;
                bestMove = m;
                if (PV) {
                    pvTable[ply][0] = m;
                    std::copy_n(pvTable[ply + 1], pvLen[ply + 1], pvTable[ply] + 1);
                    pvLen[ply] = pvLen[ply + 1] + 1;
                }
                if (score >= beta) break;
            }
        }
    }
    if (best >= beta && !isMateScore(best)) best = (best + beta) / 2;
    const int bound = best >= beta ? BOUND_LOWER : PV && best > alpha0 ? BOUND_EXACT : BOUND_UPPER;
    tt.store(pos.key, ply, bestMove, best, raw, 0, bound, tte.pv);
    return best;
}

template <bool PV>
int Worker::search(const Position& pos, Stack* ss, int alpha, int beta, int depth, bool cutNode) {
    if (depth <= 0) return qsearch<PV>(pos, ss, alpha, beta);
    const bool isRoot = PV && ply == 0;
    checkLimits();
    if (*stopFlag) return 0;
    if (PV) { pvLen[ply] = 0; seldepth = std::max(seldepth, ply); }
    depth = std::min(depth, MAX_PLY - 1);

    const bool inCheck = pos.inCheck();
    if (!isRoot) {
        if (isDraw(pos)) return VALUE_DRAW + 1 - int(nodes.load(std::memory_order_relaxed) & 2);
        if (ply >= MAX_PLY - 1) return inCheck ? 0 : evaluate(pos);
        alpha = std::max(alpha, matedIn(ply));
        beta = std::min(beta, mateIn(ply + 1));
        if (alpha >= beta) return alpha;
    }

    const Move excluded = ss->excluded;
    const TTData tte = excluded ? TTData{} : tt.probe(pos.key, ply);
    const Move ttMove = isRoot ? rootMoves[size_t(pvIdx)].move : tte.move;
    const bool ttPv = PV || tte.pv;
    if (!PV && !excluded && tte.bound && tte.depth >= depth && pos.rule50 < 90 &&
        (tte.bound == BOUND_EXACT || (tte.bound == BOUND_LOWER ? tte.score >= beta : tte.score <= alpha))) {
        if (ttMove && tte.score >= beta && !ttMove.isNoisy() && pos.isLegal(ttMove))
            updateQuiet(pos, ss, ttMove, histBonus(depth));
        return tte.score;
    }

    int raw = VALUE_NONE, eval = VALUE_NONE;
    bool improving = false;
    ss->cutoffs = 0;
    (ss + 1)->killer = NO_MOVE;
    ss->doubleExt = (ss - 1)->doubleExt;
    if (inCheck) {
        ss->staticEval = VALUE_NONE;
    } else if (excluded) {
        eval = ss->staticEval;
    } else {
        raw = tte.hit && tte.eval != VALUE_NONE ? tte.eval : evaluate(pos);
        eval = ss->staticEval = correctedEval(raw, pos, ss);
        if (!tte.hit) tt.store(pos.key, ply, NO_MOVE, VALUE_NONE, raw, 0, BOUND_NONE, ttPv);
        if (tte.bound && !isMateScore(tte.score) &&
            (tte.bound & (tte.score > eval ? BOUND_LOWER : BOUND_UPPER)))
            eval = tte.score;
        // The opponent's quiet move is judged by how much it changed the evaluation.
        if ((ss - 1)->move && !(ss - 1)->move.isNoisy() && (ss - 1)->staticEval != VALUE_NONE) {
            int b = std::clamp(-8 * ((ss - 1)->staticEval + ss->staticEval), -1200, 1200) + 200;
            (ss - 1)->quietHist->update(b / 2);
        }
    }
    if (!inCheck) {
        if ((ss - 2)->staticEval != VALUE_NONE) improving = ss->staticEval > (ss - 2)->staticEval;
        else if ((ss - 4)->staticEval != VALUE_NONE) improving = ss->staticEval > (ss - 4)->staticEval;
        else improving = true;
    }

    Position next;
    if (!PV && !inCheck && !excluded) {
        // Reverse futility
        if (depth <= 9 && eval >= beta && eval - P.rfpMargin * depth + P.rfpImproving * improving >= beta && !isMateScore(eval) &&
            beta > -VALUE_MATE_IN_MAX)
            return beta + (eval - beta) / 3;

        // Razoring
        if (depth <= 4 && eval + P.razorBase + P.razorMul * depth < alpha) {
            int s = qsearch<false>(pos, ss, alpha, alpha + 1);
            if (s <= alpha) return s;
        }

        // Null move
        if (eval >= beta && ss->staticEval >= beta - 20 * depth + P.nmpBase && (ss - 1)->move && ply >= nmpMinPly &&
            pos.hasNonPawns(pos.stm) && beta > -VALUE_MATE_IN_MAX && depth >= 2) {
            const int r = 4 + depth / 3 + std::min((eval - beta) / P.nmpDiv, 3);
            makeNull(pos, next, ss);
            int s = -search<false>(next, ss + 1, -beta, -beta + 1, depth - r, !cutNode);
            unmake();
            if (*stopFlag) return 0;
            if (s >= beta) {
                if (s >= VALUE_MATE_IN_MAX) s = beta;
                if (nmpMinPly || depth < 14) return s;
                nmpMinPly = ply + 3 * (depth - r) / 4;
                int v = search<false>(pos, ss, beta - 1, beta, depth - r, false);
                nmpMinPly = 0;
                if (v >= beta) return s;
            }
        }
    }

    // Internal iterative reduction
    if (depth >= 4 && !ttMove && !excluded && (PV || cutNode)) depth--;

    // ProbCut
    const int probBeta = beta + P.probMargin - 60 * improving;
    if (!PV && !inCheck && !excluded && depth >= 5 && !isMateScore(beta) &&
        !(tte.bound && tte.depth >= depth - 3 && tte.score < probBeta)) {
        MovePicker mp(pos, *h, ss, ttMove.isNoisy() ? ttMove : NO_MOVE, NO_MOVE, 0);
        mp.skipQuiets = true;
        while (Move m = mp.next()) {
            if (!pos.seeGE(m, probBeta - ss->staticEval)) continue;
            makeMove(pos, next, ss, m);
            int s = -qsearch<false>(next, ss + 1, -probBeta, -probBeta + 1);
            if (s >= probBeta && depth > 5)
                s = -search<false>(next, ss + 1, -probBeta, -probBeta + 1, depth - 4, !cutNode);
            unmake();
            if (*stopFlag) return 0;
            if (s >= probBeta) {
                tt.store(pos.key, ply, m, s, raw, depth - 3, BOUND_LOWER, ttPv);
                return isMateScore(s) ? s : s - (probBeta - beta);
            }
        }
    }

    MovePicker mp(pos, *h, ss, ttMove, ss->killer, 0);
    int best = -VALUE_INF, count = 0;
    Move bestMove, quiets[64], noisies[32];
    int nQuiets = 0, nNoisies = 0;
    const bool ttNoisy = ttMove.isNoisy();

    while (Move m = mp.next()) {
        if (m == excluded) continue;
        if (isRoot && std::find_if(rootMoves.begin() + pvIdx, rootMoves.end(),
                                   [&](const RootMove& r) { return r.move == m; }) == rootMoves.end())
            continue;
        count++;
        const bool quiet = !m.isNoisy();
        const int pc = pos.board[m.from()], to = m.to();
        int hist;
        if (quiet) {
            const bool ft = pos.threats & bit(m.from()), tt2 = pos.threats & bit(to);
            hist = 2 * h->quiet[pos.stm][ft][tt2][m.fromTo()] + (*(ss - 1)->cont)[pc][to] +
                   (*(ss - 2)->cont)[pc][to] + h->pawn[pos.pawnKey & 1023][pc][to];
        } else {
            hist = 2 * h->capture[pc][to][pos.capturedType(m)];
        }
        int r = lmrTable[quiet][std::min(depth, 63)][std::min(count, 63)];

        // Shallow pruning
        if (!isRoot && best > -VALUE_MATE_IN_MAX && pos.hasNonPawns(pos.stm)) {
            const int lmrDepth = std::max(0, depth - (r - hist / 8) / 1024);
            if (quiet) {
                if (count >= (4 + depth * depth) / (2 - improving)) mp.skipQuiets = true;
                if (!inCheck && lmrDepth <= 8 && ss->staticEval + P.futBase + P.futMul * lmrDepth <= alpha) {
                    mp.skipQuiets = true;
                    continue;
                }
                if (lmrDepth <= 5 && hist < -P.histPrune * depth) continue;
                if (lmrDepth <= 9 && !pos.seeGE(m, -P.seeQuiet * lmrDepth * lmrDepth)) continue;
            } else {
                if (!inCheck && lmrDepth <= 6 && ss->staticEval + P.capFutBase + P.capFutMul * lmrDepth + SeeValue[pos.capturedType(m)] <= alpha && !m.isPromo())
                    continue;
                if (depth <= 9 && !pos.seeGE(m, -P.seeNoisy * depth - hist / 64)) continue;
            }
        }

        // Singular extensions
        int ext = 0;
        if (!isRoot && ply < 2 * rootDepth && m == ttMove && !excluded && depth >= 7 && tte.depth >= depth - 3 &&
            (tte.bound & BOUND_LOWER) && !isMateScore(tte.score)) {
            const int sBeta = tte.score - (depth + (ttPv && !PV) * depth) * P.singMargin / 64;
            ss->excluded = m;
            const int s = search<false>(pos, ss, sBeta - 1, sBeta, (depth - 1) / 2, cutNode);
            ss->excluded = NO_MOVE;
            if (*stopFlag) return 0;
            if (s < sBeta) {
                ext = 1;
                if (!PV && s < sBeta - P.singDouble && ss->doubleExt < 10) {
                    ext = 2 + (quiet && s < sBeta - 90);
                    ss->doubleExt++;
                }
            } else if (s >= beta && !isMateScore(s)) {
                return s;  // multi-cut
            } else if (tte.score >= beta) {
                ext = -2 - !PV;
            } else if (cutNode) {
                ext = -2;
            }
        }

        const u64 nodesBefore = nodes.load(std::memory_order_relaxed);
        makeMove(pos, next, ss, m);
        const bool givesCheck = next.inCheck();
        int newDepth = depth - 1 + ext;
        int score = 0;
        if (depth >= 2 && count > 1 + PV + isRoot) {
            if (ttPv) r -= P.lmrTtPv + P.lmrPv * PV;
            if (cutNode) r += P.lmrCut;
            if (!improving) r += P.lmrImproving;
            if (ttNoisy) r += P.lmrTtNoisy;
            if (givesCheck) r -= P.lmrCheck;
            if (m == ss->killer) r -= P.lmrKiller;
            if ((ss + 1)->cutoffs > 3) r += P.lmrCutoffs;
            if (!inCheck && std::abs(ss->staticEval - raw) > 60 && raw != VALUE_NONE) r -= 500;
            r -= hist * (quiet ? P.lmrHistQ : P.lmrHistN) / 1024;
            const int d = std::clamp(newDepth - r / 1024, 1, newDepth + (PV || cutNode));
            score = -search<false>(next, ss + 1, -alpha - 1, -alpha, d, true);
            if (score > alpha && d < newDepth) {
                newDepth += score > best + P.deeperBase + 2 * newDepth;
                newDepth -= score < best + 8;
                if (d < newDepth) score = -search<false>(next, ss + 1, -alpha - 1, -alpha, newDepth, !cutNode);
                if (quiet) updateCont(ss, pc, to, score <= alpha ? -histMalus(newDepth) : score >= beta ? histBonus(newDepth) : 0);
            }
        } else if (!PV || count > 1) {
            score = -search<false>(next, ss + 1, -alpha - 1, -alpha, newDepth, !cutNode);
        }
        if (PV && (count == 1 || score > alpha)) score = -search<true>(next, ss + 1, -beta, -alpha, newDepth, false);
        unmake();
        if (*stopFlag) return 0;

        if (isRoot) {
            RootMove& rm = *std::find_if(rootMoves.begin(), rootMoves.end(), [&](const RootMove& x) { return x.move == m; });
            rm.nodes += nodes.load(std::memory_order_relaxed) - nodesBefore;
            if (count == 1 || score > alpha) {
                rm.score = score;
                rm.seldepth = seldepth;
                rm.pv.assign(1, m);
                rm.pv.insert(rm.pv.end(), pvTable[1], pvTable[1] + pvLen[1]);
            } else {
                rm.score = -VALUE_INF;
            }
        }

        if (score > best) {
            best = score;
            if (score > alpha) {
                bestMove = m;
                if (PV && !isRoot) {
                    pvTable[ply][0] = m;
                    std::copy_n(pvTable[ply + 1], pvLen[ply + 1], pvTable[ply] + 1);
                    pvLen[ply] = pvLen[ply + 1] + 1;
                }
                if (score >= beta) {
                    ss->cutoffs++;
                    break;
                }
                alpha = score;
                if (depth > 2 && depth < 12 && !isMateScore(score)) depth--;
            }
        }
        if (m != bestMove) {
            if (quiet && nQuiets < 64) quiets[nQuiets++] = m;
            else if (!quiet && nNoisies < 32) noisies[nNoisies++] = m;
        }
    }

    if (count == 0) return excluded ? alpha : inCheck ? matedIn(ply) : VALUE_DRAW;

    if (bestMove) {
        const int d = depth + (best > beta + 60), bonus = histBonus(d), malus = histMalus(d);
        if (!bestMove.isNoisy()) {
            ss->killer = bestMove;
            updateQuiet(pos, ss, bestMove, bonus);
            for (int i = 0; i < nQuiets; i++) updateQuiet(pos, ss, quiets[i], -malus);
        } else {
            h->capture[pos.board[bestMove.from()]][bestMove.to()][pos.capturedType(bestMove)].update(bonus);
        }
        for (int i = 0; i < nNoisies; i++)
            h->capture[pos.board[noisies[i].from()]][noisies[i].to()][pos.capturedType(noisies[i])].update(-malus);
    } else if ((ss - 1)->move && !(ss - 1)->move.isNoisy() && ply > 0) {
        // Fail low: the opponent's last move was good.
        updateCont(ss - 1, (ss - 1)->piece, (ss - 1)->to, histBonus(depth) / 2);
    }

    if (best >= beta && !isMateScore(best) && !isMateScore(beta)) best = (best * depth + beta) / (depth + 1);

    if (!excluded) {
        const int bound = best >= beta ? BOUND_LOWER : PV && bestMove ? BOUND_EXACT : BOUND_UPPER;
        if (!isRoot || pvIdx == 0) tt.store(pos.key, ply, bestMove, best, raw, depth, bound, ttPv);
        if (!inCheck && !(bestMove && bestMove.isNoisy()) && !isMateScore(best) &&
            !(bound == BOUND_LOWER && best <= ss->staticEval) && !(bound == BOUND_UPPER && best >= ss->staticEval))
            updateCorrection(pos, ss, (best - ss->staticEval) * depth / 8);
    }
    return best;
}

void Worker::printInfo(int depth, int alpha, int beta, int idx) {
    const i64 ms = std::max<i64>(1, nowMs() - limits.start);
    u64 total = 0;
    if (pool) for (auto& w : *pool) total += w->nodes.load(std::memory_order_relaxed);
    else total = nodes;
    const RootMove& rm = rootMoves[size_t(idx)];
    std::string s = "info depth " + std::to_string(depth) + " seldepth " + std::to_string(rm.seldepth);
    s += " multipv " + std::to_string(idx + 1) + " score ";
    if (isMateScore(rm.score)) {
        int m = rm.score > 0 ? (VALUE_MATE - rm.score + 1) / 2 : -(VALUE_MATE + rm.score) / 2;
        s += "mate " + std::to_string(m);
    } else {
        s += "cp " + std::to_string(rm.score * 100 / WIN_HALF);
    }
    if (rm.score >= beta) s += " lowerbound";
    else if (rm.score <= alpha) s += " upperbound";
    s += " nodes " + std::to_string(total) + " nps " + std::to_string(total * 1000 / u64(ms));
    s += " hashfull " + std::to_string(tt.hashfull()) + " time " + std::to_string(ms) + " pv";
    for (Move m : rm.pv) s += ' ' + moveToUci(m);
    std::puts(s.c_str());
    std::fflush(stdout);
}

void Worker::think(const Limits& lim, std::atomic<bool>& stop, std::atomic<bool>* pondering) {
    limits = lim;
    stopFlag = &stop;
    ponderFlag = pondering;
    nodes = 0;
    ply = nmpMinPly = completedDepth = 0;
    keys.resize(rootKeyCount);
    acc.reset(root);

    static_assert(sizeof(Stack) < 128);
    Stack stack[MAX_PLY + 16];
    for (Stack& s : stack) {
        s = Stack{};
        s.staticEval = VALUE_NONE;
        s.piece = NO_PIECE;
        s.cont = &h->cont[NO_PIECE][0];
    }
    Stack* ss = stack + 8;

    rootMoves.clear();
    MoveList list;
    root.generate<GEN_ALL>(list);
    for (Move m : list)
        if (limits.searchMoves.empty() ||
            std::find(limits.searchMoves.begin(), limits.searchMoves.end(), m) != limits.searchMoves.end()) {
            RootMove rm;
            rm.move = m;
            rm.pv.assign(1, m);
            rootMoves.push_back(rm);
        }
    if (rootMoves.empty()) return;

    const int lines = std::min<int>(multiPV, int(rootMoves.size()));
    std::vector<RootMove> stable = rootMoves;
    std::vector<int> prevScore(size_t(lines), -VALUE_INF);
    Move lastBest;
    int stability = 0, avgScore = VALUE_NONE;
    bool failedLow = false;  // the best root move of the last window searched did not reach alpha

    for (rootDepth = 1; rootDepth <= limits.depth; rootDepth++) {
        for (pvIdx = 0; pvIdx < lines; pvIdx++) {
            seldepth = 0;
            int prev = prevScore[size_t(pvIdx)], delta = 12 + std::abs(prev) / 200, fails = 0;
            int alpha = -VALUE_INF, beta = VALUE_INF;
            if (rootDepth >= 4) {
                alpha = std::max(prev - delta, -VALUE_INF);
                beta = std::min(prev + delta, VALUE_INF);
            }
            while (true) {
                for (size_t i = size_t(pvIdx); i < rootMoves.size(); i++) rootMoves[i].score = -VALUE_INF;
                const int s = search<true>(root, ss, alpha, beta, std::max(1, rootDepth - fails), false);
                std::stable_sort(rootMoves.begin() + pvIdx, rootMoves.end(),
                                 [](const RootMove& a, const RootMove& b) { return a.score > b.score; });
                failedLow = rootMoves[size_t(pvIdx)].score <= alpha;
                if (stop) break;
                // Labelled with the window that was searched, before it is widened.
                if ((s <= alpha || s >= beta) && verbose && nowMs() - limits.start > 3000) printInfo(rootDepth, alpha, beta, pvIdx);
                if (s <= alpha) {
                    beta = (alpha + beta) / 2;
                    alpha = std::max(s - delta, -VALUE_INF);
                    fails = 0;
                } else if (s >= beta) {
                    beta = std::min(s + delta, VALUE_INF);
                    fails = std::min(fails + 1, 3);
                } else {
                    break;
                }
                delta += delta / 2;
                if (delta > 600) { alpha = -VALUE_INF; beta = VALUE_INF; }
            }
            if (stop) break;
            prevScore[size_t(pvIdx)] = rootMoves[size_t(pvIdx)].score;
        }
        if (stop) {
            // An unfinished iteration counts only if it already found a better move.
            if (completedDepth > 0 && (pvIdx > 0 || failedLow || rootMoves[0].move == stable[0].move))
                rootMoves = stable;
            else if (verbose && rootMoves[0].score != -VALUE_INF)
                printInfo(rootDepth, -VALUE_INF, VALUE_INF, 0);  // the move played is the one last shown
            break;
        }
        std::stable_sort(rootMoves.begin(), rootMoves.begin() + lines,
                         [](const RootMove& a, const RootMove& b) { return a.score > b.score; });
        stable = rootMoves;
        completedDepth = rootDepth;
        if (verbose) for (int i = 0; i < lines; i++) printInfo(rootDepth, -VALUE_INF, VALUE_INF, i);
        if (id != 0) continue;

        const RootMove& rm = rootMoves[0];
        stability = rm.move == lastBest ? std::min(stability + 1, 10) : 0;
        lastBest = rm.move;
        if (avgScore == VALUE_NONE) avgScore = rm.score;
        if (limits.softNodes && nodes >= limits.softNodes) { stop = true; break; }
        if (limits.softMs && !(ponderFlag && *ponderFlag)) {
            double scale = 1.0;
            if (limits.adaptive) {
                if (rootMoves.size() == 1) scale = 0.1;
                const double frac = double(rm.nodes) / double(std::max<u64>(1, nodes));
                scale *= 2.2 - 1.6 * frac;
                scale *= 1.35 - 0.065 * stability;
                scale *= std::clamp(1.0 + (avgScore - rm.score) * 0.01, 0.75, 1.6);
            }
            if (double(nowMs() - limits.start) >= double(limits.softMs) * scale) { stop = true; break; }
        }
        avgScore = (avgScore + rm.score) / 2;
    }
}
