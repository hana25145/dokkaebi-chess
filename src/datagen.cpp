#include "datagen.h"
#include <cstdio>
#include <mutex>
#include "search.h"
#include "thread.h"

static TrainRecord pack(const Position& p, int whiteScore) {
    TrainRecord r{};
    r.occ = p.occ();
    int i = 0;
    for (Bitboard b = r.occ; b; i++) r.pieces[i / 2] |= u8(p.board[popLsb(b)] << (4 * (i & 1)));
    r.score = i16(whiteScore);
    r.stm = u8(p.stm);
    return r;
}

// Attacks on the king ring by the enemy, weighted by piece.
static int kingDanger(const Position& p, int c) {
    const Bitboard ring = pieceAttacks(KING, p.kingSq(c), 0) | bit(p.kingSq(c));
    int n = 0;
    for (int pt = KNIGHT; pt <= QUEEN; pt++)
        for (Bitboard b = p.pieces(~c, pt); b;) {
            const int hits = popcount(pieceAttacks(pt, popLsb(b), p.occ()) & ring);
            if (hits) n += (pt == QUEEN ? 2 : 1) + (hits > 2);
        }
    return n;
}

// A middlegame from earlier data in which a king is under attack. Castling rights are not stored, so none are set.
static bool attackStart(FILE* f, u64 count, Rng& rng, Position& pos) {
    for (int tries = 0; tries < 3000; tries++) {
        TrainRecord r;
        if (fseeko(f, off_t(rng.next() % count * sizeof(r)), SEEK_SET) || std::fread(&r, sizeof(r), 1, f) != 1) return false;
        if (std::abs(r.score) > 200 || popcount(r.occ) < 18) continue;
        char board[64] = {};
        int i = 0;
        for (Bitboard b = r.occ; b; i++) board[popLsb(b)] = "PNBRQKpnbrqk"[(r.pieces[i / 2] >> (4 * (i & 1))) & 15];
        std::string fen;
        for (int rank = 7; rank >= 0; rank--) {
            for (int file = 0; file < 8; file++) {
                const char c = board[rank * 8 + file];
                if (c) fen += c;
                else if (!fen.empty() && fen.back() >= '1' && fen.back() <= '8') fen.back()++;
                else fen += '1';
            }
            if (rank) fen += '/';
        }
        pos.setFen(fen + (r.stm == WHITE ? " w" : " b") + " - - 0 1");
        if (pos.pieces(WHITE, QUEEN) && pos.pieces(BLACK, QUEEN) && std::max(kingDanger(pos, WHITE), kingDanger(pos, BLACK)) >= 5) return true;
    }
    return false;
}

static bool hasMoves(const Position& p) {
    MoveList l;
    p.generate<GEN_ALL>(l);
    return l.size > 0;
}

void runDatagen(const std::string& out, u64 positions, int nodeLimit, int threads, u64 seed, const std::string& seedFile) {
    FILE* f = std::fopen(out.c_str(), "ab");
    if (!f) { std::printf("cannot open %s\n", out.c_str()); return; }
    std::mutex mtx;
    std::atomic<u64> total{0}, games{0}, attacks{0};
    std::atomic<u64> results[3] = {};
    const i64 t0 = nowMs();

    auto work = [&](int tid) {
        Rng rng(seed * 1000003 + u64(tid));
        TranspositionTable tt(8);
        Worker w(tt);
        w.clear();
        std::vector<TrainRecord> game;
        FILE* sf = seedFile.empty() ? nullptr : std::fopen(seedFile.c_str(), "rb");
        u64 seedCount = 0;
        if (sf) { fseeko(sf, 0, SEEK_END); seedCount = u64(ftello(sf)) / sizeof(TrainRecord); }
        while (total < positions) {
            // Random opening, or two random moves from an attacking position in one game out of three
            Position pos;
            std::vector<u64> keys;
            const bool attack = seedCount && rng.next() % 3 == 0 && attackStart(sf, seedCount, rng, pos);
            if (!attack) pos.setFen(START_FEN);
            const int plies = attack ? 2 : 7 + int(rng.next() % 4);
            DirtyPieces dp;
            bool ok = true;
            for (int i = 0; i < plies && ok; i++) {
                MoveList l;
                pos.generate<GEN_ALL>(l);
                if (!l.size) { ok = false; break; }
                keys.push_back(pos.key);
                pos.doMove(l.moves[rng.next() % u64(l.size)], dp);
            }
            if (!ok || !hasMoves(pos)) continue;

            tt.clear();
            w.clear();
            game.clear();
            Limits lim;
            lim.softNodes = u64(nodeLimit);
            lim.hardNodes = u64(nodeLimit) * 8;
            int result = -1, winPlies = 0, drawPlies = 0;
            for (int ply = 0; result < 0; ply++) {
                if (!hasMoves(pos)) { result = !pos.inCheck() ? 1 : pos.stm == WHITE ? 0 : 2; break; }
                int reps = 0;
                for (int i = int(keys.size()) - 2; i >= 0 && i >= int(keys.size()) - pos.rule50; i -= 2) reps += keys[size_t(i)] == pos.key;
                if (reps >= 2 || pos.rule50 >= 100 || pos.insufficientMaterial() || ply > 400) { result = 1; break; }

                std::atomic<bool> stop{false};
                w.setPosition(pos, keys);
                tt.newSearch();
                w.think(lim, stop);
                const Move m = w.rootMoves[0].move;
                const int score = w.rootMoves[0].score, white = pos.stm == WHITE ? score : -score;
                if (ply == 0 && std::abs(score) > 350) break;  // unbalanced opening

                if (std::abs(score) >= 2000) {
                    if (++winPlies >= 4 || isMateScore(score)) { result = white > 0 ? 2 : 0; break; }
                } else winPlies = 0;
                if (ply > 80 && std::abs(score) <= 5) {
                    if (++drawPlies >= 12) { result = 1; break; }
                } else drawPlies = 0;

                if (!pos.inCheck() && !m.isNoisy() && !isMateScore(score)) game.push_back(pack(pos, white));
                keys.push_back(pos.key);
                pos.doMove(m, dp);
            }
            if (result < 0 || game.empty()) continue;
            for (auto& r : game) r.result = u8(result);
            std::lock_guard<std::mutex> g(mtx);
            std::fwrite(game.data(), sizeof(TrainRecord), game.size(), f);
            std::fflush(f);  // stopping the program at any time loses at most the running games
            total += game.size();
            attacks += attack;
            results[result]++;
            if (++games % 200 == 0) {
                std::printf("games %llu positions %llu  %.0f pos/s  W/D/L %llu/%llu/%llu  attack starts %llu\n", (unsigned long long)games.load(),
                            (unsigned long long)total.load(), 1000.0 * double(total) / double(nowMs() - t0 + 1),
                            (unsigned long long)results[2].load(), (unsigned long long)results[1].load(), (unsigned long long)results[0].load(), (unsigned long long)attacks.load());
                std::fflush(stdout);
            }
        }
        if (sf) std::fclose(sf);
    };
    {
        std::vector<BigThread> pool;
        for (int i = 0; i < threads; i++) pool.emplace_back([&, i] { work(i); });
    }
    std::fclose(f);
}
