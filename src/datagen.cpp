#include "datagen.h"
#include <cmath>
#include <cstdio>
#include <ctime>
#include <chrono>
#include <mutex>
#include <thread>
#include "search.h"
#include "thread.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// Keeps Windows from slowing this program in the background, from pausing it when its window is clicked, and from
// going to sleep while data is made.
static void stayAwake() {
#ifdef _WIN32
    struct { ULONG version, control, state; } off = {1, 1, 0};  // PROCESS_POWER_THROTTLING_STATE: execution speed off
    using Set = BOOL(WINAPI*)(HANDLE, int, void*, DWORD);
    if (auto set = reinterpret_cast<Set>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleA("kernel32.dll"), "SetProcessInformation"))))
        set(GetCurrentProcess(), 4, &off, sizeof off);
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
    const HANDLE in = GetStdHandle(STD_INPUT_HANDLE);
    DWORD mode;
    if (GetConsoleMode(in, &mode)) SetConsoleMode(in, (mode & ~DWORD(ENABLE_QUICK_EDIT_MODE)) | ENABLE_EXTENDED_FLAGS);
#endif
}

// Processor time used by all threads so far, in ms.
static i64 cpuMs() {
#ifdef _WIN32
    FILETIME a, b, k, u;
    GetProcessTimes(GetCurrentProcess(), &a, &b, &k, &u);
    auto ms = [](FILETIME t) { return i64((u64(t.dwHighDateTime) << 32 | t.dwLowDateTime) / 10000); };
    return ms(k) + ms(u);
#else
    return i64(std::clock()) * 1000 / CLOCKS_PER_SEC;
#endif
}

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

// Castling rights and the move counters are not stored.
static void unpack(const TrainRecord& r, Position& pos) {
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
}

// A middlegame from earlier data in which a king is under attack. Castling rights are not stored, so none are set.
static bool attackStart(FILE* f, u64 count, Rng& rng, Position& pos) {
    for (int tries = 0; tries < 3000; tries++) {
        TrainRecord r;
        if (fseeko(f, off_t(rng.next() % count * sizeof(r)), SEEK_SET) || std::fread(&r, sizeof(r), 1, f) != 1) return false;
        if (std::abs(r.score) > 200 || popcount(r.occ) < 18) continue;
        unpack(r, pos);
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
    std::vector<TrainRecord> ready;  // finished games on their way to the file
    std::atomic<int> running{threads};
    std::atomic<u64> total{0}, games{0}, attacks{0};
    std::atomic<u64> results[3] = {};
    stayAwake();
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
            const int chosen = !attack && rng.next() % 2 ? 6 + int(rng.next() % 5) : 0;
            const int plies = attack ? 2 : chosen ? 2 + int(rng.next() % 2) : 7 + int(rng.next() % 4);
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
            // Purely random openings look like nothing that is played. In half of the games from the start position the
            // engine goes on by itself, taking one of its better moves at random.
            for (int i = 0; i < chosen && hasMoves(pos); i++) {
                std::atomic<bool> stop{false};
                Limits few;
                few.softNodes = 400;
                few.hardNodes = 4000;
                w.setPosition(pos, keys);
                w.multiPV = 6;
                tt.newSearch();
                w.think(few, stop);
                const auto& rm = w.rootMoves;
                const size_t n = std::min<size_t>(6, rm.size());
                double weight[6], sum = 0;
                for (size_t k = 0; k < n; k++) sum += weight[k] = std::exp(std::max(rm[k].score - rm[0].score, -2000) / 40.0);
                double x = double(rng.next() >> 11) / double(1ULL << 53) * sum;
                size_t k = 0;
                while (k + 1 < n && (x -= weight[k]) > 0) k++;
                keys.push_back(pos.key);
                pos.doMove(rm[k].move, dp);
            }
            w.multiPV = 1;
            if (!hasMoves(pos)) continue;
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
            ready.insert(ready.end(), game.begin(), game.end());
            total += game.size();
            attacks += attack;
            results[result]++;
            games++;
        }
        if (sf) std::fclose(sf);
        running--;
    };
    {
        std::vector<BigThread> pool;
        for (int i = 0; i < threads; i++) pool.emplace_back([&, i] { work(i); });
        // Only this thread touches the file and the screen, so the searching threads never wait for either.
        // Stopping the program at any time loses the running games and the last second.
        i64 shownMs = t0, shownCpu = cpuMs();
        u64 shown = 0;
        std::vector<TrainRecord> out;
        for (bool last = false; !last;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(running ? 1000 : 0));
            last = !running;
            out.clear();
            { std::lock_guard<std::mutex> g(mtx); out.swap(ready); }
            if (!out.empty()) { std::fwrite(out.data(), sizeof(TrainRecord), out.size(), f); std::fflush(f); }
            const i64 ms = nowMs();
            if (ms - shownMs < 10000 && !last) continue;
            const i64 cpu = cpuMs();
            const u64 n = total;
            std::printf("games %llu positions %llu  %.0f pos/s (now %.0f, cpu %.1f of %d)  W/D/L %llu/%llu/%llu  attack starts %llu\n", (unsigned long long)games.load(),
                        (unsigned long long)n, 1000.0 * double(n) / double(ms - t0 + 1), 1000.0 * double(n - shown) / double(ms - shownMs + 1),
                        double(cpu - shownCpu) / double(ms - shownMs + 1), threads, (unsigned long long)results[2].load(),
                        (unsigned long long)results[1].load(), (unsigned long long)results[0].load(), (unsigned long long)attacks.load());
            std::fflush(stdout);
            shownMs = ms; shownCpu = cpu; shown = n;
        }
    }
    std::fclose(f);
}

// Gives stored positions new scores from the current engine and keeps the game results. Drops what the generator
// would not have kept: positions whose best move is now a capture, promotion or mate.
void runRescore(const std::string& in, const std::string& out, int nodeLimit, int threads, u64 first, u64 count) {
    FILE* f = std::fopen(in.c_str(), "rb");
    FILE* o = std::fopen(out.c_str(), "wb");
    if (!f || !o) { std::puts("cannot open the files"); return; }
    fseeko(f, 0, SEEK_END);
    const u64 all = u64(ftello(f)) / sizeof(TrainRecord), end = std::min(all, count ? first + count : all);
    std::mutex mtx;
    u64 next = first, done = 0, kept = 0, chunks = 0;
    const i64 t0 = nowMs();
    auto work = [&] {
        TranspositionTable tt(8);
        Worker w(tt);
        Limits lim;
        lim.softNodes = u64(nodeLimit);
        lim.hardNodes = u64(nodeLimit) * 8;
        std::vector<TrainRecord> v, r;
        for (;;) {
            {
                std::lock_guard<std::mutex> g(mtx);
                if (next >= end) return;
                v.resize(size_t(std::min<u64>(4096, end - next)));
                fseeko(f, off_t(next * sizeof(TrainRecord)), SEEK_SET);
                if (std::fread(v.data(), sizeof(TrainRecord), v.size(), f) != v.size()) { next = end; return; }
                next += v.size();
            }
            r.clear();
            tt.clear();
            w.clear();
            for (TrainRecord t : v) {
                Position pos;
                unpack(t, pos);
                if (!hasMoves(pos) || pos.insufficientMaterial()) continue;
                std::atomic<bool> stop{false};
                w.setPosition(pos, {});
                tt.newSearch();
                w.think(lim, stop);
                const int score = w.rootMoves[0].score;
                if (pos.inCheck() || w.rootMoves[0].move.isNoisy() || isMateScore(score)) continue;
                t.score = pack(pos, pos.stm == WHITE ? score : -score).score;
                r.push_back(t);
            }
            std::lock_guard<std::mutex> g(mtx);
            std::fwrite(r.data(), sizeof(TrainRecord), r.size(), o);
            done += v.size();
            kept += r.size();
            if (++chunks % 50 == 0 || done == end - first) {
                std::printf("positions %llu/%llu kept %llu  %.0f pos/s\n", (unsigned long long)done, (unsigned long long)(end - first),
                            (unsigned long long)kept, 1000.0 * double(done) / double(nowMs() - t0 + 1));
                std::fflush(stdout);
            }
        }
    };
    {
        std::vector<BigThread> pool;
        for (int i = 0; i < threads; i++) pool.emplace_back(work);
    }
    std::fclose(f);
    std::fclose(o);
}
