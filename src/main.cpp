// Dokkaebi - UCI chess engine
#include <algorithm>
#include <cstdio>
#include <iostream>
#include <sstream>
#include "datagen.h"
#include "tune.h"
#include "search.h"
#include "thread.h"

static const char* VERSION = "1.8";

static u64 perft(const Position& pos, int depth) {
    MoveList l;
    pos.generate<GEN_ALL>(l);
    if (depth <= 1) return depth == 1 ? u64(l.size) : 1;
    u64 n = 0;
    DirtyPieces dp;
    for (Move m : l) {
        Position next = pos;
        next.doMove(m, dp);
        n += perft(next, depth - 1);
    }
    return n;
}

// Consistency check of isLegal() and incremental state against first principles.
static bool verify(const Position& pos, int depth) {
    MoveList l, a, b;
    pos.generate<GEN_ALL>(l);
    pos.generate<GEN_NOISY>(a);
    pos.generate<GEN_QUIET>(b);
    if (a.size + b.size != l.size) return false;
    int n = 0;
    for (u32 d = 1; d < 65536; d++) {
        bool legal = pos.isLegal(Move(u16(d)));
        n += legal;
        if (legal && std::find(l.begin(), l.end(), Move(u16(d))) == l.end()) {
            std::printf("isLegal mismatch %s %s flag %d\n", pos.fen().c_str(), moveToUci(Move(u16(d))).c_str(), Move(u16(d)).flag());
            return false;
        }
    }
    if (n != l.size) { std::printf("isLegal misses moves %s\n", pos.fen().c_str()); return false; }
    Position fresh;
    fresh.setFen(pos.fen());
    if (fresh.key != pos.key || fresh.pawnKey != pos.pawnKey || fresh.nonPawnKey[0] != pos.nonPawnKey[0] ||
        fresh.nonPawnKey[1] != pos.nonPawnKey[1] || fresh.threats != pos.threats) {
        std::printf("key mismatch %s\n", pos.fen().c_str());
        return false;
    }
    if (depth == 0) return true;
    DirtyPieces dp;
    for (Move m : l) {
        Position next = pos;
        next.doMove(m, dp);
        if (!verify(next, depth - 1)) return false;
    }
    return true;
}

// Incrementally updated accumulators must agree with a rebuild from scratch.
static bool verifyNnue() {
    if (!nnue::available()) return true;
    auto inc = std::make_unique<nnue::AccumulatorStack>(), fresh = std::make_unique<nnue::AccumulatorStack>();
    Rng rng(7);
    for (int game = 0; game < 2000; game++) {
        Position p;
        p.setFen(game & 1 ? START_FEN : "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        inc->reset(p);
        for (int ply = 0; ply < 120; ply++) {
            MoveList l;
            p.generate<GEN_ALL>(l);
            if (!l.size) break;
            p.doMove(l.moves[rng.next() % u64(l.size)], inc->push());
            inc->pushDone(p);
            if (rng.next() % 3) continue;  // exercise lazy updates over several plies
            fresh->reset(p);
            if (inc->evaluate(p) != fresh->evaluate(p)) { std::printf("nnue mismatch %s\n", p.fen().c_str()); return false; }
        }
    }
    return true;
}

static int runTests() {
    struct { const char* fen; int depth; u64 nodes; } cases[] = {
        {START_FEN, 6, 119060324},
        {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690},
        {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7, 178633661},
        {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292},
        {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194},
        {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551},
    };
    int fails = 0;
    for (auto& c : cases) {
        Position p;
        p.setFen(c.fen);
        i64 t = nowMs();
        u64 n = perft(p, c.depth);
        bool ok = n == c.nodes, ok2 = verify(p, 2);
        std::printf("perft %d %-10llu %s  verify %s  %lld ms\n", c.depth, (unsigned long long)n, ok ? "ok" : "FAIL", ok2 ? "ok" : "FAIL", (long long)(nowMs() - t));
        fails += !ok + !ok2;
    }
    const bool nn = verifyNnue();
    std::printf("nnue incremental update %s\n", nn ? "ok" : "FAIL");
    return fails + !nn;
}

static const char* BenchFens[] = {
    START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11",
    "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r2q1rk1/pp2bppp/2n1bn2/3p4/3P4/2N1BN2/PP2BPPP/R2Q1RK1 w - - 4 11",
    "2rq1rk1/pb1n1ppp/1p1bpn2/3p4/3P4/1PNBPN2/PB3PPP/2RQ1RK1 w - - 0 12",
    "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/5N1P/PPBN1PP1/R1BQR1K1 b - - 2 13",
    "8/8/1p1k1p2/p1p2P1p/P1P2K1P/1P6/8/8 w - - 0 40",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "3r2k1/5pp1/p3p2p/1p6/2n1P3/2N2P2/PP4PP/3R2K1 b - - 0 27",
    "6k1/5pp1/4p2p/3bP3/3P4/6P1/1r2BP1P/R5K1 b - - 3 33",
    "r1bq1r1k/1pp1n1pp/1p1p4/4p2Q/4Pp2/1BNP4/PPP2PPP/3R1RK1 w - - 2 14",
};

static void bench(int depth) {
    TranspositionTable tt(16);
    Worker w(tt);
    w.clear();
    u64 nodes = 0;
    i64 t = nowMs();
    for (const char* fen : BenchFens) {
        Position p;
        p.setFen(fen);
        w.setPosition(p, {});
        Limits l;
        l.depth = depth;
        std::atomic<bool> stop{false};
        tt.newSearch();
        w.think(l, stop);
        nodes += w.nodes;
    }
    t = std::max<i64>(1, nowMs() - t);
    std::printf("%llu nodes %llu nps\n", (unsigned long long)nodes, (unsigned long long)(nodes * 1000 / u64(t)));
}

class Uci {
public:
    Uci() : tt(16) { setThreads(1); pos.setFen(START_FEN); }
    ~Uci() { stopSearch(); }

    void loop() {
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream is(line);
            std::string cmd;
            is >> cmd;
            if (cmd == "uci") {
                std::printf("id name Dokkaebi %s\nid author Dokkaebi developers\n", VERSION);
                std::puts("option name Hash type spin default 16 min 1 max 65536");
                std::puts("option name Threads type spin default 1 min 1 max 256");
                std::puts("option name MultiPV type spin default 1 min 1 max 218");
                std::puts("option name Move Overhead type spin default 20 min 0 max 5000");
                std::puts("option name Ponder type check default false");
                std::puts("option name EvalFile type string default <embedded>");
                std::puts("uciok");
            } else if (cmd == "isready") {
                std::puts("readyok");
            } else if (cmd == "ucinewgame") {
                stopSearch();
                tt.clear(int(workers.size()));
                for (auto& w : workers) w->clear();
            } else if (cmd == "position") {
                stopSearch();
                position(is);
            } else if (cmd == "go") {
                stopSearch();
                go(is);
            } else if (cmd == "stop") {
                stopSearch();
            } else if (cmd == "ponderhit") {
                pondering = false;
            } else if (cmd == "setoption") {
                stopSearch();
                setOption(is);
            } else if (cmd == "quit") {
                break;
            } else if (cmd == "eval") {
                auto acc = std::make_unique<nnue::AccumulatorStack>();
                acc->reset(pos);
                if (nnue::available()) std::printf("nnue %d\n", acc->evaluate(pos));
                std::printf("classical %d\n", classicalEval(pos));
            } else if (cmd == "d") {
                std::printf("%s\nkey %016llx\n", pos.fen().c_str(), (unsigned long long)pos.key);
            } else if (cmd == "bench") {
                int d = 13;
                is >> d;
                bench(d);
            }
            std::fflush(stdout);
        }
    }

private:
    void setThreads(int n) {
        workers.clear();
        for (int i = 0; i < n; i++) {
            workers.push_back(std::make_unique<Worker>(tt, i));
            workers.back()->clear();
        }
        workers[0]->verbose = true;
        workers[0]->pool = &workers;
        workers[0]->multiPV = multiPV;
    }

    void position(std::istringstream& is) {
        std::string tok, fen;
        is >> tok;
        if (tok == "startpos") { fen = START_FEN; is >> tok; }
        else if (tok == "fen") while (is >> tok && tok != "moves") fen += tok + ' ';
        else return;
        Position p;
        p.setFen(fen);
        if (popcount(p.pieces(WHITE, KING)) != 1 || popcount(p.pieces(BLACK, KING)) != 1 ||
            popcount(p.occ()) > 32 || (p.byType[PAWN] & (RANK_1 | RANK_1 << 56)) || p.opponentInCheck()) {
            std::puts("info string invalid position");
            return;
        }
        pos = p;
        keys.clear();
        DirtyPieces dp;
        while (is >> tok) {
            Move m = pos.parseUci(tok);
            if (!m) { std::printf("info string illegal move %s\n", tok.c_str()); break; }
            keys.push_back(pos.key);
            pos.doMove(m, dp);
        }
    }

    void setOption(std::istringstream& is) {
        std::string tok, name, value;
        is >> tok;
        while (is >> tok && tok != "value") name += (name.empty() ? "" : " ") + tok;
        while (is >> tok) value += (value.empty() ? "" : " ") + tok;
        auto num = [&](int lo, int hi) { return std::clamp(std::atoi(value.c_str()), lo, hi); };
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (name == "hash") tt.resize(size_t(num(1, 65536)), int(workers.size()));
        else if (name == "threads") setThreads(num(1, 256));
        else if (name == "multipv") workers[0]->multiPV = multiPV = num(1, 218);
        else if (name == "move overhead") overhead = num(0, 5000);
        else if (name == "evalfile" && value != "<embedded>")
            std::printf("info string EvalFile %s\n", nnue::loadFile(value) ? "loaded" : "FAILED to load");
    }

    void go(std::istringstream& is) {
        Limits l;
        l.start = nowMs();
        i64 time[2] = {-1, -1}, inc[2] = {0, 0}, moveTime = 0;
        int mtg = 0;
        bool ponder = false, infinite = false;
        std::string tok;
        while (is >> tok) {
            if (tok == "wtime") is >> time[0];
            else if (tok == "btime") is >> time[1];
            else if (tok == "winc") is >> inc[0];
            else if (tok == "binc") is >> inc[1];
            else if (tok == "movestogo") is >> mtg;
            else if (tok == "movetime") is >> moveTime;
            else if (tok == "depth") { is >> l.depth; l.depth = std::clamp(l.depth, 1, MAX_PLY - 8); }
            else if (tok == "nodes") { is >> l.hardNodes; }
            else if (tok == "infinite") infinite = true;
            else if (tok == "ponder") ponder = true;
            else if (Move m = pos.parseUci(tok)) l.searchMoves.push_back(m);  // searchmoves
        }
        if (moveTime) {
            l.hardMs = l.softMs = std::max<i64>(1, moveTime - overhead);
        } else if (time[pos.stm] >= 0) {
            const double t = double(std::max<i64>(1, time[pos.stm] - overhead)), i = double(inc[pos.stm]);
            const double base = mtg ? t / std::min(mtg, 40) + 0.7 * i : t / 22 + 0.7 * i;
            const double cap = mtg == 1 ? 0.9 * t : 0.6 * t;
            l.softMs = std::max<i64>(1, i64(std::min(0.75 * base, cap)));
            l.hardMs = std::max<i64>(1, i64(std::min(4.0 * base, cap)));
            l.adaptive = true;
        }
        pondering = isPonder = ponder;
        stopFlag = false;
        holdBestMove = infinite || ponder;
        tt.newSearch();
        for (auto& w : workers) w->setPosition(pos, keys);
        mainThread = BigThread([this, l] {
            {
                std::vector<BigThread> helpers;
                for (size_t i = 1; i < workers.size(); i++)
                    helpers.emplace_back([this, l, i] { workers[i]->think(l, stopFlag, &pondering); });
                workers[0]->think(l, stopFlag, &pondering);
                // In "infinite" and "ponder" mode bestmove may only follow a stop or ponderhit.
                while (holdBestMove && !stopFlag && !(isPonder && !pondering))
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                stopFlag = true;
            }
            const auto& rm = workers[0]->rootMoves;
            if (rm.empty()) std::puts("bestmove 0000");
            else if (rm[0].pv.size() > 1) std::printf("bestmove %s ponder %s\n", moveToUci(rm[0].move).c_str(), moveToUci(rm[0].pv[1]).c_str());
            else std::printf("bestmove %s\n", moveToUci(rm[0].move).c_str());
            std::fflush(stdout);
        });
    }

    void stopSearch() {
        stopFlag = true;
        mainThread.join();
    }

    TranspositionTable tt;
    std::vector<std::unique_ptr<Worker>> workers;
    std::atomic<bool> stopFlag{false}, pondering{false}, isPonder{false};
    bool holdBestMove = false;
    BigThread mainThread;
    Position pos;
    std::vector<u64> keys;
    int overhead = 20, multiPV = 1;
};

int main(int argc, char** argv) {
    initBitboards();
    initZobrist();
    if (!nnue::init()) std::puts("info string no embedded network, using the bootstrap evaluation");
    std::string cmd = argc > 1 ? argv[1] : "";
    if (cmd == "bench") { bench(argc > 2 ? std::atoi(argv[2]) : 13); return 0; }
    if (cmd == "test") return runTests();
    if (cmd == "datagen") {
        if (argc < 7) { std::puts("usage: datagen <out> <positions> <nodes> <threads> <seed> [net|-] [attack start data]"); return 1; }
        if (argc > 7 && std::string(argv[7]) != "-" && !nnue::loadFile(argv[7])) { std::puts("cannot load network"); return 1; }
        runDatagen(argv[2], std::strtoull(argv[3], nullptr, 10), std::atoi(argv[4]), std::atoi(argv[5]), std::strtoull(argv[6], nullptr, 10), argc > 8 ? argv[8] : "");
        return 0;
    }
    if (cmd == "rescore") {
        if (argc < 6) { std::puts("usage: rescore <in> <out> <nodes> <threads> [first] [count]"); return 1; }
        runRescore(argv[2], argv[3], std::atoi(argv[4]), std::atoi(argv[5]), argc > 6 ? std::strtoull(argv[6], nullptr, 10) : 0, argc > 7 ? std::strtoull(argv[7], nullptr, 10) : 0);
        return 0;
    }
    if (cmd == "tune") {
        if (argc < 6) { std::puts("usage: tune <iterations> <nodes> <threads> <openings.epd>"); return 1; }
        runTune(std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), argv[5]);
        return 0;
    }
    Uci().loop();
    return 0;
}
