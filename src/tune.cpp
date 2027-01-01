#include "tune.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mutex>
#include "search.h"
#include "thread.h"

namespace {
struct Spec { const char* name; int SearchParams::*field; double lo, hi, step; };
const Spec Specs[] = {
#define X(name, def, lo, hi, step) {#name, &SearchParams::name, lo, hi, step},
    SEARCH_PARAMS(X)
#undef X
};
constexpr int N = int(sizeof(Specs) / sizeof(Specs[0]));

// Returns the result from White's side: 1, 0 or -1.
int playGame(Worker* w[2], TranspositionTable* tts, const std::string& fen, u64 nodeLimit) {
    Position pos;
    pos.setFen(fen);
    std::vector<u64> keys;
    for (int i = 0; i < 2; i++) { tts[i].clear(); w[i]->clear(); }
    Limits lim;
    lim.softNodes = nodeLimit;
    lim.hardNodes = nodeLimit * 6;
    int win = 0, loss = 0, drawish = 0;
    DirtyPieces dp;
    for (int ply = 0; ply < 400; ply++) {
        MoveList l;
        pos.generate<GEN_ALL>(l);
        if (!l.size) return !pos.inCheck() ? 0 : pos.stm == WHITE ? -1 : 1;
        int reps = 0;
        for (int i = int(keys.size()) - 2; i >= 0 && i >= int(keys.size()) - pos.rule50; i -= 2) reps += keys[size_t(i)] == pos.key;
        if (reps >= 2 || pos.rule50 >= 100 || pos.insufficientMaterial()) return 0;
        std::atomic<bool> stop{false};
        Worker& me = *w[pos.stm];
        me.setPosition(pos, keys);
        tts[pos.stm].newSearch();
        me.think(lim, stop);
        const int s = pos.stm == WHITE ? me.rootMoves[0].score : -me.rootMoves[0].score;
        win = s > 700 ? win + 1 : 0;
        loss = s < -700 ? loss + 1 : 0;
        drawish = ply > 60 && std::abs(s) < 8 ? drawish + 1 : 0;
        if (win >= 4) return 1;
        if (loss >= 4) return -1;
        if (drawish >= 10) return 0;
        keys.push_back(pos.key);
        pos.doMove(me.rootMoves[0].move, dp);
    }
    return 0;
}
}  // namespace

void runTune(int iterations, int nodeLimit, int threads, const std::string& openings) {
    std::vector<std::string> book;
    std::ifstream in(openings);
    for (std::string l; std::getline(in, l);) if (!l.empty()) book.push_back(l);
    if (book.empty()) { std::puts("no openings"); return; }

    const SearchParams defaults;
    double theta[N];
    for (int i = 0; i < N; i++) theta[i] = defaults.*Specs[i].field;
    std::mutex mtx;
    int started = 0, done = 0;
    double sum = 0;
    const double A = iterations * 0.1;
    auto print = [&] {
        std::printf("iteration %d avg %.4f\n", done, sum / std::max(done, 1));
        for (int i = 0; i < N; i++) std::printf("  %-14s %6d -> %ld\n", Specs[i].name, defaults.*Specs[i].field, std::lround(theta[i]));
        std::fflush(stdout);
    };
    auto work = [&](int tid) {
        Rng rng(u64(nowMs()) * 31 + u64(tid));
        TranspositionTable tts[2] = {TranspositionTable(8), TranspositionTable(8)};
        auto a = std::make_unique<Worker>(tts[0]), b = std::make_unique<Worker>(tts[1]);
        auto a2 = std::make_unique<Worker>(tts[1]), b2 = std::make_unique<Worker>(tts[0]);
        for (;;) {
            SearchParams plus, minus;
            double delta[N], c[N], ak;
            {
                std::lock_guard<std::mutex> g(mtx);
                if (started >= iterations) return;
                const double k = ++started;
                ak = std::pow((iterations + A) / (k + A), 0.602);
                const double ck = std::pow(double(iterations) / k, 0.101);
                for (int i = 0; i < N; i++) {
                    const Spec& s = Specs[i];
                    delta[i] = rng.next() & 1 ? 1 : -1;
                    c[i] = s.step * ck;
                    auto val = [&](double d) {
                        double v = std::clamp(theta[i] + d, s.lo, s.hi);
                        return int(std::floor(v + double(rng.next() >> 11) / double(1ULL << 53)));  // stochastic rounding
                    };
                    plus.*s.field = val(delta[i] * c[i]);
                    minus.*s.field = val(-delta[i] * c[i]);
                }
            }
            a->setParams(plus); b->setParams(minus);
            a2->setParams(plus); b2->setParams(minus);
            const std::string& fen = book[rng.next() % book.size()];
            Worker* g1[2] = {a.get(), b.get()};
            Worker* g2[2] = {b2.get(), a2.get()};
            const double r = playGame(g1, tts, fen, u64(nodeLimit)) - playGame(g2, tts, fen, u64(nodeLimit));  // -2 .. 2
            std::lock_guard<std::mutex> g(mtx);
            for (int i = 0; i < N; i++)  // final learning rate 0.002 in units of step^2
                theta[i] = std::clamp(theta[i] + 0.002 * ak * Specs[i].step * Specs[i].step * r * delta[i] / c[i] * 1.0, Specs[i].lo, Specs[i].hi);
            sum += r;
            if (++done % 1000 == 0) print();
        }
    };
    std::vector<BigThread> pool;
    for (int i = 0; i < threads; i++) pool.emplace_back([&, i] { work(i); });
    for (auto& t : pool) t.join();
    print();
}
