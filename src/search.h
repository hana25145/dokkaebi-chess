#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <vector>
#include "nnue.h"
#include "params.h"
#include "tt.h"

inline i64 nowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

struct Limits {
    i64 start = 0;
    i64 softMs = 0, hardMs = 0;  // 0 = unlimited
    u64 softNodes = 0, hardNodes = 0;
    int depth = MAX_PLY - 8;
    bool adaptive = false;       // scale the soft limit with search stability
    std::vector<Move> searchMoves;
};

template <int Max>
struct HistoryEntry {
    i16 v = 0;
    void update(int bonus) { v = i16(v + bonus - v * std::abs(bonus) / Max); }
    operator int() const { return v; }
};
constexpr int HIST_MAX = 16384;
constexpr int CORR_MAX = 1024;
constexpr int CORR_SIZE = 16384;
using Hist = HistoryEntry<HIST_MAX>;
using Corr = HistoryEntry<CORR_MAX>;
using PieceToHist = Hist[12][64];

struct Histories {
    Hist quiet[2][2][2][4096];   // stm, from attacked, to attacked, from-to
    Hist capture[12][64][7];     // piece, to, captured type
    Hist pawn[1024][12][64];     // pawn structure, piece, to
    PieceToHist cont[13][64];    // previous piece/to -> piece/to
    Corr corrPawn[2][CORR_SIZE];
    Corr corrNonPawn[2][2][CORR_SIZE];
    Corr corrCont[13][64][13][64];
};

struct Stack {
    Move move, excluded, killer;
    int staticEval;
    int piece, to;
    int cutoffs;
    int doubleExt;
    PieceToHist* cont;
    Hist* quietHist;
};

struct RootMove {
    Move move;
    int score = -VALUE_INF;
    int seldepth = 0;
    u64 nodes = 0;
    std::vector<Move> pv;
};

class Worker {
public:
    Worker(TranspositionTable& t, int threadId = 0) : tt(t), id(threadId), h(new Histories()) { setParams({}); }
    void setParams(const SearchParams& sp);
    void clear() { std::memset(static_cast<void*>(h.get()), 0, sizeof(Histories)); }
    void setPosition(const Position& p, const std::vector<u64>& gameKeys);
    // Iterative deepening. `stop` is shared by all workers.
    void think(const Limits& lim, std::atomic<bool>& stop, std::atomic<bool>* pondering = nullptr);

    std::atomic<u64> nodes{0};
    std::vector<RootMove> rootMoves;
    int completedDepth = 0;
    bool verbose = false;
    int multiPV = 1;
    std::vector<std::unique_ptr<Worker>>* pool = nullptr;

private:
    friend class MovePicker;
    template <bool PV> int search(const Position& pos, Stack* ss, int alpha, int beta, int depth, bool cutNode);
    template <bool PV> int qsearch(const Position& pos, Stack* ss, int alpha, int beta);
    int evaluate(const Position& pos);
    int correction(const Position& pos, const Stack* ss) const;
    int correctedEval(int raw, const Position& pos, const Stack* ss) const;
    void updateCorrection(const Position& pos, Stack* ss, int bonus);
    void updateQuiet(const Position& pos, Stack* ss, Move m, int bonus);
    void updateCont(Stack* ss, int pc, int to, int bonus);
    bool isDraw(const Position& pos) const;
    void makeMove(const Position& pos, Position& next, Stack* ss, Move m);
    void makeNull(const Position& pos, Position& next, Stack* ss);
    void unmake() { ply--; keys.pop_back(); acc.pop(); }
    void checkLimits();
    void printInfo(int depth, int alpha, int beta, int pvIdx);

    int histBonus(int d) const { return std::min(P.bonusMul * d - 90, P.bonusMax); }
    int histMalus(int d) const { return std::min(P.malusMul * d - 90, P.malusMax); }

    SearchParams P;
    int lmrTable[2][64][64];  // [quiet][depth][move number], in 1/1024 plies
    TranspositionTable& tt;
    int id;
    std::unique_ptr<Histories> h;
    nnue::AccumulatorStack acc;
    Position root;
    std::vector<u64> keys;  // game history followed by the current line
    size_t rootKeyCount = 0;
    int ply = 0, seldepth = 0, rootDepth = 0, pvIdx = 0, nmpMinPly = 0;
    Limits limits;
    std::atomic<bool>* stopFlag = nullptr;
    std::atomic<bool>* ponderFlag = nullptr;
    Move pvTable[MAX_PLY + 4][MAX_PLY + 4];
    int pvLen[MAX_PLY + 4];
};
