#pragma once
#include <string>
#include "arch.h"
#include "position.h"

// Network: (768 x king buckets -> HL) x 2 perspectives -> 1, SCReLU, 8 output buckets.
// The board is mirrored horizontally so that the own king is always on files a-d.
namespace nnue {

constexpr int INPUTS = 768 * KING_BUCKETS;
constexpr int HL = HL_SIZE;
constexpr int OUT_BUCKETS = 8;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int SCALE = 400;

struct Network {
    alignas(64) i16 ftW[INPUTS][HL];
    alignas(64) i16 ftB[HL];
    alignas(64) i16 outW[OUT_BUCKETS][2 * HL];
    alignas(64) i16 outB[OUT_BUCKETS];
};
constexpr size_t NET_BYTES = sizeof(i16) * (INPUTS * HL + HL + OUT_BUCKETS * 2 * HL + OUT_BUCKETS);

// King state of a perspective: bucket * 2 + mirrored. A change forces a refresh.
inline int kingState(int persp, int ksq) {
    if (persp == BLACK) ksq ^= 56;
    return kingBucket(ksq) * 2 + kingMirror(ksq);
}
inline int featureIndex(int persp, int state, int pc, int sq) {
    int rel = (pc >= 6) != persp;
    return (state >> 1) * 768 + (rel * 6 + pc % 6) * 64 + (sq ^ (persp == BLACK ? 56 : 0) ^ (state & 1 ? 7 : 0));
}
inline int outputBucket(int pieceCount) { return (pieceCount - 2) / 4; }

struct Accumulator {
    alignas(64) i16 v[2][HL];
    bool computed[2];
    u8 king[2];
    DirtyPieces dirty;
};

class AccumulatorStack {
public:
    void reset(const Position& pos);
    DirtyPieces& push() { return stack[++top].dirty; }
    void pushDone(const Position& pos) {  // call after the move was made on `pos`
        Accumulator& a = stack[top];
        a.computed[0] = a.computed[1] = false;
        a.king[0] = u8(kingState(WHITE, pos.kingSq(WHITE)));
        a.king[1] = u8(kingState(BLACK, pos.kingSq(BLACK)));
    }
    void pop() { top--; }
    int evaluate(const Position& pos);

private:
    void update(const Position& pos, int persp);
    void refresh(const Position& pos, int persp);
    // Refresh cache: the last accumulator built for each king state, and the pieces it contains.
    struct Cached {
        alignas(64) i16 v[HL];
        Bitboard byType[6], byColor[2];
    };
    Cached cache[2][KING_BUCKETS * 2];
    Accumulator stack[MAX_PLY + 8];
    int top = 0;
};

bool init();  // loads the embedded network; false when none is embedded
bool loadFile(const std::string& path);
bool available();
}  // namespace nnue

int classicalEval(const Position& pos);  // bootstrap evaluation, used when no network is loaded
