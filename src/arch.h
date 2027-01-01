#pragma once
// Network shape, shared by the engine and the trainer.
#ifndef HL_SIZE
#define HL_SIZE 512
#endif
#ifndef KING_BUCKETS
#define KING_BUCKETS 1
#endif

// `ksq` is the own king seen from its own side (rank 0 = back rank).
// The board is mirrored so that the king stands on files a-d.
constexpr bool kingMirror(int ksq) { return (ksq & 7) >= 4; }
constexpr int kingBucket(int ksq) {
    if (KING_BUCKETS == 1) return 0;
    const int f = kingMirror(ksq) ? 7 - (ksq & 7) : ksq & 7, r = ksq >> 3;
    return r == 0 ? (f <= 1 ? 0 : 1) : r == 1 ? 2 : 3;
}
