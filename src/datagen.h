#pragma once
#include <string>
#include "types.h"

// Training record, 32 bytes. Everything is stored from White's point of view.
struct TrainRecord {
    u64 occ;
    u8 pieces[16];  // one nibble per occupied square, lsb first
    i16 score;      // centipawns
    u8 result;      // 0 loss, 1 draw, 2 win
    u8 stm;
    u8 pad[4];
};
static_assert(sizeof(TrainRecord) == 32);

void runDatagen(const std::string& out, u64 positions, int nodes, int threads, u64 seed,
                const std::string& seedFile = "");
void runRescore(const std::string& in, const std::string& out, int nodes, int threads, u64 first = 0, u64 count = 0);
