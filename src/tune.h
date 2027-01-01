#pragma once
#include <string>
// SPSA tuning of SearchParams with fixed-node self-play.
void runTune(int iterations, int nodes, int threads, const std::string& openings);
