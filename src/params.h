#pragma once

// Search constants: name, default, min, max, SPSA step. Tuned by self-play (see src/tune.cpp).
#define SEARCH_PARAMS(X) \
    X(lmrBaseQ, 844, 200, 1800, 80) \
    X(lmrDivQ, 227, 120, 350, 12) \
    X(lmrBaseN, 94, -400, 900, 80) \
    X(lmrDivN, 332, 180, 500, 20) \
    X(lmrTtPv, 1103, 200, 2200, 120) \
    X(lmrPv, 553, 0, 1600, 120) \
    X(lmrCut, 1656, 500, 3200, 160) \
    X(lmrImproving, 710, 0, 1800, 120) \
    X(lmrTtNoisy, 740, 0, 1800, 120) \
    X(lmrCheck, 718, 0, 1800, 120) \
    X(lmrKiller, 1041, 0, 2200, 120) \
    X(lmrCutoffs, 737, 0, 1800, 120) \
    X(lmrHistQ, 73, 30, 180, 8) \
    X(lmrHistN, 98, 30, 220, 10) \
    X(deeperBase, 41, 10, 110, 6) \
    X(rfpMargin, 83, 35, 130, 6) \
    X(rfpImproving, 63, 20, 140, 8) \
    X(razorBase, 231, 60, 450, 25) \
    X(razorMul, 204, 80, 400, 20) \
    X(nmpBase, 169, 20, 350, 20) \
    X(nmpDiv, 176, 80, 350, 16) \
    X(probMargin, 193, 90, 350, 16) \
    X(futBase, 116, 20, 260, 14) \
    X(futMul, 93, 40, 180, 8) \
    X(histPrune, 5237, 1500, 9000, 400) \
    X(seeQuiet, 22, 8, 60, 3) \
    X(seeNoisy, 87, 30, 180, 9) \
    X(capFutBase, 239, 80, 500, 25) \
    X(capFutMul, 203, 80, 400, 20) \
    X(singMargin, 83, 32, 220, 10) \
    X(singDouble, 14, 0, 50, 4) \
    X(qsFutility, 135, 40, 300, 14) \
    X(bonusMul, 192, 60, 400, 18) \
    X(bonusMax, 1789, 600, 3600, 160) \
    X(malusMul, 248, 60, 450, 20) \
    X(malusMax, 1416, 500, 3600, 160) \
    X(corrWeight, 69, 20, 140, 7)

struct SearchParams {
#define X(name, def, lo, hi, step) int name = def;
    SEARCH_PARAMS(X)
#undef X
};
