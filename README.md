# Dokkaebi

Dokkaebi (도깨비, a goblin of Korean folklore) is a free UCI chess engine written from scratch in C++20.
Its NNUE evaluation is trained only on games the engine played against itself. No data, networks or code
from other engines are used. The network is built into the executable, so no extra files are needed.

[한국어 설명](README.ko.md)

## Strength

Dokkaebi is not on a public rating list yet. The numbers below are our own, from matches against Stockfish 16
limited to `UCI_Elo` 3190, at 10+0.1 with 1 thread and 16 MB hash.

| Version | Games | W-D-L | Elo difference (95%) |
|---|---|---|---|
| 1.6 | 800 | 446-207-147 | +136 ± 22 |
| 1.5 | 800 | 403-225-172 | +103 ± 21 |

Matches against other engines give quite different estimates at this short time control, so please treat any
single number with care.

## Build

```
make                    # optimised for this machine, creates ./dokkaebi
make ARCH=x86-64-v3     # for any CPU with AVX2
make test               # perft, move legality, hash keys, incremental network updates
./dokkaebi bench        # fixed-depth node count
```

A C++20 compiler is required: g++, or clang++ with `make CXX=clang++`.

## UCI options

`Hash`, `Threads`, `MultiPV`, `Move Overhead`, `Ponder`, `EvalFile`

## How it works

- **Board:** bitboards with magic or PEXT sliding attacks, copy-make, Zobrist keys.
- **Evaluation:** a (768 → 512) × 2 → 1 network with SCReLU, 8 output buckets, horizontal mirroring and
  incremental updates.
- **Search:** principal variation search with iterative deepening and aspiration windows; null move, reverse
  futility, razoring, ProbCut, late move reductions and pruning, SEE and history pruning, singular extensions
  and multi-cut; continuation, capture, pawn and correction histories; Lazy SMP.
- **Training:** data generation is part of the engine (`dokkaebi datagen`); the trainer is `tools/trainer.cpp`
  for CPUs and `tools/train_gpu.py` for NVIDIA cards.

## How it was made

Dokkaebi is developed with Claude Code, Anthropic's AI coding agent. The code was written by Claude under the
direction of hana25145, who also tests the engine.

## License

[MIT](LICENSE)
