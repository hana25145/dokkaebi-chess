# Dokkaebi

Dokkaebi (도깨비, a goblin of Korean folklore) is a free UCI chess engine written from scratch in C++20.
Its NNUE evaluation is trained only on games the engine played against itself. No data, networks or code
from other engines are used. The network is built into the executable, so no extra files are needed.

[한국어 설명](README.ko.md)

## Strength

Dokkaebi is not on a public rating list yet. These are our own matches at 10+0.1 with 1 thread and 16 MB hash.
The estimates use the opponents' CCRL Blitz ratings, but our games are much shorter than CCRL's, so please treat
them with care.

| Match | Games | W-D-L | Elo difference (95%) | Estimate |
|---|---|---|---|---|
| 1.8 vs SimpleChess 3.7.0 (3624) | 400 | 80-188-132 | -45 ± 25 | 3579 |
| 1.7 vs SimpleChess 3.7.0 (3624) | 298 | 50-145-103 | -62 ± 28 | 3562 |
| 1.6 vs SimpleChess 3.7.0 (3624) | 400 | 49-188-163 | -102 ± 26 | 3522 |
| 1.6 vs Stormphrax 3.0.0 (3487) | 400 | 150-221-29 | +109 ± 22 | 3595 |

The 1.7 match was planned for 400 games and stopped early to free the machine for training.
The 1.8 match was played before the last speed improvements went in.
The [development log](docs/개발일지.md) (in Korean) tells how the engine got here.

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
