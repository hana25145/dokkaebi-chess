# Dokkaebi (도깨비)

C++20으로 처음부터 작성한 UCI 체스 엔진. 평가 함수는 엔진 자신의 자가대국 데이터로만 학습한 NNUE이며,
실행 파일에 내장되어 별도 파일이 필요 없다.

## 레이팅

Stockfish 16의 `UCI_Elo`(CCRL 40/4 기준으로 보정된 값)를 상대로 1스레드, Hash 16MB, 균형 오프닝에서 측정했다.

| 버전 | 상대 | 시간 | 대국 | 승-무-패 | Elo 차 (95%) | 추정 |
|---|---|---|---|---|---|---|
| **1.6** | SF 3190 | 10+0.1 | 800 | 446-207-147 | +136 ± 22 | **3326** |
| 1.5 | SF 3190 | 10+0.1 | 800 | 403-225-172 | +103 ± 21 | 3293 |
| 1.4 | SF 3190 | 10+0.1 | 400 | 188-118-94 | +83 ± 29 | 3273 |
| 1.3 | SF 3190 | 10+0.1 | 200 | 87-60-53 | +60 ± 39 | 3250 |
| 1.2 | SF 3190 | 10+0.1 | 120 | 39-37-44 | -14 ± 50 | 3176 |
| 1.0 | SF 2800 | 6+0.06 | 100 | 55-16-29 | +92 ± 66 | 2892 |
| 1.0 | SF 3000 | 10+0.1 | 120 | 42-33-45 | -9 ± 58 | 2991 |
| 1.0 | SF 3190 | 10+0.1 | 120 | 21-37-62 | -124 ± 61 | 3066 |

자체 대국(2+0.02)에서는 1.1이 1.0보다 +186 ± 42(200판), 1.2의 신경망이 직전 신경망보다 +113 ± 25(300판),
1.3이 1.2보다 +80 ± 23(400판), 1.4가 1.3보다 +57 ± 21(400판), 1.5가 1.4보다 +50 ± 22(400판)이었다.
1.6에 넣은 8세대 신경망은 1.5보다 +27 ± 17(937판, SPRT 합격), 체크를 먼저 살피는 수 정렬은 +13 ± 9(2084판, SPRT 합격)였다.
둘을 합친 1.6은 신경망만 바꾼 버전보다 +8 ± 9(2000판)로, 더 강하다고 확정하지는 못했다.

이 표는 도깨비를 낮게 잰 값일 수 있다. 같은 조건에서 Smallbrain 6.0(CCRL Blitz 3336)이 SF 3190에게 -52 ± 29(400판)로
졌기 때문이다. 1.5는 Smallbrain 6.0에게 270-120-10, Stormphrax 1.0.0(CCRL Blitz 3368)에게 327-62-11로 이겼지만,
상대마다 추정값이 크게 달라 레이팅으로 쓰지 않는다.

CCRL에 실제로 등재된 점수는 아니며, 상대가 한 종류의 엔진뿐이라는 한계가 있다. `tools/rating.sh`로 재현할 수 있다.

## 빌드

```
make                    # 현재 CPU에 최적화, ./dokkaebi 생성
make ARCH=x86-64-v3     # AVX2 CPU용 배포 빌드
make test               # perft, 합법수, 해시 키 검증
./dokkaebi bench        # 고정 깊이 벤치마크
```

g++ 또는 clang++(`make CXX=clang++`)이 필요하다. 만들어진 실행 파일을 Cute Chess, Arena, En Croissant,
BanksiaGUI 등 UCI 지원 GUI에 엔진으로 등록하면 된다.

UCI 옵션: `Hash`, `Threads`, `MultiPV`, `Move Overhead`, `Ponder`, `EvalFile`

## 구조

| 파일 | 내용 |
|---|---|
| `src/bitboard.*` | 비트보드, 매직/PEXT 슬라이딩 공격 |
| `src/position.*` | copy-make 보드, 합법수 생성, SEE, Zobrist |
| `src/nnue.*` | (768→512)×2→1 SCReLU 신경망, 출력 버킷 8개, 증분 갱신, 좌우 미러링 |
| `src/search.*` | PVS + 반복 심화, 수 정렬, 가지치기, 히스토리, 시간 관리 |
| `src/tt.h` | 전치표 |
| `src/datagen.*` | 자가대국 학습 데이터 생성 |
| `src/classical.cpp` | 첫 세대 데이터 생성에만 쓰는 부트스트랩 평가 |
| `tools/trainer.cpp` | CPU 멀티스레드 NNUE 학습기 |

탐색 기법: aspiration window, null move, reverse futility, razoring, ProbCut, IIR, LMR, LMP, futility,
SEE/히스토리 가지치기, singular/double extension, multi-cut, continuation/capture/pawn history,
correction history, Lazy SMP.

## 신경망 다시 학습하기

```
make trainer
./dokkaebi datagen data.bin 5000000 2500 4 1 [net|-] [공격 국면 추출용 데이터]
                                                      # 출력, 국면 수, 수당 노드, 스레드, 시드
./trainer new.nnue 8 0.2 0.4 data.bin                 # 출력, 슈퍼배치, WDL 비중(시작/끝), 데이터
make NET=new.nnue
```

## 라이선스

MIT. 자세한 내용은 [LICENSE](LICENSE)에 있다.
