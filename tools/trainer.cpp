// NNUE trainer: multithreaded CPU AdamW for the network described in src/nnue.h.
// usage: trainer <out.nnue> <superbatches> <wdl start> <wdl end> <data files...>
// Env: LR (default 0.001), THREADS (default: all cores), INIT (float checkpoint to start from)
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstddef>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "../src/arch.h"
#include "../src/datagen.h"

// With several king buckets, an extra shared block of 768 inputs (a factoriser) is trained
// alongside them and folded into every bucket when the network is saved.
constexpr int INPUTS = 768 * KING_BUCKETS, FACTOR = KING_BUCKETS > 1 ? 768 : 0, HL = HL_SIZE, BUCKETS = 8, QA = 255, QB = 64;
constexpr float SCALE = 400.0f;
constexpr int BATCH = 16384, BATCHES_PER_SB = 610;  // one superbatch = 10M positions
constexpr float FT_CLIP = 1.98f, OUT_CLIP = 1.98f;

struct Params {
    alignas(64) float ftW[INPUTS + FACTOR][HL];
    alignas(64) float ftB[HL];
    alignas(64) float outW[BUCKETS][2 * HL];
    alignas(64) float outB[BUCKETS + 8];
};
constexpr size_t N_PARAMS = sizeof(Params) / sizeof(float);

struct Sample {
    int n;
    u16 us[32], them[32];
    int bucket;
    float target;
};

static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static void decode(const TrainRecord& r, float wdl, Sample& s) {
    int ksq[2] = {0, 0};
    int i = 0;
    for (u64 b = r.occ; b; b &= b - 1, i++) {
        int pc = (r.pieces[i / 2] >> (4 * (i & 1))) & 15;
        if (pc % 6 == 5) ksq[pc / 6] = std::countr_zero(b);
    }
    const int us = r.stm, them = us ^ 1;
    const int kb[2] = {kingBucket(ksq[us] ^ (us ? 56 : 0)) * 768, kingBucket(ksq[them] ^ (them ? 56 : 0)) * 768};
    const int flip[2] = {(us ? 56 : 0) ^ ((ksq[us] & 7) >= 4 ? 7 : 0), (them ? 56 : 0) ^ ((ksq[them] & 7) >= 4 ? 7 : 0)};
    s.n = 0;
    i = 0;
    for (u64 b = r.occ; b; b &= b - 1, i++) {
        int sq = std::countr_zero(b), pc = (r.pieces[i / 2] >> (4 * (i & 1))) & 15;
        int c = pc / 6, pt = pc % 6;
        s.us[s.n] = u16(kb[0] + ((c != us) * 6 + pt) * 64 + (sq ^ flip[0]));
        s.them[s.n++] = u16(kb[1] + ((c != them) * 6 + pt) * 64 + (sq ^ flip[1]));
    }
    s.bucket = (s.n - 2) / 4;
    float score = us ? -float(r.score) : float(r.score);
    float res = r.result / 2.0f;
    if (us) res = 1.0f - res;
    s.target = wdl * res + (1.0f - wdl) * sigmoid(score / SCALE);
}

// p holds the folded weights when there is a factoriser: each bucket already includes the shared block.
static double process(const Params& p, Params& g, const Sample& s) {
    alignas(64) float acc[2 * HL], grad[2 * HL];
    std::memcpy(acc, p.ftB, sizeof p.ftB);
    std::memcpy(acc + HL, p.ftB, sizeof p.ftB);
    for (int i = 0; i < s.n; i++) {
        const float *a = p.ftW[s.us[i]], *b = p.ftW[s.them[i]];
        for (int k = 0; k < HL; k++) acc[k] += a[k];
        for (int k = 0; k < HL; k++) acc[HL + k] += b[k];
    }
    const float* w = p.outW[s.bucket];
    float out = p.outB[s.bucket];
    for (int k = 0; k < 2 * HL; k++) {
        float c = std::min(std::max(acc[k], 0.0f), 1.0f);
        out += c * c * w[k];
    }
    const float y = sigmoid(out), err = y - s.target;
    const float d = 2.0f * err * y * (1.0f - y);
    float* gw = g.outW[s.bucket];
    for (int k = 0; k < 2 * HL; k++) {
        float c = std::min(std::max(acc[k], 0.0f), 1.0f);
        gw[k] += d * c * c;
        grad[k] = (acc[k] > 0.0f && acc[k] < 1.0f) ? d * 2.0f * c * w[k] : 0.0f;
    }
    g.outB[s.bucket] += d;
    for (int k = 0; k < HL; k++) g.ftB[k] += grad[k] + grad[HL + k];
    for (int i = 0; i < s.n; i++) {
        float *a = g.ftW[s.us[i]], *b = g.ftW[s.them[i]];
        for (int k = 0; k < HL; k++) a[k] += grad[k];
        for (int k = 0; k < HL; k++) b[k] += grad[HL + k];
    }
    return double(err) * err;
}

static void save(const Params& p, const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "wb");
    auto put = [&](const float* v, int n, float q) {
        for (int i = 0; i < n; i++) {
            i16 x = i16(std::lround(v[i] * q));
            std::fwrite(&x, 2, 1, f);
        }
    };
    std::vector<float> ft(&p.ftW[0][0], &p.ftW[0][0] + size_t(INPUTS) * HL);
    if (FACTOR) for (size_t i = 0; i < ft.size(); i++) ft[i] = std::clamp(ft[i] + p.ftW[INPUTS + i / HL % 768][i % HL], -FT_CLIP, FT_CLIP);
    put(ft.data(), INPUTS * HL, QA);
    put(p.ftB, HL, QA);
    put(&p.outW[0][0], BUCKETS * 2 * HL, QB);
    put(p.outB, BUCKETS, float(QA) * QB);  // network output is scaled by QA * QB
    std::fclose(f);
    f = std::fopen((path + ".ckpt").c_str(), "wb");
    std::fwrite(&p, sizeof p, 1, f);
    std::fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 6) { std::puts("usage: trainer <out.nnue> <superbatches> <wdl start> <wdl end> <data...>"); return 1; }
    const std::string out = argv[1];
    const int superbatches = std::atoi(argv[2]);
    const float wdl0 = float(std::atof(argv[3])), wdl1 = float(std::atof(argv[4]));
    const float lr0 = std::getenv("LR") ? float(std::atof(std::getenv("LR"))) : 0.001f;
    const int T = std::getenv("THREADS") ? std::atoi(std::getenv("THREADS")) : int(std::thread::hardware_concurrency());

    std::vector<TrainRecord> data;
    for (int i = 5; i < argc; i++) {
        FILE* f = std::fopen(argv[i], "rb");
        if (!f) { std::printf("cannot open %s\n", argv[i]); return 1; }
        std::fseek(f, 0, SEEK_END);
        size_t n = size_t(std::ftell(f)) / sizeof(TrainRecord), old = data.size();
        std::rewind(f);
        data.resize(old + n);
        if (std::fread(&data[old], sizeof(TrainRecord), n, f) != n) return 1;
        std::fclose(f);
    }
    // Hold out the last games for validation, shuffle the rest.
    const size_t nVal = std::min<size_t>(data.size() / 20, 200000);
    std::vector<TrainRecord> val(data.end() - long(nVal), data.end());
    data.resize(data.size() - nVal);
    Rng rng(42);
    auto shuffle = [&] { for (size_t i = data.size() - 1; i > 0; i--) std::swap(data[i], data[rng.next() % (i + 1)]); };
    shuffle();
    std::printf("%zu training positions, %zu validation, %d threads\n", data.size(), nVal, T);

    auto P = std::make_unique<Params>(), M = std::make_unique<Params>(), V = std::make_unique<Params>();
    std::memset(P.get(), 0, sizeof(Params));
    std::memset(M.get(), 0, sizeof(Params));
    std::memset(V.get(), 0, sizeof(Params));
    std::vector<std::unique_ptr<Params>> G;
    for (int i = 0; i < T; i++) { G.push_back(std::make_unique<Params>()); std::memset(G.back().get(), 0, sizeof(Params)); }
    if (const char* init = std::getenv("INIT")) {
        FILE* f = std::fopen(init, "rb");
        if (!f || std::fread(P.get(), sizeof(Params), 1, f) != 1) { std::puts("bad INIT"); return 1; }
        std::fclose(f);
    } else {
        auto uni = [&](float r) { return float(double(rng.next() >> 11) / double(1ULL << 53) * 2 - 1) * r; };
        for (int i = 0; i < INPUTS; i++) for (float& x : P->ftW[i]) x = FACTOR ? 0.0f : uni(0.06f);
        for (int i = 0; i < FACTOR; i++) for (float& x : P->ftW[INPUTS + i]) x = uni(0.06f);
        for (auto& row : P->outW) for (float& x : row) x = uni(0.06f);
        for (float& x : P->ftB) x = 0.1f;
    }

    // Folded copy used by the forward pass, refreshed after every step.
    std::unique_ptr<Params> folded = FACTOR ? std::make_unique<Params>(*P) : nullptr;
    const Params& E = FACTOR ? *folded : *P;
    for (int i = 0; i < (FACTOR ? INPUTS : 0); i++) for (int k = 0; k < HL; k++) folded->ftW[i][k] += P->ftW[INPUTS + i % 768][k];

    // Simple fork-join pool.
    std::mutex mtx;
    std::condition_variable cv, cvDone;
    int epoch = 0, running = 0;
    bool quit = false;
    std::function<void(int)> job;
    std::vector<std::thread> pool;
    for (int t = 0; t < T; t++)
        pool.emplace_back([&, t] {
            for (int seen = 0;;) {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&] { return quit || epoch != seen; });
                if (quit) return;
                seen = epoch;
                lk.unlock();
                job(t);
                lk.lock();
                if (--running == 0) cvDone.notify_one();
            }
        });
    auto parallel = [&](std::function<void(int)> f) {
        std::unique_lock<std::mutex> lk(mtx);
        job = std::move(f);
        running = T;
        epoch++;
        cv.notify_all();
        cvDone.wait(lk, [&] { return running == 0; });
    };

    size_t cursor = 0;
    long step = 0;
    int done = 0;
    // STATE=<file>: everything needed to go on is kept there after each superbatch, and read at the start if present.
    const char* state = std::getenv("STATE");
    if (FILE* f = state ? std::fopen(state, "rb") : nullptr) {
        int head[2];
        const bool ok = std::fread(head, sizeof head, 1, f) == 1 && head[1] == superbatches && std::fread(&step, sizeof step, 1, f) == 1 &&
                        std::fread(P.get(), sizeof(Params), 1, f) == 1 && std::fread(M.get(), sizeof(Params), 1, f) == 1 && std::fread(V.get(), sizeof(Params), 1, f) == 1;
        std::fclose(f);
        if (!ok) { std::puts("bad STATE"); return 1; }
        done = head[0];
        if (FACTOR) {
            *folded = *P;
            for (int i = 0; i < INPUTS; i++) for (int k = 0; k < HL; k++) folded->ftW[i][k] += P->ftW[INPUTS + i % 768][k];
        }
        rng = Rng(u64(1000 + done));
        shuffle();
        std::printf("going on after superbatch %d\n", done);
    }
    std::vector<double> loss(static_cast<size_t>(T));
    auto t0 = std::chrono::steady_clock::now();
    for (int sb = done + 1; sb <= superbatches; sb++) {
        const float prog = superbatches > 1 ? float(sb - 1) / float(superbatches - 1) : 1.0f;
        const float wdl = wdl0 + (wdl1 - wdl0) * prog;
        double total = 0;
        for (int b = 0; b < BATCHES_PER_SB; b++) {
            const float lrProg = (float(sb - 1) + float(b) / BATCHES_PER_SB) / float(superbatches);
            const float lr = lr0 * (0.005f + 0.995f * 0.5f * (1.0f + std::cos(3.14159265f * lrProg)));
            if (cursor + BATCH > data.size()) { shuffle(); cursor = 0; }
            const TrainRecord* batch = &data[cursor];
            cursor += BATCH;
            parallel([&](int t) {
                double l = 0;
                Sample s;
                for (int i = BATCH * t / T; i < BATCH * (t + 1) / T; i++) {
                    decode(batch[i], wdl, s);
                    l += process(E, *G[size_t(t)], s);
                }
                loss[size_t(t)] = l;
            });
            for (double l : loss) total += l;

            step++;
            const float b1 = 0.9f, b2 = 0.999f;
            const float c1 = 1.0f / (1.0f - std::pow(b1, float(step))), c2 = 1.0f / (1.0f - std::pow(b2, float(step)));
            constexpr size_t ftN = offsetof(Params, ftB) / sizeof(float);
            constexpr size_t owA = offsetof(Params, outW) / sizeof(float), owB = offsetof(Params, outB) / sizeof(float);
            parallel([&](int t) {
                float *p = reinterpret_cast<float*>(P.get()), *m = reinterpret_cast<float*>(M.get()), *v = reinterpret_cast<float*>(V.get());
                auto adam = [&](size_t i, float g, float clip) {
                    g /= BATCH;
                    m[i] = b1 * m[i] + (1 - b1) * g;
                    v[i] = b2 * v[i] + (1 - b2) * g * g;
                    p[i] = p[i] * (1 - lr * 0.01f) - lr * m[i] * c1 / (std::sqrt(v[i] * c2) + 1e-8f);
                    p[i] = std::clamp(p[i], -clip, clip);
                };
                // Input weights, one of the 768 inputs at a time through all buckets; the shared block gets the sum.
                for (int j = 768 * t / T; j < 768 * (t + 1) / T; j++) {
                    alignas(64) float sum[HL], shared[HL] = {};
                    for (int f = j; f < INPUTS; f += 768) {
                        std::memcpy(sum, G[0]->ftW[f], sizeof sum);
                        std::memset(G[0]->ftW[f], 0, sizeof sum);
                        for (int q = 1; q < T; q++) {
                            float* gk = G[size_t(q)]->ftW[f];
                            for (int k = 0; k < HL; k++) sum[k] += gk[k];
                            std::memset(gk, 0, sizeof sum);
                        }
                        if (FACTOR) for (int k = 0; k < HL; k++) shared[k] += sum[k];
                        for (int k = 0; k < HL; k++) adam(size_t(f) * HL + size_t(k), sum[k], FT_CLIP);
                    }
                    if (FACTOR) {
                        for (int k = 0; k < HL; k++) adam(size_t(INPUTS + j) * HL + size_t(k), shared[k], FT_CLIP);
                        for (int f = j; f < INPUTS; f += 768)
                            for (int k = 0; k < HL; k++) folded->ftW[f][k] = P->ftW[f][k] + P->ftW[INPUTS + j][k];
                    }
                }
                if (t != 0) return;
                for (size_t i = ftN; i < N_PARAMS; i++) {
                    float g = 0;
                    for (int k = 0; k < T; k++) {
                        float* gk = reinterpret_cast<float*>(G[size_t(k)].get()) + i;
                        g += *gk;
                        *gk = 0;
                    }
                    adam(i, g, i >= owA && i < owB ? OUT_CLIP : 1e30f);
                }
                if (FACTOR) std::memcpy(&folded->ftB, &P->ftB, sizeof(Params) - ftN * sizeof(float));
            });
        }
        // Validation against a fixed target blend, comparable between runs.
        std::vector<double> vl(static_cast<size_t>(T));
        parallel([&](int t) {
            double l = 0;
            Sample s;
            for (size_t i = nVal * size_t(t) / size_t(T); i < nVal * size_t(t + 1) / size_t(T); i++) {
                decode(val[i], 0.3f, s);
                l += process(E, *G[size_t(t)], s);
            }
            std::memset(G[size_t(t)].get(), 0, sizeof(Params));
            vl[size_t(t)] = l;
        });
        double vt = 0;
        for (double l : vl) vt += l;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("sb %d/%d train %.6f val %.6f  %.2fM pos/s  %.0fs\n", sb, superbatches, total / BATCHES_PER_SB / BATCH,
                    vt / double(nVal), double(sb - done) * BATCHES_PER_SB * BATCH / secs / 1e6, secs);
        std::fflush(stdout);
        save(*P, out);
        if (state) {
            const std::string tmp = std::string(state) + ".tmp";
            const int head[2] = {sb, superbatches};
            FILE* f = std::fopen(tmp.c_str(), "wb");
            const bool ok = f && std::fwrite(head, sizeof head, 1, f) == 1 && std::fwrite(&step, sizeof step, 1, f) == 1 && std::fwrite(P.get(), sizeof(Params), 1, f) == 1 &&
                            std::fwrite(M.get(), sizeof(Params), 1, f) == 1 && std::fwrite(V.get(), sizeof(Params), 1, f) == 1;
            if (!f || std::fclose(f) || !ok || std::rename(tmp.c_str(), state)) std::puts("could not save STATE");
        }
    }
    { std::lock_guard<std::mutex> g(mtx); quit = true; }
    cv.notify_all();
    for (auto& t : pool) t.join();
}
