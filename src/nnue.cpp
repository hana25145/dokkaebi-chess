#include "nnue.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef NET_FILE
#define NET_FILE "nets/default.nnue"
#endif

#if defined(__APPLE__)
#define NET_SECTION ".const_data\n"
#define SYM(x) "_" #x
#elif defined(_WIN32)
#define NET_SECTION ".section .rdata,\"dr\"\n"
#define SYM(x) #x
#else
#define NET_SECTION ".section .rodata\n"
#define SYM(x) #x
#endif
__asm__(NET_SECTION ".balign 64\n.globl " SYM(gEmbeddedNet) "\n" SYM(gEmbeddedNet) ":\n.incbin \"" NET_FILE "\"\n"
        ".globl " SYM(gEmbeddedNetEnd) "\n" SYM(gEmbeddedNetEnd) ":\n.byte 0\n.text\n");
extern "C" const unsigned char gEmbeddedNet[], gEmbeddedNetEnd[];

namespace nnue {

static Network net;
static bool loaded = false;

static bool loadBytes(const unsigned char* p, size_t n) {
    if (n != NET_BYTES) return false;
    auto take = [&](void* dst, size_t bytes) { std::memcpy(dst, p, bytes); p += bytes; };
    take(net.ftW, sizeof(i16) * INPUTS * HL);
    take(net.ftB, sizeof(i16) * HL);
    take(net.outW, sizeof(i16) * OUT_BUCKETS * 2 * HL);
    take(net.outB, sizeof(i16) * OUT_BUCKETS);
    return loaded = true;
}

bool init() { return loadBytes(gEmbeddedNet, size_t(gEmbeddedNetEnd - gEmbeddedNet)); }
bool available() { return loaded; }

bool loadFile(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<unsigned char> buf(NET_BYTES + 1);
    size_t n = std::fread(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    return loadBytes(buf.data(), n);
}

void AccumulatorStack::reset(const Position& pos) {
    top = 0;
    pushDone(pos);
}

void AccumulatorStack::update(const Position& pos, int persp) {
    Accumulator& cur = stack[top];
    if (cur.computed[persp]) return;
    const int king = cur.king[persp];

    int i = top;
    while (i > 0 && !stack[i].computed[persp] && stack[i].king[persp] == king) i--;

    if (!stack[i].computed[persp] || stack[i].king[persp] != king) {
        // The king changed its bucket or crossed the middle (or this is the root): rebuild from scratch.
        i16* __restrict v = cur.v[persp];
        std::memcpy(v, net.ftB, sizeof net.ftB);
        for (Bitboard b = pos.occ(); b;) {
            int s = popLsb(b);
            const i16* w = net.ftW[featureIndex(persp, king, pos.board[s], s)];
            for (int k = 0; k < HL; k++) v[k] += w[k];
        }
        cur.computed[persp] = true;
        return;
    }

    for (int j = i + 1; j <= top; j++) {
        const i16* __restrict src = stack[j - 1].v[persp];
        i16* __restrict dst = stack[j].v[persp];
        const DirtyPieces& d = stack[j].dirty;
        auto w = [&](const DirtyPieces::Item& it) { return net.ftW[featureIndex(persp, king, it.pc, it.sq)]; };
        if (d.nAdd == 0) {
            std::memcpy(dst, src, sizeof(i16) * HL);
        } else if (d.nAdd == 1 && d.nSub == 1) {
            const i16 *a = w(d.add[0]), *s = w(d.sub[0]);
            for (int k = 0; k < HL; k++) dst[k] = i16(src[k] + a[k] - s[k]);
        } else if (d.nAdd == 1) {
            const i16 *a = w(d.add[0]), *s = w(d.sub[0]), *s2 = w(d.sub[1]);
            for (int k = 0; k < HL; k++) dst[k] = i16(src[k] + a[k] - s[k] - s2[k]);
        } else {
            const i16 *a = w(d.add[0]), *a2 = w(d.add[1]), *s = w(d.sub[0]), *s2 = w(d.sub[1]);
            for (int k = 0; k < HL; k++) dst[k] = i16(src[k] + a[k] + a2[k] - s[k] - s2[k]);
        }
        stack[j].computed[persp] = true;
    }
}

// SCReLU dot product. |v * w| <= 255 * 127 fits in 16 bits, which lets the
// compiler use a widening multiply-add for the second product.
static i32 screluDot(const i16* __restrict v, const i16* __restrict w) {
#if defined(__AVX512BW__)
    __m512i acc = _mm512_setzero_si512();
    const __m512i lo = _mm512_setzero_si512(), hi = _mm512_set1_epi16(QA);
    for (int k = 0; k < HL; k += 32) {
        const __m512i c = _mm512_min_epi16(_mm512_max_epi16(_mm512_load_si512(v + k), lo), hi);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_mullo_epi16(c, _mm512_load_si512(w + k)), c));
    }
    return _mm512_reduce_add_epi32(acc);
#elif defined(__AVX2__)
    __m256i acc = _mm256_setzero_si256();
    const __m256i lo = _mm256_setzero_si256(), hi = _mm256_set1_epi16(QA);
    for (int k = 0; k < HL; k += 16) {
        const __m256i vk = _mm256_load_si256(reinterpret_cast<const __m256i*>(v + k));
        const __m256i wk = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + k));
        const __m256i c = _mm256_min_epi16(_mm256_max_epi16(vk, lo), hi);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_mullo_epi16(c, wk), c));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
#else
    i32 sum = 0;
    for (int k = 0; k < HL; k++) {
        i16 c = std::min<i16>(std::max<i16>(v[k], 0), QA);
        i16 cw = i16(c * w[k]);
        sum += i32(cw) * i32(c);
    }
    return sum;
#endif
}

int AccumulatorStack::evaluate(const Position& pos) {
    update(pos, WHITE);
    update(pos, BLACK);
    const Accumulator& a = stack[top];
    const int b = outputBucket(popcount(pos.occ()));
    i32 sum = screluDot(a.v[pos.stm], net.outW[b]) + screluDot(a.v[~pos.stm], net.outW[b] + HL);
    return int(i64(sum / QA + net.outB[b]) * SCALE / (QA * QB));
}
}  // namespace nnue
