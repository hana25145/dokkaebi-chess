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
    for (auto& side : cache)
        for (Cached& c : side) {  // empty board
            std::memcpy(c.v, net.ftB, sizeof net.ftB);
            std::fill_n(c.byType, 6, Bitboard(0));
            c.byColor[0] = c.byColor[1] = 0;
        }
    pushDone(pos);
}

// Brings the cached accumulator of the king state up to date; only the pieces that differ cost time.
void AccumulatorStack::refresh(const Position& pos, int persp) {
    Accumulator& cur = stack[top];
    const int king = cur.king[persp];
    Cached& c = cache[persp][king];
    const i16* add[64];
    const i16* sub[64];
    int nAdd = 0, nSub = 0;
    for (int color = 0; color < 2; color++)
        for (int pt = 0; pt < 6; pt++) {
            const Bitboard now = pos.pieces(color, pt), old = c.byColor[color] & c.byType[pt];
            for (Bitboard b = now & ~old; b;) add[nAdd++] = net.ftW[featureIndex(persp, king, color * 6 + pt, popLsb(b))];
            for (Bitboard b = old & ~now; b;) sub[nSub++] = net.ftW[featureIndex(persp, king, color * 6 + pt, popLsb(b))];
        }
    i16* __restrict v = c.v;
    int i = 0;
    for (; i < std::min(nAdd, nSub); i++) {
        const i16 *a = add[i], *s = sub[i];
        for (int k = 0; k < HL; k++) v[k] = i16(v[k] + a[k] - s[k]);
    }
    for (int j = i; j < nAdd; j++)
        for (int k = 0; k < HL; k++) v[k] = i16(v[k] + add[j][k]);
    for (int j = i; j < nSub; j++)
        for (int k = 0; k < HL; k++) v[k] = i16(v[k] - sub[j][k]);
    std::copy_n(pos.byType, 6, c.byType);
    std::copy_n(pos.byColor, 2, c.byColor);
    std::memcpy(cur.v[persp], c.v, sizeof c.v);
    cur.computed[persp] = true;
}

void AccumulatorStack::update(const Position& pos, int persp) {
    Accumulator& cur = stack[top];
    if (cur.computed[persp]) return;
    const int king = cur.king[persp];

    int i = top;
    while (i > 0 && !stack[i].computed[persp] && stack[i].king[persp] == king) i--;

    if (!stack[i].computed[persp] || stack[i].king[persp] != king) {
        // The king changed its bucket or crossed the middle (or this is the root).
        refresh(pos, persp);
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
