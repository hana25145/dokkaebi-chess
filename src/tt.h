#pragma once
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include <cstdlib>
#include <new>
#ifdef __linux__
#include <sys/mman.h>
#endif
#include "types.h"

enum Bound : int { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

struct TTData {
    bool hit = false, pv = false;
    Move move;
    int score = VALUE_NONE, eval = VALUE_NONE, depth = 0, bound = BOUND_NONE;
};

class TranspositionTable {
    struct Entry {  // 10 bytes
        u16 key, move;
        i16 score, eval;
        u8 depth;       // depth + 1, 0 = empty slot
        u8 agePvBound;  // age(5) pv(1) bound(2)
    };
    struct alignas(32) Cluster { Entry e[3]; u16 pad; };
    static_assert(sizeof(Cluster) == 32);

public:
    explicit TranspositionTable(size_t mb = 16) { resize(mb); }
    void resize(size_t mb, int threads = 1) {
        table.reset();
        count = mb * 1024 * 1024 / sizeof(Cluster);
        // 2 MB pages (Linux) save most of the address translation misses.
        constexpr size_t PAGE = 2 << 20;
        const size_t bytes = (count * sizeof(Cluster) + PAGE - 1) / PAGE * PAGE;
        table.reset(static_cast<Cluster*>(::operator new(bytes, std::align_val_t(PAGE))));
#ifdef __linux__
        madvise(static_cast<void*>(table.get()), bytes, MADV_HUGEPAGE);
#endif
        clear(threads);
    }
    void clear(int threads = 1) {
        std::vector<std::thread> pool;
        size_t chunk = count / size_t(threads);
        for (int i = 0; i < threads; i++)
            pool.emplace_back([=, this] {
                size_t a = chunk * size_t(i), b = i == threads - 1 ? count : a + chunk;
                std::memset(static_cast<void*>(table.get() + a), 0, (b - a) * sizeof(Cluster));
            });
        for (auto& t : pool) t.join();
        age = 0;
    }
    void newSearch() { age = (age + 1) & 31; }
    void prefetch(u64 key) const { __builtin_prefetch(&table[index(key)]); }

    TTData probe(u64 key, int ply) const {
        TTData d;
        const u16 k = u16(key);
        for (const Entry& slot : table[index(key)].e) {
            const Entry e = slot;
            if (e.key != k || !e.depth) continue;
            d.hit = true;
            d.move = Move(e.move);
            d.eval = e.eval;
            d.depth = e.depth - 1;
            d.bound = e.agePvBound & 3;
            d.pv = e.agePvBound & 4;
            d.score = d.bound ? e.score : VALUE_NONE;
            if (d.bound) {
                if (d.score >= VALUE_MATE_IN_MAX) d.score -= ply;
                else if (d.score <= -VALUE_MATE_IN_MAX) d.score += ply;
            }
            break;
        }
        return d;
    }

    void store(u64 key, int ply, Move move, int score, int eval, int depth, int bound, bool pv) {
        const u16 k = u16(key);
        Cluster& c = table[index(key)];
        Entry* r = &c.e[0];
        for (Entry& e : c.e) {
            if (e.key == k) { r = &e; break; }
            if (quality(e) < quality(*r)) r = &e;
        }
        if (score >= VALUE_MATE_IN_MAX) score += ply;
        else if (score <= -VALUE_MATE_IN_MAX) score -= ply;
        const bool same = r->key == k;
        if (move || !same) r->move = move.data;
        if (bound == BOUND_EXACT || !same || depth + 4 + 2 * pv > r->depth || (r->agePvBound >> 3) != age) {
            r->key = k;
            r->score = i16(score);
            r->eval = i16(eval);
            r->depth = u8(depth + 1);
            r->agePvBound = u8((age << 3) | (int(pv) << 2) | bound);
        }
    }

    int hashfull() const {
        int n = 0;
        for (size_t i = 0; i < 333 && i < count; i++)
            for (const Entry& e : table[i].e) n += e.depth && (e.agePvBound >> 3) == age;
        return n;
    }

private:
    size_t index(u64 key) const { return size_t((static_cast<unsigned __int128>(key) * count) >> 64); }
    int quality(const Entry& e) const { return e.depth - 4 * ((age - (e.agePvBound >> 3)) & 31); }
    struct Free { void operator()(Cluster* p) const { ::operator delete(p, std::align_val_t(2 << 20)); } };
    std::unique_ptr<Cluster[], Free> table;
    size_t count = 0;
    int age = 0;
};
