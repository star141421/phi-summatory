// rough_count.h -- smallC: rough-number counter for x <= bound.
//
// Counts numbers <= x with no prime factor among the first k primes.  Even
// numbers are never rough, so only odd numbers are stored: bound/2 bits, plus
// one u32 prefix per 512-bit block (one cache line), so a query is O(1):
// prefix[block] + popcount of the up-to-8 words inside the block.
//
// Memory = bound/16 bytes (bits) + bound/131072 bytes (prefix).  At N = 1e20
// with bound = sqrt(N) = 1e10 that is about 625 MB + 39 MB, i.e. a small
// constant times N^(1/2); counts fit in u32 for N <= 1e20.
#pragma once

#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "numbers.h"

class RoughCount {
public:
    void build(u64 bound, const std::vector<u32>& primes, int threads = 1) {
        bound_ = bound;
        nbits_ = (bound + 1) / 2;  // odd numbers 1, 3, 5, ..., <= bound
        size_t words = (size_t)((nbits_ + 63) / 64);
        bits_.assign(words, ~(u64)0);
        if (nbits_ & 63) bits_[words - 1] = (~(u64)0) >> (64 - (nbits_ & 63));
        // clear odd multiples of the first k primes, on word-aligned chunks so
        // that worker threads never touch the same u64 word
        auto clear_range = [&](u64 lo, u64 hi) {
            for (u32 p : primes) {
                if (p < 3) continue;  // 2 does not divide any odd number
                u64 first = (u64)(p - 1) / 2;  // index of p itself
                if (first < lo) first += ((lo - first + p - 1) / p) * p;
                for (u64 idx = first; idx < hi; idx += p) {
                    bits_[(size_t)(idx >> 6)] &= ~((u64)1 << (idx & 63));
                }
            }
        };
#ifdef _OPENMP
        if (threads > 1) {
            const u64 nwords = (u64)words;
#pragma omp parallel for schedule(static) num_threads(threads)
            for (int t = 0; t < threads; ++t) {
                u64 wlo = nwords * (u64)t / (u64)threads;
                u64 whi = nwords * (u64)(t + 1) / (u64)threads;
                u64 hi = whi * 64;
                if (hi > nbits_) hi = nbits_;
                clear_range(wlo * 64, hi);
            }
        } else
#endif
        {
            clear_range(0, nbits_);
        }
        // prefix count of full words (one u32 per 64-bit word): a query is one
        // prefix load + one masked popcount.
        pref_.assign(bits_.size() + 1, 0);
        u32 run = 0;
        for (size_t w = 0; w < bits_.size(); ++w) {
            pref_[w] = run;
            run += (u32)__builtin_popcountll(bits_[w]);
        }
        pref_[bits_.size()] = run;
    }

    bool ready() const { return !bits_.empty(); }
    u64 bound() const { return bound_; }
    u64 bytes() const { return bits_.size() * 8 + pref_.size() * 4; }


    // Number of rough x with 1 <= x <= xv; requires xv <= bound.
    u32 count(u64 xv) const {
        if (xv == 0) return 0;
        if (xv > bound_) xv = bound_;
        u64 t = xv;
        if ((t & 1) == 0) --t;  // largest odd <= xv
        u64 k = (t - 1) / 2;    // bit index of t
        u64 blk = k >> 6;
        u32 off = (u32)(k & 63);
        u64 mask = (off == 63) ? ~(u64)0 : (((u64)1 << (off + 1)) - 1);
        return pref_[(size_t)blk] + (u32)__builtin_popcountll(bits_[(size_t)blk] & mask);
    }

    // Call f(r) for every rough r in [lo, hi] (ascending), via set-bit scans.
    template <class F>
    void for_rough_in(u64 lo, u64 hi, F&& f) const {
        if (!ready() || lo > hi) return;
        if (hi > bound_) hi = bound_;
        u64 klo = (lo - 1) / 2;
        if (2 * klo + 1 < lo) ++klo;
        u64 khi = (hi - 1) / 2;
        if (khi >= nbits_) khi = nbits_ - 1;
        if (klo > khi) return;
        u64 w0 = klo >> 6, w1 = khi >> 6;
        for (u64 w = w0; w <= w1; ++w) {
            u64 bits = bits_[(size_t)w];
            if (w == w0) bits &= ~(u64)0 << (klo & 63);
            if (w == w1) {
                u32 r = (u32)(khi & 63);
                if (r != 63) bits &= (((u64)1 << (r + 1)) - 1);
            }
            while (bits) {
                u32 b = (u32)__builtin_ctzll(bits);
                bits &= bits - 1;
                f(2 * ((w << 6) + b) + 1);
            }
        }
    }

private:
    u64 bound_ = 0, nbits_ = 0;
    std::vector<u64> bits_;
    std::vector<u32> pref_;
};
