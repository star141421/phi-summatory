// phi_stream.h -- streaming segmented totient (bench-level kernel, 2026-11-22).
//
// Structure (mirrors the standalone bench in bench/phi_interval, which is 16x the
// classic formulation and ~2x our previous cursor-only kernel):
//
//   * every value n in a segment is tracked as  o = phi(smooth part of n) and
//     c = n / (smooth part), so removing a prime p is a single multiplication by
//     p^{-1} (mod 2^64):   o *= p-1; c *= inv_p     (and o *= p for each extra
//     power level p^k).  The 2-part comes from ctz.  At the end
//        phi(n) = (c == 1) ? o : o * (c - 1).
//   * the segment element is AoS {o,c} (16 B, u64 lane), so a hit touches exactly
//     one cache line.
//   * primes 13 < p <= block: flat cursor array, one strided run per segment.
//   * primes p > block (at most one hit per segment): per CHUNK of segments the
//     hits are transcribed into a flat per-segment event list by two linear walks
//     over the cursors (count, then place).  This is what makes the inner loop a
//     pure sequential stream.
//   * prime powers p^k (k >= 2) are kept in a min-heap (they are rare).
//
// Queries stay lazy: a block is sieved when first needed and its elements are
// turned into prefix increments on demand (no phi array, no table lookups).
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <queue>
#include <utility>
#include <vector>

#include "counters.h"
#include "numbers.h"

#ifdef STREAM_PROF
#include <chrono>
inline double g_sp[5] = {0, 0, 0, 0, 0};  // init, small, events, consume, transcribe
#define SP_T(i) auto _sp##i = std::chrono::steady_clock::now()
#define SP_ADD(i) \
    g_sp[i] += std::chrono::duration<double>(std::chrono::steady_clock::now() - _sp##i).count()
#else
#define SP_T(i)
#define SP_ADD(i)
#endif

// Inverse of an odd p modulo 2^64 (Newton: 3 -> 6 -> 12 -> 24 -> 48 -> 96 bits).
inline u64 modinv64_odd(u64 p) {
    u64 x = p;  // p * p == 1 (mod 8) for odd p
    for (int i = 0; i < 5; ++i) x *= 2 - p * x;
    return x;
}

struct Oc32 {
    u32 o, c;
};
struct Oc64 {
    u64 o, c;
};
struct HitEv {
    u64 inv;  // p^{-1} mod 2^64
    u32 pm1;  // p - 1
    u32 off;  // offset inside the block
};

class PhiStream {
public:
    PhiStream(const std::vector<u32>& primes, const std::vector<u32>& phi_small,
              u64 block, u64 max_x_in = 0, u64 start = 1, u128 base = 0)
        : block_(block ? block : 8192), max_x_(max_x_in), cur_(start - 1), acc_(base) {
        (void)phi_small;  // the kernel needs no phi table any more
        if (max_x_ == 0) max_x_ = (u64)primes.back() * primes.back();
        if (start < 1) start = 1;
        start_ = start;
        block_lo_ = start - 1;
        block_hi_ = start - 1;
        block_pos_ = start - 1;
        block_log_ = 0;
        while (((u64)1 << block_log_) < block_) ++block_log_;
        for (u32 p : primes) {
            if (p <= 13) continue;
            if ((u64)p * p > max_x_) break;
            const u64 inv = modinv64_odd((u64)p);
            const u64 first = ((start + (u64)p - 1) / (u64)p) * (u64)p;
            if ((u64)p <= block_) {
                bsp_.push_back(p);
                binv_.push_back(inv);
                bscur_.push_back(first);
            } else {
                lsp_.push_back(p);
                linv_.push_back(inv);
                lcur_.push_back(first);
            }
        }
        for (u32 p : primes) {
            if (p <= 13) continue;
            const u64 inv = modinv64_odd((u64)p);
            u64 pk = (u64)p * p;
            while (pk <= max_x_) {
                tasks_.push_back(Task{p, pk, inv, ((start + pk - 1) / pk) * pk});
                if (pk > max_x_ / p) break;
                pk *= p;
            }
        }
        for (size_t t = 0; t < tasks_.size(); ++t) {
            if (tasks_[t].next <= max_x_) theap_.push({tasks_[t].next, (std::uint32_t)t});
        }
        ev1_start_.assign(CSEG + 1, 0);
        if (const char* ev = std::getenv("PHISUM_CHUNK")) {
            const int v = std::atoi(ev);
            if (v > 0 && v <= 16) chunk_log_ = (u32)v;
        }
    }

    u64 cur() const { return cur_; }
    u128 value() const { return acc_; }
    Cnt counters() const { return cnt_; }
    bool calendar_mode() const { return chunk_ready_; }

    // Phi(x); requires x >= cur().
    u128 query(u64 x) {
        if (max_x_ != 0 && x > max_x_) x = max_x_;
        if (x <= cur_) return acc_;
        for (;;) {
            if (block_pos_ == block_hi_) {
                const u64 s = block_hi_ + 1;
                u64 e = s + block_ - 1;
                if (max_x_ != 0 && e > max_x_) e = max_x_;
                if (e < s) return acc_;
                load_block(s, e);
            }
            const u64 target = (x < block_hi_) ? x : block_hi_;
            const size_t to = (size_t)(target - block_lo_);
            SP_T(3);
            u64 seg_sum = 0;
            if (block32_) {
                for (size_t k = consumed_; k <= to; ++k) {
                    const u64 cc = (u64)d32_[k].c;
                    seg_sum += (u64)d32_[k].o * (cc == 1 ? 1u : (cc - 1));
                }
            } else {
                for (size_t k = consumed_; k <= to; ++k) {
                    const u64 cc = d64_[k].c;
                    seg_sum += d64_[k].o * (cc == 1 ? 1u : (cc - 1));
                }
            }
            acc_ += (u128)seg_sum;  // one 128-bit add per query
            consumed_ = to + 1;
            SP_ADD(3);
            block_pos_ = target;
            cur_ = target;
            if (x <= block_hi_) return acc_;
        }
    }

private:
    static const u32 CSEG = 64;  // segments per transcription chunk
    struct Task {
        u32 p;
        u64 pk;
        u64 inv;
        u64 next;
    };

    // Transcribe the p > block hits of the chunk containing position `lo` into
    // ev1_ (flat, one entry per hit, grouped by segment).
    void build_chunk(u64 lo) {
        SP_T(4);
        const u64 idx = (lo - start_) >> (block_log_ + chunk_log_);
        chunk_lo_ = start_ + (idx << (block_log_ + chunk_log_));
        chunk_hi_ = chunk_lo_ + (((u64)1 << (block_log_ + chunk_log_))) - 1;
        if (max_x_ != 0 && chunk_hi_ > max_x_) chunk_hi_ = max_x_;
        const u32 nseg = (u32)(((chunk_hi_ - chunk_lo_) >> block_log_) + 1);
        // pass 1: count hits per segment
        ev1_start_.assign((size_t)nseg + 1, 0);
        for (size_t k = 0; k < lsp_.size(); ++k) {
            const u64 p = lsp_[k];
            u64 v = lcur_[k];
            while (v <= chunk_hi_) {
                const u32 seg = (u32)((v - chunk_lo_) >> block_log_);
                ++ev1_start_[(size_t)seg + 1];
                v += p;
            }
        }
        for (u32 s = 0; s < nseg; ++s) ev1_start_[(size_t)s + 1] += ev1_start_[s];
        ev1_.resize(ev1_start_[nseg]);
        // pass 2: place
        std::vector<u32> pos(ev1_start_.begin(), ev1_start_.end() - 1);
        for (size_t k = 0; k < lsp_.size(); ++k) {
            const u64 p = lsp_[k];
            const u64 inv = linv_[k];
            const u32 pm1 = lsp_[k] - 1;
            u64 v = lcur_[k];
            while (v <= chunk_hi_) {
                const u32 seg = (u32)((v - chunk_lo_) >> block_log_);
                ev1_[pos[(size_t)seg]++] = HitEv{inv, pm1, (u32)(v - ((chunk_lo_ + ((u64)seg << block_log_))))};
                v += p;
            }
            lcur_[k] = v;  // cursor now points past the chunk
        }
        chunk_ready_ = true;
        CNT_ADD(cnt_.big_events, (unsigned long long)ev1_.size());
        SP_ADD(4);
    }

    void load_block(u64 s, u64 e) {
        block_lo_ = s;
        block_hi_ = e;
        block_pos_ = s - 1;
        consumed_ = 0;
        block32_ = (e < ((u64)1 << 32));
        if (!chunk_ready_ || s < chunk_lo_ || s > chunk_hi_) build_chunk(s);
        blk_idx_ = (u32)((s - chunk_lo_) >> block_log_);
        if (block32_) {
            sieve32(s, e);
        } else {
            sieve64(s, e);
        }
    }

    template <typename ST, typename ET>
    void small_primes(u64 s, u64 e, ET* d) {
        for (u32 p : {3u, 5u, 7u, 11u, 13u}) {
            const u64 inv = modinv64_odd((u64)p);
            u32 mul = p - 1;
            u64 pk = p;
            for (;;) {
                const u64 first = ((s + pk - 1) / pk) * pk;
                for (u64 v = first; v <= e; v += pk) {
                    const size_t j = (size_t)(v - s);
                    d[j].o *= (ST)mul;
                    d[j].c *= (ST)inv;
                }
                if (pk > e / p) break;
                pk *= p;
                mul = p;
            }
        }
    }

    template <typename ST, typename ET>
    void single_hit_events(ET* d) {
        const u32 b = blk_idx_;
        for (u32 t = ev1_start_[b]; t < ev1_start_[(size_t)b + 1]; ++t) {
            const HitEv& h = ev1_[t];
            d[h.off].o *= (ST)h.pm1;
            d[h.off].c *= (ST)h.inv;
        }
    }

    void powers_take_due(u64 s, u64 e) {
        while (!theap_.empty()) {
            if (theap_.top().first > e) break;
            const std::uint32_t ti = theap_.top().second;
            theap_.pop();
            CNT_INC(cnt_.task_events);
            Task& t = tasks_[(size_t)ti];
            const u64 off0 = t.next - s;
            if (block32_) {
                const u32 inv32 = (u32)t.inv;
                for (u64 off = off0; off < (u64)(e - s + 1); off += t.pk) {
                    d32_[off].o *= t.p;
                    d32_[off].c *= inv32;
                }
            } else {
                for (u64 off = off0; off < (u64)(e - s + 1); off += t.pk) {
                    d64_[off].o *= (u64)t.p;
                    d64_[off].c *= t.inv;
                }
            }
            t.next = s + off0 + ((e - t.next) / t.pk + 1) * t.pk;
            if (t.next <= max_x_) theap_.push({t.next, ti});
        }
    }

    template <typename ST, typename ET>
    void run_flat_cursors(u64 s, u64 e, ET* d) {
        const size_t np = bsp_.size();
        for (size_t k = 0; k < np; ++k) {
            if (bscur_[k] > e) continue;
            const u32 p = bsp_[k];
            const ST inv = (ST)binv_[k];
            const ST mul = (ST)(p - 1);
            u64 off = bscur_[k] - s;
            for (; off < (u64)(e - s + 1); off += p) {
                d[off].o *= mul;
                d[off].c *= inv;
            }
            bscur_[k] = s + off;
        }
    }

    void sieve32(u64 s, u64 e) {
        const size_t n = (size_t)(e - s + 1);
        CNT_INC(cnt_.stream_blocks);
        CNT_ADD(cnt_.stream_elems, (unsigned long long)n);
        d32_.resize(n);
        SP_T(0);
        for (size_t j = 0; j < n; ++j) {
            const u64 v = s + (u64)j;
            const u32 t = (u32)__builtin_ctzll(v);
            d32_[j].o = (u32)(1ull << (t ? t - 1 : 0));
            d32_[j].c = (u32)(v >> t);
        }
        SP_ADD(0);
        SP_T(1);
        small_primes<u32>(s, e, d32_.data());
        SP_ADD(1);
        SP_T(2);
        run_flat_cursors<u32>(s, e, d32_.data());
        single_hit_events<u32>(d32_.data());
        powers_take_due(s, e);
        SP_ADD(2);
    }

    void sieve64(u64 s, u64 e) {
        const size_t n = (size_t)(e - s + 1);
        CNT_INC(cnt_.stream_blocks);
        CNT_ADD(cnt_.stream_elems, (unsigned long long)n);
        d64_.resize(n);
        SP_T(0);
        for (size_t j = 0; j < n; ++j) {
            const u64 v = s + (u64)j;
            const u32 t = (u32)__builtin_ctzll(v);
            d64_[j].o = (u64)1 << (t ? t - 1 : 0);
            d64_[j].c = v >> t;
        }
        SP_ADD(0);
        SP_T(1);
        small_primes<u64>(s, e, d64_.data());
        SP_ADD(1);
        SP_T(2);
        run_flat_cursors<u64>(s, e, d64_.data());
        single_hit_events<u64>(d64_.data());
        powers_take_due(s, e);
        SP_ADD(2);
    }

    u64 block_ = 8192;
    u64 max_x_ = 0;
    u64 cur_ = 0;
    u128 acc_ = 0;
    u64 start_ = 1;
    u64 block_lo_ = 0, block_hi_ = 0, block_pos_ = 0;
    size_t consumed_ = 0;
    bool block32_ = true;
    u32 block_log_ = 0;
    u32 chunk_log_ = 7;  // chunk = 2^chunk_log_ segments (measured optimum: 2M elements)
    u64 chunk_lo_ = 0, chunk_hi_ = 0;
    bool chunk_ready_ = false;
    u32 blk_idx_ = 0;
    std::vector<u32> bsp_;
    std::vector<u64> binv_;
    std::vector<u64> bscur_;
    std::vector<u32> lsp_;
    std::vector<u64> linv_;
    std::vector<u64> lcur_;
    std::vector<Task> tasks_;
    std::priority_queue<std::pair<u64, std::uint32_t>,
                        std::vector<std::pair<u64, std::uint32_t>>,
                        std::greater<std::pair<u64, std::uint32_t>>>
        theap_;
    std::vector<HitEv> ev1_;
    std::vector<u32> ev1_start_;
    std::vector<Oc32> d32_;
    std::vector<Oc64> d64_;
    Cnt cnt_;
};
