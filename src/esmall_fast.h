// esmall_fast.h -- vectorised kernels for the E_small phase of the streaming
// solver (solver2.h).
//
// The techniques are ported from other_methods/fast1e13.cpp (the optimised
// phimu-family state pass):
//
//  * exact floor(Ni / x) by a *double* division (or up-rounded reciprocal)
//    followed by an integer fix-up test; the quotient is converted to 32 bits
//    with one instruction (this is what makes the AVX2 version possible);
//  * c_k(q) evaluated through the wheel closed form
//        c_k(q) = phi(P) * floor(q/P) + cw[q mod P]
//    where floor(q/P) is obtained by a second double multiplication and the
//    remainder by one 32-bit multiply-subtract;
//  * independent states are processed eight at a time in the rough-r walk so
//    that a single reciprocal 1/r serves eight quotients and the dense Phi
//    lookups are done with two AVX2 gathers.
//
// All arithmetic is exact: every approximate (floating point) quotient is
// verified with integer products and a scalar exact recomputation is used in
// the (rare) boundary cases.
#pragma once

#include <cstdint>
#include <cstring>
#include <vector>

#include <immintrin.h>

#include "numbers.h"
#include "sieve.h"
#include "wheel.h"

namespace esfast {

// Next double above 1/d, as in fast1e13.cpp.
inline double up_recip(u64 d) {
    double x = 1.0 / (double)d;
    u64 b;
    std::memcpy(&b, &x, 8);
    ++b;
    std::memcpy(&x, &b, 8);
    return x;
}

// Ascending iterator over rough numbers (residues coprime to the wheel
// modulus) using the wheel tables.
struct RoughWalk {
    const Wheel* w = nullptr;
    u64 rbase = 0;
    u32 idx = 0;
    u64 r = 0;
    inline void start(u64 r0) {
        const u64 P = w->P;
        const u32 phiP = (u32)w->phiP;
        rbase = w->div_p(r0) * P;
        idx = w->next_idx[(u32)(r0 - rbase)];
        if (idx == phiP) {
            idx = 0;
            rbase += P;
        }
        r = rbase + w->res_list[idx];
    }
    inline void next() {
        const u64 P = w->P;
        if (++idx == (u32)w->phiP) {
            idx = 0;
            rbase += P;
        }
        r = rbase + w->res_list[idx];
    }
};

// Sum_{x=1..x0} phi[x] * c_k(floor(Ni/x)) (exact, mod 2^128 it is exact).
// Requires k == wheel.w (no extra primes) and Ni < 2^52.
inline u128 part1(const Wheel& W, const std::vector<u32>& phi, u64 Ni, u64 x0,
                  u64* fixups = nullptr) {
    u128 s = 0;
    const u32* ph = phi.data();
    const u64 xs = (Ni >> 31) + 1;  // first x with floor(Ni/x) < 2^31
    u64 x = 1;
    const u64 head = (xs < x0 + 1) ? xs : (x0 + 1);
    for (; x < head; ++x) s += (u128)ph[x] * W.ck64(Ni / x);
#if defined(__AVX2__)
    if (x <= x0) {
        const __m256i vP = _mm256_set1_epi32((int)W.P);
        const __m256i vphiP = _mm256_set1_epi32((int)W.phiP);
        const __m256i vPm1 = _mm256_sub_epi32(vP, _mm256_set1_epi32(1));
        const __m256i vmask32 = _mm256_set1_epi64x(0xFFFFFFFFll);
        const __m256i zero = _mm256_setzero_si256();
        const __m256d vNi = _mm256_set1_pd((double)Ni);
        const __m256d vPinv = _mm256_set1_pd(up_recip(W.P));
        const __m256i vNi64 = _mm256_set1_epi64x((long long)Ni);
        const __m256i iota = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        __m256i acc0 = zero, acc1 = zero;  // 4+4 lanes of 64-bit partial sums
        u32 since_flush = 0;
        for (; x + 8 <= x0 + 1; x += 8) {
            const __m256i xv = _mm256_add_epi32(_mm256_set1_epi32((int)x), iota);
            // ---- q = floor(Ni / x), exact ----
            const __m256d qlo = _mm256_div_pd(vNi, _mm256_cvtepi32_pd(_mm256_castsi256_si128(xv)));
            const __m256d qhi = _mm256_div_pd(vNi, _mm256_cvtepi32_pd(_mm256_extracti128_si256(xv, 1)));
            const __m256i qv = _mm256_set_m128i(_mm256_cvttpd_epi32(qhi),
                                                _mm256_cvttpd_epi32(qlo));
            const __m256i pe = _mm256_mul_epu32(qv, xv);
            const __m256i po = _mm256_mul_epu32(_mm256_srli_epi64(qv, 32),
                                                _mm256_srli_epi64(xv, 32));
            const __m256i xe = _mm256_and_si256(xv, vmask32);
            const __m256i xo = _mm256_srli_epi64(xv, 32);
            const __m256i b1e = _mm256_cmpgt_epi64(pe, vNi64);
            const __m256i b1o = _mm256_cmpgt_epi64(po, vNi64);
            const __m256i b2e = _mm256_cmpgt_epi64(_mm256_add_epi64(pe, xe), vNi64);
            const __m256i b2o = _mm256_cmpgt_epi64(_mm256_add_epi64(po, xo), vNi64);
            const __m256i bade = _mm256_or_si256(b1e, _mm256_cmpeq_epi64(b2e, zero));
            const __m256i bado = _mm256_or_si256(b1o, _mm256_cmpeq_epi64(b2o, zero));
            if (_mm256_movemask_epi8(_mm256_or_si256(bade, bado))) {
                if (fixups) ++*fixups;
                for (int k = 0; k < 8; ++k) {
                    const u64 xx = x + (u64)k;
                    s += (u128)ph[xx] * W.ck64(Ni / xx);
                }
                continue;
            }
            // ---- c = c_k(q) = phiP*floor(q/P) + cw[q mod P] ----
            const __m256d t0 = _mm256_mul_pd(
                _mm256_cvtepi32_pd(_mm256_castsi256_si128(qv)), vPinv);
            const __m256d t1 = _mm256_mul_pd(
                _mm256_cvtepi32_pd(_mm256_extracti128_si256(qv, 1)), vPinv);
            const __m256i u = _mm256_set_m128i(_mm256_cvttpd_epi32(t1),
                                               _mm256_cvttpd_epi32(t0));
            const __m256i r = _mm256_sub_epi32(qv, _mm256_mullo_epi32(u, vP));
            const __m256i rok = _mm256_and_si256(
                _mm256_cmpgt_epi32(r, _mm256_set1_epi32(-1)),
                _mm256_cmpgt_epi32(vP, r));
            if (_mm256_movemask_epi8(rok) != -1) {  // 0 <= r < P failed
                if (fixups) ++*fixups;
                for (int k = 0; k < 8; ++k) {
                    const u64 xx = x + (u64)k;
                    s += (u128)ph[xx] * W.ck64(Ni / xx);
                }
                continue;
            }
            const __m256i cw = _mm256_i32gather_epi32((const int*)W.cw.data(), r, 4);
            const __m256i cv = _mm256_add_epi32(_mm256_mullo_epi32(u, vphiP), cw);
            // ---- accumulate phi[x] * c_k(q) ----
            const __m256i p8 = _mm256_loadu_si256((const __m256i*)(ph + x));
            acc0 = _mm256_add_epi64(acc0, _mm256_mul_epu32(p8, cv));
            acc1 = _mm256_add_epi64(
                acc1, _mm256_mul_epu32(_mm256_srli_epi64(p8, 32),
                                       _mm256_srli_epi64(cv, 32)));
            if (++since_flush == 128) {
                since_flush = 0;
                alignas(32) u64 t[8];
                _mm256_store_si256((__m256i*)t, acc0);
                _mm256_store_si256((__m256i*)(t + 4), acc1);
                for (int k = 0; k < 8; ++k) s += (u128)t[k];
                acc0 = zero;
                acc1 = zero;
            }
        }
        {
            alignas(32) u64 t[8];
            _mm256_store_si256((__m256i*)t, acc0);
            _mm256_store_si256((__m256i*)(t + 4), acc1);
            for (int k = 0; k < 8; ++k) s += (u128)t[k];
        }
        for (; x <= x0; ++x) s += (u128)ph[x] * W.ck64(Ni / x);
        (void)vPm1;
    }
#endif
    return s;
}

// Per-state inputs of the rough-r walk (the "part 2" of the split branch).
struct WalkState {
    u64 Ni = 0;  // < 2^52
    u64 r0 = 0;  // lower bound (exclusive)
    u64 Q = 0;   // upper bound (inclusive)
};

// Packed prefix table of Phi: delta[t] = Phi(t) - base[t >> SH] (u32) with
// base[j] = Phi(j << SH) (u64).  This halves the memory traffic of the r-walk
// lookups (the fast1e13 dense table uses the same trick); requires
// (1 << SH) * D < 2^32 so that the deltas fit 32 bits.
struct PhiPack {
    static const int SH = 5;  // 32 entries per base
    std::vector<u32> delta;
    std::vector<u64> base;
    void build(const std::vector<u64>& Phi) {
        const size_t n = Phi.size();
        delta.resize(n);
        base.assign((n >> SH) + 2, 0);
        for (size_t j = 0; j < base.size(); ++j) {
            const size_t t0 = j << SH;
            base[j] = (t0 < n) ? Phi[t0] : 0;
            const size_t lim = ((t0 + ((size_t)1 << SH)) < n) ? ((size_t)1 << SH) : (n > t0 ? n - t0 : 0);
            for (size_t k = 0; k < lim; ++k) delta[t0 + k] = (u32)(Phi[t0 + k] - base[j]);
        }
    }
    inline u64 get(u64 t) const { return base[t >> SH] + (u64)delta[t]; }
    u64 bytes() const { return delta.size() * 4 + base.size() * 8; }
};

// out[k] += sum_{rough r in (r0_k, Q_k]} Phi[floor(Ni_k / r)]
// Exact.  With cnt == 8 the common part of the ranges is walked once for all
// eight states (one 1/r for eight quotients, packed AVX2 gathers per step).
inline void rwalk_batch_p(const Wheel& W, const PhiPack& pack,
                          const WalkState* st, int cnt, u128* out,
                          u64* fixups = nullptr) {
    u64 Rlo = 0, Rhi = ~(u64)0;
    for (int k = 0; k < cnt; ++k) {
        if (st[k].r0 > Rlo) Rlo = st[k].r0;
        if (st[k].Q < Rhi) Rhi = st[k].Q;
    }
    if (Rhi <= Rlo) {
        for (int k = 0; k < cnt; ++k) {
            if (st[k].Q <= st[k].r0) continue;
            RoughWalk it;
            it.w = &W;
            it.start(st[k].r0 + 1);
            while (it.r <= st[k].Q) {
                out[k] += (u128)pack.get(st[k].Ni / it.r);
                it.next();
            }
        }
        return;
    }
    for (int k = 0; k < cnt; ++k) {
        const u64 hi = (st[k].Q < Rlo) ? st[k].Q : Rlo;
        if (hi > st[k].r0) {
            RoughWalk it;
            it.w = &W;
            it.start(st[k].r0 + 1);
            while (it.r <= hi) {
                out[k] += (u128)pack.get(st[k].Ni / it.r);
                it.next();
            }
        }
        const u64 lo = (st[k].r0 > Rhi) ? st[k].r0 : Rhi;
        if (st[k].Q > lo) {
            RoughWalk it;
            it.w = &W;
            it.start(lo + 1);
            while (it.r <= st[k].Q) {
                out[k] += (u128)pack.get(st[k].Ni / it.r);
                it.next();
            }
        }
    }
#if defined(__AVX2__)
    if (cnt == 8) {
        const __m256i vmask32 = _mm256_set1_epi64x(0xFFFFFFFFll);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vNie = _mm256_set_epi64x((long long)st[6].Ni, (long long)st[4].Ni,
                                               (long long)st[2].Ni, (long long)st[0].Ni);
        const __m256i vNio = _mm256_set_epi64x((long long)st[7].Ni, (long long)st[5].Ni,
                                               (long long)st[3].Ni, (long long)st[1].Ni);
        const __m256d vNid0 = _mm256_set_pd((double)st[3].Ni, (double)st[2].Ni,
                                            (double)st[1].Ni, (double)st[0].Ni);
        const __m256d vNid1 = _mm256_set_pd((double)st[7].Ni, (double)st[6].Ni,
                                            (double)st[5].Ni, (double)st[4].Ni);
        __m256i accA = zero, accB = zero;
        u32 since_flush = 0;
        RoughWalk it;
        it.w = &W;
        it.start(Rlo + 1);
        while (it.r <= Rhi) {
            const __m256d vr = _mm256_set1_pd(up_recip(it.r));
            const __m128i q0 = _mm256_cvttpd_epi32(_mm256_mul_pd(vNid0, vr));
            const __m128i q1 = _mm256_cvttpd_epi32(_mm256_mul_pd(vNid1, vr));
            const __m256i qv = _mm256_set_m128i(q1, q0);
            const __m256i qe = _mm256_and_si256(qv, vmask32);
            const __m256i qo = _mm256_srli_epi64(qv, 32);
            const __m256i vr64 = _mm256_set1_epi64x((long long)it.r);
            const __m256i pe = _mm256_mul_epu32(qe, vr64);
            const __m256i po = _mm256_mul_epu32(qo, vr64);
            const __m256i b1e = _mm256_cmpgt_epi64(pe, vNie);
            const __m256i b1o = _mm256_cmpgt_epi64(po, vNio);
            const __m256i b2e = _mm256_cmpgt_epi64(_mm256_add_epi64(pe, vr64), vNie);
            const __m256i b2o = _mm256_cmpgt_epi64(_mm256_add_epi64(po, vr64), vNio);
            const __m256i bad = _mm256_or_si256(
                _mm256_or_si256(b1e, b1o),
                _mm256_or_si256(_mm256_cmpeq_epi64(b2e, zero),
                                _mm256_cmpeq_epi64(b2o, zero)));
            if (_mm256_movemask_epi8(bad)) {
                if (fixups) ++*fixups;
                for (int k = 0; k < 8; ++k) out[k] += (u128)pack.get(st[k].Ni / it.r);
            } else {
                // Phi(q) = base[q >> SH] + delta[q]
                const __m256i dA = _mm256_cvtepu32_epi64(
                    _mm_i32gather_epi32((const int*)pack.delta.data(), q0, 4));
                const __m256i dB = _mm256_cvtepu32_epi64(
                    _mm_i32gather_epi32((const int*)pack.delta.data(), q1, 4));
                const __m256i bA = _mm256_i32gather_epi64(
                    (const long long*)pack.base.data(), _mm_srli_epi32(q0, PhiPack::SH), 8);
                const __m256i bB = _mm256_i32gather_epi64(
                    (const long long*)pack.base.data(), _mm_srli_epi32(q1, PhiPack::SH), 8);
                accA = _mm256_add_epi64(accA, _mm256_add_epi64(bA, dA));
                accB = _mm256_add_epi64(accB, _mm256_add_epi64(bB, dB));
                if (++since_flush == 16384) {
                    since_flush = 0;
                    alignas(32) u64 t[8];
                    _mm256_store_si256((__m256i*)t, accA);
                    _mm256_store_si256((__m256i*)(t + 4), accB);
                    for (int k = 0; k < 8; ++k) out[k] += (u128)t[k];
                    accA = zero;
                    accB = zero;
                }
            }
            it.next();
        }
        alignas(32) u64 t[8];
        _mm256_store_si256((__m256i*)t, accA);
        _mm256_store_si256((__m256i*)(t + 4), accB);
        for (int k = 0; k < 8; ++k) out[k] += (u128)t[k];
        return;
    }
#endif
    for (int k = 0; k < cnt; ++k) {
        RoughWalk it;
        it.w = &W;
        it.start(Rlo + 1);
        while (it.r <= Rhi) {
            out[k] += (u128)pack.get(st[k].Ni / it.r);
            it.next();
        }
    }
}

// out[k] += sum_{rough r in (r0_k, Q_k]} Phi[floor(Ni_k / r)]
// Exact.  With cnt == 8 the common part of the ranges is walked once for all
// eight states (one 1/r for eight quotients, two AVX2 gathers per step).
inline void rwalk_batch(const Wheel& W, const std::vector<u64>& Phi,
                        const WalkState* st, int cnt, u128* out,
                        u64* fixups = nullptr) {
    const u64* ph = Phi.data();
    u64 Rlo = 0, Rhi = ~(u64)0;
    for (int k = 0; k < cnt; ++k) {
        if (st[k].r0 > Rlo) Rlo = st[k].r0;
        if (st[k].Q < Rhi) Rhi = st[k].Q;
    }
    if (Rhi <= Rlo) {
        // Ranges do not overlap: fall back to independent scalar walks.
        for (int k = 0; k < cnt; ++k) {
            if (st[k].Q <= st[k].r0) continue;
            RoughWalk it;
            it.w = &W;
            it.start(st[k].r0 + 1);
            while (it.r <= st[k].Q) {
                out[k] += (u128)ph[st[k].Ni / it.r];
                it.next();
            }
        }
        return;
    }
    // ---- per-state edge ranges (scalar, exact) ----
    for (int k = 0; k < cnt; ++k) {
        const u64 hi = (st[k].Q < Rlo) ? st[k].Q : Rlo;
        if (hi > st[k].r0) {
            RoughWalk it;
            it.w = &W;
            it.start(st[k].r0 + 1);
            while (it.r <= hi) {
                out[k] += (u128)ph[st[k].Ni / it.r];
                it.next();
            }
        }
        const u64 lo = (st[k].r0 > Rhi) ? st[k].r0 : Rhi;
        if (st[k].Q > lo) {
            RoughWalk it;
            it.w = &W;
            it.start(lo + 1);
            while (it.r <= st[k].Q) {
                out[k] += (u128)ph[st[k].Ni / it.r];
                it.next();
            }
        }
    }
#if defined(__AVX2__)
    if (cnt == 8) {
        const __m256i vmask32 = _mm256_set1_epi64x(0xFFFFFFFFll);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i vNie = _mm256_set_epi64x((long long)st[6].Ni, (long long)st[4].Ni,
                                               (long long)st[2].Ni, (long long)st[0].Ni);
        const __m256i vNio = _mm256_set_epi64x((long long)st[7].Ni, (long long)st[5].Ni,
                                               (long long)st[3].Ni, (long long)st[1].Ni);
        const __m256d vNid0 = _mm256_set_pd((double)st[3].Ni, (double)st[2].Ni,
                                            (double)st[1].Ni, (double)st[0].Ni);
        const __m256d vNid1 = _mm256_set_pd((double)st[7].Ni, (double)st[6].Ni,
                                            (double)st[5].Ni, (double)st[4].Ni);
        __m256i accA = zero, accB = zero;  // states 0..3, states 4..7
        u32 since_flush = 0;
        RoughWalk it;
        it.w = &W;
        it.start(Rlo + 1);
        while (it.r <= Rhi) {
            const __m256d vr = _mm256_set1_pd(up_recip(it.r));
            const __m128i q0 = _mm256_cvttpd_epi32(_mm256_mul_pd(vNid0, vr));
            const __m128i q1 = _mm256_cvttpd_epi32(_mm256_mul_pd(vNid1, vr));
            const __m256i qv = _mm256_set_m128i(q1, q0);
            const __m256i qe = _mm256_and_si256(qv, vmask32);
            const __m256i qo = _mm256_srli_epi64(qv, 32);
            const __m256i vr64 = _mm256_set1_epi64x((long long)it.r);
            const __m256i pe = _mm256_mul_epu32(qe, vr64);
            const __m256i po = _mm256_mul_epu32(qo, vr64);
            const __m256i b1e = _mm256_cmpgt_epi64(pe, vNie);
            const __m256i b1o = _mm256_cmpgt_epi64(po, vNio);
            const __m256i b2e = _mm256_cmpgt_epi64(_mm256_add_epi64(pe, vr64), vNie);
            const __m256i b2o = _mm256_cmpgt_epi64(_mm256_add_epi64(po, vr64), vNio);
            const __m256i bad = _mm256_or_si256(
                _mm256_or_si256(b1e, b1o),
                _mm256_or_si256(_mm256_cmpeq_epi64(b2e, zero),
                                _mm256_cmpeq_epi64(b2o, zero)));
            if (_mm256_movemask_epi8(bad)) {
                if (fixups) ++*fixups;
                for (int k = 0; k < 8; ++k) out[k] += (u128)ph[st[k].Ni / it.r];
            } else {
                accA = _mm256_add_epi64(
                    accA, _mm256_i32gather_epi64((const long long*)ph, q0, 8));
                accB = _mm256_add_epi64(
                    accB, _mm256_i32gather_epi64((const long long*)ph, q1, 8));
                if (++since_flush == 16384) {
                    since_flush = 0;
                    alignas(32) u64 t[8];
                    _mm256_store_si256((__m256i*)t, accA);
                    _mm256_store_si256((__m256i*)(t + 4), accB);
                    for (int k = 0; k < 8; ++k) out[k] += (u128)t[k];
                    accA = zero;
                    accB = zero;
                }
            }
            it.next();
        }
        alignas(32) u64 t[8];
        _mm256_store_si256((__m256i*)t, accA);
        _mm256_store_si256((__m256i*)(t + 4), accB);
        for (int k = 0; k < 8; ++k) out[k] += (u128)t[k];
        return;
    }
#endif
    // scalar fallback for partial batches
    for (int k = 0; k < cnt; ++k) {
        RoughWalk it;
        it.w = &W;
        it.start(Rlo + 1);
        while (it.r <= Rhi) {
            out[k] += (u128)ph[st[k].Ni / it.r];
            it.next();
        }
    }
}

}  // namespace esfast
