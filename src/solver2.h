// solver2.h -- streaming solver (optimized version).
//
// Same math as the frozen baseline (baseline_v2/), but with the hot loops
// optimized:
//   * Phi stream uses the modular-inverse totient kernel (no per-prime
//     division, p=2 deferred);
//   * h(j) is sieved only over rough j through the wheel gap tables;
//   * pass A iterates quotient values x = floor(N/j) instead of every j,
//     summing h over the corresponding j-interval with prefix sums;
//   * c_k(N/(i x)) uses 64-bit divisions when the dividend fits in u64.
//
//   Phi(N) = sum_{i in I} mu(i) H_k(N/i) - E_small - E_mid   (mod 2^128),
//   I = { rough i <= D },  D = floor(N/(U+1)),  U around N^(2/3),
//   E_small = sum_{i in I} mu(i) [ sum_{x<=D} phi(x) c_k(N/(i x))
//                                  - Phi(D) c_k(N/(i(D+1))) ],
//   E_mid   = sum_{j rough, D<j<=N/(D+1)} h(j) Phi(N/j),
//             h(j) = sum_{i in I, i|j} mu(i).
//
// Memory stays O(N^(1/3) + block + segment), with no N^(1/2)-scale table.
#pragma once

#include <cstdint>
#include <vector>

#include "counters.h"
#include "esmall_fast.h"
#include "numbers.h"
#include "phi_stream.h"
#include "rough_count.h"
#include "sieve.h"
#include "wheel.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>


#ifdef _OPENMP
#include <omp.h>
#endif


// Phase timers.  Always compiled in (a handful of clock reads per solve) and
// recorded into SolveStats2 so main can append them to the counter log; printed to
// stderr only for the top-level solve (stats != nullptr).
struct ProfTimes {
    double build_hsum = 0, esmall = 0, prep = 0, bases = 0;
    double passA_cpu = 0, passB_cpu = 0, passes = 0, total = 0;
};


struct SolveParams2 {
    int k = 6;
    u128 U = 0;          // 0 => (floor cbrt(N))^2
    u64 block_phi = 0;   // 0 => auto
    u64 seg_h = 0;       // 0 => auto
    u64 small_direct = 1000;
    u64 max_d = 200000000ull;
    u64 smallc = 1;                 // 0 = off; 1 = use smallC up to sqrt(N)
    u64 hr_all = 0;                 // 1 = sieve rough_mu over all odd multiples + rough mask
    int threads = 1;                // worker threads (OpenMP)
    u64 smallc_bytes = 3ull << 30;  // memory cap for the smallC table
    int es_fast = -1;               // -1 = auto, 0 = off, 1 = force on
};

struct SolveStats2 {
    u128 N = 0, U = 0, D = 0, Uj = 0;
    u64 J0 = 0, num_I = 0;
    u64 seg_h = 0, block_phi = 0;
    int cal_mode = 0;
    int h_bound = 0;  // exact extremal |h| (int8 safety)
    ProfTimes prof;
    Cnt cnt;
    int smallc_on = 0;
    u64 smallc_bytes = 0, smallc_bound = 0;
    u128 Hpos = 0, Hneg = 0, Esp = 0, Esn = 0, Emp = 0, Emn = 0;
    u128 EmpA = 0, EmnA = 0, EmpB = 0, EmnB = 0;
    u64 es_fixups = 0;   // float-division fix-ups taken by the fast E_small path
};

enum class SolveStatus2 {
    kOk = 0,
    kBadWheel = 1,
    kBadParams = 2,
    kTooBig = 3,
};

// Exact extremal |h| (and max |partial sum|) over all rough j <= Uj.
//
// h(j) = sum_{i | j, i <= D} mu(i) = sum over divisor subsets with product <= D of
// (-1)^|S|.  The allowed subsets form a down-set, which is largest when the primes
// are the smallest ones, so enumerating the subsets of the w smallest tail primes
// (w = number of distinct prime factors) bounds every j.  The sieve writes divisors
// in increasing order, so the running partial sums are bounded too.
// Returns the maximum |partial sum|; int8 storage is safe iff this is <= 120.
inline int h_bound_max(u64 Uj, u64 D, const std::vector<u32>& primes) {
    std::vector<u64> tail;
    for (u32 p : primes) {
        if (p > 13) tail.push_back((u64)p);
    }
    int best = 1;
    for (size_t w = 1; w <= tail.size() && w <= 10; ++w) {
        u64 prod = 1;
        bool fits = true;
        for (size_t t = 0; t < w; ++t) {
            if (prod > Uj / tail[t]) {
                fits = false;
                break;
            }
            prod *= tail[t];
        }
        if (!fits) break;
        const u64 n = 1ull << w;
        std::vector<std::pair<u64, int>> items;
        items.reserve((size_t)n);
        for (u64 mask = 0; mask < n; ++mask) {
            u64 pr = 1;
            int bits = 0;
            bool over = false;
            for (size_t t = 0; t < w; ++t) {
                if ((mask >> t) & 1) {
                    ++bits;
                    if (pr > D / tail[t]) {
                        over = true;
                        break;
                    }
                    pr *= tail[t];
                }
            }
            if (!over) items.push_back({pr, (bits & 1) ? -1 : 1});
        }
        std::sort(items.begin(), items.end());
        int run = 0, mx = 0;
        for (const auto& it : items) {
            run += it.second;
            const int a = run < 0 ? -run : run;
            if (a > mx) mx = a;
        }
        if (mx > best) best = mx;
    }
    return best;
}

inline u64 pow2_le(u64 v) {
    u64 p = 1;
    while ((p << 1) <= v && p < (u64)1 << 40) p <<= 1;
    return p;
}

inline u64 clamp_u64(u128 v, u64 lo, u64 hi) {
    if (v < (u128)lo) return lo;
    if (v > (u128)hi) return hi;
    return (u64)v;
}

inline SolveStatus2 solve_phi_mod(u128 N, const SolveParams2& par, u128& r_mod,
                                  SolveStats2* stats = nullptr);

// Exact Phi(y) mod 2^128 at one point (used for chunk boundaries when threaded).
inline u128 phi_point(u128 y) {
    if (y == 0) return 0;
    SolveParams2 p;
    p.k = 6;
    p.threads = 1;
    u128 r = 0;
    SolveStatus2 rc = solve_phi_mod(y, p, r, nullptr);
    return (rc == SolveStatus2::kOk) ? r : 0;
}

inline SolveStatus2 solve_phi_mod(u128 N, const SolveParams2& par, u128& r_mod,
                                  SolveStats2* stats) {
    Wheel wheel;
    if (!wheel.build(par.k)) return SolveStatus2::kBadWheel;

    if (N <= (u128)par.small_direct) {
        PhiTables t;
        if (!build_phi_tables((u64)N, wheel.primes, t)) return SolveStatus2::kTooBig;
        r_mod = (u128)t.Phi[(size_t)N];
        if (stats) {
            *stats = SolveStats2();
            stats->N = N;
        }
        return SolveStatus2::kOk;
    }

    u64 c = icbrt(N);
    u128 U = par.U;
    if (U == 0) {
        // Cost model: E_small = O(N/sqrt(U)) (vectorised fast path), pass A's
        // visit count is U-independent while its updates and pass B scale with
        // U, so the optimum with the fast E_small moved from c^2/6 to about
        // c^2/12 (verified at N=1e17: U=1.79e10 is the measured optimum).
        U = (u128)c * c / 12;
        u128 D0 = N / (U + 1);
        if (D0 > U) U = (u128)c * c / 2;  // small N fallback
    }
    if (U == 0) return SolveStatus2::kBadParams;
    u128 D = N / (U + 1);
    if (D == 0 || D > U) return SolveStatus2::kBadParams;
    u128 Uj = N / (D + 1);
    if (D > (u128)par.max_d) return SolveStatus2::kTooBig;
    if (Uj > (u128)(~(u64)0)) return SolveStatus2::kTooBig;

    PhiTables tab;
    if (!build_phi_tables((u64)D, wheel.primes, tab)) return SolveStatus2::kTooBig;

    const u64 J0 = isqrt128(N);
    const u64 Uj64 = (u64)Uj;
    const u64 D64 = (u64)D;

    u64 lim = isqrt128(Uj);
    std::vector<u32> primes = build_primes(lim);
    std::vector<u32> phi_small = build_phi_small(lim);

    std::vector<u32> I;
    I.reserve(1024);
    for (u64 i = 1; i <= D64; ++i) {
        if (tab.rough[(size_t)i] && tab.mu[(size_t)i] != 0) I.push_back((u32)i);
    }

    const int nt = (par.threads > 1) ? par.threads : 1;
    (void)0;

    const auto _prof_t0 = std::chrono::steady_clock::now();
    auto _prof_prev = _prof_t0;
    ProfTimes _prof;
    auto _prof_mark = [&](double& field, const char* name) {
        const auto now = std::chrono::steady_clock::now();
        field = std::chrono::duration<double>(now - _prof_prev).count();
        _prof_prev = now;
        if (stats) std::fprintf(stderr, "[prof] %-10s %8.2f s\n", name, field);
    };
    // H part: sum_{i in I} mu(i) H_k(N/i), accumulated mod 2^128 (parallel over i).
    u128 Hpos = 0, Hneg = 0;
#ifdef _OPENMP
    if (nt > 1) {
        std::vector<u128> hp((size_t)nt, 0), hn((size_t)nt, 0);
#pragma omp parallel num_threads(nt)
        {
            u128 lp = 0, ln = 0;
#pragma omp for schedule(dynamic, 16)
            for (long long t = 0; t < (long long)I.size(); ++t) {
                u32 i = I[(size_t)t];
                u128 v = wheel.Hk(N / (u128)i);
                if (tab.mu[(size_t)i] > 0) {
                    lp += v;
                } else {
                    ln += v;
                }
            }
            int id = omp_get_thread_num();
            hp[(size_t)id] = lp;
            hn[(size_t)id] = ln;
        }
        for (int t = 0; t < nt; ++t) {
            Hpos += hp[(size_t)t];
            Hneg += hn[(size_t)t];
        }
    } else
#endif
    {
        for (u32 i : I) {
            u128 v = wheel.Hk(N / (u128)i);
            if (tab.mu[(size_t)i] > 0) {
                Hpos += v;
            } else {
                Hneg += v;
            }
        }
    }

    _prof_mark(_prof.build_hsum, "build+hsum");
    // int8 storage for h: exact extremal |h| (subset enumeration over the extremal
    // prime sets).  Refuse sizes outside the provable range instead of overflowing.
    const int hcap = h_bound_max(Uj64, D64, wheel.primes);
    if (hcap > 120) return SolveStatus2::kTooBig;
    const std::vector<u32>& xprimes = wheel.extra_primes;
    // E_small, after summation by parts:
    //   sum_{x<=D} phi(x) c_k(N/(i x)) - Phi(D) c_k(N/(i(D+1))).
    // Most arguments are <= sqrt(N): answer those from the smallC table.
    RoughCount rank;
    const u64 B = J0;  // sqrt(N) (rounded down)
    bool use_rank = false;
    if (par.smallc != 0 && B >= 2) {
        u64 bytes_est = B / 16 + B / 32 + 64;  // bits (u64 words) + one u32 prefix per word
        // The rank table wins while it is cache-resident (~<=16 MB); beyond that
        // the table-free wheel formulas are faster (and save sqrt(N) memory).
        if (bytes_est <= par.smallc_bytes && bytes_est <= (16u << 20)) {
            rank.build(B, wheel.primes, nt);
            use_rank = rank.ready();
        }
    }
    if (const char* ev = std::getenv("PHISUM_NORANK")) {
        if (std::atoi(ev) != 0) use_rank = false;
    }

    u128 Esp = 0, Esn = 0;
    Cnt ecount;
    const u128 PhiD = (u128)tab.Phi[(size_t)D64];
    const u128 u64max = (u128)(~(u64)0);
    const bool can_split = (D64 <= B);
    // rough r walk in [r1, r2] using the wheel residue cycle (no table needed)
    auto walk_rough = [&](u64 r1, u64 r2, u128 Ni, u128 PhiX0, u128& s, Cnt& cnt) {
        const u64 wP = wheel.P;
        const u32 wN = (u32)wheel.phiP;
        const std::uint16_t* wRL = wheel.res_list.data();
        const std::uint16_t* wNX = wheel.next_idx.data();
        u64 rbase = wheel.div_p(r1) * wP;
        u32 idx = wNX[(u32)(r1 - rbase)];
        if (idx == wN) {
            idx = 0;
            rbase += wP;
        }
        u64 r = rbase + wRL[idx];
        while (r <= r2) {
            bool ok = true;
            if (!xprimes.empty()) {
                for (u32 p : xprimes) {
                    if ((r % p) == 0) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                CNT_INC(cnt.es_rwalk);
                const u64 t = div_u128_u64(Ni, r);
                s += (u128)tab.Phi[(size_t)t] - PhiX0;
            }
            if (++idx == wN) {
                idx = 0;
                rbase += wP;
            }
            r = rbase + wRL[idx];
        }
    };
    auto esmall_one = [&](u32 i, Cnt& cnt) -> u128 {
        u128 Ni = N / (u128)i;
        u128 s = 0;
        // optimal split: x0^2 ~ delta * Ni (delta = rough density), clamped
        u64 x0 = isqrt128(Ni / 6);
        if (x0 == 0) x0 = 1;
        if (x0 > D64) x0 = D64;
        u64 Q = 0, r0 = 0;
        bool split = false;
        if (can_split && x0 < D64) {
            Q = (u64)(Ni / (u128)(x0 + 1));
            r0 = (u64)(Ni / (u128)D64);
            // the rough-r enumeration uses the smallC bitset, so it needs Q <= B
            // (then r0 < Q <= B as well)
            u64 nrough_r = 0;
            if (use_rank && Q <= B) {
                nrough_r = (Q > r0) ? ((u64)rank.count(Q) - (u64)rank.count(r0)) : 0;
            } else {
                nrough_r = (Q > r0) ? (u64)(wheel.ck64(Q) - wheel.ck64(r0)) : 0;
            }
            split = (x0 + nrough_r + 8 < D64);
        }
        if (split) {
            CNT_INC(cnt.es_split);
            const u128 PhiX0 = (u128)tab.Phi[(size_t)x0];
            // x <= x0: quotients are large (few of them exceed B)
            if (Ni <= u64max) {
                const u64 Ni64 = (u64)Ni;
                for (u64 x = 1; x <= x0; ++x) {
                    u64 q = Ni64 / x;
                    CNT_INC(cnt.es_terms);
                    CNT_INC(cnt.es_ck);
                    u128 cv = (use_rank && q <= B) ? (u128)rank.count(q) : wheel.ck64(q);
                    if (use_rank && q <= B) CNT_INC(cnt.es_rank);
                    s += (u128)tab.phi[(size_t)x] * cv;
                }
            } else {
                for (u64 x = 1; x <= x0; ++x) {
                    u128 q = Ni / (u128)x;
                    CNT_INC(cnt.es_terms);
                    CNT_INC(cnt.es_ck);
                    u128 cv = (use_rank && q <= (u128)B)
                                  ? (u128)rank.count((u64)q)
                                  : (q <= u64max ? wheel.ck64((u64)q) : wheel.ck(q));
                    if (use_rank && q <= (u128)B) CNT_INC(cnt.es_rank);
                    s += (u128)tab.phi[(size_t)x] * cv;
                }
            }
            // x > x0: enumerate rough r with floor(Ni/r) > x0
            u64 mb = (Q < r0) ? Q : r0;
            s += (PhiD - PhiX0) *
                 ((use_rank && mb <= B) ? (u128)rank.count(mb) : wheel.ck64(mb));
            if (Q > r0) {
                if (use_rank && Q <= B) {
                    rank.for_rough_in(r0 + 1, Q, [&](u64 r) {
                        CNT_INC(cnt.es_rwalk);
                        u64 t = div_u128_u64(Ni, r);
                        s += (u128)tab.Phi[(size_t)t] - PhiX0;
                    });
                } else {
                    walk_rough(r0 + 1, Q, Ni, PhiX0, s, cnt);
                }
            }
        } else {
            // y = floor(Ni/x) <= B  <=>  x >= floor(Ni/(B+1)) + 1
            u64 xs = D64 + 1;
            if (use_rank) {
                if (Ni <= (u128)B) {
                    xs = 1;
                } else {
                    u128 t = Ni / (u128)(B + 1) + 1;
                    xs = (t > (u128)D64) ? D64 + 1 : (u64)t;
                }
            }
            const u64 xm = (xs < D64 + 1) ? xs : D64 + 1;  // first x with y <= B
            if (Ni <= u64max) {
                const u64 Ni64 = (u64)Ni;
                for (u64 x = 1; x < xm; ++x) {
                    CNT_INC(cnt.es_terms);
                    CNT_INC(cnt.es_ck);
                    s += (u128)tab.phi[(size_t)x] * wheel.ck64(Ni64 / x);
                }
                if (xm <= D64) {
                    for (u64 x = xm; x <= D64; ++x) {
                        CNT_INC(cnt.es_terms);
                        CNT_INC(cnt.es_rank);
                        s += (u128)tab.phi[(size_t)x] * (u128)rank.count(Ni64 / x);
                    }
                }
            } else {
                for (u64 x = 1; x < xm; ++x) {
                    CNT_INC(cnt.es_terms);
                    CNT_INC(cnt.es_ck);
                    u128 q = Ni / (u128)x;
                    if (q <= u64max) {
                        s += (u128)tab.phi[(size_t)x] * wheel.ck64((u64)q);
                    } else {
                        s += (u128)tab.phi[(size_t)x] * wheel.ck(q);
                    }
                }
                for (u64 x = xm; x <= D64; ++x) {
                    CNT_INC(cnt.es_terms);
                    CNT_INC(cnt.es_rank);
                    s += (u128)tab.phi[(size_t)x] * (u128)rank.count((u64)(Ni / (u128)x));
                }
            }
        }
        u128 z = Ni / (u128)(D64 + 1);
        s -= PhiD * ((use_rank && z <= (u128)B) ? (u128)rank.count((u64)z) : wheel.ck(z));
        return s;
    };

    // ---- fast path: vectorised kernels from esmall_fast.h -------------------
    // Techniques ported from other_methods/fast1e13.cpp: exact floor division
    // by double division + integer fix-up, wheel closed form for c_k, and eight
    // independent states sharing one rough-r walk with AVX2 gathers.  Only the
    // split branch with no extra wheel primes and sqrt(N/i) < 2^52 qualifies.
    int es_fast_mode = par.es_fast;
    if (const char* ev = std::getenv("PHISUM_ESFAST")) es_fast_mode = std::atoi(ev);
    struct EsPrep {
        u32 i = 0;
        u64 Ni = 0, x0 = 0, Q = 0, r0 = 0;
        u128 PhiX0 = 0;
        bool ni_ok = false;
    };
    auto es_prep = [&](u32 i) -> EsPrep {
        EsPrep p;
        p.i = i;
        const u128 Ni128 = N / (u128)i;
        p.ni_ok = (Ni128 <= (u128)(~(u64)0));
        p.Ni = (u64)Ni128;
        u64 x0 = isqrt128(Ni128 / 6);
        if (x0 == 0) x0 = 1;
        if (x0 > D64) x0 = D64;
        p.x0 = x0;
        p.Q = (u64)(Ni128 / (u128)(x0 + 1));
        p.r0 = (u64)(Ni128 / (u128)D64);
        p.PhiX0 = (u128)tab.Phi[(size_t)x0];
        return p;
    };
    auto es_fast_ok_prep = [&](const EsPrep& p) -> bool {
        if (es_fast_mode == 0) return false;
        if (wheel.extras.size() != 1) return false;
        if (!can_split) return false;
        if (D64 >= (1ull << 31)) return false;
        if (!p.ni_ok || (u128)p.Ni >= ((u128)1 << 52)) return false;
        if (p.x0 >= D64) return false;
        const u64 nrough_r =
            (p.Q > p.r0) ? (u64)(wheel.ck64(p.Q) - wheel.ck64(p.r0)) : 0;
        return (p.x0 + nrough_r + 8 < D64);
    };
    // E_small(split branch) for a batch of at most 8 states.
    auto es_fast_batch = [&](const u32* ids, int cnt, u128* out, Cnt& cnt_, u64& fix) {
        EsPrep pr[8];
        for (int k = 0; k < cnt; ++k) pr[k] = es_prep(ids[k]);
        for (int k = 0; k < cnt; ++k) {
            u128 s = esfast::part1(wheel, tab.phi, pr[k].Ni, pr[k].x0, &fix);
            const u64 mb = (pr[k].Q < pr[k].r0) ? pr[k].Q : pr[k].r0;
            s += (PhiD - pr[k].PhiX0) * wheel.ck64(mb);
            out[k] = s;
            CNT_ADD(cnt_.es_terms, pr[k].x0);
            CNT_ADD(cnt_.es_ck, pr[k].x0);
            CNT_INC(cnt_.es_split);
        }
        esfast::WalkState ws[8];
        for (int k = 0; k < cnt; ++k) {
            ws[k].Ni = pr[k].Ni;
            ws[k].r0 = pr[k].r0;
            ws[k].Q = pr[k].Q;
        }
        u128 sum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        esfast::rwalk_batch(wheel, tab.Phi, ws, cnt, sum, &fix);
        for (int k = 0; k < cnt; ++k) {
            const u64 nrough_r = (pr[k].Q > pr[k].r0)
                                     ? (u64)(wheel.ck64(pr[k].Q) - wheel.ck64(pr[k].r0))
                                     : 0;
            out[k] += sum[k] - (u128)nrough_r * pr[k].PhiX0;
            const u128 z = (u128)pr[k].Ni / (u128)(D64 + 1);
            out[k] -= PhiD * wheel.ck64(z);
            CNT_ADD(cnt_.es_rwalk, nrough_r);
        }
    };
    // Task list: batches of eight consecutive fast states, singletons otherwise.
    struct EsTask {
        int kind;  // 0 = old scalar path, 1 = fast batch of `cnt` states
        size_t j;
        int cnt;
    };
    std::vector<EsTask> etasks;
    etasks.reserve(I.size());
    size_t jfast = I.size();
    if (es_fast_mode != 0) {
        for (size_t j = 0; j < I.size(); ++j) {
            if (es_fast_ok_prep(es_prep(I[j]))) {
                jfast = j;
                break;
            }
        }
    }
    for (size_t j = 0; j < jfast; ++j) etasks.push_back({0, j, 1});
    for (size_t j = jfast; j < I.size(); j += 8) {
        const int cnt = (int)((I.size() - j < 8) ? (I.size() - j) : 8);
        bool allok = true;
        for (int k = 0; k < cnt; ++k) {
            if (!es_fast_ok_prep(es_prep(I[j + (size_t)k]))) {
                allok = false;
                break;
            }
        }
        if (allok) {
            etasks.push_back({1, j, cnt});
        } else {
            for (int k = 0; k < cnt; ++k) etasks.push_back({0, j + (size_t)k, 1});
        }
    }
    u64 es_fixups = 0;
#ifdef _OPENMP
    if (nt > 1) {
        std::vector<u128> ep((size_t)nt, 0), en((size_t)nt, 0);
        std::vector<Cnt> ec((size_t)nt);
        std::vector<u64> ef((size_t)nt, 0);
#pragma omp parallel num_threads(nt)
        {
            u128 lp = 0, ln = 0;
            Cnt lc;
            u64 lfix = 0;
#pragma omp for schedule(dynamic, 4)
            for (long long t = 0; t < (long long)etasks.size(); ++t) {
                const EsTask& tk = etasks[(size_t)t];
                if (tk.kind == 0) {
                    u32 i = I[tk.j];
                    u128 s = esmall_one(i, lc);
                    if (tab.mu[(size_t)i] > 0) {
                        lp += s;
                    } else {
                        ln += s;
                    }
                } else {
                    u32 ids[8];
                    u128 out[8];
                    for (int k = 0; k < tk.cnt; ++k) ids[k] = I[tk.j + (size_t)k];
                    es_fast_batch(ids, tk.cnt, out, lc, lfix);
                    for (int k = 0; k < tk.cnt; ++k) {
                        if (tab.mu[(size_t)ids[k]] > 0) {
                            lp += out[k];
                        } else {
                            ln += out[k];
                        }
                    }
                }
            }
            int id = omp_get_thread_num();
            ep[(size_t)id] = lp;
            en[(size_t)id] = ln;
            ec[(size_t)id] = lc;
            ef[(size_t)id] = lfix;
        }
        for (int t = 0; t < nt; ++t) {
            Esp += ep[(size_t)t];
            Esn += en[(size_t)t];
            ecount.add(ec[(size_t)t]);
            es_fixups += ef[(size_t)t];
        }
    } else
#endif
    {
        for (const EsTask& tk : etasks) {
            if (tk.kind == 0) {
                u32 i = I[tk.j];
                u128 s = esmall_one(i, ecount);
                if (tab.mu[(size_t)i] > 0) {
                    Esp += s;
                } else {
                    Esn += s;
                }
            } else {
                u32 ids[8];
                u128 out[8];
                for (int k = 0; k < tk.cnt; ++k) ids[k] = I[tk.j + (size_t)k];
                es_fast_batch(ids, tk.cnt, out, ecount, es_fixups);
                for (int k = 0; k < tk.cnt; ++k) {
                    if (tab.mu[(size_t)ids[k]] > 0) {
                        Esp += out[k];
                    } else {
                        Esn += out[k];
                    }
                }
            }
        }
    }

    _prof_mark(_prof.esmall, "esmall");
    // Block / segment sizes.
    u64 seg = par.seg_h;
    if (seg == 0) {
        u64 range = (Uj64 > J0 ? Uj64 - J0 : 0) + (J0 > D64 ? J0 - D64 : 0);
        seg = pow2_le((u64)c);
    if (seg < (1u << 12)) seg = 1u << 12;
    {
        const char* ev = std::getenv("PHISUM_SEG_EXACT");
        if (ev && std::atoi(ev) != 0) seg = (u64)c;
    }
    }
    // pass-A segment length: power of two near cbrt(N) (keeps |I| * #segments = O(N^(2/3)))
    // pass-A segment length: ~2*cbrt(N) rounded to a multiple of 64K (no quantized
    // power-of-two jumps), so |I| * #segments stays O(N^(2/3)).
    u64 seg_len = (2 * (u64)c + 65535) / 65536 * 65536;
    if (seg_len < (1u << 16)) seg_len = 1u << 16;
    const bool exact_sizes = []() {
        const char* ev = std::getenv("PHISUM_SEG_EXACT");
        return ev && std::atoi(ev) != 0;
    }();
    if (exact_sizes) seg_len = (u64)c;  // scaling studies: no fixed floor/quantization
    if (const char* ev = std::getenv("PHISUM_SEG")) {
        u64 v = std::strtoull(ev, nullptr, 10);
        if (v) seg_len = v;
    }
    u64 block_phi = par.block_phi;
    if (block_phi == 0) {
        // Cache-sized constant: the phi stream keeps its two block arrays in L2, and
        // the prime-scan term is bounded by the block calendars instead of by
        // shrinking the block (which would only hurt cache locality).
        block_phi = (exact_sizes ? (u64)c : 16384);
    }

    _prof_mark(_prof.prep, "prep");
    // h(j) = sum_{i in I, i|j} mu(i)  (only rough j matter).
    // Two equivalent fills:
    //  * hr_all == 0: iterate only rough r (wheel gap steps + extra-prime tests);
    //  * hr_all != 0: sieve every odd multiple with rough_mu(i) = mu(i)*[i rough],
    //    then zero the non-rough j with a segmented rough mask (simpler inner
    //    loop, no extra-prime tests).
    auto compute_h = [&](std::vector<std::int8_t>& h_odd, std::vector<u64>& hmask_odd,
                         u64 a, u64 b, Cnt& cnt) {
        const u64 a2 = a >> 1;  // h holds odd j only: index (j >> 1) - (a >> 1)
        size_t len = (size_t)((b >> 1) - a2 + 1);
        h_odd.assign(len, 0);
        if (par.hr_all == 0) {
            const u64 wP = wheel.P;
            const u32 wN = (u32)wheel.phiP;
            const std::uint16_t* wRL = wheel.res_list.data();
            const std::uint16_t* wNX = wheel.next_idx.data();
            const bool noextra = xprimes.empty();
            // For i >= segment length there is at most one multiple in [a,b]:
            // one division + one rough test replaces the wheel walk (measured
            // 1.08x on pass A, exact; I is ascending).
            const u64 segl = b - a + 1;
            const size_t isplit = (size_t)(std::lower_bound(
                                               I.begin(), I.end(),
                                               (u32)((segl + 1) > 0xffffffffull
                                                         ? 0xffffffffull
                                                         : (segl + 1))) -
                                           I.begin());
            size_t ti = 0;
            for (u32 i : I) {
                const u64 ii = i;
                const std::int16_t mui = tab.mu[(size_t)i];
                CNT_INC(cnt.h_visits);
                if (ti++ >= isplit) {
                    const u64 q = b / ii;  // one division
                    if (q * ii < a) continue;
                    const u64 rb = wheel.div_p(q) * wP;
                    if (!wheel.cop[(size_t)(q - rb)]) continue;
                    bool ok = true;
                    if (!noextra) {
                        for (u32 p : xprimes) {
                            if ((q % p) == 0) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (!ok) continue;
                    const size_t off = (size_t)(((ii * q) >> 1) - a2);
                    h_odd[off] = (std::int8_t)(h_odd[off] + mui);
                    CNT_INC(cnt.h_updates);
                    continue;
                }
                u64 r1 = (a + ii - 1) / ii;
                const u64 r2 = b / ii;
                if (r1 > r2) continue;
                u64 rbase = wheel.div_p(r1) * wP;
                u32 idx = wNX[(u32)(r1 - rbase)];
                if (idx == wN) {
                    idx = 0;
                    rbase += wP;
                }
                u64 r = rbase + wRL[idx];
                while (r <= r2) {
                    bool ok = true;
                    if (!noextra) {
                        for (u32 p : xprimes) {
                            if ((r % p) == 0) {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if (ok) {
                        size_t off = (size_t)(((ii * r) >> 1) - a2);
                        h_odd[off] = (std::int8_t)(h_odd[off] + mui);
                        CNT_INC(cnt.h_updates);
                    }
                    if (++idx == wN) {
                        idx = 0;
                        rbase += wP;
                    }
                    r = rbase + wRL[idx];
                }
            }
            return;
        }
        for (u32 i : I) {
            u64 ii = i;
            u64 r1 = (a + ii - 1) / ii;
            if (!(r1 & 1)) ++r1;  // i and r are odd, so j is odd
            for (u64 j = ii * r1; j <= b; j += 2 * ii) {
                size_t off = (size_t)((j >> 1) - a2);
                h_odd[off] = (std::int8_t)(h_odd[off] + tab.mu[(size_t)i]);
            }
        }
        u64 j0 = a + ((a & 1) ? 0 : 1);  // first odd j in the segment
        if (j0 > b) return;
        size_t nodd = (size_t)((b - j0) / 2 + 1);
        hmask_odd.assign((nodd + 63) / 64, ~(u64)0);
        for (u32 p : wheel.primes) {
            if (p < 3) continue;
            u64 st = j0 + ((p - (j0 % p)) % p);
            if (!(st & 1)) st += p;
            for (u64 v = st; v <= b; v += 2 * p) {
                size_t k = (size_t)((v - j0) / 2);
                hmask_odd[k >> 6] &= ~((u64)1 << (k & 63));
            }
        }
        if (nodd & 63) hmask_odd.back() &= (((u64)1 << (nodd & 63)) - 1);
        for (size_t k = 0; k < nodd; ++k) {
            if (!((hmask_odd[k >> 6] >> (k & 63)) & 1)) {
                h_odd[(size_t)((j0 >> 1) + (u64)k - a2)] = 0;
            }
        }
    };

    u128 Emp = 0, Emn = 0;
    const u64 split = (Uj64 < J0) ? Uj64 : J0;
    const u64 loA = split + 1;
    const u64 loB = D64 + 1;
    const bool doA = (Uj64 > split);
    const bool doB = (split > D64);

    // One chunk of pass A: x in [xlo, xhi], Phi(xlo-1) = base.  Each x uses its
    // whole interval [floor(N/(x+1))+1, floor(N/x)], so the j's are partitioned.
    auto passA_chunk = [&](u64 xlo, u64 xhi, u128 base, u128& ep, u128& en, Cnt& cnt) {
        u64 ja = (u64)(N / (u128)(xhi + 1)) + 1;
        if (ja < loA) ja = loA;
        u64 jb = (u64)(N / (u128)xlo);
        if (jb > Uj64) jb = Uj64;
        if (ja > jb) return;
        PhiStream st(primes, phi_small, block_phi, xhi, xlo, base);
        if (stats) stats->cal_mode = st.calendar_mode() ? 1 : 0;
        // h_odd[k] = h at the odd j = 2 * ((seg_a >> 1) + k) + 1 (odd-only index)
        std::vector<std::int8_t> h_odd;
        std::vector<u64> hmask_odd;
        u64 seg_a = 0, seg_b = 0;
        const u64 segl = seg_len;  // grows like cbrt(N)
        auto load_seg = [&](u64 hi) {
            seg_b = hi;
            u64 len = hi - ja + 1;
            seg_a = (len >= segl) ? (hi - segl + 1) : ja;
            compute_h(h_odd, hmask_odd, seg_a, seg_b, cnt);
            CNT_INC(cnt.segments);
            CNT_ADD(cnt.pref_elems, seg_b - seg_a + 1);
        };
        CNT_ADD(cnt.span_a, jb - ja + 1);
        load_seg(jb);
        // The x intervals partition [ja, jb] and move downwards, so the h values
        // are consumed as a stream (no prefix array is ever materialised).
        u64 pos = jb;  // largest j not yet consumed
        // floor(N/(x+1)) is carried: jlo(x) = jhi(x+1) + 1, so one u128
        // division per x instead of two (measured 1.16x on the consumption loop).
        u64 hcur = (u64)(N / (u128)xlo);
        const u64 hlast = (u64)(N / (u128)(xhi + 1));
        for (u64 x = xlo; x <= xhi; ++x) {
            CNT_INC(cnt.x_iters);
            const u64 hnext = (x < xhi) ? (u64)(N / (u128)(x + 1)) : hlast;
            u64 jhi = hcur;
            if (jhi > jb) jhi = jb;
            u64 jlo = hnext + 1;
            if (jlo < ja) jlo = ja;
            hcur = hnext;
            if (jlo > jhi) continue;
            if (jhi > pos) jhi = pos;
            std::int64_t bucket = 0;
            u64 jj = (jhi & 1) ? jhi : (jhi - 1);
            while (jj >= jlo) {
                while (jj < seg_a) {
                    if (seg_a <= ja) {
                        jj = 0;
                        break;
                    }
                    load_seg(seg_a - 1);
                }
                if (jj < jlo) break;
                bucket += (std::int64_t)h_odd[(size_t)((jj >> 1) - (seg_a >> 1))];
                if (jj < 2) break;
                jj -= 2;
            }
            pos = (jlo > 0) ? (jlo - 1) : 0;
            if (bucket != 0) {
                CNT_INC(cnt.em_queries);
                u128 p = st.query(x);
                u128 mag = (u128)(bucket > 0 ? bucket : -bucket);
                if (bucket > 0) {
                    ep += p * mag;
                } else {
                    en += p * mag;
                }
            }
        }        CNT_ADD(cnt.task_scan, st.counters().task_scan);
    };

    // One chunk of pass B: j in [jlo, jhi]; its x's are floor(N/j).
    auto passB_chunk = [&](u64 jlo, u64 jhi, u128 base, u128& ep, u128& en, Cnt& cnt) {
        if (jlo > jhi) return;
        u64 x_first = (u64)(N / (u128)jhi);
        u64 x_last = (u64)(N / (u128)jlo);
        PhiStream st(primes, phi_small, block_phi, x_last, x_first, base);
        if (stats) stats->cal_mode = st.calendar_mode() ? 1 : 0;
        CNT_ADD(cnt.span_b, jhi - jlo + 1);
        // h_odd[k] = h at the odd j = 2 * ((seg_a >> 1) + k) + 1 (odd-only index)
        std::vector<std::int8_t> h_odd;
        std::vector<u64> hmask_odd;
        u64 seg_a = 0, seg_b = 0;
        for (u64 j = jhi;; --j) {
            if (seg_b == 0 || j < seg_a) {
                u64 hi = (seg_b == 0) ? jhi : (seg_a - 1);
                seg_b = hi;
                u64 len = hi - jlo + 1;
                seg_a = (len >= seg) ? (hi - seg + 1) : jlo;
                compute_h(h_odd, hmask_odd, seg_a, seg_b, cnt);
                CNT_INC(cnt.segments_b);
            }
            CNT_INC(cnt.j_iters);
            if ((j & 1) == 0) {
                if (j == jlo) break;
                continue;
            }
            std::int8_t hj = h_odd[(size_t)((j >> 1) - (seg_a >> 1))];
            if (hj != 0) {
                CNT_INC(cnt.em_queries);
                u64 x = (u64)(N / (u128)j);
                u128 p = st.query(x);
                u128 mag = (u128)(hj > 0 ? hj : -hj);
                if (hj > 0) {
                    ep += p * mag;
                } else {
                    en += p * mag;
                }
            }
            if (j == jlo) break;
        }
        CNT_ADD(cnt.stream_elems, st.counters().stream_elems);
        CNT_ADD(cnt.stream_blocks, st.counters().stream_blocks);
        CNT_ADD(cnt.big_events, st.counters().big_events);
        CNT_ADD(cnt.big_scan, st.counters().big_scan);
        CNT_ADD(cnt.task_events, st.counters().task_events);
        CNT_ADD(cnt.task_scan, st.counters().task_scan);
    };

    struct Task2 {
        int kind = 0;        // 0 = pass A (x range), 1 = pass B (j range)
        u64 a0 = 0, a1 = 0;  // pass A x-range
        u64 b0 = 0, b1 = 0;  // pass B j-range
        u128 base = 0;
        u128 ep = 0, en = 0;
        double tA = 0, tB = 0, tb = 0;  // chunk time, boundary-solve time
    Cnt cnt;
    };
    std::vector<Task2> tasks;
    const int mult = 2;  // chunks per thread (smaller tail imbalance)
    if (doA) {
        u64 xa0 = (u64)(N / (u128)Uj64);
        if (xa0 < D64 + 1) xa0 = D64 + 1;
        u64 xa1 = (u64)(N / (u128)loA);
        const int nA = nt * mult;
        long double u0 = 1.0L / (long double)xa0;
        long double u1 = 1.0L / (long double)(xa1 + 1);
        u64 prev = xa0;
        for (int t = 0; t < nA; ++t) {
            u64 b;
            if (t + 1 == nA) {
                b = xa1 + 1;
            } else {
                long double u = u0 + (u1 - u0) * (long double)(t + 1) / (long double)nA;
                b = (u64)(1.0L / u);
                if (b <= prev) b = prev + 1;
                if (b > xa1 + 1) b = xa1 + 1;
            }
            if (b > prev) {
                Task2 c;
                c.kind = 0;
                c.a0 = prev;
                c.a1 = b - 1;
                tasks.push_back(c);
            }
            prev = b;
            if (prev > xa1) break;
        }
    }
    if (doB) {
        const u64 xb0 = (u64)(N / (u128)split);
        const u64 xb1 = (u64)(N / (u128)loB);
        const u64 span = xb1 - xb0 + 1;
        const int nB = nt * mult;
        std::vector<u64> bnd((size_t)nB + 1);
        bnd[0] = xb0;
        for (int t = 1; t <= nB; ++t) {
            u64 b = (t == nB) ? (xb1 + 1) : (xb0 + span * (u64)t / (u64)nB);
            if (b <= bnd[(size_t)(t - 1)]) b = bnd[(size_t)(t - 1)] + 1;
            bnd[(size_t)t] = b;
        }
        for (int t = 0; t < nB; ++t) {
            u64 jlo = (u64)(N / (u128)bnd[(size_t)(t + 1)]) + 1;
            if (jlo < loB) jlo = loB;
            u64 jhi = (u64)(N / (u128)bnd[(size_t)t]);
            if (jhi > split) jhi = split;
            if (jlo > jhi) continue;
            Task2 c;
            c.kind = 1;
            c.b0 = jlo;
            c.b1 = jhi;
            tasks.push_back(c);
        }
    }
#ifdef _OPENMP
    if (nt > 1) {
#pragma omp parallel for schedule(dynamic, 1) num_threads(nt)
        for (long long ti = 0; ti < (long long)tasks.size(); ++ti) {
            Task2& c = tasks[(size_t)ti];
            auto _t0 = std::chrono::steady_clock::now();
            if (c.kind == 0) {
                if (c.a0 > 1) c.base = phi_point((u128)c.a0 - 1);
                auto _t1 = std::chrono::steady_clock::now();
                c.tb = std::chrono::duration<double>(_t1 - _t0).count();
                passA_chunk(c.a0, c.a1, c.base, c.ep, c.en, c.cnt);
                c.tA = std::chrono::duration<double>(std::chrono::steady_clock::now() - _t1).count();
            } else {
                u64 bx = (u64)(N / (u128)c.b1);
                if (bx > 1) c.base = phi_point((u128)bx - 1);
                auto _t1 = std::chrono::steady_clock::now();
                c.tb = std::chrono::duration<double>(_t1 - _t0).count();
                passB_chunk(c.b0, c.b1, c.base, c.ep, c.en, c.cnt);
                c.tB = std::chrono::duration<double>(std::chrono::steady_clock::now() - _t1).count();
            }
        }
    } else
#endif
    {
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
            Task2& c = tasks[ti];
            auto _t0 = std::chrono::steady_clock::now();
            if (c.kind == 0) {
                if (c.a0 > 1) c.base = phi_point((u128)c.a0 - 1);
                auto _t1 = std::chrono::steady_clock::now();
                c.tb = std::chrono::duration<double>(_t1 - _t0).count();
                passA_chunk(c.a0, c.a1, c.base, c.ep, c.en, c.cnt);
                c.tA = std::chrono::duration<double>(std::chrono::steady_clock::now() - _t1).count();
            } else {
                u64 bx = (u64)(N / (u128)c.b1);
                if (bx > 1) c.base = phi_point((u128)bx - 1);
                auto _t1 = std::chrono::steady_clock::now();
                c.tb = std::chrono::duration<double>(_t1 - _t0).count();
                passB_chunk(c.b0, c.b1, c.base, c.ep, c.en, c.cnt);
                c.tB = std::chrono::duration<double>(std::chrono::steady_clock::now() - _t1).count();
            }
        }
    }
    _prof_mark(_prof.passes, "passes");
    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        _prof.passA_cpu += tasks[ti].tA;
        _prof.passB_cpu += tasks[ti].tB;
        _prof.bases += tasks[ti].tb;
    }
    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        Emp += tasks[ti].ep;
        Emn += tasks[ti].en;
    }
    if (stats) {
        for (size_t ti = 0; ti < tasks.size(); ++ti) stats->cnt.add(tasks[ti].cnt);
        stats->cnt.add(ecount);
        stats->seg_h = seg_len;
        stats->block_phi = block_phi;
        stats->h_bound = hcap;
        stats->EmpA = Emp;
        stats->EmnA = Emn;
    }
    u128 lhs = Hpos + Esn + Emn;
    u128 rhs = Hneg + Esp + Emp;
    r_mod = lhs - rhs;  // modulo 2^128

    if (stats) {
        stats->EmpB = Emp - stats->EmpA;
        stats->EmnB = Emn - stats->EmnA;
        stats->N = N;
        stats->U = U;
        stats->D = D;
        stats->Uj = Uj;
        stats->J0 = J0;
        stats->num_I = (u64)I.size();
        stats->smallc_on = use_rank ? 1 : 0;
        stats->smallc_bytes = use_rank ? rank.bytes() : 0;
        stats->smallc_bound = use_rank ? B : 0;
        stats->es_fixups = es_fixups;
        stats->seg_h = seg_len;  // pass-A segment (pass B uses the same dynamic size)
        stats->block_phi = block_phi;
        _prof.total = std::chrono::duration<double>(std::chrono::steady_clock::now() - _prof_t0).count();
        stats->prof = _prof;
        stats->Hpos = Hpos;
        stats->Hneg = Hneg;
        stats->Esp = Esp;
        stats->Esn = Esn;
        stats->Emp = Emp;
        stats->Emn = Emn;
    }
    return SolveStatus2::kOk;
}


