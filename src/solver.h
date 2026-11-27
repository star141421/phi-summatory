// solver.h -- Phi(N) via the regrouped ALT identity.
//
// Notation:
//   h(x)   = x(x+1)/2
//   H_k(x) = sum_{m smooth} mu(m) h(x/m),  smooth = only first k primes
//   c_k(x) = number of rough integers <= x (rough = no prime factor in the
//            first k primes)
//   U      = middle bound, chosen around N^(2/3)
//   D      = floor(N/(U+1)), so D is around N^(1/3)
//   I      = { rough i <= D }
//
// Then
//   Phi(N) = sum_{i in I} mu(i) H_k(N/i) - E_small - E_mid,
//   E_small = sum_{i in I} mu(i) sum_{x<=D} Phi(x) (c_k(N/(i x))
//                                                     - c_k(N/(i(x+1)))),
//   E_mid   = sum_{j rough, D<j<=N/(D+1)} h(j) Phi(N/j),
//             h(j) = sum_{i in I, i|j} mu(i).
//
// This validation version stores Phi(x) for x <= U, so memory is O(U); the
// streaming version removes that array.  All values use __int128, so N is
// limited to roughly 1e19.
#pragma once

#include <cstdint>
#include <vector>

#include "numbers.h"
#include "sieve.h"
#include "wheel.h"

struct SolveParams {
    int k = 6;                    // first k primes define rough / smooth
    u128 U = 0;                   // 0 means (floor cbrt(N))^2
    u64 direct_limit = 1000;      // direct sieve for N <= direct_limit
    u64 max_table = 100000000ull; // refuse Phi tables larger than this
};

struct SolveStats {
    u128 N = 0;
    u128 U = 0, D = 0, Uj = 0;
    u64 num_I = 0;
    u128 Hpos = 0, Hneg = 0;
    u128 Esp = 0, Esn = 0;
    u128 Emp = 0, Emn = 0;
};

enum class SolveStatus {
    kOk = 0,
    kBadWheel = 1,
    kBadParams = 2,
    kTableTooBig = 3,
    kNegative = 4,
};

inline SolveStatus solve_phi(u128 N, const SolveParams& par, u128& out,
                             SolveStats* stats = nullptr) {
    Wheel wheel;
    if (!wheel.build(par.k)) return SolveStatus::kBadWheel;

    if (N <= (u128)par.direct_limit) {
        u64 nn = (u64)N;
        PhiTables t;
        if (!build_phi_tables(nn, wheel.primes, t)) return SolveStatus::kTableTooBig;
        out = (u128)t.Phi[(size_t)nn];
        if (stats) {
            stats->N = N;
            stats->U = nn;
            stats->D = 0;
            stats->Uj = 0;
            stats->num_I = 0;
        }
        return SolveStatus::kOk;
    }

    u64 c = icbrt(N);
    u128 U = (par.U != 0) ? par.U : (u128)c * c;
    if (U == 0) return SolveStatus::kBadParams;
    u128 D = N / (U + 1);
    if (D == 0 || D > U) return SolveStatus::kBadParams;
    u128 Uj = N / (D + 1);
    if (Uj > U) return SolveStatus::kBadParams;
    if (U > (u128)par.max_table) return SolveStatus::kTableTooBig;

    PhiTables tab;
    if (!build_phi_tables((u64)U, wheel.primes, tab)) return SolveStatus::kTableTooBig;

    std::vector<u32> idx;  // rough i <= D with mu(i) != 0
    idx.reserve(1024);
    for (u64 i = 1; i <= (u64)D; ++i) {
        if (tab.rough[(size_t)i] && tab.mu[(size_t)i] != 0) idx.push_back((u32)i);
    }

    // H part: sum_{i in I} mu(i) H_k(N/i)
    u128 Hpos = 0, Hneg = 0;
    for (u32 i : idx) {
        u128 v = wheel.Hk(N / (u128)i);
        if (tab.mu[(size_t)i] > 0) {
            Hpos += v;
        } else {
            Hneg += v;
        }
    }

    // E_small: args x <= D come from the stored Phi table
    u128 Esp = 0, Esn = 0;
    const u64 D64 = (u64)D;
    for (u32 i : idx) {
        u128 Ni = N / (u128)i;
        u128 s = 0;
        for (u64 x = 1; x <= D64; ++x) {
            u128 a = wheel.ck(Ni / x);
            u128 b = wheel.ck(Ni / (x + 1));
            if (a != b) s += (u128)tab.Phi[(size_t)x] * (a - b);
        }
        if (tab.mu[(size_t)i] > 0) {
            Esp += s;
        } else {
            Esn += s;
        }
    }

    // E_mid: h(j) for D < j <= N/(D+1), then pair with Phi(floor(N/j))
    const u64 lo = D64 + 1;
    const u64 hi = (u64)Uj;
    std::vector<std::int16_t> h((size_t)(hi - lo + 1), 0);
    for (u32 i : idx) {
        u64 start = ((lo + (u64)i - 1) / (u64)i) * (u64)i;
        for (u64 j = start; j <= hi; j += (u64)i) {
            size_t p = (size_t)(j - lo);
            h[p] = (std::int16_t)(h[p] + tab.mu[(size_t)i]);
        }
    }
    u128 Emp = 0, Emn = 0;
    for (u64 j = lo; j <= hi; ++j) {
        if (!tab.rough[(size_t)j]) continue;
        std::int16_t hj = h[(size_t)(j - lo)];
        if (hj == 0) continue;
        u128 x = N / (u128)j;
        u128 term = (u128)tab.Phi[(size_t)x] * (u128)(hj < 0 ? -hj : hj);
        if (hj > 0) {
            Emp += term;
        } else {
            Emn += term;
        }
    }

    // Phi = (Hpos + Esn + Emn) - (Hneg + Esp + Emp)
    u128 lhs = Hpos + Esn + Emn;
    u128 rhs = Hneg + Esp + Emp;
    if (lhs < rhs) return SolveStatus::kNegative;
    out = lhs - rhs;

    if (stats) {
        stats->N = N;
        stats->U = U;
        stats->D = D;
        stats->Uj = Uj;
        stats->num_I = (u64)idx.size();
        stats->Hpos = Hpos;
        stats->Hneg = Hneg;
        stats->Esp = Esp;
        stats->Esn = Esn;
        stats->Emp = Emp;
        stats->Emn = Emn;
    }
    return SolveStatus::kOk;
}
