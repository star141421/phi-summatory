// sieve.h -- phi / mu / Phi prefix table plus rough-number flags.
//
// Built up to some bound n.  Phi[x] fits in u64 for n up to about 7.8e9; the
// small table used by the solver (x <= D ~ N^(1/3)) is far below that.
#pragma once

#include <vector>

#include "numbers.h"

struct PhiTables {
    u64 n = 0;
    std::vector<u32> phi;         // phi[1..n]
    std::vector<std::int8_t> mu;  // mu[1..n]
    std::vector<u64> Phi;         // Phi[x] = sum_{i<=x} phi(i), x in [0,n]
    std::vector<std::uint8_t> rough;  // 1 iff x has no prime factor in r_primes
};

inline bool build_phi_tables(u64 n, const std::vector<u32>& r_primes, PhiTables& t) {
    t.n = n;
    t.phi.assign((size_t)n + 1, 1);
    t.mu.assign((size_t)n + 1, 0);
    t.rough.assign((size_t)n + 1, 1);
    t.Phi.assign((size_t)n + 1, 0);
    t.phi[0] = 0;
    t.rough[0] = 0;
    if (n >= 1) {
        t.mu[1] = 1;
    }
    for (u64 i = 2; i <= n; ++i) {
        t.phi[(size_t)i] = (u32)i;
        t.mu[(size_t)i] = 1;
    }
    for (u64 p = 2; p <= n; ++p) {
        if (t.phi[(size_t)p] != (u32)p) continue;  // not prime
        for (u64 j = p; j <= n; j += p) {
            t.phi[(size_t)j] -= t.phi[(size_t)j] / (u32)p;
            t.mu[(size_t)j] = (std::int8_t)(-t.mu[(size_t)j]);
        }
        u64 pp = p * p;
        for (u64 j = pp; j <= n; j += pp) t.mu[(size_t)j] = 0;
    }
    u64 acc = 0;
    for (u64 i = 1; i <= n; ++i) {
        acc += t.phi[(size_t)i];
        t.Phi[(size_t)i] = acc;
    }
    for (u32 p : r_primes) {
        for (u64 j = p; j <= n; j += p) t.rough[(size_t)j] = 0;
    }
    return true;
}

inline std::vector<u32> build_primes(u64 n) {
    std::vector<std::uint8_t> comp((size_t)n + 1, 0);
    std::vector<u32> ps;
    for (u64 i = 2; i <= n; ++i) {
        if (comp[(size_t)i]) continue;
        ps.push_back((u32)i);
        for (u64 j = i * i; j <= n; j += i) comp[(size_t)j] = 1;
    }
    return ps;
}

// phi[0..n] by a plain sieve (n is small, only used up to sqrt(middle bound)).
inline std::vector<u32> build_phi_small(u64 n) {
    std::vector<u32> phi((size_t)n + 1);
    for (u64 i = 0; i <= n; ++i) phi[(size_t)i] = (u32)i;
    for (u64 p = 2; p <= n; ++p) {
        if (phi[(size_t)p] != (u32)p) continue;
        for (u64 j = p; j <= n; j += p) phi[(size_t)j] -= phi[(size_t)j] / (u32)p;
    }
    return phi;
}
