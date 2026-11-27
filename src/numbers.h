// numbers.h -- 128-bit integer helpers (ASCII only).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using u128 = unsigned __int128;
using i128 = __int128;

inline u128 u128_max() { return ~(u128)0; }

// h(x) = x * (x + 1) / 2, exact.  Requires x * (x + 1) < 2^128.
inline u128 h_of(u128 x) { return (x * (x + 1)) >> 1; }

// h(x) mod 2^128.  Exact for every u128 x (no overflow above), because the
// factor of two is removed before the multiplication wraps.
inline u128 h_mod128(u128 x) {
    if ((x & 1) != 0) return x * ((x + 1) >> 1);
    return (x >> 1) * (x + 1);
}

// floor(n^(1/3)).  Covers n < 1.25e20.
inline u64 icbrt(u128 n) {
    u64 lo = 0;
    u64 hi = 5000000;
    while (lo < hi) {
        u64 mid = lo + (hi - lo + 1) / 2;
        u128 cube = (u128)mid * mid * mid;
        if (cube <= n) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// floor(sqrt(n)).
inline u64 isqrt128(u128 n) {
    u64 lo = 0;
    u64 hi = 1ull << 40;  // covers n < 2^160
    while (lo < hi) {
        u64 mid = lo + (hi - lo + 1) / 2;
        u128 sq = (u128)mid * mid;
        if (sq <= n) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

inline std::string to_dec(u128 v) {
    if (v == 0) return "0";
    std::string out;
    while (v > 0) {
        u32 r = (u32)(v % 1000000000u);
        v /= 1000000000u;
        for (int i = 0; i < 9; ++i) {
            out.push_back((char)('0' + (r % 10)));
            r /= 10;
        }
    }
    while (out.size() > 1 && out.back() == '0') out.pop_back();
    std::reverse(out.begin(), out.end());
    return out;
}

inline bool from_dec(const std::string& s, u128& out) {
    u128 v = 0;
    for (char ch : s) {
        if (ch < '0' || ch > '9') return false;
        u64 d = (u64)(ch - '0');
        if (v > (u128_max() - d) / 10) return false;
        v = v * 10 + d;
    }
    out = v;
    return true;
}

inline long double to_ld(u128 v) {
    return (long double)(u64)(v >> 64) * 18446744073709551616.0L + (long double)(u64)v;
}

// Recover the quotient floor(Phi(N) / 2^128) from r = Phi(N) mod 2^128 using
// Phi(N) = 3 N^2 / pi^2 + O(N log N).  Returns false if no candidate is
// consistent (should not happen for realistic N).
inline bool recover_high(u128 N, u128 r, u64& q_out) {
    const long double kbase = 340282366920938463463374607431768211456.0L;  // 2^128
    const long double kc = 0.30396355092701331433163838962918291670L;      // 3/pi^2
    long double n = to_ld(N);
    long double a = kc * n * n;
    long double rl = to_ld(r);
    // Classical bound: |Phi(N) - 3N^2/pi^2| = O(N log N).  Use a generous
    // constant, but keep the tolerance far below 2^127 so a wrong quotient
    // (which differs by 2^128) can never win.
    long double lg = logl(n > 1.0L ? n : 1.0L) / 0.69314718055994530942L + 2.0L;
    long double tol = 4.0L * n * lg;
    if (tol > kbase / 8.0L) return false;
    long double q0 = floorl(a / kbase);
    if (q0 < 0) q0 = 0;
    long double best = -1.0L;
    long double best_q = 0.0L;
    for (int d = -1; d <= 2; ++d) {
        long double q = q0 + (long double)d;
        if (q < 0) continue;
        long double cand = q * kbase + rl;
        long double err = fabsl(cand - a);
        if (best < 0 || err < best) {
            best = err;
            best_q = q;
        }
    }
    if (best > tol) return false;
    q_out = (u64)best_q;
    return true;
}

// Decimal output of q * 2^128 + r (3-limb, base 2^64).
inline std::string to_dec_192(u64 q, u128 r) {
    u64 limb[3] = {(u64)r, (u64)(r >> 64), q};
    if (limb[0] == 0 && limb[1] == 0 && limb[2] == 0) return "0";
    std::string out;
    while (limb[0] != 0 || limb[1] != 0 || limb[2] != 0) {
        u64 rem = 0;
        for (int i = 2; i >= 0; --i) {
            u128 cur = ((u128)rem << 64) | limb[i];
            limb[i] = (u64)(cur / 1000000000u);
            rem = (u64)(cur % 1000000000u);
        }
        for (int k = 0; k < 9; ++k) {
            out.push_back((char)('0' + (rem % 10)));
            rem /= 10;
        }
    }
    while (out.size() > 1 && out.back() == '0') out.pop_back();
    std::reverse(out.begin(), out.end());
    return out;
}

// u128 / u64 with a 64-bit fast path (most call sites have small dividends).
inline u64 div_u128_u64(u128 y, u64 d) {
    if (y <= (u128)(~(u64)0)) return (u64)y / d;
    return (u64)(y / (u128)d);
}

// c_k(y) for y small: same formula, but no 128-bit division.
inline u128 ck_small(u64 y, u64 P, u64 phiP, const std::vector<u32>& cw) {
    u64 q = y / P;
    u64 r = y - q * P;
    return (u128)phiP * q + (u128)cw[(size_t)r];
}
