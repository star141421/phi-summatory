// wheel.h -- prime wheel for the rough/smooth split.
//
//   rough  = integer with no prime factor among the first k primes
//   smooth = integer whose prime factors are all among the first k primes
//   c_k(x) = #{1 <= v <= x : v rough}
//   H_k(x) = sum_{m smooth} mu(m) * h(x/m)   (always taken mod 2^128 here)
//
// The wheel part uses the first w = min(k, WHEEL_PRIMES) primes.  c_k is then
// 2^(k-w) evaluations of the O(1) wheel formula
//   c_w(y) = phi(P) * (y / P) + cw[y mod P],  P = product of first w primes,
// which keeps the cw table at 30030 bytes when k = 6 and grows only by the
// 2^(k-w) factor for larger k.
#pragma once

#include <vector>

#include <cstdint>

#include "numbers.h"

struct Wheel {
    static const int WHEEL_PRIMES = 6;

    int k = 0;      // number of leading primes used to define rough/smooth
    int w = 0;      // number of primes folded into the wheel table
    std::vector<u32> primes;  // first k primes
    u64 P = 1;                // product of first w primes
    u64 phiP = 0;
    std::vector<u32> cw;      // cw[r] = c_w(r), 0 <= r < P
    std::vector<std::uint8_t> cop;  // cop[r] = 1 iff gcd(r, P) == 1
    std::vector<std::uint16_t> res_list;  // coprime residues in [0,P), ascending
    std::vector<std::uint16_t> next_idx;  // next_idx[r] = first index with res_list >= r
    std::vector<std::uint16_t> gap_fwd;   // distance to next coprime residue
    std::vector<std::uint16_t> gap_back;  // distance to previous coprime residue
    std::vector<u32> extra_primes;  // primes[w..k-1], not folded into the wheel
    // extra[0] = (1, +1); the rest encode subsets of primes[w..k-1]
    std::vector<std::pair<u64, int>> extras;  // (product, sign)
    u64 p_magic = 0;  // floor(2^64/P)+1 for division by P
    // H_w quadratic form H_w(y) = qA*q^2 + qB[r]*q + qC[r], y = P*q + r
    bool quad_ok = false;
    std::int64_t qA = 0;
    std::vector<std::int64_t> qB, qC;

    bool build(int kk) {
        static const u32 first_primes[] = {2,  3,  5,  7,  11, 13, 17, 19,
                                           23, 29, 31, 37, 41, 43, 47, 53};
        if (kk < 1 || kk > 14) return false;
        k = kk;
        primes.assign(first_primes, first_primes + kk);
        w = kk < WHEEL_PRIMES ? kk : WHEEL_PRIMES;
        P = 1;
        for (int j = 0; j < w; ++j) P *= primes[j];
        u64 ph = P;
        for (int j = 0; j < w; ++j) ph = ph / primes[j] * (primes[j] - 1);
        phiP = ph;
        std::vector<std::uint8_t> ok((size_t)P, 1);
        ok[0] = 0;
        for (int j = 0; j < w; ++j) {
            for (u64 m = primes[j]; m < P; m += primes[j]) ok[(size_t)m] = 0;
        }
        cw.assign((size_t)P, 0);
        u32 run = 0;
        for (u64 r = 0; r < P; ++r) {
            if (ok[(size_t)r]) ++run;
            cw[(size_t)r] = run;
        }
        cop = ok;
        extras.clear();
        extras.push_back({1, +1});
        for (int j = w; j < k; ++j) {
            size_t old = extras.size();
            for (size_t t = 0; t < old; ++t) {
                extras.push_back({extras[t].first * primes[j], -extras[t].second});
            }
        }
        extra_primes.assign(primes.begin() + w, primes.end());
        // coprime residue list + next-index table (counter stepping, no %P)
        res_list.clear();
        for (u32 r = 1; r < (u32)P; ++r) {
            if (cop[(size_t)r]) res_list.push_back((std::uint16_t)r);
        }
        next_idx.assign((size_t)P, 0);
        {
            u32 j = 0;
            for (u32 r = 0; r < (u32)P; ++r) {
                while (j < res_list.size() && res_list[j] < r) ++j;
                next_idx[(size_t)r] = (std::uint16_t)j;
            }
        }
        // round-up magic for division by P (exact after one correction)
        p_magic = (u64)(((u128)1 << 64) / P) + 1;
        // cyclic gap tables (P is small, brute force is fine)
        gap_fwd.assign((size_t)P, 0);
        gap_back.assign((size_t)P, 0);
        for (u64 r = 0; r < P; ++r) {
            u64 d = 0;
            while (!cop[(size_t)((r + d) % P)]) ++d;
            gap_fwd[(size_t)r] = (std::uint16_t)d;
            d = 0;
            while (!cop[(size_t)((r + P - d % P) % P)]) ++d;
            gap_back[(size_t)r] = (std::uint16_t)d;
        }
        // Quadratic form for H_w:  H_w(y) = A*q^2 + B[r]*q + C[r]  with
        // y = P*q + r.  Derived from sum_u (-1)^|u| h(a_u q + b_u), a_u = P/P_u,
        // b_u = floor(r/P_u); the halves are integral for w >= 2.
        std::vector<u64> prod_u;
        std::vector<std::int64_t> a_u, sgn_u;
        prod_u.push_back(1);
        a_u.push_back((std::int64_t)P);
        sgn_u.push_back(1);
        for (int j = 0; j < w; ++j) {
            size_t old = prod_u.size();
            for (size_t t = 0; t < old; ++t) {
                prod_u.push_back(prod_u[t] * primes[j]);
                a_u.push_back((std::int64_t)(P / prod_u.back()));
                sgn_u.push_back(-sgn_u[t]);
            }
        }
        std::int64_t Ap = 0;
        for (size_t t = 0; t < a_u.size(); ++t) Ap += sgn_u[t] * a_u[t] * a_u[t];
        quad_ok = (w >= 2) && ((Ap & 1) == 0) && (kk > 8);
        qA = Ap / 2;
        qB.assign((size_t)P, 0);
        qC.assign((size_t)P, 0);
        if (quad_ok) {
            for (u64 r = 0; r < P; ++r) {
                std::int64_t Bp = 0, Cp = 0;
                for (size_t t = 0; t < prod_u.size(); ++t) {
                    std::int64_t b = (std::int64_t)(r / prod_u[t]);
                    Bp += sgn_u[t] * a_u[t] * (2 * b + 1);
                    Cp += sgn_u[t] * b * (b + 1);
                }
                qB[(size_t)r] = Bp / 2;
                qC[(size_t)r] = Cp / 2;
            }
        }
        return true;
    }

    // floor(x / P) with a magic constant (exact after one correction).
    inline u64 div_p(u64 x) const {
        u64 q = (u64)(((u128)x * p_magic) >> 64);
        u64 r = x - q * P;
        if (r > x) {  // q overshot
            --q;
            r += P;
        }
        if (r >= P) ++q;
        return q;
    }

    // c_w(y) for y >= 0 (wheel primes only).  The division by P is done with a
    // magic constant (div_p), so a call costs one multiply + one table load.
    inline u128 cw_lookup64(u64 y) const {
        const u64 q = div_p(y);
        return (u128)phiP * q + (u128)cw[(size_t)(y - q * P)];
    }
    inline u128 cw_lookup(u128 y) const {
        if (y <= (u128)(~(u64)0)) return cw_lookup64((u64)y);
        return (u128)phiP * (y / P) + (u128)cw[(size_t)(y % P)];
    }

    // Rough test for the first k primes: wheel residue plus the extra primes.
    inline bool is_rough(u128 x) const {
        if (!cop[(size_t)(x % P)]) return false;
        for (u32 p : extra_primes) {
            if ((x % p) == 0) return false;
        }
        return true;
    }

    // c_k(y) for y that fits in u64 (includes the k-w extra primes).
    inline u128 ck64(u64 y) const {
        if (extras.size() == 1) return cw_lookup64(y);
        i128 s = 0;
        for (size_t t = 0; t < extras.size(); ++t) {
            s += (i128)extras[t].second * (i128)cw_lookup64(y / extras[t].first);
        }
        return (u128)s;
    }

    // c_k(y), exact (includes the k-w extra primes).
    inline u128 ck(u128 y) const {
        if (extras.size() == 1) return cw_lookup(y);
        i128 s = 0;
        for (size_t t = 0; t < extras.size(); ++t) {
            s += (i128)extras[t].second * (i128)cw_lookup(y / extras[t].first);
        }
        return (u128)s;
    }

    // H_w(y) mod 2^128 via the quadratic form.
    inline u128 hq(u128 y) const {
        u64 q, r;
        if (y <= (u128)(~(u64)0)) {
            q = div_p((u64)y);
            r = (u32)((u64)y - q * P);
        } else {
            q = (u64)(y / P);
            r = (u32)(y % P);
        }
        u128 qq = (u128)q;
        u128 acc = (u128)(i128)qA * qq * qq;
        acc += (u128)(i128)qB[(size_t)r] * qq;
        acc += (u128)(i128)qC[(size_t)r];
        return acc;
    }

    // H_k(x) mod 2^128, including the k-w extra primes.
    inline u128 Hk(u128 x) const {
        if (quad_ok) {  // k > 8: quadratic form for H_w plus the extra primes
            if (extras.size() == 1) return hq(x);
            i128 s = 0;
            for (size_t t = 0; t < extras.size(); ++t) {
                s += (i128)extras[t].second * (i128)hq(x / extras[t].first);
            }
            return (u128)s;
        }
        const int masks = 1 << k;
        u128 pos = 0, neg = 0;
        for (int mask = 0; mask < masks; ++mask) {
            u64 prod = 1;
            int bits = 0;
            for (int j = 0; j < k; ++j) {
                if ((mask >> j) & 1) {
                    prod *= primes[j];
                    ++bits;
                }
            }
            u128 v = h_mod128(x / prod);
            if (bits & 1) {
                neg += v;
            } else {
                pos += v;
            }
        }
        return pos - neg;
    }
};
