// main.cpp -- compute Phi(N) = sum_{i<=N} phi(i).
//
// Usage:
//   phi N [k] [U [block [seg]]]  streaming solver, all arithmetic mod 2^128 with
//                        the high part recovered from 3N^2/pi^2
//   phi --v1 N [k] [U]   table solver (v1), exact, N up to about 1e12
//   phi --rmod N [k] [U] streaming solver, print only Phi(N) mod 2^128
//   phi --nosmallc ...        disable the smallC rough-count table
//
// k = number of leading primes defining rough/smooth (default 6)
// U = middle bound (default (floor cbrt(N))^2)
#include <cstdio>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "numbers.h"
#include "solver.h"
#include "solver2.h"

static bool parse_u64(const char* s, u64& out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0') return false;
    out = (u64)v;
    return true;
}

int main(int argc, char** argv) {
    int arg = 1;
    bool use_v1 = false;
    bool print_mod_only = false;
    bool use_smallc = true;
    bool h_all_multiples = false;
    int threads = 1;
    while (arg < argc && std::strncmp(argv[arg], "--", 2) == 0) {
        if (std::strcmp(argv[arg], "--v1") == 0) {
            use_v1 = true;
        } else if (std::strcmp(argv[arg], "--rmod") == 0) {
            print_mod_only = true;
        } else if (std::strcmp(argv[arg], "--nosmallc") == 0) {
            use_smallc = false;
        } else if (std::strcmp(argv[arg], "--hall") == 0) {
            h_all_multiples = true;
        } else if (std::strcmp(argv[arg], "--threads") == 0 && arg + 1 < argc) {
            threads = std::atoi(argv[arg + 1]);
            ++arg;
        } else {
            std::fprintf(stderr, "unknown option %s\n", argv[arg]);
            return 1;
        }
        ++arg;
    }
    if (arg >= argc) {
        std::fprintf(stderr, "usage: phi [--v1|--rmod|--nosmallc|--hall] [--threads T] N [k] [U [block [seg]]]\n");
        return 1;
    }
    u128 N = 0;
    if (!from_dec(argv[arg], N)) {
        std::fprintf(stderr, "bad N\n");
        return 1;
    }
    ++arg;
    int k = 6;
    u128 U = 0;
    if (arg < argc) {
        u64 kk = 0;
        if (!parse_u64(argv[arg], kk)) {
            std::fprintf(stderr, "bad k\n");
            return 1;
        }
        k = (int)kk;
        ++arg;
    }
    if (arg < argc) {
        if (!from_dec(argv[arg], U)) {
            std::fprintf(stderr, "bad U\n");
            return 1;
        }
        ++arg;
    }
    u64 block_phi = 0, seg_h = 0;
    if (arg < argc) {
        u64 v = 0;
        if (!parse_u64(argv[arg], v)) return 1;
        block_phi = v;
        ++arg;
    }
    if (arg < argc) {
        u64 v = 0;
        if (!parse_u64(argv[arg], v)) return 1;
        seg_h = v;
        ++arg;
    }

    if (use_v1) {
        SolveParams par;
        par.k = k;
        par.U = U;
        u128 ans = 0;
        SolveStatus rc = solve_phi(N, par, ans, nullptr);
        if (rc != SolveStatus::kOk) {
            std::fprintf(stderr, "v1 solve failed: status=%d\n", (int)rc);
            return 2;
        }
        std::printf("%s\n", to_dec(ans).c_str());
        return 0;
    }

    SolveParams2 par;
    par.k = k;
    par.U = U;
    par.block_phi = block_phi;
    par.seg_h = seg_h;
    par.smallc = use_smallc ? 1 : 0;
    par.hr_all = h_all_multiples ? 1 : 0;
    par.threads = threads > 1 ? threads : 1;
    SolveStats2 st;
    u128 r = 0;
    SolveStatus2 rc = solve_phi_mod(N, par, r, &st);
    if (rc != SolveStatus2::kOk) {
        std::fprintf(stderr, "v2 solve failed: status=%d\n", (int)rc);
        return 2;
    }
    if (print_mod_only) {
        std::printf("%s\n", to_dec(r).c_str());
        return 0;
    }
    u64 q = 0;
    if (!recover_high(N, r, q)) {
        std::fprintf(stderr, "high-part recovery failed\n");
        return 3;
    }
    if (st.D != 0) {
        std::fprintf(stderr,
                     "U=%s D=%s Uj=%s |I|=%llu J0=%llu seg=%llu block=%llu q=%llu esfix=%llu\n",
                     to_dec(st.U).c_str(), to_dec(st.D).c_str(), to_dec(st.Uj).c_str(),
                     (unsigned long long)st.num_I, (unsigned long long)st.J0,
                     (unsigned long long)st.seg_h,
                     (unsigned long long)st.block_phi, (unsigned long long)q,
                     (unsigned long long)st.es_fixups);
    }
    // Counter log (CSV, one line per run, appended): used for scaling fits.
    {
        const char* lp = std::getenv("PHISUM_LOG");
        const char* path = (lp && *lp) ? lp : "log/counters.log";
        std::FILE* f = std::fopen(path, "a");
        bool empty = false;
        {
            std::FILE* chk = std::fopen(path, "rb");
            if (chk) {
                std::fseek(chk, 0, SEEK_END);
                empty = (std::ftell(chk) == 0);
                std::fclose(chk);
            }
        }
        if (f) {
            if (empty) {
                std::fprintf(f,
                             "N,k,U,D,segl,block,cal,threads,I,J0,"
                             "h_visits,h_updates,segments,segments_b,span_a,span_b,pref_elems,x_iters,j_iters,"
                             "em_queries,stream_elems,stream_blocks,big_events,big_scan,"
                             "task_events,task_scan,es_terms,es_rwalk,es_ck,es_rank,es_split,"
                             "t_build_hsum,t_esmall,t_prep,t_bases,t_passA_cpu,t_passB_cpu,t_passes_wall,t_total\n");
            }
            std::fprintf(f,
                         "%s,%d,%s,%s,%llu,%llu,%d,%d,%llu,%llu,"
                         "%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
                         "%llu,%llu,%llu,%llu,%llu,"
                         "%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
                         "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                         to_dec(N).c_str(), k, to_dec(st.U).c_str(), to_dec(st.D).c_str(),
                         (unsigned long long)st.seg_h, (unsigned long long)st.block_phi,
                         st.cal_mode, par.threads,
                         (unsigned long long)st.num_I, (unsigned long long)st.J0,
                         st.cnt.h_visits, st.cnt.h_updates, st.cnt.segments, st.cnt.segments_b,
                         st.cnt.span_a, st.cnt.span_b, st.cnt.pref_elems,
                         st.cnt.x_iters, st.cnt.j_iters, st.cnt.em_queries, st.cnt.stream_elems,
                         st.cnt.stream_blocks, st.cnt.big_events, st.cnt.big_scan,
                         st.cnt.task_events, st.cnt.task_scan, st.cnt.es_terms, st.cnt.es_rwalk,
                         st.cnt.es_ck, st.cnt.es_rank, st.cnt.es_split,
                         st.prof.build_hsum, st.prof.esmall, st.prof.prep, st.prof.bases,
                         st.prof.passA_cpu, st.prof.passB_cpu, st.prof.passes, st.prof.total);
            std::fclose(f);
        }
    }
    std::printf("%s\n", to_dec_192(q, r).c_str());
    return 0;
}
