// Operation counters for scaling analysis (no timing).
//
// Every hot phase bumps a counter; the totals are written by main to a log file
// (PHISUM_LOG, default log/counters.log) as one CSV line per run, so the growth
// exponent of each kind of work can be fitted offline.
#pragma once

// Compile-time switch: counters cost a few percent in the hottest loops, so they
// are only enabled in the research build (-DPHISUM_COUNTERS, build/phi_cnt.exe).
#ifdef PHISUM_COUNTERS
#define CNT_INC(x) (++(x))
#define CNT_ADD(x, v) ((x) += (v))
#else
#define CNT_INC(x) ((void)0)
#define CNT_ADD(x, v) ((void)0)
#endif

#include <cstdint>

struct Cnt {
    unsigned long long h_visits = 0;      // (i, segment) visits in the h sieve
    unsigned long long h_updates = 0;     // nonzero h entries written
    unsigned long long segments = 0;      // pass-A segments loaded
    unsigned long long segments_b = 0;    // pass-B segments loaded
    unsigned long long span_a = 0;        // j-range covered by pass A
    unsigned long long span_b = 0;        // j-range covered by pass B
    unsigned long long pref_elems = 0;    // prefix entries built
    unsigned long long x_iters = 0;       // pass-A x iterations
    unsigned long long j_iters = 0;       // pass-B j iterations
    unsigned long long em_queries = 0;    // pass-A/B queries of the Phi stream
    unsigned long long stream_elems = 0;  // elements sieved by PhiStream
    unsigned long long stream_blocks = 0; // blocks sieved by PhiStream
    unsigned long long big_events = 0;    // big primes actually processed
    unsigned long long big_scan = 0;      // big-prime records examined (scan mode)
    unsigned long long task_events = 0;   // prime-power tasks processed
    unsigned long long task_scan = 0;     // task records examined (scan mode)
    unsigned long long es_terms = 0;      // E_small x-terms
    unsigned long long es_rwalk = 0;      // E_small rough-r steps
    unsigned long long es_ck = 0;         // E_small c_k calls
    unsigned long long es_rank = 0;       // E_small rank.count calls
    unsigned long long es_split = 0;      // i values using the split path

    void add(const Cnt& o) {
        h_visits += o.h_visits;
        h_updates += o.h_updates;
        segments += o.segments;
        segments_b += o.segments_b;
        span_a += o.span_a;
        span_b += o.span_b;
        pref_elems += o.pref_elems;
        x_iters += o.x_iters;
        j_iters += o.j_iters;
        em_queries += o.em_queries;
        stream_elems += o.stream_elems;
        stream_blocks += o.stream_blocks;
        big_events += o.big_events;
        big_scan += o.big_scan;
        task_events += o.task_events;
        task_scan += o.task_scan;
        es_terms += o.es_terms;
        es_rwalk += o.es_rwalk;
        es_ck += o.es_ck;
        es_rank += o.es_rank;
        es_split += o.es_split;
    }
};
