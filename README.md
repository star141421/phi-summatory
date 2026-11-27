# Exact computation of the totient summatory function Φ(N) — an $n^{1/3}$-space algorithm

This repository contains a program, the mathematical description and run records
for the exact computation of the **totient summatory function**

$$\Phi(N)=\sum_{k\le N}\varphi(k)$$

in ordinary decimal. The largest value computed so far is $N=10^{19}$, on an
8-core desktop CPU:

```
Φ(10^19) = 30396355092701331435065976498046398788        (38 digits)
```

The value is **verified bit-for-bit against the published value of
L. A. Brown, *Computation of the Totient Summatory Function*,
arXiv:2506.07386 (2025)**, who obtained the same number with a different algorithm
(Algorithm 13 of that paper, single-threaded, <9 days, 7 GB, run twice).

| | this work | Brown 2025 |
|---|---|---|
| algorithm space | $O(N^{1/3})$ (novel streaming variant) | $\tilde O(N^{1/3})$ |
| machine | AMD Ryzen 7 5800H, 8 physical cores (8 threads used) | AMD Ryzen 9 7950X, single thread |
| time | **48 min 18 s** (8 threads) | < 9 days (1 thread) |
| memory | **481 MB** | 7 GB |
| Φ(10¹⁹) | 30396355092701331435065976498046398788 | 30396355092701331435065976498046398788 |

See [`RESULTS.md`](RESULTS.md) for the complete run record and
[`METHOD.md`](METHOD.md) for the algorithm.

## Build and run

Requirements: C++17 compiler with OpenMP, x86-64 with AVX2 (any recent g++/clang),
no external libraries, no network.

```
make                 # or: .\build.ps1      (Windows / MinGW-w64)
./phi 10000000000000000000            # exact Phi(N), high part recovered
./phi --rmod 10000000000000000000     # Phi(N) mod 2^128 only (faster startup)
./phi --threads 8 10000000000000000000
```

The program prints the exact decimal value of $\Phi(N)$ for any $N\le 10^{20}$
(subject to time/memory), for example:

```
$ ./phi 1000000000000
303963550927059804025910
```

$N=10^{19}$ takes about 48 minutes on 8 cores. The next milestone, $N=10^{20}$,
is expected to take about 4 hours and 1.5 GB (no public value exists yet); the
time and space grow as $N^{2/3}$ and $N^{1/3}$, so larger $N$ remains feasible.

## Layout

```
README.md            this file
METHOD.md            the algorithm: identities, decomposition, kernels, complexity
RESULTS.md           run record of Phi(1e19), timings, memory, verification
Makefile, build.ps1  build scripts
src/                 self-contained source (10 files, ~140 KB)
  main.cpp             CLI, high-part recovery, CSV logging
  solver2.h            the main solver (H-sum, E_small, pass A, pass B)
  esmall_fast.h        AVX2 kernels for E_small (exact division, wheel form, batching)
  solver.h             alternative dense-table solver (validation, small N)
  phi_stream.h         lazy segmented totient stream (pass B)
  wheel.h              prime wheel: c_k, H_k, rough numbers
  sieve.h              phi/mu/Phi tables up to the middle bound D
  rough_count.h        small rough-count rank table (used when it fits in cache)
  numbers.h            128-bit helpers, decimal I/O, high-part recovery
  counters.h           optional work counters
records/             raw outputs of the N = 1e19 run
  2026-11-27_phi-1e19.result.txt     the value
  2026-11-27_phi-1e19.run.log        phase timings + parameters (stderr)
  2026-11-27_phi-1e19.counters.csv   one-line CSV with all counters and timings
  2026-11-27_phi-1e19.wall.txt       wall clock
  VERIFY.md                          verification notes and reference value
```

## Verification

* `test/test_phi.cpp` of the parent project: 3752 correctness tests (brute force
  for $N\le 5\cdot10^6$, wheel unit tests for $k=4,6,7,8,10$, two independent
  E_small implementations, block-size variants, high-part recovery simulations).
* For $N$ from $10^{12}$ to $10^{18}$ the values agree with OEIS A064018, with two
  independent implementations of the same formula, and with Brown's Algorithm 13 port
  (e.g. $\Phi(10^{18})=303963550927013314319686824781290348$).
* $N = 10^{19}$ agrees bit-for-bit with the value published in arXiv:2506.07386.
* All arithmetic is exact: the computation is carried out modulo $2^{128}$ and the
  quotient $\lfloor\Phi(N)/2^{128}\rfloor$ is recovered from
  $\Phi(N)=\frac{3}{\pi^2}N^2+O(N\log N)$; for $N=10^{19}$ the recovered quotient
  is 0, so the printed value is the exact integer itself.

## Reference

L. A. Brown, *Computation of the Totient Summatory Function*,
arXiv:[2506.07386](https://arxiv.org/abs/2506.07386), 2025.

The algorithm implemented here is a different (streaming, $O(N^{1/3})$-space)
decomposition; the vectorized inner kernels were adapted from the state-pass
optimization techniques of a separate $\sqrt N$-space implementation of the
same project. Details in [`METHOD.md`](METHOD.md).

## License / contact

No license is attached yet — contact the author before redistribution.
