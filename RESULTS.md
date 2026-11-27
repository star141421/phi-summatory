# Run record — Φ(10¹⁹) (largest run so far)

## Result

$$\Phi(10^{19})=30396355092701331435065976498046398788$$

38 decimal digits, $3.0396\times10^{37}$, i.e. well below $2^{128}$. The high-part
recovery therefore returned quotient $q=0$ and the printed number is the exact integer.
The value **matches the published value of arXiv:2506.07386 bit for bit** (see
[`records/VERIFY.md`](records/VERIFY.md)).

## Run

| item | value |
|---|---|
| date | 2026-11-27, started 21:32:49 (Asia/Shanghai) |
| command | `./phi.exe --threads 8 10000000000000000000` |
| program version | 2026-11-27 sources in `src/` (vectorized E_small, $U=c^2/12$, improved pass A) |
| machine | AMD Ryzen 7 5800H, 8 physical cores / 16 threads, 16 GB RAM |
| OS / compiler | Windows 11, MinGW-w64 g++ 13.2.0, `-O3 -march=native -fopenmp` |
| **wall clock** | **2897.5 s = 48 min 18 s** |
| total CPU time | ≈ 6.3 CPU-hours (8 threads, ≈97 % utilisation) |
| **peak memory** | **≈ 481 MB** (working set) |
| output | `records/2026-11-27_phi-1e19.result.txt` |
| parameters | `U=386798821696 (= c²/12), D=25853232, Uj=386798819319, |I|=4877415, J0=3162277660, seg=4325376, block=16384, k=6` |
| high part | `q = 0` (Φ < 2¹²⁸) |
| float-division fallbacks | `esfix = 0` (the exactness checks in the AVX2 kernels never fired) |

## Phase breakdown

| phase | time | share |
|---|---|---|
| table build + $H$-sum | 0.72 s | 0.02 % |
| $E_{\text{small}}$ (vectorized) | 1656.38 s | 57.2 % |
| pass A (h-sieve + consumption) | — | — |
| pass B (φ stream) | — | — |
| passes, total (wall) | 1238.87 s | 42.8 % |
| chunk-boundary exact solves (`bases`) | 3.18 s | 0.11 % |
| **total** | **2897.5 s** | 100 % |

Pass CPU times (summed over chunks): pass A **5622.2 CPU-s**, pass B **3934.3 CPU-s**.
$E_{\text{small}}$ is 57 % of the wall clock, consistent with the earlier projection
that it is the dominant component at large $N$.

## Raw log

`records/2026-11-27_phi-1e19.run.log`:

```
[prof] build+hsum     0.72 s
[prof] esmall      1656.38 s
[prof] prep           0.00 s
[prof] passes      1238.87 s
U=386798821696 D=25853232 Uj=386798819319 |I|=4877415 J0=3162277660 seg=4325376 block=16384 q=0 esfix=0
```

`records/2026-11-27_phi-1e19.counters.csv` is the one-line CSV written by the program
(`PHISUM_LOG`), containing every parameter, counter and timer of the run.

## Comparison

| | this run | Brown 2025 (arXiv:2506.07386) |
|---|---|---|
| algorithm | streaming $O(N^{1/3})$-space decomposition (this project) | Mertens-first, Algorithm 13 (Brown) |
| threads | 8 | 1 |
| time | 48 min 18 s | < 9 days |
| memory | 481 MB | 7 GB |
| runs | 1 (plus the value cross-checked against an independent published run) | 2 (results matched) |

The 2026-11-27 version is also **1.55× faster end-to-end than the previous version of
the same algorithm** on this machine ($N=10^{17}$: 171.4 s → 110.7 s, 8 threads; the
gateway is the vectorized $E_{\text{small}}$ described in [`METHOD.md`](METHOD.md) §3).
With the previous version $N=10^{19}$ would have taken about 75 minutes.

## Reproduce

```
make                      # or .\build.ps1 on Windows
./phi 10000000000000000000
```

Expected output: `30396355092701331435065976498046398788` (about 48 min on 8 cores).
Quick sanity checks of the same binary: `./phi 1000000000000` must print
`303963550927059804025910`.
