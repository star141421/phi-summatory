# Method

Exact computation of $\Phi(N)=\sum_{k\le N}\varphi(k)$ for $N$ up to $10^{20}$, in
time $\tilde O(N^{2/3})$ and memory $O(N^{1/3})$, with **no table of size $\sqrt N$**.
All sums are evaluated modulo $2^{128}$; the quotient is recovered at the end.

The decomposition below is a streaming variant developed in this project (to our
knowledge it is not described in the literature). The vectorized inner kernels follow
the state-pass optimisation techniques of a separate $\sqrt N$-space implementation of
the same project.

---

## 1. Identities

Let $\mu$ be Möbius' function, $h(x)=x(x+1)/2$, and $\varphi=\mu\ast\mathrm{id}$. Then

$$\Phi(N)=\sum_{d\le N}\mu(d)h(\lfloor N/d\rfloor)\quad (1)$$

Fix $k=6$ and $P=2\cdot3\cdot5\cdot7\cdot11\cdot13=30030$. Call $n$ **rough** if
$(n,P)=1$ and **smooth** if all its prime factors are at most 13; let
$R(n)=[n\text{ is rough}]$. Two standard facts:

* $[n\text{ rough}]=\sum_{d\mid n,\ d\text{ smooth}}\mu(d)$;
* for every $n$ the factorization $n=(\text{rough part})\cdot(\text{smooth part})$ is
  unique, hence $\mu=R\ast f$ with $f=\mu\cdot[\text{smooth}]$, and $\Phi=\mu\ast h=R\ast H_k$.

Here $H_k=f\ast h$ is the *smooth* part of the sum, a Dirichlet convolution over smooth
numbers only. Because $\mu$ vanishes on non-squarefree arguments, its smooth part is
supported on the $2^k$ divisors of $P$:

$$H_k(y)=\sum_{d\mid P}\mu(d)h(\lfloor y/d\rfloor)\quad (2)$$

and the number of rough integers up to $y$ has the wheel closed form

$$c_k(y)=\varphi(P)\lfloor y/P\rfloor+\mathrm{cw}[y\bmod P]\quad (3)$$

with a table $\mathrm{cw}$ of size $P$. Since $R$ is multiplicative,
$\Phi=\mu\ast h=R\ast H_k$; conversely $H_k=R\ast\Phi$. Therefore

$$\Phi(N)=\sum_{e\text{ rough}}\mu(e)H_k(\lfloor N/e\rfloor)=\sum_{r\text{ rough}}\Phi(\lfloor N/r\rfloor)\quad (4)$$

For $y=Pq+r_s$ the inner function $H_k$ is a quadratic in $q$:

$$H_k(y)=Aq^2+B_{r_s}q+C_{r_s}\quad (5)$$

where $A$ and the two tables $B,C$ (of size $P$) are precomputed from the $2^k$ divisors
of $P$, so each $H_k$ evaluation is a handful of multiplications and two table lookups.

## 2. Decomposition

Let $c=\lfloor N^{1/3}\rfloor$ and choose the middle bound and its dual

$$U=\frac{c^2}{12},\qquad D=\lfloor N/(U+1)\rfloor\approx 12c,\qquad U_j=\lfloor N/(D+1)\rfloor\approx U$$

together with the state set
$I=\lbrace i\le D: i\text{ rough},\ \mu(i)\ne 0\rbrace$.

Start from the left identity of (4) and split the sum at $e\le D$ and $e\gt D$. The tail is
converted, using $H_k=R\ast\Phi$, into a sum over products $k=er$:

$$\Phi(N)=\sum_{i\in I}\mu(i)H_k(\lfloor N/i\rfloor)-\sum_{k\gt D,\ k\text{ rough}}h(k)\Phi(\lfloor N/k\rfloor)\quad (6)$$

where the first term is called the **H-sum**, the second the **tail**, and

$$h(k)=\sum_{i\in I,\ i\mid k}\mu(i)\quad (7)$$

The tail is the only place where large arguments of $\Phi$ appear. It is cut at $U_j$
(where $\lfloor N/k\rfloor$ drops below $D$) and evaluated in two algebraically
equivalent ways:

* $E_{\text{mid}}=\sum_{D\lt k\le U_j,\ k\text{ rough}}h(k)\Phi(\lfloor N/k\rfloor)$
  has all arguments at least $D$; it is computed by sieving $h$ and reading $\Phi$ from a
  stream (section 4).
* $E_{\text{small}}=\sum_{k\gt U_j,\ k\text{ rough}}h(k)\Phi(\lfloor N/k\rfloor)$
  has all arguments at most $D$. By summation by parts (writing the rough count as a
  difference of $c_k$ values) this equals

$$E_{\text{small}}=\sum_{i\in I}\mu(i)\left[\sum_{x\le D}\varphi(x)c_k(\lfloor N_i/x\rfloor)-\Phi(D)c_k(\lfloor N_i/(D+1)\rfloor)\right]\quad (8)$$

with $N_i=\lfloor N/i\rfloor$, which uses only the dense $\varphi$ table up to $D$ and
$O(1)$-per-term $c_k$ calls. Hence the implemented formula is

$$\Phi(N)=\sum_{i\in I}\mu(i)H_k(\lfloor N/i\rfloor)\quad-\quad E_{\text{small}}\quad-\quad E_{\text{mid}}\pmod{2^{128}}\quad (9)$$

## 3. Evaluating $E_{\text{small}}$

For a fixed $i$ the inner sum of (8) is

$$S_i=\sum_{r\text{ rough},\ r\gt N_i/(D+1)}\Phi(\lfloor N_i/r\rfloor)$$

so there is a trade-off: enumerating $r$ needs one $\Phi$ lookup per term, while (8)
needs one division and one $c_k$ per term. The code splits at

$$x_0=\lfloor\sqrt{N_i/6}\rfloor\approx\sqrt{\delta N_i},\qquad \delta=\varphi(P)/P=0.1919\ldots$$

For $x\le x_0$ it uses the $c_k$ form of (8) directly; for larger $x$ it walks the rough
$r$ in $(N_i/(D+1), N_i/(x_0+1)]$ and reads $\Phi$ from the dense table (all arguments
are below $D$). This gives $2\sqrt{\delta N_i}+O(1)$ terms per state, i.e. $O(N^{2/3})$
terms in total, and every state is independent (embarrassingly parallel).

**Vectorized kernels (2026-11-27).** Both loops are AVX2-vectorized eight terms at a
time with exact integer semantics:

* $\lfloor N_i/x\rfloor$ from a double division, verified with 64-bit products
  ($qx\le N_i$ and $N_i\lt (q+1)x$). A failing lane (boundary case) is recomputed in
  scalar integer arithmetic; the measured frequency is a few per $10^8$ terms
  (0 in the $10^{19}$ run).
* $c_k(q)$ from the wheel closed form (3): $q/P$ by a double multiplication with the
  upward-rounded reciprocal of $P$, $q\bmod P$ by one 32-bit multiply-subtract, then a
  single 8-lane gather of the $\mathrm{cw}$ table.
* The walk over rough $r$ processes **eight states at once**: one reciprocal $1/r$ serves
  eight quotients, and two AVX2 gathers read the eight $\Phi$ values.
* Accumulation uses 64-bit lanes flushed into 128-bit accumulators.

Measured effect: $E_{\text{small}}$ drops from 14.1 to 7.6 CPU-hours at $N=10^{20}$
(1.86 times), and the end-to-end solver is 1.55 times faster at $N=10^{17}$
(171.4 s to 110.7 s, 8 threads), which is why $N=10^{19}$ runs in 48 minutes.

## 4. Evaluating $E_{\text{mid}}$ (two passes)

* **pass B** for $j\in(D,\lfloor\sqrt N\rfloor]$: each $x=\lfloor N/j\rfloor\ge\sqrt N$ is
  obtained from a *lazy segmented totient stream* over $[\sqrt N, U]$. Every integer in
  the range is tracked as $(\varphi(\text{sieved part}),\ \text{cofactor})$ with one
  multiplication per prime hit, so a query is a prefix sum of $\varphi$ answered on
  demand. Queries are monotone; the range is processed in chunks of segments with a
  transposed event list for large primes.
* **pass A** for $j\in(\lfloor\sqrt N\rfloor, U_j]$: for a segment of $j$ the
  coefficients $h(j)=\sum_{i\mid j,\ i\in I}\mu(i)$ are sieved by walking, for every
  $i\in I$, the rough multiples of $i$ (the array is `int8` over odd $j$; the exact
  extremal $\lvert h\rvert\le 35$ is proved by subset enumeration, so `int8` cannot
  overflow). The segment is then consumed as a stream while $x=\lfloor N/j\rfloor$
  descends through its intervals; each $x$ needs one $\Phi(x)$ query against the same
  kind of stream, and one 128-bit division instead of two (the next interval bound is
  carried).

Both passes are parallel over $x$- or $j$-chunks; chunk boundaries need the exact values
$\Phi(\cdot)$ at a few points only.

## 5. Parameters, complexity, memory

| quantity | value / bound |
|---|---|
| wheel | $k=6$, $P=30030$, rough density $\delta=0.1919$ |
| middle bound | $U=c^2/12$ (re-tuned optimum; $D\approx 12c$) |
| state set | $\lvert I\rvert\approx 0.19D\approx 2.3c$ |
| time | $\tilde O(N^{2/3})$: H-sum $O(N^{1/3})$, $E_{\text{small}}$ $O(N^{2/3})$ terms, two passes $O(N^{2/3})$ stream elements |
| memory | $O(N^{1/3})$: $\varphi,\mu,\Phi$,rough tables to $D$ (about $14D=168c$ bytes) plus per-thread stream buffers (a few MB) |

For $N=10^{19}$: $c=2154434$, $U=386798821696$, $D=25853232$,
$\lvert I\rvert=4877415$, measured peak memory 481 MB.

## 6. Exact output

Everything is accumulated modulo $2^{128}$ (exact arithmetic in that ring). The true
value satisfies $\Phi(N)=\frac{3}{\pi^2}N^2+O(N\log N)$, which determines the quotient
$q=\lfloor\Phi(N)/2^{128}\rfloor$ uniquely once $N$ is large enough; the program checks
that exactly one candidate $q$ is consistent with the bound and prints $q\cdot 2^{128}+r$.
For $N=10^{19}$ we have $\Phi(10^{19})\lt 2^{128}$, so $q=0$ and the printed value is the
exact integer.

## 7. Verification

* 3752 unit and brute-force tests in the parent project (including an independent dense
  solver up to $N\approx 10^{13}$, wheel variants $k=4,6,7,8,10$, and block-size
  variants).
* $N=10^{12}$ to $10^{18}$ agree with OEIS A064018 and with a port of Brown's
  Algorithm 13; for example $\Phi(10^{18})=303963550927013314319686824781290348$.
* $N=10^{19}$ agrees bit-for-bit with the value published in arXiv:2506.07386
  (a different algorithm, a different machine, two independent runs).
