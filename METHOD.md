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

Let $\mu$ be Möbius' function, $h(x)=x(x+1)/2$, and $\varphi=\mu*\mathrm{id}$. Then

$$\Phi(N)=\sum_{d\le N}\mu(d)\,h\!\left(\left\lfloor\frac Nd\right\rfloor\right). \tag{1}$$

Fix $k=6$ and $P=2\cdot3\cdot5\cdot7\cdot11\cdot13=30030$. Call $n$ **rough** if
$(n,P)=1$ and **smooth** if all its prime factors are $\le 13$; let $R(n)=[n\text{ is
rough}]$. Two standard facts:

* $[n\text{ rough}]=\sum_{d\mid n,\ d\text{ smooth}}\mu(d)$;
* for every $n$ the factorization $n=(\text{rough part})\cdot(\text{smooth part})$ is
  unique, hence $\mu=R*f$ with $f=\mu\cdot[\text{smooth}]$, and $\Phi=\mu*h=R*H_k$.

Here $H_k=f*h$ is the *smooth* part of the sum, which is a Dirichlet convolution over
smooth numbers only. Because $\mu$ vanishes on non-squarefree arguments, its smooth
part is supported on the $2^k$ divisors of $P$:

$$H_k(y)=\sum_{d\mid P}\mu(d)\,h\!\left(\left\lfloor\frac yd\right\rfloor\right),
\qquad
c_k(y)=\#\{v\le y:\ v\text{ rough}\}=\varphi(P)\left\lfloor\frac yP\right\rfloor+\mathrm{cw}[y\bmod P].$$

Since $R$ is multiplicative, $\Phi=\mu*h=R*H_k$; conversely $H_k=R*\Phi$. Therefore

$$\Phi(N)=\sum_{e\text{ rough}}\mu(e)\,H_k\!\left(\left\lfloor\frac Ne\right\rfloor\right)
        =\sum_{r\text{ rough}}\Phi\!\left(\left\lfloor\frac Nr\right\rfloor\right). \tag{2}$$

For $y=Pq+r_s$ the inner function $H_k$ is a quadratic in $q$ (with a table of size $P$):

$$H_k(y)=A q^2+B_{r_s}q+C_{r_s}, \qquad c_k(y)=\varphi(P)q+\mathrm{cw}[r_s].$$

## 2. Decomposition

Let $c=\lfloor N^{1/3}\rfloor$ and choose the middle bound and its dual

$$U=\frac{c^2}{12},\qquad
D=\left\lfloor\frac{N}{U+1}\right\rfloor\approx 12c,\qquad
U_j=\left\lfloor\frac{N}{D+1}\right\rfloor\approx U,\qquad
I=\{i\le D:\ i\text{ rough},\ \mu(i)\ne 0\}.$$

Start from the left identity of (2) and split the sum at $e\le D$ / $e>D$. The tail is
converted, using $H_k=R*\Phi$, into a sum over products $k=er$:

$$\Phi(N)=\underbrace{\sum_{i\in I}\mu(i)H_k\!\left(\left\lfloor\frac Ni\right\rfloor\right)}_{H\text{-sum}}
-\underbrace{\sum_{\substack{k>D\\ k\text{ rough}}}\,h(k)\,\Phi\!\left(\left\lfloor\frac Nk\right\rfloor\right)}_{\text{tail}},
\qquad h(k)=\sum_{i\in I,\ i\mid k}\mu(i). \tag{3}$$

The tail is now *the only place where large arguments of $\Phi$ appear*. It is cut at
$U_j$ (where $\lfloor N/k\rfloor$ drops below $D$) and evaluated in two algebraically
equivalent ways:

* $E_{\text{mid}}=\sum_{D<k\le U_j,\ k\text{ rough}}h(k)\,\Phi(\lfloor N/k\rfloor)$
  — arguments $\ge D$; computed by sieving $h$ and reading $\Phi$ from a stream (§4).
* $E_{\text{small}}=\sum_{k>U_j,\ k\text{ rough}}h(k)\,\Phi(\lfloor N/k\rfloor)$
  — all arguments are $\le D$. By summation by parts (writing the rough count as a
  difference of $c_k$ values) this is equivalent to

$$E_{\text{small}}=\sum_{i\in I}\mu(i)\left[\sum_{x\le D}\varphi(x)\,c_k\!\left(\left\lfloor\frac{N_i}{x}\right\rfloor\right)
-\Phi(D)\,c_k\!\left(\left\lfloor\frac{N_i}{D+1}\right\rfloor\right)\right],
\qquad N_i=\left\lfloor\frac Ni\right\rfloor, \tag{4}$$

which uses only the dense $\varphi$ table up to $D$ and $O(1)$-per-term $c_k$ calls.

Hence

$$\boxed{\ \Phi(N)=\sum_{i\in I}\mu(i)H_k\!\left(\left\lfloor\frac Ni\right\rfloor\right)-E_{\text{small}}-E_{\text{mid}}\pmod{2^{128}}\ }$$

## 3. Evaluating $E_{\text{small}}$

For a fixed $i$ the inner sum of (4) is

$$S_i=\sum_{r\text{ rough},\ r>N_i/(D+1)}\Phi\!\left(\left\lfloor\frac{N_i}{r}\right\rfloor\right),$$

so there is a trade-off: enumerating $r$ needs one $\Phi$ lookup per term, while (4)
needs one division and one $c_k$ per term. The code splits at

$$x_0=\left\lfloor\sqrt{N_i/6}\right\rfloor \approx \sqrt{\delta N_i},\qquad \delta=\varphi(P)/P=0.1919\ldots$$

For $x\le x_0$ it uses the $c_k$ form of (4) directly; for larger $x$ it walks the rough
$r$ in $(N_i/(D+1),\ N_i/(x_0+1)]$ and reads $\Phi$ from the dense table (arguments are
$<D$). This gives $2\sqrt{\delta N_i}+O(1)$ terms per state, i.e. $O(N^{2/3})$ terms in
total, and each state is independent (embarrassingly parallel).

**Vectorized kernels (2026-11-27).** Both loops are AVX2-vectorized eight terms at a
time with exact integer semantics:

* `floor(N_i/x)` from a double division, verified with 64-bit products
  ($qx\le N_i<(q+1)x$). A failing lane (a boundary case) is recomputed scalar; measured
  frequency is a few per $10^8$ terms (0 in the $10^{19}$ run).
* $c_k(q)$ from the wheel closed form; $q/P$ by a double multiplication with the
  upward-rounded reciprocal of $P$, $q\bmod P$ by one 32-bit multiply-subtract, then a
  single 8-lane gather of the $\mathrm{cw}$ table.
* The rough-$r$ walk processes **eight states at once**: one reciprocal $1/r$ serves
  eight quotients, and two AVX2 gathers read the eight $\Phi$ values.
* Accumulation uses 64-bit lanes flushed into 128-bit accumulators.

Measured effect: $E_{\text{small}}$ drops from 14.1 to 7.6 CPU-hours at $N=10^{20}$
(1.86×), and the end-to-end solver is 1.55× faster at $N=10^{17}$ (171.4 s → 110.7 s,
8 threads), which is why $N=10^{19}$ runs in 48 minutes.

## 4. Evaluating $E_{\text{mid}}$ (two passes)

* **pass B** — $j\in(D,\lfloor\sqrt N\rfloor]$: each $x=\lfloor N/j\rfloor\ge\sqrt N$ is
  obtained from a *lazy segmented totient stream* over $[\sqrt N,\ U]$: every integer in
  the range is tracked as $(\varphi(\text{sieved part}),\ \text{cofactor})$ with one
  multiplication per prime hit, so a query is a prefix sum of $\varphi$ answered on
  demand. The stream is monotone (queries move in one direction), processed in chunks of
  segments with a transposed event list for large primes.
* **pass A** — $j\in(\lfloor\sqrt N\rfloor,U_j]$: for a segment of $j$ the coefficients
  $h(j)=\sum_{i|j,\,i\in I}\mu(i)$ are sieved by walking, for every $i\in I$, the rough
  multiples of $i$ (the array is `int8` over odd $j$; the exact extremal $|h|\le 35$ is
  proved by subset enumeration, so `int8` cannot overflow). The segment is then consumed
  as a stream while $x=\lfloor N/j\rfloor$ descends through its intervals; each $x$ needs
  one $\Phi(x)$ query against the same kind of stream, and one 128-bit division instead
  of two (the next interval bound is carried).

Both passes are parallel over $x$- or $j$-chunks; chunk boundaries only need the values
$\Phi(\cdot)$ at a few points.

## 5. Parameters, complexity, memory

| quantity | value / bound |
|---|---|
| wheel | $k=6$, $P=30030$, rough density $\delta=0.1919$ |
| middle bound | $U=c^2/12$ (re-tuned optimum; $D\approx12c$) |
| state set | $|I|=\#\{i\le D\text{ rough, squarefree}\}\approx0.19D\approx2.3c$ |
| time | $\tilde O(N^{2/3})$: H-sum $O(N^{1/3})$, $E_{\text{small}}$ $O(N^{2/3})$ terms, two passes $O(N^{2/3})$ stream elements |
| memory | $O(N^{1/3})$: $\varphi,\mu,\Phi$,rough tables to $D$ ($\approx14D=168c$ bytes) + per-thread stream buffers ($\sim$2 MB) |

For $N=10^{19}$: $c=2\,154\,434$, $U=386\,798\,821\,696$, $D=25\,853\,232$,
$|I|=4\,877\,415$, measured peak memory 481 MB.

## 6. Exact output

Everything is accumulated modulo $2^{128}$ (exact arithmetic on $\mathbb{Z}/2^{128}$).
The true value satisfies $\Phi(N)=\frac{3}{\pi^2}N^2+O(N\log N)$, which determines the
quotient $q=\lfloor\Phi(N)/2^{128}\rfloor$ uniquely once $N$ is large enough; the program
verifies that exactly one candidate $q$ is consistent with the bound and prints
$q\cdot2^{128}+r$. For $N=10^{19}$ we have $\Phi(10^{19})<2^{128}$, so $q=0$ and the
printed value is the exact integer.

## 7. Verification

* 3752 unit/brute-force tests in the parent project (including an independent dense
  solver up to $N\approx10^{13}$, wheel variants $k=4,6,7,8,10$, and block-size variants).
* $N=10^{12}$–$10^{18}$ agree with OEIS A064018 and with a port of Brown's Algorithm 13;
  for example $\Phi(10^{18})=303963550927013314319686824781290348$.
* $N=10^{19}$ agrees bit-for-bit with the value published in arXiv:2506.07386
  (a different algorithm, different machine, two independent runs).
