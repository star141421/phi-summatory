# Verification of the Φ(10¹⁹) value

Reference value, published in **L. A. Brown, _Computation of the Totient Summatory
Function_, arXiv:2506.07386 (2025)**, abstract and Table 1 (the author ran it twice;
the two results matched):

```
Phi(10^19) = 30396355092701331435065976498046398788
```

Value computed by this program (`records/2026-11-27_phi-1e19.result.txt`):

```
30396355092701331435065976498046398788
```

**Comparison: bit-for-bit identical (38/38 digits).**

Supporting checks:

1. The run used exact arithmetic modulo $2^{128}$ throughout; the recovered high part
   is $q=0$ (consistent with $\Phi(10^{19})\approx3.04\times10^{37}\lt 2^{128}$), so the
   printed value is the exact integer, not an approximation.
2. The AVX2 kernels are exact by construction: every floating-point quotient is verified
   by integer products and a boundary case is recomputed in scalar integer arithmetic.
   The run reported `esfix=0`, i.e. no fallback was needed.
3. The same binary reproduces the known anchors:
   * $\Phi(10^{6})=303963552392$
   * $\Phi(10^{10})=30396355092886216366$
   * $\Phi(10^{13})=30396355092702898919527444$
   * $\Phi(10^{18})=303963550927013314319686824781290348$ (OEIS A064018 / Brown 2025)
4. The parent project's test suite (3752 tests: brute force for $N\le5\cdot10^6$, wheel
   unit tests, two independent $E_{\text{small}}$ implementations, block-size variants,
   high-part recovery simulations) passes.

The value in `records/` can be re-checked with `verify.py` (needs Python 3 only).
