![vanilla-silicon header](assets/header.jpg)
*Decorative banner artwork. Supported models are European vanilla Black-Scholes-Merton (1973), Black-76 Futures (1976), and Bachelier Normal (1900) pricing, exact analytical Greeks, and safeguarded 3rd-order Householder implied volatility inversion; American/early-exercise, exotic payoffs, and stochastic-volatility calibration are outside scope (see [Scope, Limitations & Where We Lose](#scope-limitations--where-we-lose)).*

# vanilla-silicon

**Black-Scholes-Merton, Black-76 & Bachelier Option Pricing, Exact Analytical Greeks & Branch-Free Householder-3 Implied Volatility in Raw ARM64 + 128-bit NEON Machine Code**

`vanilla-silicon` emits a standalone **16,634-byte (16.2 KiB)** macOS Apple Silicon Mach-O executable (`dist/vanilla_arm64`) directly from pure-Python 32-bit AArch64 instruction words — **zero C compiler, zero assembler, zero linker, zero `libc`/`libm` imports** (`nm -u` exit `0` and stdout empty; direct XNU `svc #0x80` syscalls; inline SHA-256 `LC_CODE_SIGNATURE`; `LC_LOAD_DYLIB /usr/lib/libSystem.B.dylib` is present solely to satisfy macOS `dyld` loader validation and zero symbols are imported from it).

Across **2,240 ARM64 instructions** (including **861 128-bit NEON `.2d`/`.16b` SIMD instructions** — 38.4% of the executable), the binary implements:
- **Sub-3-ULP 2-wide NEON FP64 transcendentals & Normal primitives (measured directly on `dist/vanilla_arm64` Mode 3 vs 50-digit `mpmath` over $z \in [-30, +30]$):**
  - `_neon_exp_2d`: Cody-Waite split reduction + degree-13 Horner FMA (`max = 1.0 ULP`, `2.11e-16` max rel err)
  - `_neon_log_2d`: IEEE-754 mantissa centered on $[\sqrt{1/2}, \sqrt{2}]$ + degree-19 odd-series Horner (`max = 2.0 ULP`, `p99 = 1.0 ULP`, `2.91e-16` max rel err)
  - `_neon_norm_pdf_cdf_2d` & `_neon_erfcx_2d`: 1-FMA 106-bit Dekker exact-square $e^{-z^2/2} = e^{-h}(1 - e)$ + Cody (1969) Table I/II + 36-step 2-wide NEON Laplace continued fraction with cancellation-free tail ratio $1 - u R(u) = \text{cf}/(x + \text{cf})$ (`phi <= 2.0 ULP`, `Phi <= 3.0 ULP`, `erfc <= 2.0 ULP`, `erfcx <= 2.0 ULP`)
- **Vectorized NEON `.2d` Pricing + All 8 Analytical Greeks (`Mode 0`):** Computes `Price, Delta, Gamma, Vega, Theta, Rho, Vanna, Volga` for **Black-Scholes-Merton (1973)**, **Black-76 Futures (1976)** (true futures $\rho = -T V$ holding $F$ fixed), and **Bachelier Normal (1900)** (supporting negative forwards and negative strikes, e.g. negative interest rates or negative commodity forwards, plus exact zero-volatility boundary handling).
- **Branch-Free 2-Wide NEON 3rd-Order Householder Implied Volatility Inversion (`Mode 1` & `Mode 2` Round-Trip):**
  - Enforces strict no-arbitrage bounds (`intrinsic <= price < discounted_upper`), cleanly flagging violations (`status = 1.0`, `NaN`) and exact-intrinsic contracts (`status = 2.0`, `0.0`) without divergence.
  - Reduces Calls and Puts via put-call parity to normalized OTM time value, solving deep-OTM contracts in **underflow-free log-price space** ($g(s) = \ln b(s) - \ln\beta$) and near-ATM/concave contracts in direct price space via **4th-order-convergent 3rd-order Householder steps** backed by a monotonically shrinking safeguarded bracket `[lo, hi]`.
  - Converges in **~4.1–4.3 mean iterations** to **`<= 1.5e-15` relative price residual** across real Cboe SPX, live Deribit BTC+ETH, and 100,000-contract extreme stress grids (`T = 1e-4..5`, `|log(F/K)| <= 3`, negative forwards/strikes).

![vanilla-silicon 4-way benchmark, ULP audit, and real SPX/Deribit volatility smiles](assets/vanilla_benchmark.png)

---

## Verified Disassembly (`otool -tvj dist/vanilla_arm64`)

Core 2-wide NEON FP64 range-reduced exponential (`_neon_exp_2d`), odd-series logarithm (`_neon_log_2d`), and 106-bit Dekker FMA exact-square inside `_neon_norm_pdf_cdf_2d`:

| Virtual Address | Hex Word | ARM64 / NEON Instruction | Operation |
| :--- | :--- | :--- | :--- |
| `0x1000012fc` | `d5033fdf` | `isb` | Serialize instruction stream before reading `CNTVCT_EL0` |
| `0x100001b98` | `6e61dc02` | `fmul.2d v2, v0, v1` | Multiply 2× FP64 inputs by $1/\ln 2$ |
| `0x100001b9c` | `4e618842` | `frintn.2d v2, v2` | Round to nearest integer $k$ (ties even) |
| `0x100001ba0` | `4e61a843` | `fcvtns.2d v3, v2` | Convert $k$ to 2× signed `int64` |
| `0x100001bac` | `4ee4cc40` | `fmls.2d v0, v2, v4` | Cody-Waite split reduction $r = x - k \cdot \ln 2_{\text{hi}}$ |
| `0x100001bb0` | `4ee5cc40` | `fmls.2d v0, v2, v5` | Low-order correction $r \leftarrow r - k \cdot \ln 2_{\text{lo}}$ |
| `0x100001bbc` | `4e60cc85` | `fmla.2d v5, v4, v0` | Degree-13 Horner FMA chain ($1/13! \dots 1/1!$) |
| `0x100001c5c` | `4f745463` | `shl.2d v3, v3, #0x34` | Reconstruct $2^k = (k + 1023) \ll 52$ in parallel |
| `0x100001c80` | `4f4c0442` | `sshr.2d v2, v2, #0x34` | Extract 2× signed IEEE-754 exponents $e$ in `_neon_log_2d` |
| `0x100001c8c` | `4e61d842` | `scvtf.2d v2, v2` | Convert 2× integer exponents to FP64 |
| `0x100001cac` | `4e64cca6` | `fmla.2d v6, v5, v4` | Degree-19 odd-series Horner FMA ($2/(2k+1)$) |
| `0x100001f88` | `4e78cc59` | `fmla.2d v25, v2, v24` | 106-bit Dekker square residual $e = \operatorname{fma}(\tfrac{1}{2}z, z, -h)$ |
| `0x100001f94` | `4ef9cc00` | `fmls.2d v0, v0, v25` | 106-bit tail Gaussian $e^{-z^2/2} \leftarrow e^{-h} - e^{-h}\cdot e$ |

Binary hygiene (`scripts/verify.sh`): **16,634 B** (`<= 65,536 B`), `nm -u` exit `0` and stdout empty, `codesign -vvv` valid on disk, **861** NEON `.2d`/`.16b` instructions, **0** `mov x*, sp`, **0** `xzr`/`wzr`, **0** `x18`/`w18`, **0** invalid `.long` words, overflow-checked payload size validation, `(st_dev, st_ino)` input==output aliasing guard executed before `O_TRUNC` (exit `7`), strict IEEE-754 exponent `0x7FF` finiteness check rejecting both `NaN` and `±Inf` (exit `8`), and deterministic exit codes `0..8` tested across all 3 native binaries.

---

## Direct Binary Transcendental ULP Audit & Numerical Parity

### Direct Mode 3 ULP Error on `dist/vanilla_arm64` vs 50-Digit `mpmath` ($z \in [-30, +30]$, 601 grid points)

| Primitive (`dist/vanilla_arm64` Mode 3) | Max Rel Err | Max ULP | 99th-Pct ULP | Median ULP |
| :--- | ---: | ---: | ---: | ---: |
| `exp(x)` (degree-13 Horner) | `2.11e-16` | **1.0** | 1.0 | 0.0 |
| `log(\|x\| + 1e-6)` (degree-19 odd series) | `2.91e-16` | **2.0** | 1.0 | 0.0 |
| `phi(z)` (106-bit Dekker FMA exact-square) | `2.69e-16` | **2.0** | 2.0 | 1.0 |
| `Phi(z)` (Cody I/II + 36-step Laplace CF) | `4.92e-16` | **3.0** | 3.0 | 0.0 |
| `erfc(x)` | `4.21e-16` | **2.0** | 2.0 | 0.0 |
| `erfcx(\|x\|)` | `3.81e-16` | **2.0** | 1.0 | 0.0 |

### Real Option Chains & Stress Suite Parity vs QuantLib `1.44.1`, SciPy `brentq` & 50-Digit `mpmath`

| Dataset / Stress Suite | Model | Contracts | Converged | Arbitrage Flagged | Mean Householder Iters | Max Relative Price Residual | Reference Oracle Agreement |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Cboe S&P 500 (`2013-06-24`)** | BSM | 346 | 309 | 37 | 4.26 | **`2.89e-16`** (`4.55e-13` abs) | `< 1e-12` IV diff vs SciPy `brentq` |
| **Deribit Live BTC + ETH** | Black-76 | 1,773 | 1,682 | 91 | 4.10 | **`5.97e-16`** | `< 1e-11` vs SciPy; `1.07e-4` median vs Deribit `mark_iv` |
| **100k BSM Stress Grid** (`T=1e-4..5`, `\|log(F/K)\|<=3`) | BSM | 100,000 | 100,000 | 0 | 4.12 | **`5.25e-16`** | `0` max-iter fallbacks, `0` NaN |
| **100k Bachelier Stress Grid** (`F, K in [-50, 150]`) | Bachelier | 100,000 | 100,000 | 0 | 5.17 | **`1.48e-15`** | `0` max-iter fallbacks, `0` NaN |
| **8 Canonical Multi-Model Cases** (incl. negative `F, K, r`) | All 3 | 8 | 8 | 0 | — | **`< 1e-13`** | `< 1e-12` all 8 Greeks vs 50d `mpmath` & QuantLib `1.44.1` |

---

## Apple M5 Benchmarks (4-Way Interleaved: ARM64 NEON vs NEON-C vs Scalar-C vs Python)

Measured on **Apple M5** (`arm64`, macOS 27.3.1) using **interleaved repetitions** (rotating engine order each trial to eliminate thermal drift) with `ISB`-serialized **`CNTVCT_EL0`** hardware counters strictly around the compute loop (file I/O, `mmap`, finiteness validation, and output allocation sit outside the timer). All timings are recorded verbatim in [`data/benchmark_results.json`](data/benchmark_results.json) with binary SHA-256 receipts and live per-binary `CNTFRQ_EL0` (`24,000,000 Hz` for `dist/vanilla_arm64` targeting macOS 14.0 vs `1,000,000,000 Hz` for Apple clang binaries).
- **`NEON-C`** (`baselines/c/vanilla_c_simd.c`, `clang -O3 -mcpu=native -lm`, `50,384 B`): matched `<arm_neon.h>` baseline running the identical algorithm, wire protocol, and timer boundaries.
- **`Scalar-C`** (`baselines/c/vanilla_c.c`, `clang -O3 -fno-tree-vectorize -fno-slp-vectorize -lm`, `33,896 B`): clean scalar C + `libm` baseline with `#if defined(__aarch64__)` portable timer guard.
- **`Python`**: vectorized NumPy/`scipy.special.ndtr` for Pricing + 8 Greeks; scalar `scipy.optimize.brentq` for IV inversion (100k IV timings scaled `50×` from exact `2,000`-contract runs, marked `scaled_from_n: 2000` in JSON).

| Workload | ARM64 Compute | ARM64 E2E | NEON-C Compute | Scalar-C Compute | Python Compute | vs NEON-C | vs Scalar-C | vs Python |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cboe SPX 2013-06-24 Chain** (`N=346`, BSM IV + 8 Greeks) | **0.0665 ms** | 3.00 ms | 0.0611 ms | 0.0752 ms | 11.48 ms | 0.92× | **1.13×** | **172.8×** |
| **Deribit Live BTC+ETH Chains** (`N=1,773`, B76 IV + 8 Greeks) | **0.3339 ms** | 3.28 ms | 0.3055 ms | 0.3751 ms | 52.02 ms | 0.91× | **1.12×** | **155.8×** |
| **100k Stress Grid — Price + 8 Analytical Greeks** (All 3 Models) | **5.21 ms** | 9.94 ms | 4.78 ms | 5.58 ms | 7.02 ms | 0.92× | **1.07×** | **1.35×** |
| **100k Stress Grid — BSM IV Inversion** (Random Shuffled) | **30.09 ms** | 34.55 ms | 27.67 ms | 27.97 ms | 842.07 ms* | 0.92× | 0.93× | **28.0×** |
| **100k Stress Grid — Bachelier IV Inversion** (Random Shuffled) | **34.37 ms** | 39.10 ms | 32.96 ms | 24.97 ms | 916.24 ms* | 0.96× | 0.73× | **26.7×** |
| **100k Stress Grid — BSM Full Round-Trip** (IV + 8 Greeks) | **34.91 ms** | 40.66 ms | 31.82 ms | 31.52 ms | — | 0.91× | 0.90× | — |

*\*Python 100k IV times are measured directly on the first 2,000 contracts and scaled linearly `×50` (`scaled_from_n = 2000` in `data/benchmark_results.json`).*

---

## Primary-Source Public Datasets (`data/manifest.json`)

Zero mock or synthetic market data. Every raw download and derived LF-only CSV/JSON is SHA-256 pinned in [`data/manifest.json`](data/manifest.json) and verified read-only by `python3 scripts/fetch_data.py --verify`:

1. **Cboe S&P 500 (SPX) Option Chain (`2013-06-24`):** Extracted from CRAN `RND` v1.2 (`RND_1.2.tar.gz`, `45,047 B`, SHA-256 `05b18330fbe73415...`, `sp500.2013.06.24.rda`). `173` strikes from `500` to `1,900` (`346` calls + puts), spot close $S_0 = 1573.09$, $T = 53/365$, 3-month Treasury rate $r = 0.0005$, ATM put-call parity implied forward $F = 1568.4481$ and dividend yield $q = 0.020852$.
2. **Deribit Live Public BTC & ETH European Options (`2026-12-24T14:27:43+00:00` UTC snapshot):** Retrieved from Deribit Public API `get_book_summary_by_currency` (`data/deribit_btc_options.json`, `1,044` raw BTC records; `data/deribit_eth_options.json`, `810` raw ETH records -> `data/deribit_options.csv`, `1,773` positive-maturity, positive-mark contracts: `1,000` BTC + `773` ETH). Because Deribit BTC/ETH options are **coin-settled**, premiums are converted to USD via `price_usd = mark_price_coin * underlying_price_usd` on the matched futures contract (`underlying_index`) and priced under Black-76 with `r = 0`.

### Citations
- Black, F., & Scholes, M. (1973). The Pricing of Options and Corporate Liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Merton, R. C. (1973). Theory of Rational Option Pricing. *Bell Journal of Economics and Management Science*, 4(1), 141–183.
- Black, F. (1976). The Pricing of Commodity Contracts. *Journal of Financial Economics*, 3(1–2), 167–179.
- Bachelier, L. (1900). Théorie de la spéculation. *Annales scientifiques de l'École Normale Supérieure*, 17, 21–86.
- Jäckel, P. (2015). Let's Be Rational. *Wilmott*, 2015(75), 40–53.
- Cody, W. J. (1969). Rational Chebyshev Approximations for the Error Function. *Mathematics of Computation*, 23(107), 631–637.
- Hamidieh, K. (2017). `RND`: Risk Neutral Density Extraction Package (CRAN v1.2).

---

## Scope, Limitations & Where We Lose

- **European exercise only:** Implements exact closed-form European vanilla pricing, analytical Greeks, and implied volatility inversion for Black-Scholes-Merton, Black-76, and Bachelier Normal models. American/Bermudan early-exercise (binomial/finite-difference/Barone-Adesi-Whaley), discrete cash dividends, local/stochastic volatility (Heston, SABR), and multi-asset exotic payoffs are intentionally outside scope.
- **Where Scalar-C beats 2-wide NEON (randomly shuffled 100k IV grids):** On `grid_100k_bach_iv` (`0.73×` vs Scalar-C) and `grid_100k_bsm_iv` (`0.93×`), Scalar-C outperforms both raw ARM64+NEON and `NEON-C`. This is classic **SIMD lane divergence in iterative root-finding**: when adjacent contracts in a 2-wide NEON vector have uncorrelated random moneyness, one lane often converges in 3 iterations while its partner needs 5–6, or one lane lands on the lower log-price branch while the other lands on the upper direct-price branch (forcing both branches and both Cody Table I/II/CF paths to execute). On **real strike-sorted market chains** (`SPX` and `Deribit`), adjacent contracts share nearly identical moneyness and branch behavior, so 2-wide NEON wins cleanly (`1.12×–1.13×` over Scalar-C).
- **Honest `NEON-C` (`clang -O3 -mcpu=native`) comparison (`0.91×–0.96×`):** When given the exact same degree-13 `exp_2d`, degree-19 `log_2d`, 106-bit Dekker FMA `norm_pdf_cdf_2d`, and Householder-3 algorithm, `clang -O3` runs ~4%–9% faster than our raw ARM64 binary because `clang` aggressively inlines every transcendental helper directly into the loop body and allocates registers across call boundaries (eliminating `bl`/`ret` calls and `WS` scratchpad loads/stores), at the cost of a `50.4 KiB` binary linked against `libSystem`/`libm` vs our `16.2 KiB` zero-`libc`/zero-`libm` Mach-O.
- **Subprocess launch overhead on small chains:** End-to-end subprocess time for a 346-contract SPX chain is `3.00 ms` (`~98%` macOS process launch + `mmap` + output write vs `0.0665 ms` compute). For latency-critical single-option quotes, embed the kernel in-process or batch full chains (`>= 10,000` contracts) where compute dominates E2E (`34.55 ms` E2E vs `30.09 ms` compute on 100k BSM IV).
- **Ill-conditioned deep-OTM vega floor & coin-settled Deribit conversion:** When an option's true Black price approaches IEEE-754 underflow (`< 1e-300`) or when deep-ITM market mid-quotes suffer tick rounding (`S*Dq - K*D` cancellation), implied volatility becomes intrinsically ill-conditioned ($\partial\sigma / \partial V = 1/\mathcal{V} \to \infty$); our solver guarantees `< 1e-13` relative price residual and flags exact arbitrage violations (`status = 1.0`, `NaN`) cleanly. For Deribit, our Black-76 `price_usd = mark_price_coin * underlying_price_usd` conversion matches Deribit's published `mark_iv` to a median of `0.0107` vol points (`1.07e-4`), with small residual differences arising from Deribit's discrete timestamp rounding and mark-smoothing model.
- **Normal vs Lognormal volatility units & `CNTFRQ_EL0` resolution:** Bachelier $\sigma_N$ is quoted in **absolute underlying units per $\sqrt{\text{year}}$** (e.g. `0.008 = 80 bps/yr` for rates, `$22/√yr` for WTI), whereas BSM/Black-76 $\sigma$ is **dimensionless annualized lognormal volatility** (e.g. `0.25 = 25%`). Because `dist/vanilla_arm64` declares `LC_BUILD_VERSION` macOS 14.0, XNU exposes the native `24 MHz` Apple Silicon counter (`41.67 ns` resolution) while clang binaries targeting macOS 26 receive XNU's scaled `1 GHz` counter; every binary records its own live `CNTFRQ_EL0` and converts ticks with overflow-safe `(q, r)` arithmetic. Targets macOS Apple Silicon (`arm64` Mach-O + XNU syscalls) only.

---

## Build & 6-Gate Local Verification

```bash
# Run all 6 local verification gates (read-only manifest SHA-256, rebuild ARM64 + both C baselines,
# binary hygiene + NEON/reg-31/x18 scan, QuantLib/SciPy/mpmath50/safety pytest suite, ruff, no hosted CI)
bash scripts/verify.sh

# Regenerate interleaved 4-way benchmarks, JSON receipts, and assets/vanilla_benchmark.png
PYTHONPATH=. uv run --with numpy --with pandas --with scipy --with mpmath --with QuantLib --with matplotlib python3 scripts/benchmark_and_plot.py
```

## License

MIT — see [LICENSE](LICENSE).
