/*
 * vanilla_c_simd.c — Matched NEON-C baseline for vanilla-silicon.
 *
 * Uses Apple Silicon <arm_neon.h> 2-wide FP64 (float64x2_t) with the EXACT same
 * degree-13 Horner exp_2d, degree-19 odd-series log_2d, Cody (1969) Table I/II +
 * 36-step Laplace CF erfcx_2d, vectorized BSM/Black-76/Bachelier pricing & 7 Greeks,
 * and SIMD-vectorized 2-wide 3rd-order Householder + safeguarded bracket IV inversion
 * as dist/vanilla_arm64. Compiled with clang -O3 -mcpu=native -lm.
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN   0x314E41564C49534EULL
#define MAGIC_OUT  0x314F41564C49534EULL
#define HEADER_BYTES 64ULL
#define MAX_N      500000ULL
#define MAX_ITER_LIMIT 256ULL

#define MODE_PRICE_GREEKS    0ULL
#define MODE_IV_INVERT       1ULL
#define MODE_CHAIN_ROUNDTRIP 2ULL
#define MODE_MATH_PROBE      3ULL

#define EXIT_OK          0
#define EXIT_BAD_ARGS    1
#define EXIT_IN_IO       2
#define EXIT_BAD_HEADER  3
#define EXIT_OUT_OPEN    4
#define EXIT_OUT_WRITE   5
#define EXIT_MMAP_FAIL   6
#define EXIT_ALIAS_GUARD 7
#define EXIT_DOMAIN_ERR  8

static const double LN2_VAL      = 0.69314718055994530942;
static const double LN2_HI       = 0.6931471803691238;
static const double LN2_LO       = 1.9082149292705877e-10;
static const double INV_LN2      = 1.44269504088896340736;
static const double INV_SQRT_2   = 0.70710678118654752440;
static const double SQRT_2       = 1.41421356237309504880;
static const double INV_SQRT_PI  = 0.56418958354775628695;
static const double INV_SQRT_2PI = 0.39894228040143267794;
static const double SQRT_2PI     = 2.50662827463100050242;
static const double SQRT_PI_2    = 1.25331413731550025121;
static const double HALF_LOG_2PI = 0.91893853320467274178;
static const double BACH_THRESH  = 0.08331547058768630;

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(f));
    return f;
}

static inline int is_finite_ieee(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline float64x2_t neon_exp_2d(float64x2_t x) {
    float64x2_t vmin = vdupq_n_f64(-746.0);
    float64x2_t vmax = vdupq_n_f64(709.782712893384);
    uint64x2_t under = vcgtq_f64(vmin, x);
    uint64x2_t over  = vcgtq_f64(x, vmax);
    float64x2_t xc = vminq_f64(vmaxq_f64(x, vmin), vmax);

    float64x2_t kf = vrndnq_f64(vmulq_f64(xc, vdupq_n_f64(INV_LN2)));
    int64x2_t ki = vcvtnq_s64_f64(kf);
    float64x2_t r = vfmsq_f64(xc, kf, vdupq_n_f64(LN2_HI));
    r = vfmsq_f64(r, kf, vdupq_n_f64(LN2_LO));

    /* Degree-13 Horner FMA + split-k scaling -> <= 1 ULP across normal & subnormal IEEE-754 range */
    float64x2_t p = vdupq_n_f64(1.0 / 6227020800.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(0.5), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);

    int64x2_t k1 = vshrq_n_s64(ki, 1);
    int64x2_t k2 = vsubq_s64(ki, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    float64x2_t res = vmulq_f64(vmulq_f64(p, s1), s2);
    res = vbslq_f64(under, vdupq_n_f64(0.0), res);
    return vbslq_f64(over, vdupq_n_f64(INFINITY), res);
}

static inline float64x2_t neon_log_2d(float64x2_t x) {
    uint64x2_t is_zero = vceqzq_f64(x);
    float64x2_t dbl_min = vreinterpretq_f64_u64(vdupq_n_u64(0x0010000000000000ULL));
    uint64x2_t is_sub = vcgtq_f64(dbl_min, x);
    float64x2_t xn = vbslq_f64(is_sub, vmulq_f64(x, vdupq_n_f64(18014398509481984.0)), x);
    float64x2_t ebias = vbslq_f64(is_sub, vdupq_n_f64(54.0), vdupq_n_f64(0.0));

    uint64x2_t offset = vdupq_n_u64(0x3FE6A09E667F3BCDULL);
    int64x2_t diff = vreinterpretq_s64_u64(vsubq_u64(vreinterpretq_u64_f64(xn), offset));
    int64x2_t e = vshrq_n_s64(diff, 52);
    int64x2_t shift = vshlq_n_s64(e, 52);
    float64x2_t m = vreinterpretq_f64_u64(vsubq_u64(vreinterpretq_u64_f64(xn), vreinterpretq_u64_s64(shift)));
    float64x2_t ef = vsubq_f64(vcvtq_f64_s64(e), ebias);

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t z = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t s = vmulq_f64(z, z);

    float64x2_t p = vdupq_n_f64(2.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 17.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 15.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 13.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 11.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 9.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 7.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 5.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0 / 3.0), p, s);
    p = vfmaq_f64(vdupq_n_f64(2.0), p, s);

    float64x2_t res = vfmaq_f64(vmulq_f64(ef, vdupq_n_f64(LN2_VAL)), p, z);
    return vbslq_f64(is_zero, vdupq_n_f64(-INFINITY), res);
}

static inline float64x2_t neon_erfcx_2d(float64x2_t x, float64x2_t ez, float64x2_t *tail_ratio_out) {
    float64x2_t t1 = vdupq_n_f64(0.46875);
    float64x2_t t2 = vdupq_n_f64(4.0);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t half = vdupq_n_f64(0.5);

    uint64x2_t m_small = vcgeq_f64(t1, x);
    uint64x2_t m_tail  = vcgtq_f64(x, t2);
    uint64x2_t m_mid   = vbicq_u64(vdupq_n_u64(~0ULL), vorrq_u64(m_small, m_tail));

    float64x2_t ex = vdupq_n_f64(0.0);

    if (vgetq_lane_u64(m_small, 0) | vgetq_lane_u64(m_small, 1)) {
        float64x2_t xs = vminq_f64(x, t1);
        float64x2_t x2 = vmulq_f64(xs, xs);
        float64x2_t p1 = vdupq_n_f64(1.85777706184603153e-1);
        float64x2_t q1 = one;
        p1 = vfmaq_f64(vdupq_n_f64(3.16112374387056560e00), p1, x2);
        q1 = vfmaq_f64(vdupq_n_f64(2.36012909523441209e01), q1, x2);
        p1 = vfmaq_f64(vdupq_n_f64(1.13864154151050156e02), p1, x2);
        q1 = vfmaq_f64(vdupq_n_f64(2.44024637934444173e02), q1, x2);
        p1 = vfmaq_f64(vdupq_n_f64(3.77485237685302021e02), p1, x2);
        q1 = vfmaq_f64(vdupq_n_f64(1.28261652607737228e03), q1, x2);
        p1 = vfmaq_f64(vdupq_n_f64(3.20937758913846947e03), p1, x2);
        q1 = vfmaq_f64(vdupq_n_f64(2.84423683343917062e03), q1, x2);
        float64x2_t r1 = vdivq_f64(vfmsq_f64(one, xs, vdivq_f64(p1, q1)), vmaxq_f64(ez, half));
        ex = vbslq_f64(m_small, r1, ex);
    }

    if (vgetq_lane_u64(m_mid, 0) | vgetq_lane_u64(m_mid, 1)) {
        float64x2_t xm = vminq_f64(x, t2);
        float64x2_t p2 = vdupq_n_f64(2.15311535474403846e-8);
        float64x2_t q2 = one;
        static const double C[8] = {
            5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01,
            2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
            2.05107837782607147e03, 1.23033935479799725e03
        };
        static const double D[8] = {
            1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
            1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
            3.43936767414372164e03, 1.23033935480374942e03
        };
        for (int i = 0; i < 8; ++i) {
            p2 = vfmaq_f64(vdupq_n_f64(C[i]), p2, xm);
            q2 = vfmaq_f64(vdupq_n_f64(D[i]), q2, xm);
        }
        float64x2_t r2 = vdivq_f64(p2, q2);
        ex = vbslq_f64(m_mid, r2, ex);
    }

    float64x2_t tr = vfmsq_f64(one, vmulq_f64(x, vdupq_n_f64(SQRT_2 * SQRT_PI_2)), ex);

    if (vgetq_lane_u64(m_tail, 0) | vgetq_lane_u64(m_tail, 1)) {
        float64x2_t xt = vmaxq_f64(x, t2);
        float64x2_t cf = vdupq_n_f64(0.0);
        for (int k = 36; k >= 1; --k) {
            cf = vdivq_f64(vdupq_n_f64(0.5 * (double)k), vaddq_f64(xt, cf));
        }
        float64x2_t den = vaddq_f64(xt, cf);
        float64x2_t r3 = vdivq_f64(vdupq_n_f64(INV_SQRT_PI), den);
        float64x2_t tr3 = vdivq_f64(cf, den);
        ex = vbslq_f64(m_tail, r3, ex);
        tr = vbslq_f64(m_tail, tr3, tr);
    }
    if (tail_ratio_out) *tail_ratio_out = tr;
    return ex;
}

static inline void neon_norm_pdf_cdf_2d(
    float64x2_t z, float64x2_t *phi_out, float64x2_t *Phi_out, float64x2_t *tail_out
) {
    /* Exact 106-bit Dekker square via hardware FMA: -0.5*z^2 = -h - e -> exp(-h)*(1 - e) */
    float64x2_t hz = vmulq_f64(vdupq_n_f64(0.5), z);
    float64x2_t h  = vmulq_f64(hz, z);
    float64x2_t e  = vfmaq_f64(vnegq_f64(h), hz, z);
    float64x2_t ez = neon_exp_2d(vnegq_f64(h));
    ez = vfmsq_f64(ez, ez, e);
    float64x2_t x = vmulq_f64(vabsq_f64(z), vdupq_n_f64(INV_SQRT_2));
    float64x2_t ex = neon_erfcx_2d(x, ez, tail_out);
    *phi_out = vmulq_f64(vdupq_n_f64(INV_SQRT_2PI), ez);
    float64x2_t q = vmulq_f64(vdupq_n_f64(0.5), vmulq_f64(ez, ex));
    uint64x2_t is_neg = vclezq_f64(z);
    *Phi_out = vbslq_f64(is_neg, q, vsubq_f64(vdupq_n_f64(1.0), q));
}

/* Vectorized 2-wide pricing + all 8 analytical Greeks for BSM (0), Black-76 (1), Bachelier (2) */
static inline void price_greeks_2d(
    float64x2_t sf, float64x2_t K, float64x2_t T, float64x2_t r, float64x2_t q,
    float64x2_t sigma, float64x2_t w, float64x2_t model,
    float64x2_t *o_price, float64x2_t *o_delta, float64x2_t *o_gamma, float64x2_t *o_vega,
    float64x2_t *o_theta, float64x2_t *o_rho, float64x2_t *o_vanna, float64x2_t *o_volga
) {
    float64x2_t zero = vdupq_n_f64(0.0);
    float64x2_t half = vdupq_n_f64(0.5);
    float64x2_t one  = vdupq_n_f64(1.0);
    float64x2_t two  = vdupq_n_f64(2.0);
    uint64x2_t m_bsm  = vceqzq_f64(model);
    uint64x2_t m_bach = vceqq_f64(model, two);

    float64x2_t D = neon_exp_2d(vnegq_f64(vmulq_f64(r, T)));
    float64x2_t Dq_raw = neon_exp_2d(vnegq_f64(vmulq_f64(q, T)));
    float64x2_t Dq = vbslq_f64(m_bsm, Dq_raw, D);
    float64x2_t sqrtT = vsqrtq_f64(T);
    float64x2_t v = vmulq_f64(sigma, sqrtT);
    uint64x2_t m_zero_v = vclezq_f64(v);
    float64x2_t v_safe = vbslq_f64(m_zero_v, one, v);
    float64x2_t sig_safe = vbslq_f64(m_zero_v, one, sigma);

    uint64_t b0 = vgetq_lane_u64(m_bach, 0);
    uint64_t b1 = vgetq_lane_u64(m_bach, 1);

    float64x2_t ln_price = zero, ln_delta = zero, ln_gamma = zero, ln_vega = zero;
    float64x2_t ln_theta = zero, ln_rho = zero, ln_vanna = zero, ln_volga = zero;

    if (!(b0 & b1)) {
        /* Branch 1: BSM / Black-76 lognormal (skipped when both lanes are Bachelier!) */
        float64x2_t sf_pos = vbslq_f64(m_bach, one, sf);
        float64x2_t k_pos  = vbslq_f64(m_bach, one, K);
        float64x2_t drift  = vbslq_f64(m_bsm, vmulq_f64(vsubq_f64(r, q), T), zero);
        float64x2_t log_fk = vaddq_f64(neon_log_2d(vdivq_f64(sf_pos, k_pos)), drift);
        float64x2_t d1 = vfmaq_f64(vdivq_f64(log_fk, v_safe), half, v_safe);
        float64x2_t d2 = vsubq_f64(d1, v_safe);
        float64x2_t phi1, N1, tr1, phi2, N2, tr2;
        neon_norm_pdf_cdf_2d(vmulq_f64(w, d1), &phi1, &N1, &tr1);
        neon_norm_pdf_cdf_2d(vmulq_f64(w, d2), &phi2, &N2, &tr2);

        ln_price = vmulq_f64(w, vsubq_f64(vmulq_f64(vmulq_f64(sf_pos, Dq), N1),
                                          vmulq_f64(vmulq_f64(k_pos, D), N2)));
        ln_delta = vmulq_f64(w, vmulq_f64(Dq, N1));
        ln_gamma = vdivq_f64(vmulq_f64(Dq, phi1), vmulq_f64(sf_pos, v_safe));
        ln_vega  = vmulq_f64(vmulq_f64(sf_pos, Dq), vmulq_f64(sqrtT, phi1));
        float64x2_t term_th  = vdivq_f64(vmulq_f64(vmulq_f64(sf_pos, Dq), vmulq_f64(sigma, phi1)),
                                         vmulq_f64(two, sqrtT));
        float64x2_t bsm_th   = vsubq_f64(vfmaq_f64(vnegq_f64(term_th), vmulq_f64(w, q), vmulq_f64(vmulq_f64(sf_pos, Dq), N1)),
                                         vmulq_f64(vmulq_f64(w, r), vmulq_f64(vmulq_f64(k_pos, D), N2)));
        float64x2_t b76_th   = vsubq_f64(vmulq_f64(r, ln_price), term_th);
        ln_theta = vbslq_f64(m_bsm, bsm_th, b76_th);
        float64x2_t bsm_rho  = vmulq_f64(vmulq_f64(w, k_pos), vmulq_f64(T, vmulq_f64(D, N2)));
        float64x2_t b76_rho  = vnegq_f64(vmulq_f64(T, ln_price));
        ln_rho   = vbslq_f64(m_bsm, bsm_rho, b76_rho);
        ln_vanna = vdivq_f64(vnegq_f64(vmulq_f64(vmulq_f64(Dq, phi1), d2)), sig_safe);
        ln_volga = vdivq_f64(vmulq_f64(ln_vega, vmulq_f64(d1, d2)), sig_safe);

        /* Zero-vol override for BSM / Black-76 */
        if (vgetq_lane_u64(m_zero_v, 0) | vgetq_lane_u64(m_zero_v, 1)) {
            float64x2_t sf_Dq = vmulq_f64(sf_pos, Dq);
            float64x2_t diff = vmulq_f64(w, vsubq_f64(sf_Dq, vmulq_f64(k_pos, D)));
            uint64x2_t itm = vcgtzq_f64(diff);
            uint64x2_t atm = vceqzq_f64(diff);
            float64x2_t zp = vbslq_f64(itm, diff, zero);
            float64x2_t zd = vbslq_f64(itm, vmulq_f64(w, Dq), zero);
            float64x2_t zvg = vbslq_f64(atm, vmulq_f64(vmulq_f64(sf_Dq, sqrtT), vdupq_n_f64(INV_SQRT_2PI)), zero);
            float64x2_t zth_bsm = vbslq_f64(itm, vmulq_f64(w, vsubq_f64(vmulq_f64(q, sf_Dq),
                                                                         vmulq_f64(r, vmulq_f64(k_pos, D)))), zero);
            float64x2_t zth_b76 = vmulq_f64(r, zp);
            float64x2_t zrh_bsm = vbslq_f64(itm, vmulq_f64(w, vmulq_f64(k_pos, vmulq_f64(T, D))), zero);
            float64x2_t zrh_b76 = vnegq_f64(vmulq_f64(T, zp));
            ln_price = vbslq_f64(m_zero_v, zp, ln_price);
            ln_delta = vbslq_f64(m_zero_v, zd, ln_delta);
            ln_gamma = vbslq_f64(m_zero_v, zero, ln_gamma);
            ln_vega  = vbslq_f64(m_zero_v, zvg, ln_vega);
            ln_theta = vbslq_f64(m_zero_v, vbslq_f64(m_bsm, zth_bsm, zth_b76), ln_theta);
            ln_rho   = vbslq_f64(m_zero_v, vbslq_f64(m_bsm, zrh_bsm, zrh_b76), ln_rho);
            ln_vanna = vbslq_f64(m_zero_v, zero, ln_vanna);
            ln_volga = vbslq_f64(m_zero_v, zero, ln_volga);
        }

        if (!(b0 | b1)) {
            *o_price = ln_price; *o_delta = ln_delta; *o_gamma = ln_gamma; *o_vega = ln_vega;
            *o_theta = ln_theta; *o_rho = ln_rho; *o_vanna = ln_vanna; *o_volga = ln_volga;
            return;
        }
    }

    /* Branch 2: Bachelier Normal (only executed when at least one lane is Bachelier!) */
    float64x2_t wd = vmulq_f64(w, vsubq_f64(sf, K));
    float64x2_t d_b = vdivq_f64(wd, v_safe);
    float64x2_t phi_b, N_b, tr_b;
    neon_norm_pdf_cdf_2d(d_b, &phi_b, &N_b, &tr_b);
    uint64x2_t deep_neg = vcgtq_f64(vdupq_n_f64(-5.656854249492381), d_b);
    float64x2_t core_std = vfmaq_f64(vmulq_f64(wd, N_b), v_safe, phi_b);
    float64x2_t core_cf  = vmulq_f64(vmulq_f64(v_safe, phi_b), tr_b);
    float64x2_t ba_price = vmulq_f64(D, vbslq_f64(deep_neg, core_cf, core_std));
    float64x2_t ba_delta = vmulq_f64(w, vmulq_f64(D, N_b));
    float64x2_t ba_gamma = vdivq_f64(vmulq_f64(D, phi_b), v_safe);
    float64x2_t ba_vega  = vmulq_f64(vmulq_f64(D, sqrtT), phi_b);
    float64x2_t ba_theta = vsubq_f64(vmulq_f64(r, ba_price),
                                     vdivq_f64(vmulq_f64(vmulq_f64(D, sigma), phi_b), vmulq_f64(two, sqrtT)));
    float64x2_t ba_rho   = vnegq_f64(vmulq_f64(T, ba_price));
    float64x2_t ba_vanna = vdivq_f64(vnegq_f64(vmulq_f64(vmulq_f64(w, D), vmulq_f64(phi_b, d_b))), sig_safe);
    float64x2_t ba_volga = vdivq_f64(vmulq_f64(ba_vega, vmulq_f64(d_b, d_b)), sig_safe);

    if (vgetq_lane_u64(m_zero_v, 0) | vgetq_lane_u64(m_zero_v, 1)) {
        uint64x2_t itm = vcgtzq_f64(wd);
        uint64x2_t atm = vceqzq_f64(wd);
        float64x2_t zp = vbslq_f64(itm, vmulq_f64(D, wd), zero);
        float64x2_t zd = vbslq_f64(itm, vmulq_f64(w, D), zero);
        float64x2_t zvg = vbslq_f64(atm, vmulq_f64(vmulq_f64(D, sqrtT), vdupq_n_f64(INV_SQRT_2PI)), zero);
        ba_price = vbslq_f64(m_zero_v, zp, ba_price);
        ba_delta = vbslq_f64(m_zero_v, zd, ba_delta);
        ba_gamma = vbslq_f64(m_zero_v, zero, ba_gamma);
        ba_vega  = vbslq_f64(m_zero_v, zvg, ba_vega);
        ba_theta = vbslq_f64(m_zero_v, vmulq_f64(r, zp), ba_theta);
        ba_rho   = vbslq_f64(m_zero_v, vnegq_f64(vmulq_f64(T, zp)), ba_rho);
        ba_vanna = vbslq_f64(m_zero_v, zero, ba_vanna);
        ba_volga = vbslq_f64(m_zero_v, zero, ba_volga);
    }

    *o_price = vbslq_f64(m_bach, ba_price, ln_price);
    *o_delta = vbslq_f64(m_bach, ba_delta, ln_delta);
    *o_gamma = vbslq_f64(m_bach, ba_gamma, ln_gamma);
    *o_vega  = vbslq_f64(m_bach, ba_vega, ln_vega);
    *o_theta = vbslq_f64(m_bach, ba_theta, ln_theta);
    *o_rho   = vbslq_f64(m_bach, ba_rho, ln_rho);
    *o_vanna = vbslq_f64(m_bach, ba_vanna, ln_vanna);
    *o_volga = vbslq_f64(m_bach, ba_volga, ln_volga);
}

/* Vectorized 2-wide NEON branch-free 3rd-order Householder + safeguarded bracket IV inversion */
static inline void invert_iv_bs_2d(
    float64x2_t sf, float64x2_t K, float64x2_t T, float64x2_t r, float64x2_t q,
    float64x2_t price_mkt, float64x2_t w, float64x2_t model, uint64_t max_iter,
    float64x2_t *o_sigma, float64x2_t *o_status, float64x2_t *o_iters, float64x2_t *o_resid
) {
    float64x2_t zero = vdupq_n_f64(0.0);
    float64x2_t half = vdupq_n_f64(0.5);
    float64x2_t one  = vdupq_n_f64(1.0);
    float64x2_t two  = vdupq_n_f64(2.0);
    float64x2_t tiny = vdupq_n_f64(1e-300);
    uint64x2_t m_bsm = vceqzq_f64(model);

    float64x2_t D = neon_exp_2d(vnegq_f64(vmulq_f64(r, T)));
    float64x2_t F_bsm = vmulq_f64(sf, neon_exp_2d(vmulq_f64(vsubq_f64(r, q), T)));
    float64x2_t F = vbslq_f64(m_bsm, F_bsm, sf);
    float64x2_t sqrtT = vsqrtq_f64(T);
    float64x2_t p_raw = vdivq_f64(price_mkt, D);
    float64x2_t p_int = vmaxq_f64(vmulq_f64(w, vsubq_f64(F, K)), zero);
    float64x2_t p_max = vbslq_f64(vcgtzq_f64(w), F, K);
    float64x2_t scale = vmaxq_f64(one, vmaxq_f64(F, K));
    float64x2_t arb_tol = vmulq_f64(vdupq_n_f64(1e-12), scale);

    uint64x2_t is_arb = vorrq_u64(
        vcltzq_f64(p_raw),
        vorrq_u64(vcltq_f64(p_raw, vsubq_f64(p_int, arb_tol)), vcgeq_f64(p_raw, p_max))
    );
    uint64x2_t is_int = vbicq_u64(vcleq_f64(p_raw, p_int), is_arb);
    uint64x2_t active = vbicq_u64(vdupq_n_u64(~0ULL), vorrq_u64(is_arb, is_int));

    float64x2_t true_min = vreinterpretq_f64_u64(vdupq_n_u64(1ULL));
    float64x2_t tau = vmaxq_f64(vsubq_f64(p_raw, p_int), true_min);
    float64x2_t sfk = vsqrtq_f64(vmulq_f64(F, K));
    float64x2_t x_abs = vabsq_f64(neon_log_2d(vdivq_f64(F, K)));
    float64x2_t beta = vmaxq_f64(vdivq_f64(tau, sfk), true_min);
    float64x2_t b_max = neon_exp_2d(vmulq_f64(vdupq_n_f64(-0.5), x_abs));
    float64x2_t inv_b_max = vdivq_f64(one, b_max);
    float64x2_t s_c = vsqrtq_f64(vmulq_f64(two, x_abs));
    float64x2_t ex_c = neon_erfcx_2d(vsqrtq_f64(x_abs), neon_exp_2d(vnegq_f64(x_abs)), NULL);
    float64x2_t b_c = vmulq_f64(vmulq_f64(half, b_max), vsubq_f64(one, ex_c));

    uint64x2_t is_lower = vandq_u64(vcltq_f64(beta, b_c), vcgtzq_f64(x_abs));
    float64x2_t ln_beta = neon_log_2d(beta);

    /* Initial guesses & brackets for lower vs upper branch */
    float64x2_t u_est = vmaxq_f64(half, vsubq_f64(vmulq_f64(vdupq_n_f64(-2.0), vaddq_f64(ln_beta, vdupq_n_f64(HALF_LOG_2PI))),
                                                  vmulq_f64(two, neon_log_2d(vaddq_f64(one, x_abs)))));
    float64x2_t s_lo_init = vdivq_f64(x_abs, vsqrtq_f64(u_est));
    s_lo_init = vminq_f64(vmaxq_f64(s_lo_init, vmulq_f64(vdupq_n_f64(1e-6), s_c)), vmulq_f64(vdupq_n_f64(0.99), s_c));

    float64x2_t rem = vmaxq_f64(vsubq_f64(b_max, beta), tiny);
    float64x2_t q_hi = vminq_f64(vdupq_n_f64(0.499999), vdivq_f64(vmulq_f64(half, rem), b_max));
    float64x2_t s_asym = vsqrtq_f64(vmaxq_f64(vdupq_n_f64(1e-6),
                                              vmulq_f64(vdupq_n_f64(-8.0), neon_log_2d(vmaxq_f64(vmulq_f64(q_hi, vdupq_n_f64(SQRT_2PI)), tiny)))));
    float64x2_t hi_u = vmaxq_f64(vfmaq_f64(one, two, s_c),
                                 vmaxq_f64(vmulq_f64(two, s_asym),
                                           vfmaq_f64(vsqrtq_f64(vmulq_f64(vdupq_n_f64(16.0), vmaxq_f64(one, vnegq_f64(neon_log_2d(vdivq_f64(rem, b_max)))))),
                                                     two, s_c)));
    uint64x2_t near_atm = vcltq_f64(x_abs, vdupq_n_f64(1e-12));
    float64x2_t s_hi_init = vbslq_f64(near_atm, vmulq_f64(vdupq_n_f64(SQRT_2PI), beta), vmulq_f64(half, vaddq_f64(s_c, s_asym)));
    float64x2_t s_hi_lo_clamp = vfmaq_f64(s_c, vdupq_n_f64(0.1), vsubq_f64(hi_u, s_c));
    s_hi_init = vbslq_f64(vcleq_f64(s_hi_init, s_c), s_hi_lo_clamp, s_hi_init);
    s_hi_init = vbslq_f64(vcgeq_f64(s_hi_init, hi_u), vmulq_f64(half, vaddq_f64(s_c, hi_u)), s_hi_init);

    float64x2_t lo = vbslq_f64(is_lower, zero, s_c);
    float64x2_t hi = vbslq_f64(is_lower, s_c, hi_u);
    float64x2_t s  = vbslq_f64(is_lower, s_lo_init, s_hi_init);
    /* Keep inactive lanes strictly positive so they never divide by zero */
    s = vbslq_f64(active, s, one);

    float64x2_t iters = zero;
    uint64x2_t conv_mask = vdupq_n_u64(0);

    for (uint64_t it = 0; it < max_iter; ++it) {
        if (!(vgetq_lane_u64(active, 0) | vgetq_lane_u64(active, 1))) break;

        float64x2_t inv_s = vdivq_f64(one, s);
        float64x2_t x_over_s = vmulq_f64(x_abs, inv_s);
        float64x2_t half_s = vmulq_f64(half, s);
        float64x2_t dp = vsubq_f64(half_s, x_over_s);
        float64x2_t dm = vsubq_f64(vnegq_f64(x_over_s), half_s);

        float64x2_t ez_p = neon_exp_2d(vmulq_f64(vdupq_n_f64(-0.5), vmulq_f64(dp, dp)));
        float64x2_t ez_m = neon_exp_2d(vmulq_f64(vdupq_n_f64(-0.5), vmulq_f64(dm, dm)));
        float64x2_t ex_p = neon_erfcx_2d(vmulq_f64(vabsq_f64(dp), vdupq_n_f64(INV_SQRT_2)), ez_p, NULL);
        float64x2_t ex_m = neon_erfcx_2d(vmulq_f64(vabsq_f64(dm), vdupq_n_f64(INV_SQRT_2)), ez_m, NULL);

        float64x2_t x2_s2 = vmulq_f64(x_over_s, x_over_s);
        float64x2_t r2_b = vfmsq_f64(vmulq_f64(x2_s2, inv_s), vdupq_n_f64(0.25), s);
        float64x2_t r3_b = vsubq_f64(vfmsq_f64(vmulq_f64(r2_b, r2_b), vdupq_n_f64(3.0), vmulq_f64(x2_s2, vmulq_f64(inv_s, inv_s))),
                                     vdupq_n_f64(0.25));

        /* Lower branch (log-price space) — only when at least one active lane is lower */
        uint64x2_t act_lo = vandq_u64(active, is_lower);
        uint64x2_t act_hi = vbicq_u64(active, is_lower);
        float64x2_t exp_arg = vsubq_f64(vmulq_f64(vdupq_n_f64(-0.5), x2_s2), vmulq_f64(vdupq_n_f64(0.125), vmulq_f64(s, s)));
        float64x2_t nu_lo = zero, r2_lo = zero, r3_lo = zero, g_lo = zero;
        float64x2_t nu_hi = zero, f_hi = zero;

        if (vgetq_lane_u64(act_lo, 0) | vgetq_lane_u64(act_lo, 1)) {
            float64x2_t diff_R = vmulq_f64(vdupq_n_f64(SQRT_PI_2), vmaxq_f64(vsubq_f64(ex_p, ex_m), tiny));
            g_lo = vsubq_f64(vaddq_f64(vsubq_f64(exp_arg, vdupq_n_f64(HALF_LOG_2PI)), neon_log_2d(diff_R)), ln_beta);
            float64x2_t bp_over_b = vdivq_f64(one, diff_R);
            nu_lo = vnegq_f64(vmulq_f64(g_lo, diff_R));
            r2_lo = vsubq_f64(r2_b, bp_over_b);
            r3_lo = vfmaq_f64(vfmsq_f64(r3_b, vdupq_n_f64(3.0), vmulq_f64(r2_b, bp_over_b)),
                              two, vmulq_f64(bp_over_b, bp_over_b));
        }

        if (vgetq_lane_u64(act_hi, 0) | vgetq_lane_u64(act_hi, 1)) {
            float64x2_t q_p = vmulq_f64(half, vmulq_f64(ez_p, ex_p));
            float64x2_t q_m = vmulq_f64(half, vmulq_f64(ez_m, ex_m));
            float64x2_t Phi_p = vbslq_f64(vclezq_f64(dp), q_p, vsubq_f64(one, q_p));
            float64x2_t Phi_m = vbslq_f64(vclezq_f64(dm), q_m, vsubq_f64(one, q_m));
            float64x2_t b_val = vsubq_f64(vmulq_f64(b_max, Phi_p), vmulq_f64(inv_b_max, Phi_m));
            float64x2_t b_prime = vmulq_f64(vdupq_n_f64(INV_SQRT_2PI), neon_exp_2d(exp_arg));
            f_hi = vsubq_f64(b_val, beta);
            nu_hi = vdivq_f64(vnegq_f64(f_hi), vmaxq_f64(b_prime, tiny));
        }

        float64x2_t nu = vbslq_f64(is_lower, nu_lo, nu_hi);
        float64x2_t r2 = vbslq_f64(is_lower, r2_lo, r2_b);
        float64x2_t r3 = vbslq_f64(is_lower, r3_lo, r3_b);
        float64x2_t err_sign = vbslq_f64(is_lower, g_lo, f_hi);
        float64x2_t err_rel  = vbslq_f64(is_lower, vabsq_f64(g_lo), vdivq_f64(vabsq_f64(f_hi), vmaxq_f64(beta, tiny)));

        /* Update brackets */
        uint64x2_t m_neg = vandq_u64(active, vcltzq_f64(err_sign));
        uint64x2_t m_pos = vandq_u64(active, vcgtzq_f64(err_sign));
        lo = vbslq_f64(m_neg, vmaxq_f64(lo, s), lo);
        hi = vbslq_f64(m_pos, vminq_f64(hi, s), hi);

        /* 3rd-order Householder step with bracket safeguard */
        float64x2_t nu2 = vmulq_f64(nu, nu);
        float64x2_t denom = vfmaq_f64(vfmaq_f64(one, nu, r2), vdupq_n_f64(1.0 / 6.0), vmulq_f64(nu2, r3));
        float64x2_t numer = vmulq_f64(nu, vfmaq_f64(one, half, vmulq_f64(nu, r2)));
        float64x2_t ds = vdivq_f64(numer, denom);
        float64x2_t s_cand = vaddq_f64(s, ds);

        uint64x2_t ok_denom = vcgtq_f64(vabsq_f64(denom), vdupq_n_f64(1e-12));
        uint64x2_t ok_brack = vandq_u64(vcgtq_f64(s_cand, lo), vcltq_f64(s_cand, hi));
        uint64x2_t ok_step  = vandq_u64(ok_denom, ok_brack);
        float64x2_t s_mid   = vmulq_f64(half, vaddq_f64(lo, hi));
        float64x2_t s_next  = vbslq_f64(ok_step, s_cand, s_mid);
        float64x2_t step    = vabsq_f64(vsubq_f64(s_next, s));

        s = vbslq_f64(active, s_next, s);
        iters = vbslq_f64(active, vaddq_f64(iters, one), iters);

        float64x2_t tol = vmulq_f64(vdupq_n_f64(1e-15), vmaxq_f64(one, s));
        float64x2_t tol_brack = vmulq_f64(vdupq_n_f64(1e-14), vmaxq_f64(tiny, s));
        uint64x2_t done_step = vandq_u64(vcleq_f64(step, tol), vcleq_f64(err_rel, vdupq_n_f64(1e-14)));
        uint64x2_t done_brack = vandq_u64(vcleq_f64(vsubq_f64(hi, lo), tol_brack), vcleq_f64(err_rel, vdupq_n_f64(1e-10)));
        uint64x2_t newly_conv = vandq_u64(active, vorrq_u64(done_step, done_brack));
        conv_mask = vorrq_u64(conv_mask, newly_conv);
        active = vbicq_u64(active, newly_conv);
    }

    float64x2_t sig = vdivq_f64(s, sqrtT);
    float64x2_t nan_v = vdupq_n_f64(NAN);
    sig = vbslq_f64(is_int, zero, sig);
    sig = vbslq_f64(is_arb, nan_v, sig);

    float64x2_t status = vbslq_f64(conv_mask, zero, vdupq_n_f64(3.0));
    status = vbslq_f64(is_int, two, status);
    status = vbslq_f64(is_arb, one, status);

    float64x2_t sig_eval = vbslq_f64(is_arb, zero, sig);
    float64x2_t rp, d0, g0, vg0, th0, rh0, vn0, vl0;
    price_greeks_2d(sf, K, T, r, q, sig_eval, w, model, &rp, &d0, &g0, &vg0, &th0, &rh0, &vn0, &vl0);
    float64x2_t resid = vbslq_f64(is_arb, nan_v, vsubq_f64(rp, price_mkt));

    *o_sigma  = sig;
    *o_status = status;
    *o_iters  = iters;
    *o_resid  = resid;
}

static inline void invert_iv_bach_2d(
    float64x2_t sf, float64x2_t K, float64x2_t T, float64x2_t r, float64x2_t q,
    float64x2_t price_mkt, float64x2_t w, float64x2_t model, uint64_t max_iter,
    float64x2_t *o_sigma, float64x2_t *o_status, float64x2_t *o_iters, float64x2_t *o_resid
) {
    float64x2_t zero = vdupq_n_f64(0.0);
    float64x2_t half = vdupq_n_f64(0.5);
    float64x2_t one  = vdupq_n_f64(1.0);
    float64x2_t two  = vdupq_n_f64(2.0);
    float64x2_t tiny = vdupq_n_f64(1e-300);

    float64x2_t D = neon_exp_2d(vnegq_f64(vmulq_f64(r, T)));
    float64x2_t sqrtT = vsqrtq_f64(T);
    float64x2_t p_raw = vdivq_f64(price_mkt, D);
    float64x2_t p_int = vmaxq_f64(vmulq_f64(w, vsubq_f64(sf, K)), zero);
    float64x2_t scale = vmaxq_f64(one, vmaxq_f64(vabsq_f64(sf), vabsq_f64(K)));
    float64x2_t arb_tol = vmulq_f64(vdupq_n_f64(1e-12), scale);

    uint64x2_t is_arb = vorrq_u64(vcltzq_f64(p_raw), vcltq_f64(p_raw, vsubq_f64(p_int, arb_tol)));
    uint64x2_t is_int = vbicq_u64(vcleq_f64(p_raw, p_int), is_arb);
    float64x2_t true_min = vreinterpretq_f64_u64(vdupq_n_u64(1ULL));
    float64x2_t tau_raw = vsubq_f64(p_raw, p_int);
    float64x2_t tau = vmaxq_f64(tau_raw, true_min);
    float64x2_t m = vabsq_f64(vsubq_f64(sf, K));
    uint64x2_t is_atm = vbicq_u64(vcleq_f64(m, vmulq_f64(vdupq_n_f64(1e-15), scale)), vorrq_u64(is_arb, is_int));
    uint64x2_t active = vbicq_u64(vdupq_n_u64(~0ULL), vorrq_u64(vorrq_u64(is_arb, is_int), is_atm));

    float64x2_t m_safe = vmaxq_f64(m, tiny);
    uint64x2_t is_lower = vcltq_f64(tau, vmulq_f64(vdupq_n_f64(BACH_THRESH), m_safe));
    float64x2_t ln_tau = neon_log_2d(tau);

    /* Lower branch init */
    float64x2_t ratio = vmaxq_f64(vmulq_f64(vdivq_f64(tau, m_safe), vdupq_n_f64(SQRT_2PI)), tiny);
    float64x2_t u0 = vsqrtq_f64(vmaxq_f64(vdupq_n_f64(1.01), vmulq_f64(vdupq_n_f64(-2.0), neon_log_2d(ratio))));
    float64x2_t v_lo_init = vminq_f64(vmaxq_f64(vdivq_f64(m_safe, u0), vmulq_f64(vdupq_n_f64(1e-6), m_safe)),
                                      vmulq_f64(vdupq_n_f64(0.99), m_safe));

    /* Upper branch init */
    float64x2_t hi_u = vmulq_f64(vdupq_n_f64(SQRT_2PI), vfmaq_f64(tau, half, m_safe));
    hi_u = vbslq_f64(vcleq_f64(hi_u, vmulq_f64(vdupq_n_f64(1.0001), m_safe)), vmulq_f64(vdupq_n_f64(1.5), m_safe), hi_u);
    float64x2_t v_hi_init = vmulq_f64(vdupq_n_f64(SQRT_2PI), vfmaq_f64(tau, vdupq_n_f64(0.25), m_safe));
    float64x2_t mid_u = vmulq_f64(half, vaddq_f64(m_safe, hi_u));
    v_hi_init = vbslq_f64(vorrq_u64(vcleq_f64(v_hi_init, m_safe), vcgeq_f64(v_hi_init, hi_u)), mid_u, v_hi_init);

    float64x2_t lo = vbslq_f64(is_lower, zero, m_safe);
    float64x2_t hi = vbslq_f64(is_lower, m_safe, hi_u);
    float64x2_t v  = vbslq_f64(is_lower, v_lo_init, v_hi_init);
    v = vbslq_f64(is_atm, vmulq_f64(tau_raw, vdupq_n_f64(SQRT_2PI)), v);
    v = vbslq_f64(vorrq_u64(is_arb, is_int), one, v);

    float64x2_t iters = zero;
    uint64x2_t conv_mask = is_atm;

    for (uint64_t it = 0; it < max_iter; ++it) {
        if (!(vgetq_lane_u64(active, 0) | vgetq_lane_u64(active, 1))) break;

        float64x2_t u = vdivq_f64(m_safe, v);
        float64x2_t u2 = vmulq_f64(u, u);
        float64x2_t ez = neon_exp_2d(vmulq_f64(vdupq_n_f64(-0.5), u2));
        float64x2_t tail_r;
        float64x2_t ex = neon_erfcx_2d(vmulq_f64(u, vdupq_n_f64(INV_SQRT_2)), ez, &tail_r);

        float64x2_t inv_v = vdivq_f64(one, v);
        float64x2_t r2_b = vmulq_f64(u2, inv_v);
        float64x2_t r3_b = vmulq_f64(vmulq_f64(u2, vsubq_f64(u2, vdupq_n_f64(3.0))), vmulq_f64(inv_v, inv_v));

        uint64x2_t act_lo = vandq_u64(active, is_lower);
        uint64x2_t act_hi = vbicq_u64(active, is_lower);
        float64x2_t nu_lo = zero, r2_lo = zero, r3_lo = zero, g_lo = zero;
        float64x2_t nu_hi = zero, f_hi = zero;

        /* Lower branch (skipped unless at least one active lane is lower — matches ARM64!) */
        if (vgetq_lane_u64(act_lo, 0) | vgetq_lane_u64(act_lo, 1)) {
            uint64x2_t deep_u = vcgtq_f64(u, vdupq_n_f64(5.656854249492381));
            float64x2_t omur_std = vfmsq_f64(one, vmulq_f64(u, vdupq_n_f64(SQRT_PI_2)), ex);
            float64x2_t omur = vmaxq_f64(vbslq_f64(deep_u, tail_r, omur_std), tiny);
            float64x2_t ln_g = vaddq_f64(vsubq_f64(vmulq_f64(vdupq_n_f64(-0.5), u2), vdupq_n_f64(HALF_LOG_2PI)),
                                         vaddq_f64(neon_log_2d(v), neon_log_2d(omur)));
            g_lo = vsubq_f64(ln_g, ln_tau);
            float64x2_t gp_over_g = vdivq_f64(one, vmulq_f64(v, omur));
            nu_lo = vnegq_f64(vmulq_f64(g_lo, vmulq_f64(v, omur)));
            r2_lo = vsubq_f64(r2_b, gp_over_g);
            r3_lo = vfmaq_f64(vfmsq_f64(r3_b, vdupq_n_f64(3.0), vmulq_f64(r2_b, gp_over_g)),
                              two, vmulq_f64(gp_over_g, gp_over_g));
        }

        /* Upper branch (skipped unless at least one active lane is upper — matches ARM64!) */
        if (vgetq_lane_u64(act_hi, 0) | vgetq_lane_u64(act_hi, 1)) {
            float64x2_t phi_u = vmulq_f64(vdupq_n_f64(INV_SQRT_2PI), ez);
            float64x2_t Phi_nu = vmulq_f64(half, vmulq_f64(ez, ex));
            f_hi = vsubq_f64(vfmsq_f64(vmulq_f64(v, phi_u), m_safe, Phi_nu), tau);
            nu_hi = vdivq_f64(vnegq_f64(f_hi), vmaxq_f64(phi_u, tiny));
        }

        float64x2_t nu = vbslq_f64(is_lower, nu_lo, nu_hi);
        float64x2_t r2 = vbslq_f64(is_lower, r2_lo, r2_b);
        float64x2_t r3 = vbslq_f64(is_lower, r3_lo, r3_b);
        float64x2_t err_sign = vbslq_f64(is_lower, g_lo, f_hi);
        float64x2_t err_rel  = vbslq_f64(is_lower, vabsq_f64(g_lo), vdivq_f64(vabsq_f64(f_hi), vmaxq_f64(tau, tiny)));

        uint64x2_t m_neg = vandq_u64(active, vcltzq_f64(err_sign));
        uint64x2_t m_pos = vandq_u64(active, vcgtzq_f64(err_sign));
        lo = vbslq_f64(m_neg, vmaxq_f64(lo, v), lo);
        hi = vbslq_f64(m_pos, vminq_f64(hi, v), hi);

        float64x2_t nu2 = vmulq_f64(nu, nu);
        float64x2_t denom = vfmaq_f64(vfmaq_f64(one, nu, r2), vdupq_n_f64(1.0 / 6.0), vmulq_f64(nu2, r3));
        float64x2_t dv = vdivq_f64(vmulq_f64(nu, vfmaq_f64(one, half, vmulq_f64(nu, r2))), denom);
        float64x2_t v_cand = vaddq_f64(v, dv);

        uint64x2_t ok_step = vandq_u64(vcgtq_f64(vabsq_f64(denom), vdupq_n_f64(1e-12)),
                                       vandq_u64(vcgtq_f64(v_cand, lo), vcltq_f64(v_cand, hi)));
        float64x2_t v_next = vbslq_f64(ok_step, v_cand, vmulq_f64(half, vaddq_f64(lo, hi)));
        float64x2_t step = vabsq_f64(vsubq_f64(v_next, v));

        v = vbslq_f64(active, v_next, v);
        iters = vbslq_f64(active, vaddq_f64(iters, one), iters);

        float64x2_t tol = vmulq_f64(vdupq_n_f64(1e-15), vmaxq_f64(one, v));
        float64x2_t tol_brack = vmulq_f64(vdupq_n_f64(1e-14), vmaxq_f64(tiny, v));
        uint64x2_t done_step = vandq_u64(vcleq_f64(step, tol), vcleq_f64(err_rel, vdupq_n_f64(1e-14)));
        uint64x2_t done_brack = vandq_u64(vcleq_f64(vsubq_f64(hi, lo), tol_brack), vcleq_f64(err_rel, vdupq_n_f64(1e-10)));
        uint64x2_t done = vandq_u64(active, vorrq_u64(done_step, done_brack));
        conv_mask = vorrq_u64(conv_mask, done);
        active = vbicq_u64(active, done);
    }

    float64x2_t sig = vdivq_f64(v, sqrtT);
    float64x2_t nan_v = vdupq_n_f64(NAN);
    sig = vbslq_f64(is_int, zero, sig);
    sig = vbslq_f64(is_arb, nan_v, sig);

    float64x2_t status = vbslq_f64(conv_mask, zero, vdupq_n_f64(3.0));
    status = vbslq_f64(is_int, two, status);
    status = vbslq_f64(is_arb, one, status);

    float64x2_t sig_eval = vbslq_f64(is_arb, zero, sig);
    float64x2_t rp, d0, g0, vg0, th0, rh0, vn0, vl0;
    price_greeks_2d(sf, K, T, r, q, sig_eval, w, model, &rp, &d0, &g0, &vg0, &th0, &rh0, &vn0, &vl0);
    float64x2_t resid = vbslq_f64(is_arb, nan_v, vsubq_f64(rp, price_mkt));

    *o_sigma  = sig;
    *o_status = status;
    *o_iters  = iters;
    *o_resid  = resid;
}

static inline void invert_iv_dispatch_2d(
    float64x2_t sf, float64x2_t K, float64x2_t T, float64x2_t r, float64x2_t q,
    float64x2_t price_mkt, float64x2_t w, float64x2_t model, uint64_t max_iter,
    float64x2_t *o_sigma, float64x2_t *o_status, float64x2_t *o_iters, float64x2_t *o_resid
) {
    uint64x2_t m_bach = vceqq_f64(model, vdupq_n_f64(2.0));
    uint64_t b0 = vgetq_lane_u64(m_bach, 0);
    uint64_t b1 = vgetq_lane_u64(m_bach, 1);
    if (!(b0 | b1)) {
        invert_iv_bs_2d(sf, K, T, r, q, price_mkt, w, model, max_iter, o_sigma, o_status, o_iters, o_resid);
    } else if (b0 & b1) {
        invert_iv_bach_2d(sf, K, T, r, q, price_mkt, w, model, max_iter, o_sigma, o_status, o_iters, o_resid);
    } else {
        float64x2_t one = vdupq_n_f64(1.0);
        float64x2_t sf_bs = vbslq_f64(m_bach, one, sf);
        float64x2_t k_bs  = vbslq_f64(m_bach, one, K);
        float64x2_t md_bs = vbslq_f64(m_bach, vdupq_n_f64(0.0), model);
        float64x2_t s_bs, st_bs, it_bs, rs_bs;
        float64x2_t s_ba, st_ba, it_ba, rs_ba;
        invert_iv_bs_2d(sf_bs, k_bs, T, r, q, price_mkt, w, md_bs, max_iter, &s_bs, &st_bs, &it_bs, &rs_bs);
        invert_iv_bach_2d(sf, K, T, r, q, price_mkt, w, vdupq_n_f64(2.0), max_iter, &s_ba, &st_ba, &it_ba, &rs_ba);
        *o_sigma  = vbslq_f64(m_bach, s_ba, s_bs);
        *o_status = vbslq_f64(m_bach, st_ba, st_bs);
        *o_iters  = vbslq_f64(m_bach, it_ba, it_bs);
        *o_resid  = vbslq_f64(m_bach, rs_ba, rs_bs);
    }
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t rem = len;
    while (rem > 0) {
        ssize_t n = write(fd, p, rem);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)n;
        rem -= (size_t)n;
    }
    return 0;
}

static inline float64x2_t load_pair(const double *arr, uint64_t i, uint64_t N) {
    if (i + 1 < N) return vld1q_f64(arr + i);
    double tmp[2] = { arr[i], arr[i] };
    return vld1q_f64(tmp);
}

static inline void store_pair(double *arr, uint64_t i, uint64_t N, float64x2_t v) {
    if (i + 1 < N) {
        vst1q_f64(arr + i, v);
    } else {
        arr[i] = vgetq_lane_f64(v, 0);
    }
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_BAD_ARGS;

    int fd_in;
    do {
        fd_in = open(argv[1], O_RDONLY);
    } while (fd_in < 0 && errno == EINTR);
    if (fd_in < 0) return EXIT_IN_IO;

    struct stat st_in, st_out;
    int fstat_in_rc;
    do {
        fstat_in_rc = fstat(fd_in, &st_in);
    } while (fstat_in_rc != 0 && errno == EINTR);
    if (fstat_in_rc != 0) {
        close(fd_in);
        return EXIT_IN_IO;
    }
    /* Early static alias fast-fail; authoritative TOCTOU-free check runs on fd_out below */
    if (stat(argv[2], &st_out) == 0 &&
        st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(fd_in);
        return EXIT_ALIAS_GUARD;
    }
    if (st_in.st_size < (off_t)HEADER_BYTES) {
        close(fd_in);
        return EXIT_IN_IO;
    }

    size_t file_size = (size_t)st_in.st_size;
    void *in_map = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd_in, 0);
    close(fd_in);
    if (in_map == MAP_FAILED) return EXIT_IN_IO;

    const uint64_t *hdr = (const uint64_t *)in_map;
    uint64_t magic = hdr[0];
    uint64_t mode = hdr[1];
    uint64_t N = hdr[2];
    uint64_t max_iter = hdr[4];

    if (magic != MAGIC_IN || mode > MODE_MATH_PROBE || N == 0 || N > MAX_N ||
        max_iter == 0 || max_iter > MAX_ITER_LIMIT) {
        munmap(in_map, file_size);
        return EXIT_BAD_HEADER;
    }

    uint64_t in_cols = (mode == MODE_MATH_PROBE) ? 1ULL : 8ULL;
    uint64_t expected_in_bytes = HEADER_BYTES + in_cols * N * sizeof(double);
    if (file_size != expected_in_bytes) {
        munmap(in_map, file_size);
        return EXIT_BAD_HEADER;
    }

    const double *in_data = (const double *)((const uint8_t *)in_map + HEADER_BYTES);

    if (mode == MODE_MATH_PROBE) {
        for (uint64_t i = 0; i < N; ++i) {
            if (!is_finite_ieee(in_data[i])) {
                munmap(in_map, file_size);
                return EXIT_DOMAIN_ERR;
            }
        }
    } else {
        const double *sf_arr = in_data + 0 * N;
        const double *k_arr  = in_data + 1 * N;
        const double *t_arr  = in_data + 2 * N;
        const double *r_arr  = in_data + 3 * N;
        const double *q_arr  = in_data + 4 * N;
        const double *v_arr  = in_data + 5 * N;
        const double *w_arr  = in_data + 6 * N;
        const double *m_arr  = in_data + 7 * N;
        for (uint64_t i = 0; i < N; ++i) {
            double sf = sf_arr[i], K = k_arr[i], T = t_arr[i];
            double r = r_arr[i], q = q_arr[i], vp = v_arr[i];
            double w = w_arr[i], md = m_arr[i];
            if (!is_finite_ieee(sf) || !is_finite_ieee(K) || !is_finite_ieee(T) ||
                !is_finite_ieee(r) || !is_finite_ieee(q) || !is_finite_ieee(vp) ||
                !is_finite_ieee(w) || !is_finite_ieee(md)) {
                munmap(in_map, file_size);
                return EXIT_DOMAIN_ERR;
            }
            if (T <= 0.0 || (w != 1.0 && w != -1.0) ||
                (md != 0.0 && md != 1.0 && md != 2.0)) {
                munmap(in_map, file_size);
                return EXIT_DOMAIN_ERR;
            }
            if (md != 2.0 && (sf <= 0.0 || K <= 0.0)) {
                munmap(in_map, file_size);
                return EXIT_DOMAIN_ERR;
            }
            if (mode == MODE_PRICE_GREEKS && vp < 0.0) {
                munmap(in_map, file_size);
                return EXIT_DOMAIN_ERR;
            }
        }
    }

    uint64_t n_cols_out = (mode == MODE_PRICE_GREEKS) ? 8ULL :
                          (mode == MODE_IV_INVERT) ? 4ULL :
                          (mode == MODE_CHAIN_ROUNDTRIP) ? 12ULL : 6ULL;
    size_t out_bytes = (size_t)(HEADER_BYTES + n_cols_out * N * sizeof(double));
    void *out_buf = mmap(NULL, out_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        munmap(in_map, file_size);
        return EXIT_MMAP_FAIL;
    }

    double *out_data = (double *)((uint8_t *)out_buf + HEADER_BYTES);
    uint64_t n_conv = 0;
    uint64_t n_arb = 0;
    uint64_t cntfrq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    if (mode == MODE_MATH_PROBE) {
        for (uint64_t i = 0; i < N; i += 2) {
            float64x2_t x = load_pair(in_data, i, N);
            float64x2_t ax = vabsq_f64(x);
            float64x2_t e_x = neon_exp_2d(x);
            float64x2_t l_x = neon_log_2d(vaddq_f64(ax, vdupq_n_f64(1e-6)));
            float64x2_t phi_x, Phi_x, tr;
            neon_norm_pdf_cdf_2d(x, &phi_x, &Phi_x, &tr);
            float64x2_t x2 = vmulq_f64(x, x);
            float64x2_t x2_err = vfmaq_f64(vnegq_f64(x2), x, x);
            float64x2_t ez2 = neon_exp_2d(vnegq_f64(x2));
            ez2 = vfmsq_f64(ez2, ez2, x2_err);
            float64x2_t ex = neon_erfcx_2d(ax, ez2, NULL);
            float64x2_t erfc_pos = vmulq_f64(ez2, ex);
            float64x2_t erfc_x = vbslq_f64(vcgezq_f64(x), erfc_pos, vsubq_f64(vdupq_n_f64(2.0), erfc_pos));
            store_pair(out_data + 0 * N, i, N, e_x);
            store_pair(out_data + 1 * N, i, N, l_x);
            store_pair(out_data + 2 * N, i, N, phi_x);
            store_pair(out_data + 3 * N, i, N, Phi_x);
            store_pair(out_data + 4 * N, i, N, erfc_x);
            store_pair(out_data + 5 * N, i, N, ex);
        }
        n_conv = N;
    } else if (mode == MODE_PRICE_GREEKS) {
        const double *sf_arr = in_data + 0 * N;
        const double *k_arr  = in_data + 1 * N;
        const double *t_arr  = in_data + 2 * N;
        const double *r_arr  = in_data + 3 * N;
        const double *q_arr  = in_data + 4 * N;
        const double *s_arr  = in_data + 5 * N;
        const double *w_arr  = in_data + 6 * N;
        const double *m_arr  = in_data + 7 * N;
        for (uint64_t i = 0; i < N; i += 2) {
            float64x2_t pr, dl, gm, vg, th, rh, vn, vl;
            price_greeks_2d(
                load_pair(sf_arr, i, N), load_pair(k_arr, i, N), load_pair(t_arr, i, N),
                load_pair(r_arr, i, N),  load_pair(q_arr, i, N), load_pair(s_arr, i, N),
                load_pair(w_arr, i, N),  load_pair(m_arr, i, N),
                &pr, &dl, &gm, &vg, &th, &rh, &vn, &vl
            );
            store_pair(out_data + 0 * N, i, N, pr);
            store_pair(out_data + 1 * N, i, N, dl);
            store_pair(out_data + 2 * N, i, N, gm);
            store_pair(out_data + 3 * N, i, N, vg);
            store_pair(out_data + 4 * N, i, N, th);
            store_pair(out_data + 5 * N, i, N, rh);
            store_pair(out_data + 6 * N, i, N, vn);
            store_pair(out_data + 7 * N, i, N, vl);
        }
        n_conv = N;
    } else {
        const double *sf_arr = in_data + 0 * N;
        const double *k_arr  = in_data + 1 * N;
        const double *t_arr  = in_data + 2 * N;
        const double *r_arr  = in_data + 3 * N;
        const double *q_arr  = in_data + 4 * N;
        const double *p_arr  = in_data + 5 * N;
        const double *w_arr  = in_data + 6 * N;
        const double *m_arr  = in_data + 7 * N;
        for (uint64_t i = 0; i < N; i += 2) {
            float64x2_t sf = load_pair(sf_arr, i, N);
            float64x2_t K  = load_pair(k_arr, i, N);
            float64x2_t T  = load_pair(t_arr, i, N);
            float64x2_t r  = load_pair(r_arr, i, N);
            float64x2_t q  = load_pair(q_arr, i, N);
            float64x2_t pm = load_pair(p_arr, i, N);
            float64x2_t w  = load_pair(w_arr, i, N);
            float64x2_t md = load_pair(m_arr, i, N);
            float64x2_t sig, st, iters, resid;
            invert_iv_dispatch_2d(sf, K, T, r, q, pm, w, md, max_iter, &sig, &st, &iters, &resid);
            store_pair(out_data + 0 * N, i, N, sig);
            store_pair(out_data + 1 * N, i, N, st);
            store_pair(out_data + 2 * N, i, N, iters);
            store_pair(out_data + 3 * N, i, N, resid);

            double s0 = vgetq_lane_f64(st, 0);
            if (s0 == 0.0) ++n_conv;
            if (s0 == 1.0) ++n_arb;
            if (i + 1 < N) {
                double s1 = vgetq_lane_f64(st, 1);
                if (s1 == 0.0) ++n_conv;
                if (s1 == 1.0) ++n_arb;
            }

            if (mode == MODE_CHAIN_ROUNDTRIP) {
                uint64x2_t is_arb = vceqq_f64(st, vdupq_n_f64(1.0));
                float64x2_t nan_v = vdupq_n_f64(NAN);
                float64x2_t sig_ok = vbslq_f64(is_arb, vdupq_n_f64(0.0), sig);
                float64x2_t pr, dl, gm, vg, th, rh, vn, vl;
                price_greeks_2d(sf, K, T, r, q, sig_ok, w, md, &pr, &dl, &gm, &vg, &th, &rh, &vn, &vl);
                store_pair(out_data + 4 * N, i, N, vbslq_f64(is_arb, nan_v, pr));
                store_pair(out_data + 5 * N, i, N, vbslq_f64(is_arb, nan_v, dl));
                store_pair(out_data + 6 * N, i, N, vbslq_f64(is_arb, nan_v, gm));
                store_pair(out_data + 7 * N, i, N, vbslq_f64(is_arb, nan_v, vg));
                store_pair(out_data + 8 * N, i, N, vbslq_f64(is_arb, nan_v, th));
                store_pair(out_data + 9 * N, i, N, vbslq_f64(is_arb, nan_v, rh));
                store_pair(out_data + 10 * N, i, N, vbslq_f64(is_arb, nan_v, vn));
                store_pair(out_data + 11 * N, i, N, vbslq_f64(is_arb, nan_v, vl));
            }
        }
    }

    uint64_t t1 = read_cntvct();
    uint64_t *ohdr = (uint64_t *)out_buf;
    ohdr[0] = MAGIC_OUT;
    ohdr[1] = mode;
    ohdr[2] = N;
    ohdr[3] = n_cols_out;
    ohdr[4] = t1 - t0;
    ohdr[5] = cntfrq;
    ohdr[6] = n_conv;
    ohdr[7] = n_arb;

    /* Open output WITHOUT O_TRUNC, fstat fd_out (fail closed), verify != (in_dev, in_ino), then ftruncate */
    int fd_out;
    do {
        fd_out = open(argv[2], O_WRONLY | O_CREAT, 0644);
    } while (fd_out < 0 && errno == EINTR);
    if (fd_out < 0) {
        munmap(out_buf, out_bytes);
        munmap(in_map, file_size);
        return EXIT_OUT_OPEN;
    }
    struct stat st_out_fd;
    int fs_out_rc;
    do {
        fs_out_rc = fstat(fd_out, &st_out_fd);
    } while (fs_out_rc != 0 && errno == EINTR);
    if (fs_out_rc != 0) {
        close(fd_out);
        munmap(out_buf, out_bytes);
        munmap(in_map, file_size);
        return EXIT_OUT_OPEN;
    }
    if (st_out_fd.st_dev == st_in.st_dev && st_out_fd.st_ino == st_in.st_ino) {
        close(fd_out);
        munmap(out_buf, out_bytes);
        munmap(in_map, file_size);
        return EXIT_ALIAS_GUARD;
    }
    int tr_rc;
    do {
        tr_rc = ftruncate(fd_out, 0);
    } while (tr_rc != 0 && errno == EINTR);
    if (tr_rc != 0) {
        close(fd_out);
        munmap(out_buf, out_bytes);
        munmap(in_map, file_size);
        return EXIT_OUT_WRITE;
    }
    int wrc = write_all(fd_out, out_buf, out_bytes);
    close(fd_out);
    munmap(out_buf, out_bytes);
    munmap(in_map, file_size);
    return (wrc == 0) ? EXIT_OK : EXIT_OUT_WRITE;
}
