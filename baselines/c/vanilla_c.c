/*
 * vanilla_c.c — Matched Scalar-C baseline for vanilla-silicon.
 *
 * Implements the EXACT same wire protocol, mathematical models (Black-Scholes-Merton,
 * Black-76 Futures, Bachelier Normal), 3rd-order Householder + safeguarded bracket IV
 * inversion, input validation, (st_dev, st_ino) aliasing guard, and compute-only
 * CNTVCT_EL0 / CNTFRQ_EL0 timer boundaries as dist/vanilla_arm64, using clean scalar
 * C + libm (compiled with -O3 -fno-tree-vectorize -fno-slp-vectorize).
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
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

#define MODEL_BSM       0
#define MODEL_BLACK76   1
#define MODEL_BACHELIER 2

#define EXIT_OK          0
#define EXIT_BAD_ARGS    1
#define EXIT_IN_IO       2
#define EXIT_BAD_HEADER  3
#define EXIT_OUT_OPEN    4
#define EXIT_OUT_WRITE   5
#define EXIT_MMAP_FAIL   6
#define EXIT_ALIAS_GUARD 7
#define EXIT_DOMAIN_ERR  8

static const double INV_SQRT_2     = 0.70710678118654752440;
static const double INV_SQRT_PI    = 0.56418958354775628695;
static const double INV_SQRT_2PI   = 0.39894228040143267794;
static const double SQRT_2PI       = 2.50662827463100050242;
static const double SQRT_PI_2      = 1.25331413731550025121;
static const double HALF_LOG_2PI   = 0.91893853320467274178;
static const double BACH_THRESH    = 0.08331547058768630; /* phi(1) - Phi(-1) */

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, CNTVCT_EL0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline int is_finite_ieee(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

/* Cody (1969) Table I/II + 36-step Laplace continued fraction for erfcx(x >= 0).
 * Also returns cancellation-free `1 - u*R(u) = cf / (x + cf)` for deep tail x > 4.0. */
static inline double scalar_erfcx(double x, double exp_neg_x2, double *tail_ratio_out) {
    static const double A[5] = {
        3.16112374387056560e00, 1.13864154151050156e02, 3.77485237685302021e02,
        3.20937758913846947e03, 1.85777706184603153e-1
    };
    static const double B[4] = {
        2.36012909523441209e01, 2.44024637934444173e02,
        1.28261652607737228e03, 2.84423683343917062e03
    };
    static const double C[9] = {
        5.64188496988670089e-1, 8.88314979438837594e00, 6.61191906371416295e01,
        2.98635138197400131e02, 8.81952221241769090e02, 1.71204761263407058e03,
        2.05107837782607147e03, 1.23033935479799725e03, 2.15311535474403846e-8
    };
    static const double D[8] = {
        1.57449261107098347e01, 1.17693950891312499e02, 5.37181101862009858e02,
        1.62138957456669019e03, 3.29079923573345963e03, 4.36261909014324716e03,
        3.43936767414372164e03, 1.23033935480374942e03
    };

    if (x <= 0.46875) {
        double x2 = x * x;
        double p = (((A[4] * x2 + A[0]) * x2 + A[1]) * x2 + A[2]) * x2 + A[3];
        double q = (((x2 + B[0]) * x2 + B[1]) * x2 + B[2]) * x2 + B[3];
        double ex = (1.0 - x * (p / q)) / (exp_neg_x2 > 0.5 ? exp_neg_x2 : 0.5);
        if (tail_ratio_out) *tail_ratio_out = 1.0 - (x * 1.4142135623730950488) * SQRT_PI_2 * ex;
        return ex;
    }
    if (x <= 4.0) {
        double p = C[8];
        double q = 1.0;
        for (int i = 0; i < 8; ++i) {
            p = p * x + C[i];
            q = q * x + D[i];
        }
        double ex = p / q;
        if (tail_ratio_out) *tail_ratio_out = 1.0 - (x * 1.4142135623730950488) * SQRT_PI_2 * ex;
        return ex;
    }
    double cf = 0.0;
    for (int k = 36; k >= 1; --k) {
        cf = (0.5 * (double)k) / (x + cf);
    }
    if (tail_ratio_out) *tail_ratio_out = cf / (x + cf);
    return INV_SQRT_PI / (x + cf);
}

static inline void scalar_norm_pdf_cdf(double z, double *phi_out, double *Phi_out, double *tail_out) {
    double hz = 0.5 * z;
    double h = hz * z;
    double e = fma(hz, z, -h);
    double ez = exp(-h);
    ez = fma(-ez, e, ez);
    double x = fabs(z) * INV_SQRT_2;
    double ex = scalar_erfcx(x, ez, tail_out);
    *phi_out = INV_SQRT_2PI * ez;
    double q = 0.5 * ez * ex;
    *Phi_out = (z <= 0.0) ? q : (1.0 - q);
}

static inline void price_greeks_one(
    double sf, double K, double T, double r, double q, double sigma, double w, int model,
    double *out_price, double *out_delta, double *out_gamma, double *out_vega,
    double *out_theta, double *out_rho, double *out_vanna, double *out_volga
) {
    double D = exp(-r * T);
    double sqrtT = sqrt(T);
    double v = sigma * sqrtT;

    if (model == MODEL_BACHELIER) {
        if (v <= 0.0) {
            double intrinsic = w * (sf - K);
            double price = (intrinsic > 0.0) ? (D * intrinsic) : 0.0;
            double delta = (intrinsic > 0.0) ? (w * D) : 0.0;
            double vega = (intrinsic == 0.0) ? (D * sqrtT * INV_SQRT_2PI) : 0.0;
            *out_price = price;
            *out_delta = delta;
            *out_gamma = 0.0;
            *out_vega  = vega;
            *out_theta = r * price;
            *out_rho   = -T * price;
            *out_vanna = 0.0;
            *out_volga = 0.0;
            return;
        }
        double d = w * (sf - K) / v;
        double phi_d, N_d, tail_ratio;
        scalar_norm_pdf_cdf(d, &phi_d, &N_d, &tail_ratio);
        double core;
        if (d < -5.656854249492381) {
            core = v * phi_d * tail_ratio;
        } else {
            core = w * (sf - K) * N_d + v * phi_d;
        }
        double price = D * core;
        double vega = D * sqrtT * phi_d;
        *out_price = price;
        *out_delta = w * D * N_d;
        *out_gamma = D * phi_d / v;
        *out_vega  = vega;
        *out_theta = r * price - (D * sigma * phi_d) / (2.0 * sqrtT);
        *out_rho   = -T * price;
        *out_vanna = -w * D * phi_d * d / sigma;
        *out_volga = vega * (d * d) / sigma;
        return;
    }

    /* BSM (model == 0) or Black-76 (model == 1) */
    double Dq = (model == MODEL_BSM) ? exp(-q * T) : D;
    if (v <= 0.0) {
        double sf_Dq = sf * Dq;
        double diff = w * (sf_Dq - K * D);
        double price = (diff > 0.0) ? diff : 0.0;
        double itm = (diff > 0.0) ? 1.0 : 0.0;
        double vega = (diff == 0.0) ? (sf_Dq * sqrtT * INV_SQRT_2PI) : 0.0;
        *out_price = price;
        *out_delta = itm * w * Dq;
        *out_gamma = 0.0;
        *out_vega  = vega;
        if (model == MODEL_BSM) {
            *out_theta = itm * w * (q * sf_Dq - r * K * D);
            *out_rho   = itm * w * K * T * D;
        } else {
            *out_theta = r * price;
            *out_rho   = -T * price;
        }
        *out_vanna = 0.0;
        *out_volga = 0.0;
        return;
    }

    double log_fk = log(sf / K) + ((model == MODEL_BSM) ? (r - q) * T : 0.0);
    double d1 = log_fk / v + 0.5 * v;
    double d2 = d1 - v;
    double phi1, N1, dummy1, phi2, N2, dummy2;
    scalar_norm_pdf_cdf(w * d1, &phi1, &N1, &dummy1);
    scalar_norm_pdf_cdf(w * d2, &phi2, &N2, &dummy2);
    (void)phi2;
    (void)dummy1;
    (void)dummy2;

    double price = w * (sf * Dq * N1 - K * D * N2);
    double vega = sf * Dq * sqrtT * phi1;
    *out_price = price;
    *out_delta = w * Dq * N1;
    *out_gamma = Dq * phi1 / (sf * v);
    *out_vega  = vega;
    if (model == MODEL_BSM) {
        *out_theta = -(sf * Dq * sigma * phi1) / (2.0 * sqrtT) + w * q * sf * Dq * N1 - w * r * K * D * N2;
        *out_rho   = w * K * T * D * N2;
    } else {
        *out_theta = r * price - (D * sf * sigma * phi1) / (2.0 * sqrtT);
        *out_rho   = -T * price;
    }
    *out_vanna = -Dq * phi1 * d2 / sigma;
    *out_volga = vega * d1 * d2 / sigma;
}

static inline void invert_iv_one(
    double sf, double K, double T, double r, double q, double price_mkt, double w, int model,
    uint64_t max_iter,
    double *out_sigma, double *out_status, double *out_iters, double *out_resid
) {
    double D = exp(-r * T);
    double sqrtT = sqrt(T);
    double p_raw = price_mkt / D;

    if (model == MODEL_BACHELIER) {
        double p_int = w * (sf - K);
        if (p_int < 0.0) p_int = 0.0;
        double scale = fabs(sf) > fabs(K) ? fabs(sf) : fabs(K);
        if (scale < 1.0) scale = 1.0;
        double arb_tol = 1e-12 * scale;
        if (p_raw < 0.0 || p_raw < p_int - arb_tol) {
            *out_sigma = NAN;
            *out_status = 1.0;
            *out_iters = 0.0;
            *out_resid = NAN;
            return;
        }
        if (p_raw <= p_int) {
            *out_sigma = 0.0;
            *out_status = 2.0;
            *out_iters = 0.0;
            *out_resid = D * p_int - price_mkt;
            return;
        }
        double tau = p_raw - p_int;
        double m = fabs(sf - K);
        if (m <= 1e-15 * scale) {
            double v = tau * SQRT_2PI;
            double sig = v / sqrtT;
            double rp, d0, g0, vg0, th0, rh0, vn0, vl0;
            price_greeks_one(sf, K, T, r, q, sig, w, MODEL_BACHELIER,
                             &rp, &d0, &g0, &vg0, &th0, &rh0, &vn0, &vl0);
            *out_sigma = sig;
            *out_status = 0.0;
            *out_iters = 0.0;
            *out_resid = rp - price_mkt;
            return;
        }

        int is_lower = (tau < BACH_THRESH * m);
        double lo, hi, v, ln_tau = log(tau);
        if (is_lower) {
            lo = 0.0;
            hi = m;
            double ratio = (tau / m) * SQRT_2PI;
            if (ratio < 1e-300) ratio = 1e-300;
            double u0 = sqrt(fmax(1.01, -2.0 * log(ratio)));
            v = m / u0;
            if (v < 1e-6 * m) v = 1e-6 * m;
            if (v > 0.99 * m) v = 0.99 * m;
        } else {
            lo = m;
            hi = SQRT_2PI * (tau + 0.5 * m);
            if (hi <= lo * 1.0001) hi = lo * 1.5;
            v = SQRT_2PI * (tau + 0.25 * m);
            if (v <= lo) v = 0.5 * (lo + hi);
            if (v >= hi) v = 0.5 * (lo + hi);
        }

        uint64_t it = 0;
        int converged = 0;
        for (; it < max_iter; ++it) {
            double u = m / v;
            double ez = exp(-0.5 * u * u);
            double tail_r = 0.0;
            double ex = scalar_erfcx(u * INV_SQRT_2, ez, &tail_r);
            double nu, r2, r3, err_sign, err_rel;
            double r2_b = (u * u) / v;
            double r3_b = (u * u * (u * u - 3.0)) / (v * v);

            if (is_lower) {
                double omur = (u > 5.656854249492381) ? tail_r : (1.0 - u * SQRT_PI_2 * ex);
                if (omur < 1e-300) omur = 1e-300;
                double ln_g = -HALF_LOG_2PI - 0.5 * u * u + log(v) + log(omur);
                double g = ln_g - ln_tau;
                double gp_over_g = 1.0 / (v * omur);
                nu = -g / gp_over_g;
                r2 = r2_b - gp_over_g;
                r3 = r3_b - 3.0 * r2_b * gp_over_g + 2.0 * gp_over_g * gp_over_g;
                err_sign = g;
                err_rel = fabs(g);
            } else {
                double phi_u = INV_SQRT_2PI * ez;
                double Phi_nu = 0.5 * ez * ex;
                double f = v * phi_u - m * Phi_nu - tau;
                nu = -f / fmax(phi_u, 1e-300);
                r2 = r2_b;
                r3 = r3_b;
                err_sign = f;
                err_rel = fabs(f) / fmax(tau, 1e-300);
            }

            if (err_sign < 0.0 && v > lo) lo = v;
            if (err_sign > 0.0 && v < hi) hi = v;

            double denom = 1.0 + nu * r2 + (1.0 / 6.0) * nu * nu * r3;
            double dv = (fabs(denom) > 1e-12) ? (nu * (1.0 + 0.5 * nu * r2) / denom) : 0.0;
            double v_cand = v + dv;
            int ok = is_finite_ieee(v_cand) && (fabs(denom) > 1e-12) && (v_cand > lo) && (v_cand < hi);
            double v_next = ok ? v_cand : (0.5 * (lo + hi));
            double step = fabs(v_next - v);
            v = v_next;

            if ((step <= 1e-15 * fmax(1.0, v) && err_rel <= 1e-14) ||
                ((hi - lo) <= 1e-14 * fmax(1e-300, v) && err_rel <= 1e-10)) {
                converged = 1;
                ++it;
                break;
            }
        }

        double sig = v / sqrtT;
        double rp, d0, g0, vg0, th0, rh0, vn0, vl0;
        price_greeks_one(sf, K, T, r, q, sig, w, MODEL_BACHELIER,
                         &rp, &d0, &g0, &vg0, &th0, &rh0, &vn0, &vl0);
        *out_sigma = sig;
        *out_status = converged ? 0.0 : 3.0;
        *out_iters = (double)it;
        *out_resid = rp - price_mkt;
        return;
    }

    /* Black-Scholes-Merton (0) or Black-76 (1) */
    double F = (model == MODEL_BSM) ? (sf * exp((r - q) * T)) : sf;
    double p_int = w * (F - K);
    if (p_int < 0.0) p_int = 0.0;
    double p_max = (w > 0.0) ? F : K;
    double scale = F > K ? F : K;
    if (scale < 1.0) scale = 1.0;
    double arb_tol = 1e-12 * scale;

    if (p_raw < 0.0 || p_raw < p_int - arb_tol || p_raw >= p_max) {
        *out_sigma = NAN;
        *out_status = 1.0;
        *out_iters = 0.0;
        *out_resid = NAN;
        return;
    }
    if (p_raw <= p_int) {
        *out_sigma = 0.0;
        *out_status = 2.0;
        *out_iters = 0.0;
        *out_resid = D * p_int - price_mkt;
        return;
    }

    double tau = p_raw - p_int;
    double sfk = sqrt(F * K);
    double x_abs = fabs(log(F / K));
    double beta = tau / sfk;
    double b_max = exp(-0.5 * x_abs);
    double inv_b_max = 1.0 / b_max;
    double s_c = sqrt(2.0 * x_abs);
    double ex_c = scalar_erfcx(sqrt(x_abs), exp(-x_abs), NULL);
    double b_c = 0.5 * b_max * (1.0 - ex_c);

    int is_lower = (beta < b_c) && (x_abs > 0.0);
    double lo, hi, s;
    double ln_beta = log(fmax(beta, 4.9406564584124654e-324));

    if (is_lower) {
        lo = 0.0;
        hi = s_c;
        double u_est = fmax(0.5, -2.0 * (ln_beta + HALF_LOG_2PI) - 2.0 * log(1.0 + x_abs));
        s = x_abs / sqrt(u_est);
        if (s < 1e-6 * s_c) s = 1e-6 * s_c;
        if (s > 0.99 * s_c) s = 0.99 * s_c;
    } else {
        lo = s_c;
        double rem = fmax(b_max - beta, 1e-300);
        double q_hi = 0.5 * rem / b_max;
        if (q_hi > 0.499999) q_hi = 0.499999;
        double s_asym = sqrt(fmax(1e-6, -8.0 * log(fmax(q_hi * SQRT_2PI, 1e-300))));
        hi = fmax(2.0 * s_c + 1.0, fmax(2.0 * s_asym, sqrt(16.0 * fmax(1.0, -log(rem / b_max))) + 2.0 * s_c));
        s = (x_abs < 1e-12) ? (SQRT_2PI * beta) : (0.5 * (s_c + s_asym));
        if (s <= lo) s = lo + 0.1 * (hi - lo);
        if (s >= hi) s = 0.5 * (lo + hi);
    }

    uint64_t it = 0;
    int converged = 0;
    for (; it < max_iter; ++it) {
        double inv_s = 1.0 / s;
        double x_over_s = x_abs * inv_s;
        double half_s = 0.5 * s;
        double dp = -x_over_s + half_s;
        double dm = -x_over_s - half_s;

        double ez_p = exp(-0.5 * dp * dp);
        double ez_m = exp(-0.5 * dm * dm);
        double ex_p = scalar_erfcx(fabs(dp) * INV_SQRT_2, ez_p, NULL);
        double ex_m = scalar_erfcx(fabs(dm) * INV_SQRT_2, ez_m, NULL);

        double r2_b = x_over_s * x_over_s * inv_s - 0.25 * s;
        double r3_b = r2_b * r2_b - 3.0 * (x_over_s * x_over_s * inv_s * inv_s) - 0.25;
        double nu, r2, r3, err_sign, err_rel;

        if (is_lower) {
            double diff_R = SQRT_PI_2 * fmax(ex_p - ex_m, 1e-300);
            double ln_b = -HALF_LOG_2PI - 0.5 * x_over_s * x_over_s - 0.125 * s * s + log(diff_R);
            double g = ln_b - ln_beta;
            double bp_over_b = 1.0 / diff_R;
            nu = -g * diff_R;
            r2 = r2_b - bp_over_b;
            r3 = r3_b - 3.0 * r2_b * bp_over_b + 2.0 * bp_over_b * bp_over_b;
            err_sign = g;
            err_rel = fabs(g);
        } else {
            double Phi_p = (dp <= 0.0) ? (0.5 * ez_p * ex_p) : (1.0 - 0.5 * ez_p * ex_p);
            double Phi_m = (dm <= 0.0) ? (0.5 * ez_m * ex_m) : (1.0 - 0.5 * ez_m * ex_m);
            double b_val = b_max * Phi_p - inv_b_max * Phi_m;
            double b_prime = INV_SQRT_2PI * exp(-0.5 * x_over_s * x_over_s - 0.125 * s * s);
            double f = b_val - beta;
            nu = -f / fmax(b_prime, 1e-300);
            r2 = r2_b;
            r3 = r3_b;
            err_sign = f;
            err_rel = fabs(f) / fmax(beta, 1e-300);
        }

        if (err_sign < 0.0 && s > lo) lo = s;
        if (err_sign > 0.0 && s < hi) hi = s;

        double denom = 1.0 + nu * r2 + (1.0 / 6.0) * nu * nu * r3;
        double ds = (fabs(denom) > 1e-12) ? (nu * (1.0 + 0.5 * nu * r2) / denom) : 0.0;
        double s_cand = s + ds;
        int ok = is_finite_ieee(s_cand) && (fabs(denom) > 1e-12) && (s_cand > lo) && (s_cand < hi);
        double s_next = ok ? s_cand : (0.5 * (lo + hi));
        double step = fabs(s_next - s);
        s = s_next;

        if ((step <= 1e-15 * fmax(1.0, s) && err_rel <= 1e-14) ||
            ((hi - lo) <= 1e-14 * fmax(1e-300, s) && err_rel <= 1e-10)) {
            converged = 1;
            ++it;
            break;
        }
    }

    double sig = s / sqrtT;
    double rp, d0, g0, vg0, th0, rh0, vn0, vl0;
    price_greeks_one(sf, K, T, r, q, sig, w, model,
                     &rp, &d0, &g0, &vg0, &th0, &rh0, &vn0, &vl0);
    *out_sigma = sig;
    *out_status = converged ? 0.0 : 3.0;
    *out_iters = (double)it;
    *out_resid = rp - price_mkt;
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

    /* Strict finiteness (NaN & +/-Inf) and domain validation OUTSIDE timer */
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
        double *o_exp   = out_data + 0 * N;
        double *o_log   = out_data + 1 * N;
        double *o_phi   = out_data + 2 * N;
        double *o_Phi   = out_data + 3 * N;
        double *o_erfc  = out_data + 4 * N;
        double *o_erfcx = out_data + 5 * N;
        for (uint64_t i = 0; i < N; ++i) {
            double x = in_data[i];
            double ax = fabs(x);
            o_exp[i] = exp(x);
            o_log[i] = log(ax + 1e-6);
            double phi_x, Phi_x, tr;
            scalar_norm_pdf_cdf(x, &phi_x, &Phi_x, &tr);
            o_phi[i] = phi_x;
            o_Phi[i] = Phi_x;
            double x2 = x * x;
            double x2_err = fma(x, x, -x2);
            double ez2 = exp(-x2);
            ez2 = fma(-ez2, x2_err, ez2);
            double ex = scalar_erfcx(ax, ez2, NULL);
            o_erfcx[i] = ex;
            o_erfc[i] = (x >= 0.0) ? (ez2 * ex) : (2.0 - ez2 * ex);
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
        for (uint64_t i = 0; i < N; ++i) {
            price_greeks_one(
                sf_arr[i], k_arr[i], t_arr[i], r_arr[i], q_arr[i], s_arr[i], w_arr[i], (int)m_arr[i],
                &out_data[0 * N + i], &out_data[1 * N + i], &out_data[2 * N + i], &out_data[3 * N + i],
                &out_data[4 * N + i], &out_data[5 * N + i], &out_data[6 * N + i], &out_data[7 * N + i]
            );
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
        for (uint64_t i = 0; i < N; ++i) {
            double sig, st, iters, resid;
            int md = (int)m_arr[i];
            invert_iv_one(
                sf_arr[i], k_arr[i], t_arr[i], r_arr[i], q_arr[i], p_arr[i], w_arr[i], md,
                max_iter, &sig, &st, &iters, &resid
            );
            out_data[0 * N + i] = sig;
            out_data[1 * N + i] = st;
            out_data[2 * N + i] = iters;
            out_data[3 * N + i] = resid;
            if (st == 0.0) ++n_conv;
            if (st == 1.0) ++n_arb;
            if (mode == MODE_CHAIN_ROUNDTRIP) {
                if (st == 1.0) {
                    for (int c = 4; c < 12; ++c) out_data[(size_t)c * N + i] = NAN;
                } else {
                    price_greeks_one(
                        sf_arr[i], k_arr[i], t_arr[i], r_arr[i], q_arr[i], sig, w_arr[i], md,
                        &out_data[4 * N + i], &out_data[5 * N + i], &out_data[6 * N + i], &out_data[7 * N + i],
                        &out_data[8 * N + i], &out_data[9 * N + i], &out_data[10 * N + i], &out_data[11 * N + i]
                    );
                }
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
