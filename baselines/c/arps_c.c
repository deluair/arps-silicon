/*
 * Matched Scalar-C baseline for Batched Arps (1945) Decline Curve Analysis.
 * Compile: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra baselines/c/arps_c.c -lm -o baselines/c/arps_c
 *
 * Implements the EXACT same binary protocol, private read-copy input snapshot,
 * strict finiteness & aliasing guards, post-compute 0x7FF output finiteness guard,
 * deterministic exit codes (0..7), full 3-variable box KKT active-set LM solver with
 * Bates-Watts orthogonality convergence, subnormal-safe ln & split-k exp,
 * Modified-Hyperbolic EUR, output zero-fill/pre-touch, and timer boundaries as dist/arps_arm64.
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

static const uint64_t MAGIC_IN  = 0x31304E4953505241ULL; /* "ARPSIN01" */
static const uint64_t MAGIC_OUT = 0x3154554F53505241ULL; /* "ARPSOUT1" */

static const double LN2_HI = 6.93147180558298714e-01;    /* 0x3fe62e42fefa0000 */
static const double LN2_LO = 1.64659495828970823e-12;    /* 0x3d7cf79abc9e3b3a */
static const double INV_LN2 = 1.44269504088896340736;
static const double SQRT2_VAL = 1.41421356237309504880;
static const double SUBNORM_THRESH = 2.2250738585072014e-308; /* 2^-1022 */
static const double TWO_54 = 18014398509481984.0;             /* 2^54 */

static inline int is_finite_u64(uint64_t bits) {
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

static inline int is_finite_d(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return is_finite_u64(bits);
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t t;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t) :: "memory");
    return t;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline double scalar_exp(double x) {
    static const double c[14] = {
        1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0, 1.0 / 720.0,
        1.0 / 5040.0, 1.0 / 40320.0, 1.0 / 362880.0, 1.0 / 3628800.0,
        1.0 / 39916800.0, 1.0 / 479001600.0, 1.0 / 6227020800.0
    };
    if (x != x) return x;
    if (x < -747.0) x = -747.0;
    else if (x > 710.0) x = 710.0;
    double kf = rint(x * INV_LN2);
    int64_t k = (int64_t)kf;
    double r = (x - kf * LN2_HI) - kf * LN2_LO;
    double p = c[13];
    for (int i = 12; i >= 0; --i) {
        p = fma(p, r, c[i]);
    }
    int64_t k1 = k >> 1;
    int64_t k2 = k - k1;
    uint64_t b1 = (uint64_t)(k1 + 1023) << 52;
    uint64_t b2 = (uint64_t)(k2 + 1023) << 52;
    double s1, s2;
    memcpy(&s1, &b1, 8);
    memcpy(&s2, &b2, 8);
    return (p * s1) * s2;
}

static inline double scalar_ln(double x) {
    int64_t e_adj = 0;
    if (x < SUBNORM_THRESH) {
        x *= TWO_54;
        e_adj = -54;
    }
    uint64_t bits;
    memcpy(&bits, &x, 8);
    int64_t e = (int64_t)(bits >> 52) - 1023 + e_adj;
    uint64_t mb = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;
    double m;
    memcpy(&m, &mb, 8);
    if (m > SQRT2_VAL) {
        m *= 0.5;
        e += 1;
    }
    double s = (m - 1.0) / (m + 1.0);
    double w = s * s;
    double p = 1.0 / 19.0;
    p = fma(p, w, 1.0 / 17.0);
    p = fma(p, w, 1.0 / 15.0);
    p = fma(p, w, 1.0 / 13.0);
    p = fma(p, w, 1.0 / 11.0);
    p = fma(p, w, 1.0 / 9.0);
    p = fma(p, w, 1.0 / 7.0);
    p = fma(p, w, 1.0 / 5.0);
    p = fma(p, w, 1.0 / 3.0);
    double s2 = 2.0 * s;
    double lnm = fma(s2 * w, p, s2);
    double ef = (double)e;
    return fma(ef, LN2_HI, fma(ef, LN2_LO, lnm));
}

static inline void eval_arps_point(
    double t, double qi, double Di, double b,
    double *qhat, double *J0, double *J1, double *J2
) {
    static const double ec[10] = {
        1.0, -0.5, 1.0/3.0, -0.25, 0.2, -1.0/6.0, 1.0/7.0, -0.125, 1.0/9.0, -0.1
    };
    static const double dec[10] = {
        1.0/2.0, -1.0/6.0, 1.0/12.0, -1.0/20.0, 1.0/30.0,
        -1.0/42.0, 1.0/56.0, -1.0/72.0, 1.0/90.0, -1.0/110.0
    };
    double u = Di * t;
    double z = b * u;
    double one_p_z = 1.0 + z;
    double E, dE;
    if (z > 0.05) {
        double ln1z = scalar_ln(one_p_z);
        double b_safe = b > 1e-6 ? b : 1e-6;
        E = -ln1z / b_safe;
        dE = (one_p_z * ln1z - z) / (b_safe * b_safe * one_p_z);
    } else {
        double pe = ec[9];
        for (int k = 8; k >= 0; --k) pe = fma(pe, z, ec[k]);
        E = -u * pe;
        double pd = dec[9];
        for (int k = 8; k >= 0; --k) pd = fma(pd, z, dec[k]);
        dE = ((u * u) / one_p_z) * pd;
    }
    double g = scalar_exp(E);
    double qh = qi * g;
    *qhat = qh;
    *J0 = g;
    *J1 = -(qh * t) / one_p_z;
    *J2 = qh * dE;
}

static void eval_normals(
    const double *t, const double *q, uint32_t n_obs,
    double qi, double Di, double b, double out[10]
) {
    double sse = 0, g0 = 0, g1 = 0, g2 = 0;
    double h00 = 0, h01 = 0, h02 = 0, h11 = 0, h12 = 0, h22 = 0;
    for (uint32_t k = 0; k < n_obs; ++k) {
        double qh, j0, j1, j2;
        eval_arps_point(t[k], qi, Di, b, &qh, &j0, &j1, &j2);
        double r = qh - q[k];
        sse = fma(r, r, sse);
        g0  = fma(j0, r, g0);
        g1  = fma(j1, r, g1);
        g2  = fma(j2, r, g2);
        h00 = fma(j0, j0, h00);
        h01 = fma(j0, j1, h01);
        h02 = fma(j0, j2, h02);
        h11 = fma(j1, j1, h11);
        h12 = fma(j1, j2, h12);
        h22 = fma(j2, j2, h22);
    }
    out[0] = sse; out[1] = g0; out[2] = g1; out[3] = g2;
    out[4] = h00; out[5] = h01; out[6] = h02; out[7] = h11; out[8] = h12; out[9] = h22;
}

static double eval_sse_only(
    const double *t, const double *q, uint32_t n_obs,
    double qi, double Di, double b
) {
    static const double ec[10] = {
        1.0, -0.5, 1.0/3.0, -0.25, 0.2, -1.0/6.0, 1.0/7.0, -0.125, 1.0/9.0, -0.1
    };
    double sse = 0.0;
    for (uint32_t k = 0; k < n_obs; ++k) {
        double u = Di * t[k];
        double z = b * u;
        double E;
        if (z > 0.05) {
            double b_safe = b > 1e-6 ? b : 1e-6;
            E = -scalar_ln(1.0 + z) / b_safe;
        } else {
            double pe = ec[9];
            for (int j = 8; j >= 0; --j) pe = fma(pe, z, ec[j]);
            E = -u * pe;
        }
        double r = qi * scalar_exp(E) - q[k];
        sse = fma(r, r, sse);
    }
    return sse;
}

/* Full 3-variable box KKT active-set damped Cholesky solve (act_mask: bit0=qi, bit1=Di, bit2=b). */
static int chol_solve(const double buf[10], uint32_t act_mask, double lam, double delta[3]) {
    double g0 = buf[1], g1 = buf[2], g2 = buf[3];
    double a00 = buf[4] + lam * (buf[4] > 1e-12 ? buf[4] : 1e-12);
    double a01 = buf[5], a02 = buf[6];
    double a11 = buf[7] + lam * (buf[7] > 1e-12 ? buf[7] : 1e-12);
    double a12 = buf[8];
    double a22 = buf[9] + lam * (buf[9] > 1e-12 ? buf[9] : 1e-12);

    if (act_mask & 1U) { a00 = 1.0; a01 = 0.0; a02 = 0.0; g0 = 0.0; }
    if (act_mask & 2U) { a11 = 1.0; a01 = 0.0; a12 = 0.0; g1 = 0.0; }
    if (act_mask & 4U) { a22 = 1.0; a02 = 0.0; a12 = 0.0; g2 = 0.0; }

    if (!(a00 > 1e-30)) return 1;
    double l00 = sqrt(a00);
    double l10 = a01 / l00;
    double p1 = a11 - l10 * l10;
    if (!(p1 > 1e-30)) return 1;
    double l11 = sqrt(p1);
    double l20 = a02 / l00;
    double l21 = (a12 - l20 * l10) / l11;
    double p2 = a22 - l20 * l20 - l21 * l21;
    if (!(p2 > 1e-30)) return 1;
    double l22 = sqrt(p2);

    double y0 = -g0 / l00;
    double y1 = (-g1 - l10 * y0) / l11;
    double y2 = (-g2 - l20 * y0 - l21 * y1) / l22;
    delta[2] = y2 / l22;
    delta[1] = (y1 - l21 * delta[2]) / l11;
    delta[0] = (y0 - l10 * delta[1] - l20 * delta[2]) / l00;
    return 0;
}

static inline double clamp_d(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline uint32_t kkt_mask_and_cos(
    const double buf[10], int fix_b,
    double qi, double Di, double b,
    double q_min, double q_max, double b_max,
    double *out_max_cos
) {
    uint32_t mask = 0;
    if ((qi <= q_min && buf[1] > 0.0) || (qi >= q_max && buf[1] < 0.0)) mask |= 1U;
    if ((Di <= 1e-5 && buf[2] > 0.0) || (Di >= 50.0 && buf[2] < 0.0)) mask |= 2U;
    if (fix_b || (b <= 0.0 && buf[3] > 0.0) || (b >= b_max && buf[3] < 0.0)) mask |= 4U;

    double sse = buf[0];
    if (!is_finite_d(sse) || sse < 0.0) {
        *out_max_cos = NAN;
        return mask;
    }
    double sse_zero = q_max * q_max * 1e-28;
    if (sse_zero < 1e-30) sse_zero = 1e-30;
    if (sse <= sse_zero || mask == 7U) {
        *out_max_cos = 0.0;
        return mask;
    }
    double mc = 0.0;
    const double gs[3] = { buf[1], buf[2], buf[3] };
    const double hs[3] = { buf[4], buf[7], buf[9] };
    for (int j = 0; j < 3; ++j) {
        if (!(mask & (1U << j))) {
            double hjj = hs[j] > 1e-30 ? hs[j] : 1e-30;
            double c = fabs(gs[j]) / sqrt(hjj * sse);
            if (!(c <= mc)) mc = c; /* propagates NaN! */
        }
    }
    *out_max_cos = mc;
    return mask;
}

static void lm_solve(
    const double *t, const double *q, uint32_t n_obs,
    int fix_b, uint32_t max_iter,
    double qi, double Di, double b, double q0, double b_max, double tol,
    double *out_qi, double *out_Di, double *out_b, double *out_sse,
    uint32_t *out_iters, uint32_t *out_conv
) {
    double q_min = q0 * 1e-6;
    if (q_min < 1e-9) q_min = 1e-9;
    double q_max = q0 * 100.0;

    qi = clamp_d(qi, q_min, q_max);
    Di = clamp_d(Di, 1e-5, 50.0);
    if (!fix_b) b = clamp_d(b, 0.0, b_max);

    double buf[10];
    eval_normals(t, q, n_obs, qi, Di, b, buf);
    double sse = buf[0];
    double lam = 1e-3;
    uint32_t iters = 0, conv = 0;

    while (iters < max_iter) {
        double max_cos = 1.0;
        uint32_t act_mask = kkt_mask_and_cos(buf, fix_b, qi, Di, b, q_min, q_max, b_max, &max_cos);
        if (max_cos < 1e-8) {
            conv = 1;
            break;
        }
        iters++;

        double delta[3];
        if (chol_solve(buf, act_mask, lam, delta) != 0) {
            lam *= 10.0;
            if (!(lam <= 1e12)) {
                if (max_cos < 1e-6) conv = 1;
                break;
            }
            continue;
        }
        double qi_n = clamp_d(qi + delta[0], q_min, q_max);
        double Di_n = clamp_d(Di + delta[1], 1e-5, 50.0);
        double b_n = fix_b ? b : clamp_d(b + delta[2], 0.0, b_max);

        double sse_n = eval_sse_only(t, q, n_obs, qi_n, Di_n, b_n);
        if (sse_n < sse) {
            double denom = sse > 1e-30 ? sse : 1e-30;
            double rel_imp = (sse - sse_n) / denom;
            double dq = fabs(qi_n - qi) / (qi > 1e-12 ? qi : 1e-12);
            double dD = fabs(Di_n - Di) / (Di > 1e-12 ? Di : 1e-12);
            double db = fabs(b_n - b);
            double max_step = dq > dD ? dq : dD;
            if (db > max_step) max_step = db;

            qi = qi_n; Di = Di_n; b = b_n; sse = sse_n;
            lam *= 0.3;
            if (lam < 1e-12) lam = 1e-12;

            eval_normals(t, q, n_obs, qi, Di, b, buf);
            sse = buf[0];
            double new_cos = 1.0;
            kkt_mask_and_cos(buf, fix_b, qi, Di, b, q_min, q_max, b_max, &new_cos);
            if (new_cos < 1e-8 || (rel_imp < tol && max_step < 1e-9 && new_cos < 1e-6)) {
                conv = 1;
                break;
            }
        } else {
            lam *= 10.0;
            if (!(lam <= 1e12)) {
                if (max_cos < 1e-6) conv = 1;
                break;
            }
        }
    }
    *out_qi = qi; *out_Di = Di; *out_b = b; *out_sse = sse;
    *out_iters = iters; *out_conv = conv;
}

static double eur_hyp_integral(double qi, double Di, double b, double t_h) {
    static const double ec[10] = {
        1.0, -0.5, 1.0/3.0, -0.25, 0.2, -1.0/6.0, 1.0/7.0, -0.125, 1.0/9.0, -0.1
    };
    static const double pc[8] = {
        1.0, -0.5, 1.0/6.0, -1.0/24.0, 1.0/120.0, -1.0/720.0, 1.0/5040.0, -1.0/40320.0
    };
    if (t_h <= 0.0) return 0.0;
    double u = Di * t_h;
    double z = b * u;
    double Lb;
    if (z < 0.05) {
        double p = ec[9];
        for (int k = 8; k >= 0; --k) p = fma(p, z, ec[k]);
        Lb = u * p;
    } else {
        Lb = scalar_ln(1.0 + z) / b;
    }
    double w = (1.0 - b) * Lb;
    double phi;
    if (fabs(w) < 0.05) {
        double p = pc[7];
        for (int k = 6; k >= 0; --k) p = fma(p, w, pc[k]);
        phi = p;
    } else {
        phi = (1.0 - scalar_exp(-w)) / w;
    }
    return (qi * Lb / Di) * phi;
}

static void compute_eur(
    double qi, double Di, double b, double d_min, double horizon, double scale_days,
    double *eur_h, double *eur_inf, double *t_switch
) {
    double t_s, q_s, D_term;
    if (b <= 1e-15) {
        t_s = 0.0; q_s = qi; D_term = Di > d_min ? Di : d_min;
    } else if (d_min <= 0.0) {
        t_s = 1e30; q_s = 0.0; D_term = Di;
    } else if (Di <= d_min) {
        t_s = 0.0; q_s = qi; D_term = d_min;
    } else {
        t_s = (Di - d_min) / (b * Di * d_min);
        q_s = qi * scalar_exp(-scalar_ln(Di / d_min) / b);
        D_term = d_min;
    }
    double t_h = horizon < t_s ? horizon : t_s;
    double I_h = eur_hyp_integral(qi, Di, b, t_h);
    double t_e = horizon - t_s;
    double I_e = t_e > 0.0 ? (q_s / D_term) * (1.0 - scalar_exp(-D_term * t_e)) : 0.0;
    *eur_h = scale_days * (I_h + I_e);
    if (d_min > 0.0 || b <= 1e-15) {
        *eur_inf = scale_days * (eur_hyp_integral(qi, Di, b, t_s) + q_s / D_term);
    } else if (b < 1.0) {
        *eur_inf = scale_days * qi / (Di * (1.0 - b));
    } else {
        *eur_inf = 1e30;
    }
    *t_switch = t_s;
}

static void compute_se(const double buf[10], uint32_t n_obs, double se[3]) {
    double dof = n_obs > 3 ? (double)(n_obs - 3) : 1.0;
    double s2 = buf[0] / dof;
    double h00 = buf[4], h01 = buf[5], h02 = buf[6];
    double h11 = buf[7], h12 = buf[8], h22 = buf[9];
    double m = h00 > h11 ? h00 : h11;
    if (h22 > m) m = h22;
    if (1e-12 > m) m = 1e-12;
    double ptol = m * 1e-18;
    if (!(h00 > ptol)) { se[0] = se[1] = se[2] = 0.0; return; }
    double l00 = sqrt(h00);
    double l10 = h01 / l00;
    double p1 = h11 - l10 * l10;
    if (!(p1 > ptol)) { se[0] = se[1] = se[2] = 0.0; return; }
    double l11 = sqrt(p1);
    double l20 = h02 / l00;
    double l21 = (h12 - l20 * l10) / l11;
    double p2 = h22 - l20 * l20 - l21 * l21;
    if (!(p2 > ptol)) { se[0] = se[1] = se[2] = 0.0; return; }
    double l22 = sqrt(p2);

    double m00 = 1.0 / l00;
    double m11 = 1.0 / l11;
    double m10 = -(l10 * m00) / l11;
    double m22 = 1.0 / l22;
    double m21 = -(l21 * m11) / l22;
    double m20 = -(l20 * m00 + l21 * m10) / l22;

    se[0] = sqrt((m00 * m00 + m10 * m10 + m20 * m20) * s2);
    se[1] = sqrt((m11 * m11 + m21 * m21) * s2);
    se[2] = sqrt((m22 * m22) * s2);
}

static int check_output_finite(const uint8_t *out_ptr, size_t out_size) {
    size_t n_words = (out_size - 64) / 8;
    const uint64_t *words = (const uint64_t *)(out_ptr + 64);
    for (size_t i = 0; i < n_words; ++i) {
        if (!is_finite_u64(words[i])) return 0;
    }
    return 1;
}

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version, mode, n_wells, total_obs, max_iter, flags;
    double d_min, horizon_yr, b_max, tol;
} ArpsInHdr;

typedef struct __attribute__((packed)) {
    uint64_t magic;
    uint32_t version, mode, n_wells, count2;
    uint64_t ticks, cntfrq, total_iters, n_b_ge_1, n_switched;
} ArpsOutHdr;

typedef struct __attribute__((packed)) {
    uint32_t obs_off, n_obs;
    double scale_days;
} WellDesc0;

typedef struct __attribute__((packed)) {
    uint32_t obs_off, n_obs;
    double qi, Di, b, scale_days;
} WellDesc1;

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    int fd_in = open(argv[1], O_RDONLY);
    if (fd_in < 0) return 2;
    struct stat st_in;
    if (fstat(fd_in, &st_in) != 0 || st_in.st_size < 64) { close(fd_in); return 2; }
    size_t in_size = (size_t)st_in.st_size;

    /* Private anonymous read-copy buffer: immune to concurrent writes & SIGBUS truncation */
    uint8_t *in_buf = mmap(NULL, in_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_buf == MAP_FAILED) { close(fd_in); return 2; }
    size_t got = 0;
    while (got < in_size) {
        ssize_t n = read(fd_in, in_buf + got, in_size - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            munmap(in_buf, in_size); close(fd_in); return 2;
        }
        if (n == 0) { munmap(in_buf, in_size); close(fd_in); return 2; }
        got += (size_t)n;
    }
    const uint8_t *in_ptr = in_buf;

    ArpsInHdr hdr;
    memcpy(&hdr, in_ptr, 64);
    if (hdr.magic != MAGIC_IN || hdr.version != 1 || hdr.mode > 3) {
        munmap(in_buf, in_size); close(fd_in); return 3;
    }
    if (hdr.n_wells == 0) {
        munmap(in_buf, in_size); close(fd_in); return 4;
    }

    size_t expected_in = 0, out_size = 0;
    if (hdr.mode == 0) {
        if (hdr.n_wells > 1000000U || hdr.total_obs == 0 || hdr.total_obs > 50000000U ||
            hdr.max_iter == 0 || hdr.max_iter > 500U) { munmap(in_buf, in_size); close(fd_in); return 4; }
        expected_in = 64ULL + (uint64_t)hdr.n_wells * 16ULL + (uint64_t)hdr.total_obs * 16ULL;
        if (expected_in != in_size) { munmap(in_buf, in_size); close(fd_in); return 4; }
        out_size = 64ULL + (uint64_t)hdr.n_wells * 192ULL;
        if (!is_finite_d(hdr.d_min) || !is_finite_d(hdr.horizon_yr) ||
            !is_finite_d(hdr.b_max) || !is_finite_d(hdr.tol)) { munmap(in_buf, in_size); close(fd_in); return 5; }
        if (hdr.d_min < 0.0 || hdr.horizon_yr <= 0.0 || hdr.b_max <= 0.0 ||
            hdr.b_max > 5.0 || hdr.tol <= 0.0) { munmap(in_buf, in_size); close(fd_in); return 4; }
        const WellDesc0 *descs = (const WellDesc0 *)(in_ptr + 64);
        uint64_t running_off = 0;
        for (uint32_t w = 0; w < hdr.n_wells; ++w) {
            if (descs[w].n_obs < 4 || (uint64_t)descs[w].obs_off != running_off) {
                munmap(in_buf, in_size); close(fd_in); return 4;
            }
            running_off += descs[w].n_obs;
            if (running_off > hdr.total_obs) { munmap(in_buf, in_size); close(fd_in); return 4; }
            if (!is_finite_d(descs[w].scale_days) || descs[w].scale_days <= 0.0) {
                munmap(in_buf, in_size); close(fd_in); return 5;
            }
        }
        if (running_off != hdr.total_obs) { munmap(in_buf, in_size); close(fd_in); return 4; }
        const double *t_all = (const double *)(in_ptr + 64 + (size_t)hdr.n_wells * 16);
        const double *q_all = t_all + hdr.total_obs;
        for (uint32_t i = 0; i < hdr.total_obs; ++i) {
            if (!is_finite_d(t_all[i]) || t_all[i] < 0.0) { munmap(in_buf, in_size); close(fd_in); return 5; }
            if (!is_finite_d(q_all[i]) || q_all[i] <= 0.0) { munmap(in_buf, in_size); close(fd_in); return 5; }
        }
    } else if (hdr.mode == 1) {
        if (hdr.n_wells > 1000000U || hdr.total_obs == 0 || hdr.total_obs > 50000000U) {
            munmap(in_buf, in_size); close(fd_in); return 4;
        }
        expected_in = 64ULL + (uint64_t)hdr.n_wells * 40ULL + (uint64_t)hdr.total_obs * 16ULL;
        if (expected_in != in_size) { munmap(in_buf, in_size); close(fd_in); return 4; }
        out_size = 64ULL + (uint64_t)hdr.total_obs * 40ULL + (uint64_t)hdr.n_wells * 24ULL;
        if (!is_finite_d(hdr.d_min) || !is_finite_d(hdr.horizon_yr) ||
            !is_finite_d(hdr.b_max) || !is_finite_d(hdr.tol)) { munmap(in_buf, in_size); close(fd_in); return 5; }
        if (hdr.d_min < 0.0 || hdr.horizon_yr <= 0.0 || hdr.b_max <= 0.0 ||
            hdr.b_max > 5.0 || hdr.tol <= 0.0) { munmap(in_buf, in_size); close(fd_in); return 4; }
        const WellDesc1 *descs = (const WellDesc1 *)(in_ptr + 64);
        uint64_t running_off = 0;
        for (uint32_t w = 0; w < hdr.n_wells; ++w) {
            if (descs[w].n_obs == 0 || (uint64_t)descs[w].obs_off != running_off) {
                munmap(in_buf, in_size); close(fd_in); return 4;
            }
            running_off += descs[w].n_obs;
            if (running_off > hdr.total_obs) { munmap(in_buf, in_size); close(fd_in); return 4; }
            if (!is_finite_d(descs[w].qi) || descs[w].qi <= 0.0 ||
                !is_finite_d(descs[w].Di) || descs[w].Di <= 0.0 ||
                !is_finite_d(descs[w].b) || descs[w].b < 0.0 ||
                !is_finite_d(descs[w].scale_days) || descs[w].scale_days <= 0.0) {
                munmap(in_buf, in_size); close(fd_in); return 5;
            }
        }
        if (running_off != hdr.total_obs) { munmap(in_buf, in_size); close(fd_in); return 4; }
        const double *t_all = (const double *)(in_ptr + 64 + (size_t)hdr.n_wells * 40);
        const double *q_all = t_all + hdr.total_obs;
        for (uint32_t i = 0; i < hdr.total_obs; ++i) {
            if (!is_finite_d(t_all[i]) || t_all[i] < 0.0) { munmap(in_buf, in_size); close(fd_in); return 5; }
            if (!is_finite_d(q_all[i]) || q_all[i] <= 0.0) { munmap(in_buf, in_size); close(fd_in); return 5; }
        }
    } else {
        if (hdr.n_wells > 10000000U) { munmap(in_buf, in_size); close(fd_in); return 4; }
        expected_in = 64ULL + (uint64_t)hdr.n_wells * 8ULL;
        if (expected_in != in_size) { munmap(in_buf, in_size); close(fd_in); return 4; }
        out_size = expected_in;
        const double *x = (const double *)(in_ptr + 64);
        for (uint32_t i = 0; i < hdr.n_wells; ++i) {
            if (!is_finite_d(x[i])) { munmap(in_buf, in_size); close(fd_in); return 5; }
            if (hdr.mode == 3 && x[i] <= 0.0) { munmap(in_buf, in_size); close(fd_in); return 5; }
        }
    }

    int fd_out = open(argv[2], O_RDWR | O_CREAT, 0644);
    if (fd_out < 0) { munmap(in_buf, in_size); close(fd_in); return 7; }
    struct stat st_out;
    if (fstat(fd_out, &st_out) != 0) { close(fd_out); munmap(in_buf, in_size); close(fd_in); return 7; }
    if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(fd_out); munmap(in_buf, in_size); close(fd_in);
        return 6;
    }
    if (ftruncate(fd_out, (off_t)out_size) != 0) { close(fd_out); munmap(in_buf, in_size); close(fd_in); return 7; }
    uint8_t *out_ptr = mmap(NULL, out_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_out, 0);
    if (out_ptr == MAP_FAILED) { close(fd_out); munmap(in_buf, in_size); close(fd_in); return 7; }

    /* Zero-fill & pre-touch all output pages identically across all 3 binaries before timer */
    memset(out_ptr, 0, out_size);

    uint64_t total_iters = 0, n_b_ge_1 = 0, n_switched = 0;
    uint32_t n_conv = 0;
    uint64_t cntfrq = read_cntfrq();
    uint64_t t0 = read_cntvct();

    if (hdr.mode == 2) {
        const double *x = (const double *)(in_ptr + 64);
        double *y = (double *)(out_ptr + 64);
        for (uint32_t i = 0; i < hdr.n_wells; ++i) y[i] = scalar_exp(x[i]);
    } else if (hdr.mode == 3) {
        const double *x = (const double *)(in_ptr + 64);
        double *y = (double *)(out_ptr + 64);
        for (uint32_t i = 0; i < hdr.n_wells; ++i) y[i] = scalar_ln(x[i]);
    } else if (hdr.mode == 1) {
        const WellDesc1 *descs = (const WellDesc1 *)(in_ptr + 64);
        const double *t_all = (const double *)(in_ptr + 64 + (size_t)hdr.n_wells * 40);
        const double *q_all = t_all + hdr.total_obs;
        double *out_obs = (double *)(out_ptr + 64);
        double *out_eur = (double *)(out_ptr + 64 + (size_t)hdr.total_obs * 40);
        for (uint32_t w = 0; w < hdr.n_wells; ++w) {
            uint32_t off = descs[w].obs_off, n = descs[w].n_obs;
            for (uint32_t k = 0; k < n; ++k) {
                double qh, j0, j1, j2;
                eval_arps_point(t_all[off + k], descs[w].qi, descs[w].Di, descs[w].b, &qh, &j0, &j1, &j2);
                double *dst = out_obs + (size_t)(off + k) * 5;
                dst[0] = qh; dst[1] = qh - q_all[off + k]; dst[2] = j0; dst[3] = j1; dst[4] = j2;
            }
            double eh, ei, ts;
            compute_eur(descs[w].qi, descs[w].Di, descs[w].b, hdr.d_min, hdr.horizon_yr, descs[w].scale_days, &eh, &ei, &ts);
            out_eur[w * 3 + 0] = eh; out_eur[w * 3 + 1] = ei; out_eur[w * 3 + 2] = ts;
        }
    } else {
        const WellDesc0 *descs = (const WellDesc0 *)(in_ptr + 64);
        const double *t_all = (const double *)(in_ptr + 64 + (size_t)hdr.n_wells * 16);
        const double *q_all = t_all + hdr.total_obs;
        double *out_recs = (double *)(out_ptr + 64);
        for (uint32_t w = 0; w < hdr.n_wells; ++w) {
            const double *tw = t_all + descs[w].obs_off;
            const double *qw = q_all + descs[w].obs_off;
            uint32_t n = descs[w].n_obs;
            double scale_days = descs[w].scale_days;
            double q0 = qw[0];

            double st = 0, stt = 0, sy = 0, sty = 0, sq = 0;
            for (uint32_t k = 0; k < n; ++k) {
                double yk = scalar_ln(qw[k]);
                st += tw[k]; stt = fma(tw[k], tw[k], stt);
                sy += yk; sty = fma(tw[k], yk, sty);
                sq += qw[k];
            }
            double N = (double)n;
            double qm = sq / N;
            double denom = N * stt - st * st;
            double D_est = 0.5;
            if (denom > 1e-12) {
                D_est = clamp_d(-(N * sty - st * sy) / denom, 0.02, 5.0);
            }
            double sst = 0;
            for (uint32_t k = 0; k < n; ++k) {
                double d = qw[k] - qm;
                sst = fma(d, d, sst);
            }

            double b_qi, b_Di, b_b, b_sse;
            uint32_t b_it, b_cv;
            double b1 = 0.5 < hdr.b_max ? 0.5 : hdr.b_max;
            lm_solve(tw, qw, n, 0, hdr.max_iter, q0, D_est, b1, q0, hdr.b_max, hdr.tol,
                     &b_qi, &b_Di, &b_b, &b_sse, &b_it, &b_cv);
            total_iters += b_it;
            double sse_start1 = b_sse;
            double ms_imp = 0.0;
            double *rec = out_recs + (size_t)w * 24;

            if (hdr.flags & 1U) {
                double q2, D2, b2, s2; uint32_t it2, cv2;
                double d_init2 = 2.0 * D_est < 5.0 ? 2.0 * D_est : 5.0;
                double b_init2 = 1.2 < hdr.b_max ? 1.2 : hdr.b_max;
                lm_solve(tw, qw, n, 0, hdr.max_iter, q0, d_init2, b_init2, q0, hdr.b_max, hdr.tol,
                         &q2, &D2, &b2, &s2, &it2, &cv2);
                total_iters += it2;
                if (s2 < b_sse) { b_qi = q2; b_Di = D2; b_b = b2; b_sse = s2; b_it = it2; b_cv = cv2; }

                double d_init3 = 0.5 * D_est > 0.02 ? 0.5 * D_est : 0.02;
                double b_init3 = 0.05 < hdr.b_max ? 0.05 : hdr.b_max;
                lm_solve(tw, qw, n, 0, hdr.max_iter, q0, d_init3, b_init3, q0, hdr.b_max, hdr.tol,
                         &q2, &D2, &b2, &s2, &it2, &cv2);
                total_iters += it2;
                if (s2 < b_sse) { b_qi = q2; b_Di = D2; b_b = b2; b_sse = s2; b_it = it2; b_cv = cv2; }

                if (sse_start1 - b_sse > 1e-10 * sse_start1) ms_imp = 1.0;

                /* Exponential (b = 0) */
                lm_solve(tw, qw, n, 1, hdr.max_iter, q0, D_est, 0.0, q0, hdr.b_max, hdr.tol,
                         &q2, &D2, &b2, &s2, &it2, &cv2);
                total_iters += it2;
                rec[12] = q2; rec[13] = D2; rec[14] = sqrt(s2 / N);
                double eh, ei, ts;
                compute_eur(q2, D2, 0.0, hdr.d_min, hdr.horizon_yr, scale_days, &eh, &ei, &ts);
                rec[15] = eh;

                /* Harmonic (b = 1) */
                lm_solve(tw, qw, n, 1, hdr.max_iter, q0, D_est, 1.0, q0, hdr.b_max, hdr.tol,
                         &q2, &D2, &b2, &s2, &it2, &cv2);
                total_iters += it2;
                rec[16] = q2; rec[17] = D2; rec[18] = sqrt(s2 / N);
                compute_eur(q2, D2, 1.0, hdr.d_min, hdr.horizon_yr, scale_days, &eh, &ei, &ts);
                rec[19] = eh;
            } else {
                for (int k = 12; k < 20; ++k) rec[k] = 0.0;
            }

            rec[0] = b_qi; rec[1] = b_Di; rec[2] = b_b;
            rec[3] = sqrt(b_sse / N);
            rec[4] = 1.0 - b_sse / (sst > 1e-30 ? sst : 1e-30);
            double eh, ei, ts;
            compute_eur(b_qi, b_Di, b_b, hdr.d_min, hdr.horizon_yr, scale_days, &eh, &ei, &ts);
            rec[5] = eh; rec[6] = ei; rec[7] = ts;
            if (ts > 0.0 && ts < hdr.horizon_yr) n_switched++;
            if (b_b >= 1.0) { rec[23] = 1.0; n_b_ge_1++; } else { rec[23] = 0.0; }

            double nbuf[10], se[3];
            eval_normals(tw, qw, n, b_qi, b_Di, b_b, nbuf);
            compute_se(nbuf, n, se);
            rec[8] = se[0]; rec[9] = se[1]; rec[10] = se[2];
            rec[11] = b_sse;
            rec[20] = (double)b_it; rec[21] = (double)b_cv; rec[22] = ms_imp;
            n_conv += b_cv;
        }
    }

    /* Post-compute IEEE-754 0x7FF output finiteness guard across EVERY output field */
    int finite_ok = check_output_finite(out_ptr, out_size);

    uint64_t ticks = read_cntvct() - t0;
    ArpsOutHdr oh = {
        MAGIC_OUT, 1, hdr.mode, hdr.n_wells,
        hdr.mode == 0 ? n_conv : hdr.total_obs,
        ticks, cntfrq, total_iters, n_b_ge_1, n_switched
    };
    memcpy(out_ptr, &oh, 64);

    int rc = finite_ok ? 0 : 7;
    if (munmap(out_ptr, out_size) != 0) rc = 7;
    if (munmap(in_buf, in_size) != 0) rc = 7;
    if (close(fd_out) != 0) rc = 7;
    if (close(fd_in) != 0) rc = 7;
    return rc;
}
