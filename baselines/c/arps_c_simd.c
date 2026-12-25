/*
 * Matched NEON-C baseline for Batched Arps (1945) Decline Curve Analysis.
 * Compile: clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/arps_c_simd.c -lm -o baselines/c/arps_c_simd
 *
 * Uses explicit ARM64 NEON float64x2_t intrinsics (<arm_neon.h>) implementing the
 * EXACT same algorithm as dist/arps_arm64: branch-free subnormal-safe ln_2d (MODE_ULP_LN)
 * & normal-domain ln_ge1_2d (1+z >= 1.0), split-k exp_2d, 10-term Taylor b->0+ limit,
 * 2x-unrolled (4 obs/iter, dual-interleaved A/B) eval_normals, 3x-unrolled (6 obs/iter,
 * triple-interleaved A/B/C) eval_sse_only with branchless tail outside hot loops,
 * full 3-variable box KKT active-set LM solver with Bates-Watts convergence,
 * Modified-Hyperbolic EUR, private read-copy input, post-compute 0x7FF output guard,
 * zero-fill/pre-touch output, checked munmap/close, and timer boundaries.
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
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static inline uint64_t read_cntvct(void) {
    uint64_t t;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(t) :: "memory");
    return t;
}

static inline float64x2_t neon_exp_2d(float64x2_t x) {
    /* IEEE-754 vmaxq/vminq propagate NaN; split-k covers subnormals (-745) and 709.5 -> DBL_MAX,
     * and naturally overflows to +Inf for x >= 709.7828 (clamped at 710.0) without silent saturation. */
    x = vmaxq_f64(x, vdupq_n_f64(-747.0));
    x = vminq_f64(x, vdupq_n_f64(710.0));
    float64x2_t kf = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(INV_LN2)));
    int64x2_t k = vcvtq_s64_f64(kf);
    float64x2_t r = vfmsq_f64(vfmsq_f64(x, kf, vdupq_n_f64(LN2_HI)), kf, vdupq_n_f64(LN2_LO));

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

    int64x2_t k1 = vshrq_n_s64(k, 1);
    int64x2_t k2 = vsubq_s64(k, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    return vmulq_f64(vmulq_f64(p, s1), s2);
}

static inline float64x2_t neon_ln_2d(float64x2_t x) {
    /* Branchless 2^54 subnormal normalization: exact down to 5e-324 */
    uint64x2_t is_sub = vcltq_f64(x, vdupq_n_f64(SUBNORM_THRESH));
    x = vbslq_f64(is_sub, vmulq_f64(x, vdupq_n_f64(TWO_54)), x);
    int64x2_t e_sub = vandq_s64(vreinterpretq_s64_u64(is_sub), vdupq_n_s64(54));

    uint64x2_t xb = vreinterpretq_u64_f64(x);
    int64x2_t e = vsubq_s64(
        vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xb, 52)), vdupq_n_s64(1023)),
        e_sub
    );
    uint64x2_t mb = vorrq_u64(vandq_u64(xb, vdupq_n_u64(0x000FFFFFFFFFFFFFULL)),
                              vdupq_n_u64(0x3FF0000000000000ULL));
    float64x2_t m = vreinterpretq_f64_u64(mb);
    uint64x2_t gt = vcgtq_f64(m, vdupq_n_f64(SQRT2_VAL));
    e = vsubq_s64(e, vreinterpretq_s64_u64(gt));
    m = vbslq_f64(gt, vmulq_f64(m, vdupq_n_f64(0.5)), m);

    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t w = vmulq_f64(s, s);
    float64x2_t p = vdupq_n_f64(1.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), p, w);

    float64x2_t s2 = vaddq_f64(s, s);
    float64x2_t lnm = vfmaq_f64(s2, vmulq_f64(s2, w), p);
    float64x2_t ef = vcvtq_f64_s64(e);
    return vfmaq_f64(vfmaq_f64(lnm, ef, vdupq_n_f64(LN2_LO)), ef, vdupq_n_f64(LN2_HI));
}


static inline __attribute__((always_inline)) float64x2_t neon_ln_ge1_2d(float64x2_t x) {
    uint64x2_t xb = vreinterpretq_u64_f64(x);
    int64x2_t e = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xb, 52)), vdupq_n_s64(1023));
    uint64x2_t mb = vorrq_u64(vandq_u64(xb, vdupq_n_u64(0x000FFFFFFFFFFFFFULL)),
                              vdupq_n_u64(0x3FF0000000000000ULL));
    float64x2_t m = vreinterpretq_f64_u64(mb);
    uint64x2_t gt = vcgtq_f64(m, vdupq_n_f64(SQRT2_VAL));
    e = vsubq_s64(e, vreinterpretq_s64_u64(gt));
    m = vbslq_f64(gt, vmulq_f64(m, vdupq_n_f64(0.5)), m);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t s = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t w = vmulq_f64(s, s);
    float64x2_t p = vdupq_n_f64(1.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), p, w);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), p, w);
    float64x2_t s2 = vaddq_f64(s, s);
    float64x2_t lnm = vfmaq_f64(s2, vmulq_f64(s2, w), p);
    float64x2_t ef = vcvtq_f64_s64(e);
    return vfmaq_f64(vfmaq_f64(lnm, ef, vdupq_n_f64(LN2_LO)), ef, vdupq_n_f64(LN2_HI));
}

static inline __attribute__((always_inline)) void neon_ln_ge1_4d(
    float64x2_t xA, float64x2_t xB, float64x2_t *outA, float64x2_t *outB
) {
    uint64x2_t xbA = vreinterpretq_u64_f64(xA), xbB = vreinterpretq_u64_f64(xB);
    int64x2_t c1023 = vdupq_n_s64(1023);
    int64x2_t eA = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xbA, 52)), c1023);
    int64x2_t eB = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xbB, 52)), c1023);
    uint64x2_t mm = vdupq_n_u64(0x000FFFFFFFFFFFFFULL), ob = vdupq_n_u64(0x3FF0000000000000ULL);
    float64x2_t mA = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(xbA, mm), ob));
    float64x2_t mB = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(xbB, mm), ob));
    float64x2_t sq2 = vdupq_n_f64(SQRT2_VAL);
    uint64x2_t gtA = vcgtq_f64(mA, sq2), gtB = vcgtq_f64(mB, sq2);
    eA = vsubq_s64(eA, vreinterpretq_s64_u64(gtA));
    eB = vsubq_s64(eB, vreinterpretq_s64_u64(gtB));
    float64x2_t half = vdupq_n_f64(0.5);
    mA = vbslq_f64(gtA, vmulq_f64(mA, half), mA);
    mB = vbslq_f64(gtB, vmulq_f64(mB, half), mB);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t sA = vdivq_f64(vsubq_f64(mA, one), vaddq_f64(mA, one));
    float64x2_t sB = vdivq_f64(vsubq_f64(mB, one), vaddq_f64(mB, one));
    float64x2_t wA = vmulq_f64(sA, sA), wB = vmulq_f64(sB, sB);
    float64x2_t pA = vdupq_n_f64(1.0/19.0), pB = pA;
    pA = vfmaq_f64(vdupq_n_f64(1.0/17.0), pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/17.0), pB, wB);
    pA = vfmaq_f64(vdupq_n_f64(1.0/15.0), pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/15.0), pB, wB);
    pA = vfmaq_f64(vdupq_n_f64(1.0/13.0), pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/13.0), pB, wB);
    pA = vfmaq_f64(vdupq_n_f64(1.0/11.0), pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/11.0), pB, wB);
    pA = vfmaq_f64(vdupq_n_f64(1.0/9.0),  pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/9.0),  pB, wB);
    pA = vfmaq_f64(vdupq_n_f64(1.0/7.0),  pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/7.0),  pB, wB);
    pA = vfmaq_f64(vdupq_n_f64(1.0/5.0),  pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/5.0),  pB, wB);
    pA = vfmaq_f64(vdupq_n_f64(1.0/3.0),  pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/3.0),  pB, wB);
    float64x2_t s2A = vaddq_f64(sA, sA), s2B = vaddq_f64(sB, sB);
    float64x2_t lnmA = vfmaq_f64(s2A, vmulq_f64(s2A, wA), pA);
    float64x2_t lnmB = vfmaq_f64(s2B, vmulq_f64(s2B, wB), pB);
    float64x2_t efA = vcvtq_f64_s64(eA), efB = vcvtq_f64_s64(eB);
    float64x2_t lo = vdupq_n_f64(LN2_LO), hi = vdupq_n_f64(LN2_HI);
    *outA = vfmaq_f64(vfmaq_f64(lnmA, efA, lo), efA, hi);
    *outB = vfmaq_f64(vfmaq_f64(lnmB, efB, lo), efB, hi);
}

static inline __attribute__((always_inline)) void neon_exp_4d(
    float64x2_t xA, float64x2_t xB, float64x2_t *outA, float64x2_t *outB
) {
    float64x2_t cmin = vdupq_n_f64(-747.0), cmax = vdupq_n_f64(710.0), inv = vdupq_n_f64(INV_LN2);
    xA = vminq_f64(vmaxq_f64(xA, cmin), cmax);
    xB = vminq_f64(vmaxq_f64(xB, cmin), cmax);
    float64x2_t kfA = vrndnq_f64(vmulq_f64(xA, inv)), kfB = vrndnq_f64(vmulq_f64(xB, inv));
    int64x2_t kA = vcvtq_s64_f64(kfA), kB = vcvtq_s64_f64(kfB);
    float64x2_t hi = vdupq_n_f64(LN2_HI), lo = vdupq_n_f64(LN2_LO);
    float64x2_t rA = vfmsq_f64(vfmsq_f64(xA, kfA, hi), kfA, lo);
    float64x2_t rB = vfmsq_f64(vfmsq_f64(xB, kfB, hi), kfB, lo);
    float64x2_t pA = vdupq_n_f64(1.0 / 6227020800.0), pB = pA;
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0),  pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0),  pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0),   pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0),   pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0),    pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0),    pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0),     pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0),     pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0),      pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0),      pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 720.0),       pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 720.0),       pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 120.0),       pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 120.0),       pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 24.0),        pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 24.0),        pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 6.0),         pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 6.0),         pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(0.5),               pA, rA); pB = vfmaq_f64(vdupq_n_f64(0.5),               pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0),               pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0),               pB, rB);
    pA = vfmaq_f64(vdupq_n_f64(1.0),               pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0),               pB, rB);
    int64x2_t bias = vdupq_n_s64(1023);
    int64x2_t k1A = vshrq_n_s64(kA, 1), k1B = vshrq_n_s64(kB, 1);
    int64x2_t k2A = vsubq_s64(kA, k1A), k2B = vsubq_s64(kB, k1B);
    float64x2_t s1A = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1A, bias), 52));
    float64x2_t s1B = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1B, bias), 52));
    float64x2_t s2A = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2A, bias), 52));
    float64x2_t s2B = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2B, bias), 52));
    *outA = vmulq_f64(vmulq_f64(pA, s1A), s2A);
    *outB = vmulq_f64(vmulq_f64(pB, s1B), s2B);
}

static inline __attribute__((always_inline)) void neon_ln_ge1_6d(
    float64x2_t xA, float64x2_t xB, float64x2_t xC,
    float64x2_t *outA, float64x2_t *outB, float64x2_t *outC
) {
    uint64x2_t xbA = vreinterpretq_u64_f64(xA), xbB = vreinterpretq_u64_f64(xB), xbC = vreinterpretq_u64_f64(xC);
    int64x2_t c1023 = vdupq_n_s64(1023);
    int64x2_t eA = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xbA, 52)), c1023);
    int64x2_t eB = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xbB, 52)), c1023);
    int64x2_t eC = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xbC, 52)), c1023);
    uint64x2_t mm = vdupq_n_u64(0x000FFFFFFFFFFFFFULL), ob = vdupq_n_u64(0x3FF0000000000000ULL);
    float64x2_t mA = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(xbA, mm), ob));
    float64x2_t mB = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(xbB, mm), ob));
    float64x2_t mC = vreinterpretq_f64_u64(vorrq_u64(vandq_u64(xbC, mm), ob));
    float64x2_t sq2 = vdupq_n_f64(SQRT2_VAL);
    uint64x2_t gtA = vcgtq_f64(mA, sq2), gtB = vcgtq_f64(mB, sq2), gtC = vcgtq_f64(mC, sq2);
    eA = vsubq_s64(eA, vreinterpretq_s64_u64(gtA));
    eB = vsubq_s64(eB, vreinterpretq_s64_u64(gtB));
    eC = vsubq_s64(eC, vreinterpretq_s64_u64(gtC));
    float64x2_t half = vdupq_n_f64(0.5);
    mA = vbslq_f64(gtA, vmulq_f64(mA, half), mA);
    mB = vbslq_f64(gtB, vmulq_f64(mB, half), mB);
    mC = vbslq_f64(gtC, vmulq_f64(mC, half), mC);
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t sA = vdivq_f64(vsubq_f64(mA, one), vaddq_f64(mA, one));
    float64x2_t sB = vdivq_f64(vsubq_f64(mB, one), vaddq_f64(mB, one));
    float64x2_t sC = vdivq_f64(vsubq_f64(mC, one), vaddq_f64(mC, one));
    float64x2_t wA = vmulq_f64(sA, sA), wB = vmulq_f64(sB, sB), wC = vmulq_f64(sC, sC);
    float64x2_t pA = vdupq_n_f64(1.0/19.0), pB = pA, pC = pA;
    pA = vfmaq_f64(vdupq_n_f64(1.0/17.0), pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/17.0), pB, wB); pC = vfmaq_f64(vdupq_n_f64(1.0/17.0), pC, wC);
    pA = vfmaq_f64(vdupq_n_f64(1.0/15.0), pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/15.0), pB, wB); pC = vfmaq_f64(vdupq_n_f64(1.0/15.0), pC, wC);
    pA = vfmaq_f64(vdupq_n_f64(1.0/13.0), pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/13.0), pB, wB); pC = vfmaq_f64(vdupq_n_f64(1.0/13.0), pC, wC);
    pA = vfmaq_f64(vdupq_n_f64(1.0/11.0), pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/11.0), pB, wB); pC = vfmaq_f64(vdupq_n_f64(1.0/11.0), pC, wC);
    pA = vfmaq_f64(vdupq_n_f64(1.0/9.0),  pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/9.0),  pB, wB); pC = vfmaq_f64(vdupq_n_f64(1.0/9.0),  pC, wC);
    pA = vfmaq_f64(vdupq_n_f64(1.0/7.0),  pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/7.0),  pB, wB); pC = vfmaq_f64(vdupq_n_f64(1.0/7.0),  pC, wC);
    pA = vfmaq_f64(vdupq_n_f64(1.0/5.0),  pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/5.0),  pB, wB); pC = vfmaq_f64(vdupq_n_f64(1.0/5.0),  pC, wC);
    pA = vfmaq_f64(vdupq_n_f64(1.0/3.0),  pA, wA); pB = vfmaq_f64(vdupq_n_f64(1.0/3.0),  pB, wB); pC = vfmaq_f64(vdupq_n_f64(1.0/3.0),  pC, wC);
    float64x2_t s2A = vaddq_f64(sA, sA), s2B = vaddq_f64(sB, sB), s2C = vaddq_f64(sC, sC);
    float64x2_t lnmA = vfmaq_f64(s2A, vmulq_f64(s2A, wA), pA);
    float64x2_t lnmB = vfmaq_f64(s2B, vmulq_f64(s2B, wB), pB);
    float64x2_t lnmC = vfmaq_f64(s2C, vmulq_f64(s2C, wC), pC);
    float64x2_t efA = vcvtq_f64_s64(eA), efB = vcvtq_f64_s64(eB), efC = vcvtq_f64_s64(eC);
    float64x2_t lo = vdupq_n_f64(LN2_LO), hi = vdupq_n_f64(LN2_HI);
    *outA = vfmaq_f64(vfmaq_f64(lnmA, efA, lo), efA, hi);
    *outB = vfmaq_f64(vfmaq_f64(lnmB, efB, lo), efB, hi);
    *outC = vfmaq_f64(vfmaq_f64(lnmC, efC, lo), efC, hi);
}

static inline __attribute__((always_inline)) void neon_exp_6d(
    float64x2_t xA, float64x2_t xB, float64x2_t xC,
    float64x2_t *outA, float64x2_t *outB, float64x2_t *outC
) {
    float64x2_t cmin = vdupq_n_f64(-747.0), cmax = vdupq_n_f64(710.0), inv = vdupq_n_f64(INV_LN2);
    xA = vminq_f64(vmaxq_f64(xA, cmin), cmax);
    xB = vminq_f64(vmaxq_f64(xB, cmin), cmax);
    xC = vminq_f64(vmaxq_f64(xC, cmin), cmax);
    float64x2_t kfA = vrndnq_f64(vmulq_f64(xA, inv)), kfB = vrndnq_f64(vmulq_f64(xB, inv)), kfC = vrndnq_f64(vmulq_f64(xC, inv));
    int64x2_t kA = vcvtq_s64_f64(kfA), kB = vcvtq_s64_f64(kfB), kC = vcvtq_s64_f64(kfC);
    float64x2_t hi = vdupq_n_f64(LN2_HI), lo = vdupq_n_f64(LN2_LO);
    float64x2_t rA = vfmsq_f64(vfmsq_f64(xA, kfA, hi), kfA, lo);
    float64x2_t rB = vfmsq_f64(vfmsq_f64(xB, kfB, hi), kfB, lo);
    float64x2_t rC = vfmsq_f64(vfmsq_f64(xC, kfC, hi), kfC, lo);
    float64x2_t pA = vdupq_n_f64(1.0 / 6227020800.0), pB = pA, pC = pA;
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0),  pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0),  pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0),  pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0),   pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0),   pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0),   pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0),    pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0),    pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0),    pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0),     pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0),     pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0),     pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0),      pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0),      pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0),      pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 720.0),       pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 720.0),       pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 720.0),       pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 120.0),       pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 120.0),       pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 120.0),       pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 24.0),        pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 24.0),        pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 24.0),        pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0 / 6.0),         pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0 / 6.0),         pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0 / 6.0),         pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(0.5),               pA, rA); pB = vfmaq_f64(vdupq_n_f64(0.5),               pB, rB); pC = vfmaq_f64(vdupq_n_f64(0.5),               pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0),               pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0),               pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0),               pC, rC);
    pA = vfmaq_f64(vdupq_n_f64(1.0),               pA, rA); pB = vfmaq_f64(vdupq_n_f64(1.0),               pB, rB); pC = vfmaq_f64(vdupq_n_f64(1.0),               pC, rC);
    int64x2_t bias = vdupq_n_s64(1023);
    int64x2_t k1A = vshrq_n_s64(kA, 1), k1B = vshrq_n_s64(kB, 1), k1C = vshrq_n_s64(kC, 1);
    int64x2_t k2A = vsubq_s64(kA, k1A), k2B = vsubq_s64(kB, k1B), k2C = vsubq_s64(kC, k1C);
    float64x2_t s1A = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1A, bias), 52));
    float64x2_t s1B = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1B, bias), 52));
    float64x2_t s1C = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1C, bias), 52));
    float64x2_t s2A = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2A, bias), 52));
    float64x2_t s2B = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2B, bias), 52));
    float64x2_t s2C = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2C, bias), 52));
    *outA = vmulq_f64(vmulq_f64(pA, s1A), s2A);
    *outB = vmulq_f64(vmulq_f64(pB, s1B), s2B);
    *outC = vmulq_f64(vmulq_f64(pC, s1C), s2C);
}

static inline double scalar_exp(double x) {
    return vgetq_lane_f64(neon_exp_2d(vdupq_n_f64(x)), 0);
}
static inline double scalar_ln(double x) {
    return vgetq_lane_f64(neon_ln_2d(vdupq_n_f64(x)), 0);
}

static inline __attribute__((always_inline)) void eval_arps_vec2(
    float64x2_t vt, float64x2_t vqi, float64x2_t vDi, float64x2_t vb,
    float64x2_t *vqhat, float64x2_t *vJ0, float64x2_t *vJ1, float64x2_t *vJ2
) {
    float64x2_t vu = vmulq_f64(vDi, vt);
    float64x2_t vz = vmulq_f64(vb, vu);
    float64x2_t v1pz = vaddq_f64(vdupq_n_f64(1.0), vz);

    float64x2_t pe = vdupq_n_f64(-0.1);
    pe = vfmaq_f64(vdupq_n_f64(1.0/9.0), pe, vz);
    pe = vfmaq_f64(vdupq_n_f64(-0.125), pe, vz);
    pe = vfmaq_f64(vdupq_n_f64(1.0/7.0), pe, vz);
    pe = vfmaq_f64(vdupq_n_f64(-1.0/6.0), pe, vz);
    pe = vfmaq_f64(vdupq_n_f64(0.2), pe, vz);
    pe = vfmaq_f64(vdupq_n_f64(-0.25), pe, vz);
    pe = vfmaq_f64(vdupq_n_f64(1.0/3.0), pe, vz);
    pe = vfmaq_f64(vdupq_n_f64(-0.5), pe, vz);
    pe = vfmaq_f64(vdupq_n_f64(1.0), pe, vz);
    float64x2_t E_tay = vnegq_f64(vmulq_f64(vu, pe));

    float64x2_t pd = vdupq_n_f64(-1.0/110.0);
    pd = vfmaq_f64(vdupq_n_f64(1.0/90.0), pd, vz);
    pd = vfmaq_f64(vdupq_n_f64(-1.0/72.0), pd, vz);
    pd = vfmaq_f64(vdupq_n_f64(1.0/56.0), pd, vz);
    pd = vfmaq_f64(vdupq_n_f64(-1.0/42.0), pd, vz);
    pd = vfmaq_f64(vdupq_n_f64(1.0/30.0), pd, vz);
    pd = vfmaq_f64(vdupq_n_f64(-1.0/20.0), pd, vz);
    pd = vfmaq_f64(vdupq_n_f64(1.0/12.0), pd, vz);
    pd = vfmaq_f64(vdupq_n_f64(-1.0/6.0), pd, vz);
    pd = vfmaq_f64(vdupq_n_f64(0.5), pd, vz);
    float64x2_t dE_tay = vmulq_f64(vdivq_f64(vmulq_f64(vu, vu), v1pz), pd);

    float64x2_t ln1z = neon_ln_ge1_2d(v1pz);
    float64x2_t b_safe = vmaxnmq_f64(vb, vdupq_n_f64(1e-6));
    float64x2_t E_log = vnegq_f64(vdivq_f64(ln1z, b_safe));
    float64x2_t dE_log = vdivq_f64(vsubq_f64(vmulq_f64(v1pz, ln1z), vz),
                                   vmulq_f64(vmulq_f64(b_safe, b_safe), v1pz));

    uint64x2_t mask = vcgtq_f64(vz, vdupq_n_f64(0.05));
    float64x2_t vE = vbslq_f64(mask, E_log, E_tay);
    float64x2_t vdE = vbslq_f64(mask, dE_log, dE_tay);

    float64x2_t vg = neon_exp_2d(vE);
    float64x2_t vqh = vmulq_f64(vqi, vg);
    *vqhat = vqh;
    *vJ0 = vg;
    *vJ1 = vnegq_f64(vdivq_f64(vmulq_f64(vqh, vt), v1pz));
    *vJ2 = vmulq_f64(vqh, vdE);
}

static void eval_normals(
    const double *restrict t, const double *restrict q, uint32_t n_obs,
    double qi, double Di, double b, double *restrict out
) {
    const float64x2_t vqi = vdupq_n_f64(qi), vDi = vdupq_n_f64(Di), vb = vdupq_n_f64(b);
    const float64x2_t v1 = vdupq_n_f64(1.0);
    const float64x2_t b_safe = vmaxnmq_f64(vb, vdupq_n_f64(1e-6));
    const float64x2_t b_safe2 = vmulq_f64(b_safe, b_safe);
    float64x2_t vsse = vdupq_n_f64(0.0), vg0 = vsse, vg1 = vsse, vg2 = vsse;
    float64x2_t vh00 = vsse, vh01 = vsse, vh02 = vsse, vh11 = vsse, vh12 = vsse, vh22 = vsse;
    uint32_t k = 0;

    
    for (; k + 4 <= n_obs; k += 4) {
        float64x2_t vtA = vld1q_f64(t + k), vtB = vld1q_f64(t + k + 2);
        float64x2_t vuA = vmulq_f64(vDi, vtA), vuB = vmulq_f64(vDi, vtB);
        float64x2_t vzA = vmulq_f64(vb, vuA),  vzB = vmulq_f64(vb, vuB);
        float64x2_t v1pzA = vaddq_f64(v1, vzA), v1pzB = vaddq_f64(v1, vzB);

        float64x2_t peA = vdupq_n_f64(-0.1), peB = peA;
        peA = vfmaq_f64(vdupq_n_f64(1.0/9.0), peA, vzA); peB = vfmaq_f64(vdupq_n_f64(1.0/9.0), peB, vzB);
        peA = vfmaq_f64(vdupq_n_f64(-0.125),  peA, vzA); peB = vfmaq_f64(vdupq_n_f64(-0.125),  peB, vzB);
        peA = vfmaq_f64(vdupq_n_f64(1.0/7.0), peA, vzA); peB = vfmaq_f64(vdupq_n_f64(1.0/7.0), peB, vzB);
        peA = vfmaq_f64(vdupq_n_f64(-1.0/6.0),peA, vzA); peB = vfmaq_f64(vdupq_n_f64(-1.0/6.0),peB, vzB);
        peA = vfmaq_f64(vdupq_n_f64(0.2),     peA, vzA); peB = vfmaq_f64(vdupq_n_f64(0.2),     peB, vzB);
        peA = vfmaq_f64(vdupq_n_f64(-0.25),   peA, vzA); peB = vfmaq_f64(vdupq_n_f64(-0.25),   peB, vzB);
        peA = vfmaq_f64(vdupq_n_f64(1.0/3.0), peA, vzA); peB = vfmaq_f64(vdupq_n_f64(1.0/3.0), peB, vzB);
        peA = vfmaq_f64(vdupq_n_f64(-0.5),    peA, vzA); peB = vfmaq_f64(vdupq_n_f64(-0.5),    peB, vzB);
        peA = vfmaq_f64(v1,                   peA, vzA); peB = vfmaq_f64(v1,                   peB, vzB);
        float64x2_t E_tayA = vnegq_f64(vmulq_f64(vuA, peA));
        float64x2_t E_tayB = vnegq_f64(vmulq_f64(vuB, peB));

        float64x2_t pdA = vdupq_n_f64(-1.0/110.0), pdB = pdA;
        pdA = vfmaq_f64(vdupq_n_f64(1.0/90.0), pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(1.0/90.0), pdB, vzB);
        pdA = vfmaq_f64(vdupq_n_f64(-1.0/72.0),pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(-1.0/72.0),pdB, vzB);
        pdA = vfmaq_f64(vdupq_n_f64(1.0/56.0), pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(1.0/56.0), pdB, vzB);
        pdA = vfmaq_f64(vdupq_n_f64(-1.0/42.0),pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(-1.0/42.0),pdB, vzB);
        pdA = vfmaq_f64(vdupq_n_f64(1.0/30.0), pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(1.0/30.0), pdB, vzB);
        pdA = vfmaq_f64(vdupq_n_f64(-1.0/20.0),pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(-1.0/20.0),pdB, vzB);
        pdA = vfmaq_f64(vdupq_n_f64(1.0/12.0), pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(1.0/12.0), pdB, vzB);
        pdA = vfmaq_f64(vdupq_n_f64(-1.0/6.0), pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(-1.0/6.0), pdB, vzB);
        pdA = vfmaq_f64(vdupq_n_f64(0.5),      pdA, vzA); pdB = vfmaq_f64(vdupq_n_f64(0.5),      pdB, vzB);
        float64x2_t dE_tayA = vmulq_f64(vdivq_f64(vmulq_f64(vuA, vuA), v1pzA), pdA);
        float64x2_t dE_tayB = vmulq_f64(vdivq_f64(vmulq_f64(vuB, vuB), v1pzB), pdB);

        float64x2_t ln1zA, ln1zB;
        neon_ln_ge1_4d(v1pzA, v1pzB, &ln1zA, &ln1zB);
        float64x2_t E_logA = vnegq_f64(vdivq_f64(ln1zA, b_safe));
        float64x2_t E_logB = vnegq_f64(vdivq_f64(ln1zB, b_safe));
        float64x2_t dE_logA = vdivq_f64(vsubq_f64(vmulq_f64(v1pzA, ln1zA), vzA), vmulq_f64(b_safe2, v1pzA));
        float64x2_t dE_logB = vdivq_f64(vsubq_f64(vmulq_f64(v1pzB, ln1zB), vzB), vmulq_f64(b_safe2, v1pzB));

        uint64x2_t maskA = vcgtq_f64(vzA, vdupq_n_f64(0.05));
        uint64x2_t maskB = vcgtq_f64(vzB, vdupq_n_f64(0.05));
        float64x2_t vEA  = vbslq_f64(maskA, E_logA, E_tayA);
        float64x2_t vEB  = vbslq_f64(maskB, E_logB, E_tayB);
        float64x2_t vdEA = vbslq_f64(maskA, dE_logA, dE_tayA);
        float64x2_t vdEB = vbslq_f64(maskB, dE_logB, dE_tayB);

        float64x2_t vj0A, vj0B;
        neon_exp_4d(vEA, vEB, &vj0A, &vj0B);
        float64x2_t vqhA = vmulq_f64(vqi, vj0A), vqhB = vmulq_f64(vqi, vj0B);
        float64x2_t vqA = vld1q_f64(q + k), vqB = vld1q_f64(q + k + 2);
        float64x2_t vrA = vsubq_f64(vqhA, vqA), vrB = vsubq_f64(vqhB, vqB);
        float64x2_t vj1A = vnegq_f64(vdivq_f64(vmulq_f64(vqhA, vtA), v1pzA));
        float64x2_t vj1B = vnegq_f64(vdivq_f64(vmulq_f64(vqhB, vtB), v1pzB));
        float64x2_t vj2A = vmulq_f64(vqhA, vdEA), vj2B = vmulq_f64(vqhB, vdEB);

        vsse = vfmaq_f64(vfmaq_f64(vsse, vrA, vrA), vrB, vrB);
        vg0  = vfmaq_f64(vfmaq_f64(vg0,  vj0A, vrA), vj0B, vrB);
        vg1  = vfmaq_f64(vfmaq_f64(vg1,  vj1A, vrA), vj1B, vrB);
        vg2  = vfmaq_f64(vfmaq_f64(vg2,  vj2A, vrA), vj2B, vrB);
        vh00 = vfmaq_f64(vfmaq_f64(vh00, vj0A, vj0A), vj0B, vj0B);
        vh01 = vfmaq_f64(vfmaq_f64(vh01, vj0A, vj1A), vj0B, vj1B);
        vh02 = vfmaq_f64(vfmaq_f64(vh02, vj0A, vj2A), vj0B, vj2B);
        vh11 = vfmaq_f64(vfmaq_f64(vh11, vj1A, vj1A), vj1B, vj1B);
        vh12 = vfmaq_f64(vfmaq_f64(vh12, vj1A, vj2A), vj1B, vj2B);
        vh22 = vfmaq_f64(vfmaq_f64(vh22, vj2A, vj2A), vj2B, vj2B);
    }
    if (k + 2 <= n_obs) {
        float64x2_t vqh, vj0, vj1, vj2;
        eval_arps_vec2(vld1q_f64(t + k), vqi, vDi, vb, &vqh, &vj0, &vj1, &vj2);
        float64x2_t vr = vsubq_f64(vqh, vld1q_f64(q + k));
        vsse = vfmaq_f64(vsse, vr, vr);
        vg0  = vfmaq_f64(vg0,  vj0, vr); vg1 = vfmaq_f64(vg1, vj1, vr); vg2 = vfmaq_f64(vg2, vj2, vr);
        vh00 = vfmaq_f64(vh00, vj0, vj0); vh01 = vfmaq_f64(vh01, vj0, vj1); vh02 = vfmaq_f64(vh02, vj0, vj2);
        vh11 = vfmaq_f64(vh11, vj1, vj1); vh12 = vfmaq_f64(vh12, vj1, vj2); vh22 = vfmaq_f64(vh22, vj2, vj2);
        k += 2;
    }
    if (k < n_obs) {
        const double mask10_arr[2] = {1.0, 0.0};
        float64x2_t vmask = vld1q_f64(mask10_arr);
        float64x2_t vqh, vj0, vj1, vj2;
        eval_arps_vec2(vdupq_n_f64(t[k]), vqi, vDi, vb, &vqh, &vj0, &vj1, &vj2);
        float64x2_t vr = vmulq_f64(vsubq_f64(vqh, vdupq_n_f64(q[k])), vmask);
        vj0 = vmulq_f64(vj0, vmask); vj1 = vmulq_f64(vj1, vmask); vj2 = vmulq_f64(vj2, vmask);
        vsse = vfmaq_f64(vsse, vr, vr);
        vg0  = vfmaq_f64(vg0,  vj0, vr); vg1 = vfmaq_f64(vg1, vj1, vr); vg2 = vfmaq_f64(vg2, vj2, vr);
        vh00 = vfmaq_f64(vh00, vj0, vj0); vh01 = vfmaq_f64(vh01, vj0, vj1); vh02 = vfmaq_f64(vh02, vj0, vj2);
        vh11 = vfmaq_f64(vh11, vj1, vj1); vh12 = vfmaq_f64(vh12, vj1, vj2); vh22 = vfmaq_f64(vh22, vj2, vj2);
    }
    out[0] = vaddvq_f64(vsse); out[1] = vaddvq_f64(vg0); out[2] = vaddvq_f64(vg1); out[3] = vaddvq_f64(vg2);
    out[4] = vaddvq_f64(vh00); out[5] = vaddvq_f64(vh01); out[6] = vaddvq_f64(vh02);
    out[7] = vaddvq_f64(vh11); out[8] = vaddvq_f64(vh12); out[9] = vaddvq_f64(vh22);
}

static double eval_sse_only(
    const double *restrict t, const double *restrict q, uint32_t n_obs,
    double qi, double Di, double b
) {
    const float64x2_t vqi = vdupq_n_f64(qi), vDi = vdupq_n_f64(Di), vb = vdupq_n_f64(b);
    const float64x2_t v1 = vdupq_n_f64(1.0);
    const float64x2_t b_safe = vmaxnmq_f64(vb, vdupq_n_f64(1e-6));
    float64x2_t vsseA = vdupq_n_f64(0.0), vsseB = vsseA, vsseC = vsseA;
    uint32_t k = 0;

    
    for (; k + 6 <= n_obs; k += 6) {
        float64x2_t vtA = vld1q_f64(t + k), vtB = vld1q_f64(t + k + 2), vtC = vld1q_f64(t + k + 4);
        float64x2_t vuA = vmulq_f64(vDi, vtA), vuB = vmulq_f64(vDi, vtB), vuC = vmulq_f64(vDi, vtC);
        float64x2_t vzA = vmulq_f64(vb, vuA),  vzB = vmulq_f64(vb, vuB),  vzC = vmulq_f64(vb, vuC);

        float64x2_t peA = vdupq_n_f64(-0.1), peB = peA, peC = peA;
        peA = vfmaq_f64(vdupq_n_f64(1.0/9.0), peA, vzA); peB = vfmaq_f64(vdupq_n_f64(1.0/9.0), peB, vzB); peC = vfmaq_f64(vdupq_n_f64(1.0/9.0), peC, vzC);
        peA = vfmaq_f64(vdupq_n_f64(-0.125),  peA, vzA); peB = vfmaq_f64(vdupq_n_f64(-0.125),  peB, vzB); peC = vfmaq_f64(vdupq_n_f64(-0.125),  peC, vzC);
        peA = vfmaq_f64(vdupq_n_f64(1.0/7.0), peA, vzA); peB = vfmaq_f64(vdupq_n_f64(1.0/7.0), peB, vzB); peC = vfmaq_f64(vdupq_n_f64(1.0/7.0), peC, vzC);
        peA = vfmaq_f64(vdupq_n_f64(-1.0/6.0),peA, vzA); peB = vfmaq_f64(vdupq_n_f64(-1.0/6.0),peB, vzB); peC = vfmaq_f64(vdupq_n_f64(-1.0/6.0),peC, vzC);
        peA = vfmaq_f64(vdupq_n_f64(0.2),     peA, vzA); peB = vfmaq_f64(vdupq_n_f64(0.2),     peB, vzB); peC = vfmaq_f64(vdupq_n_f64(0.2),     peC, vzC);
        peA = vfmaq_f64(vdupq_n_f64(-0.25),   peA, vzA); peB = vfmaq_f64(vdupq_n_f64(-0.25),   peB, vzB); peC = vfmaq_f64(vdupq_n_f64(-0.25),   peC, vzC);
        peA = vfmaq_f64(vdupq_n_f64(1.0/3.0), peA, vzA); peB = vfmaq_f64(vdupq_n_f64(1.0/3.0), peB, vzB); peC = vfmaq_f64(vdupq_n_f64(1.0/3.0), peC, vzC);
        peA = vfmaq_f64(vdupq_n_f64(-0.5),    peA, vzA); peB = vfmaq_f64(vdupq_n_f64(-0.5),    peB, vzB); peC = vfmaq_f64(vdupq_n_f64(-0.5),    peC, vzC);
        peA = vfmaq_f64(v1,                   peA, vzA); peB = vfmaq_f64(v1,                   peB, vzB); peC = vfmaq_f64(v1,                   peC, vzC);
        float64x2_t E_tayA = vnegq_f64(vmulq_f64(vuA, peA));
        float64x2_t E_tayB = vnegq_f64(vmulq_f64(vuB, peB));
        float64x2_t E_tayC = vnegq_f64(vmulq_f64(vuC, peC));

        float64x2_t lnA, lnB, lnC;
        neon_ln_ge1_6d(vaddq_f64(v1, vzA), vaddq_f64(v1, vzB), vaddq_f64(v1, vzC), &lnA, &lnB, &lnC);
        float64x2_t E_logA = vnegq_f64(vdivq_f64(lnA, b_safe));
        float64x2_t E_logB = vnegq_f64(vdivq_f64(lnB, b_safe));
        float64x2_t E_logC = vnegq_f64(vdivq_f64(lnC, b_safe));

        float64x2_t zth = vdupq_n_f64(0.05);
        float64x2_t vEA = vbslq_f64(vcgtq_f64(vzA, zth), E_logA, E_tayA);
        float64x2_t vEB = vbslq_f64(vcgtq_f64(vzB, zth), E_logB, E_tayB);
        float64x2_t vEC = vbslq_f64(vcgtq_f64(vzC, zth), E_logC, E_tayC);

        float64x2_t vgA, vgB, vgC;
        neon_exp_6d(vEA, vEB, vEC, &vgA, &vgB, &vgC);

        float64x2_t vrA = vsubq_f64(vmulq_f64(vqi, vgA), vld1q_f64(q + k));
        float64x2_t vrB = vsubq_f64(vmulq_f64(vqi, vgB), vld1q_f64(q + k + 2));
        float64x2_t vrC = vsubq_f64(vmulq_f64(vqi, vgC), vld1q_f64(q + k + 4));

        vsseA = vfmaq_f64(vsseA, vrA, vrA);
        vsseB = vfmaq_f64(vsseB, vrB, vrB);
        vsseC = vfmaq_f64(vsseC, vrC, vrC);
    }
    while (k + 2 <= n_obs) {
        float64x2_t vt = vld1q_f64(t + k), vq = vld1q_f64(q + k);
        float64x2_t vu = vmulq_f64(vDi, vt), vz = vmulq_f64(vb, vu);
        float64x2_t pe = vdupq_n_f64(-0.1);
        pe = vfmaq_f64(vdupq_n_f64(1.0/9.0), pe, vz); pe = vfmaq_f64(vdupq_n_f64(-0.125), pe, vz);
        pe = vfmaq_f64(vdupq_n_f64(1.0/7.0), pe, vz); pe = vfmaq_f64(vdupq_n_f64(-1.0/6.0), pe, vz);
        pe = vfmaq_f64(vdupq_n_f64(0.2), pe, vz);     pe = vfmaq_f64(vdupq_n_f64(-0.25), pe, vz);
        pe = vfmaq_f64(vdupq_n_f64(1.0/3.0), pe, vz); pe = vfmaq_f64(vdupq_n_f64(-0.5), pe, vz);
        pe = vfmaq_f64(v1, pe, vz);
        float64x2_t E_tay = vnegq_f64(vmulq_f64(vu, pe));
        float64x2_t E_log = vnegq_f64(vdivq_f64(neon_ln_ge1_2d(vaddq_f64(v1, vz)), b_safe));
        float64x2_t vE = vbslq_f64(vcgtq_f64(vz, vdupq_n_f64(0.05)), E_log, E_tay);
        float64x2_t vr = vsubq_f64(vmulq_f64(vqi, neon_exp_2d(vE)), vq);
        vsseA = vfmaq_f64(vsseA, vr, vr);
        k += 2;
    }
    if (k < n_obs) {
        const double mask10_arr[2] = {1.0, 0.0};
        float64x2_t vmask = vld1q_f64(mask10_arr);
        float64x2_t vt = vdupq_n_f64(t[k]), vq = vdupq_n_f64(q[k]);
        float64x2_t vu = vmulq_f64(vDi, vt), vz = vmulq_f64(vb, vu);
        float64x2_t pe = vdupq_n_f64(-0.1);
        pe = vfmaq_f64(vdupq_n_f64(1.0/9.0), pe, vz); pe = vfmaq_f64(vdupq_n_f64(-0.125), pe, vz);
        pe = vfmaq_f64(vdupq_n_f64(1.0/7.0), pe, vz); pe = vfmaq_f64(vdupq_n_f64(-1.0/6.0), pe, vz);
        pe = vfmaq_f64(vdupq_n_f64(0.2), pe, vz);     pe = vfmaq_f64(vdupq_n_f64(-0.25), pe, vz);
        pe = vfmaq_f64(vdupq_n_f64(1.0/3.0), pe, vz); pe = vfmaq_f64(vdupq_n_f64(-0.5), pe, vz);
        pe = vfmaq_f64(v1, pe, vz);
        float64x2_t E_tay = vnegq_f64(vmulq_f64(vu, pe));
        float64x2_t E_log = vnegq_f64(vdivq_f64(neon_ln_ge1_2d(vaddq_f64(v1, vz)), b_safe));
        float64x2_t vE = vbslq_f64(vcgtq_f64(vz, vdupq_n_f64(0.05)), E_log, E_tay);
        float64x2_t vr = vmulq_f64(vsubq_f64(vmulq_f64(vqi, neon_exp_2d(vE)), vq), vmask);
        vsseA = vfmaq_f64(vsseA, vr, vr);
    }
    return vaddvq_f64(vaddq_f64(vaddq_f64(vsseA, vsseB), vsseC));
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
    const double *restrict t, const double *restrict q, uint32_t n_obs,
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
        uint32_t i = 0;
        for (; i + 1 < hdr.n_wells; i += 2) vst1q_f64(y + i, neon_exp_2d(vld1q_f64(x + i)));
        if (i < hdr.n_wells) y[i] = scalar_exp(x[i]);
    } else if (hdr.mode == 3) {
        const double *x = (const double *)(in_ptr + 64);
        double *y = (double *)(out_ptr + 64);
        uint32_t i = 0;
        for (; i + 1 < hdr.n_wells; i += 2) vst1q_f64(y + i, neon_ln_2d(vld1q_f64(x + i)));
        if (i < hdr.n_wells) y[i] = scalar_ln(x[i]);
    } else if (hdr.mode == 1) {
        const WellDesc1 *descs = (const WellDesc1 *)(in_ptr + 64);
        const double *t_all = (const double *)(in_ptr + 64 + (size_t)hdr.n_wells * 40);
        const double *q_all = t_all + hdr.total_obs;
        double *out_obs = (double *)(out_ptr + 64);
        double *out_eur = (double *)(out_ptr + 64 + (size_t)hdr.total_obs * 40);
        for (uint32_t w = 0; w < hdr.n_wells; ++w) {
            uint32_t off = descs[w].obs_off, n = descs[w].n_obs;
            float64x2_t vqi = vdupq_n_f64(descs[w].qi);
            float64x2_t vDi = vdupq_n_f64(descs[w].Di);
            float64x2_t vb = vdupq_n_f64(descs[w].b);
            for (uint32_t k = 0; k < n; k += 2) {
                float64x2_t vt = (k + 1 < n) ? vld1q_f64(t_all + off + k) : vdupq_n_f64(t_all[off + k]);
                float64x2_t vq = (k + 1 < n) ? vld1q_f64(q_all + off + k) : vdupq_n_f64(q_all[off + k]);
                float64x2_t vqh, vj0, vj1, vj2;
                eval_arps_vec2(vt, vqi, vDi, vb, &vqh, &vj0, &vj1, &vj2);
                float64x2_t vr = vsubq_f64(vqh, vq);
                double *d0 = out_obs + (size_t)(off + k) * 5;
                d0[0] = vgetq_lane_f64(vqh, 0); d0[1] = vgetq_lane_f64(vr, 0);
                d0[2] = vgetq_lane_f64(vj0, 0); d0[3] = vgetq_lane_f64(vj1, 0); d0[4] = vgetq_lane_f64(vj2, 0);
                if (k + 1 < n) {
                    double *d1 = d0 + 5;
                    d1[0] = vgetq_lane_f64(vqh, 1); d1[1] = vgetq_lane_f64(vr, 1);
                    d1[2] = vgetq_lane_f64(vj0, 1); d1[3] = vgetq_lane_f64(vj1, 1); d1[4] = vgetq_lane_f64(vj2, 1);
                }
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

                lm_solve(tw, qw, n, 1, hdr.max_iter, q0, D_est, 0.0, q0, hdr.b_max, hdr.tol,
                         &q2, &D2, &b2, &s2, &it2, &cv2);
                total_iters += it2;
                rec[12] = q2; rec[13] = D2; rec[14] = sqrt(s2 / N);
                double eh, ei, ts;
                compute_eur(q2, D2, 0.0, hdr.d_min, hdr.horizon_yr, scale_days, &eh, &ei, &ts);
                rec[15] = eh;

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
