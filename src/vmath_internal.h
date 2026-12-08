#pragma once

#include "keel/atomic.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath.h"

#if defined(KEEL_VMATH_WITH_THREADS)
#include "keel/thread_pool.h"
#endif

#if defined(_MSC_VER)
#define KEEL_VMATH_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define KEEL_VMATH_NOINLINE __attribute__((noinline))
#else
#define KEEL_VMATH_NOINLINE
#endif

namespace keel::vmath::detail {

inline constexpr usize kTranscendentalThreshold = 4 * 1024;
inline constexpr usize kElementwiseThreshold = 16 * 1024;
#if defined(__EMSCRIPTEN__)
inline constexpr usize kCheapThreshold = 4 * 1024 * 1024;
inline constexpr usize kSimdInlineThreshold = 0;
#else
inline constexpr usize kCheapThreshold = 256 * 1024;
inline constexpr usize kSimdInlineThreshold = 256 * 1024;
#endif
inline constexpr u32 kCheapMaxWorkers = 6;

template <typename F>
inline void parallel_run(usize n, usize threshold, F&& fn, u32 max_workers = 0) noexcept {
    if (n == 0) return;
#if defined(KEEL_VMATH_WITH_THREADS)
    keel::parallel_for(n, threshold, keel::forward<F>(fn), max_workers);
#else
    (void)threshold;
    (void)max_workers;
    fn(as<usize>(0), n);
#endif
}

template <RealScalar T>
[[nodiscard]] inline T sign_scalar(T v) noexcept {
    if (keel::is_nan(v)) return v;
    if (v > as<T>(0)) return as<T>(1);
    if (v < as<T>(0)) return as<T>(-1);
    return as<T>(0);
}

// MATLAB mod(a, m): sign matches m, mod(a, 0) == a (for finite a), mod(±Inf, m) == NaN.
template <RealScalar T>
[[nodiscard]] inline T mod_scalar_op(T a, T m) noexcept {
    if (keel::is_nan(a) || keel::is_nan(m)) return keel::Limits<T>::quiet_nan();
    if (keel::is_inf(a)) return keel::Limits<T>::quiet_nan();
    if (m == as<T>(0)) return a;
    if (keel::is_inf(m)) {
        if (a == as<T>(0)) return as<T>(0);
        return ((a > as<T>(0)) == (m > as<T>(0))) ? a : keel::Limits<T>::quiet_nan();
    }
    if (a == as<T>(0)) return keel::copysign(as<T>(0), m);
    T r = keel::fmod(a, m);
    if (r == as<T>(0)) return keel::copysign(as<T>(0), m);
    if ((r < as<T>(0)) != (m < as<T>(0))) {
        r += m;
    }
    return r;
}

// MATLAB rem(a, m): sign matches a, rem(a, 0) == NaN.
template <RealScalar T>
[[nodiscard]] inline T rem_scalar_op(T a, T m) noexcept {
    if (keel::is_nan(a) || keel::is_nan(m) || keel::is_inf(a) || m == as<T>(0)) {
        return keel::Limits<T>::quiet_nan();
    }
    if (keel::is_inf(m)) return a;
    return keel::fmod(a, m);
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> csin_scalar(Complex<T> z) noexcept {
    T sr{};
    T cr{};
    keel::sincos(z.re, sr, cr);
    return {sr * keel::cosh(z.im), cr * keel::sinh(z.im)};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> ccos_scalar(Complex<T> z) noexcept {
    T sr{};
    T cr{};
    keel::sincos(z.re, sr, cr);
    return {cr * keel::cosh(z.im), -sr * keel::sinh(z.im)};
}

template <RealScalar T>
[[nodiscard]] inline T exp10_scalar(T x) noexcept {
    if (keel::is_nan(x)) return x;
    if constexpr (IsSame<T, f32>) {
        if (x > 38.5318394f) return keel::Limits<f32>::infinity();
        if (x < -46.0f) return 0.0f;
        return as<f32>(keel::exp(as<f64>(x) * kLn10));
    } else {
        if (x > 308.25471555991675) return keel::Limits<f64>::infinity();
        if (x < -324.0) return 0.0;
        const f64 qd = keel::round(x * 3.32192809488736218171);
        const f64 r = (x - qd * 0.30102999566361177) - qd * 3.694239077158931e-13;
        f64 p = 0.00024166672554424694;
        p = p * r + 0.0011544997789984348;
        p = p * r + 0.00501392883377544;
        p = p * r + 0.019597694626478524;
        p = p * r + 0.06808936507443707;
        p = p * r + 0.2069958486968681;
        p = p * r + 0.5393829291955814;
        p = p * r + 1.171255148912267;
        p = p * r + 2.034678592293476;
        p = p * r + 2.650949055239199;
        p = p * r + 2.302585092994046;
        p = p * r + 1.0;
        return keel::ldexp(p, as<i32>(qd));
    }
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> cexp10_scalar(Complex<T> z) noexcept {
    if (z.im == as<T>(0)) {
        return {exp10_scalar(z.re), as<T>(0)};
    }
    const T er = exp10_scalar(z.re);
    if constexpr (IsSame<T, f32>) {
        f64 sd = 0.0;
        f64 cd = 0.0;
        keel::sincos(as<f64>(z.im) * kLn10, sd, cd);
        return {er * as<f32>(cd), er * as<f32>(sd)};
    } else {
        f64 si = 0.0;
        f64 ci = 0.0;
        keel::sincos(z.im * kLn10, si, ci);
        return {er * ci, er * si};
    }
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> cexp_scalar(Complex<T> z) noexcept {
    if (z.im == as<T>(0)) {
        return {keel::exp(z.re), as<T>(0)};
    }
    const T er = keel::exp(z.re);
    T si{};
    T ci{};
    keel::sincos(z.im, si, ci);
    return {er * ci, er * si};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> csinh_scalar(Complex<T> z) noexcept {
    T si{};
    T ci{};
    keel::sincos(z.im, si, ci);
    return {keel::sinh(z.re) * ci, keel::cosh(z.re) * si};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> ccosh_scalar(Complex<T> z) noexcept {
    T si{};
    T ci{};
    keel::sincos(z.im, si, ci);
    return {keel::cosh(z.re) * ci, keel::sinh(z.re) * si};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> cexpm1_scalar(Complex<T> z) noexcept {
    if (z.im == as<T>(0)) {
        return {keel::expm1(z.re), z.im};
    }
    const T er = keel::exp(z.re);
    if (!keel::is_finite(er) || !keel::is_finite(z.im)) {
        const Complex<T> ez = cexp_scalar(z);
        return {ez.re - as<T>(1), ez.im};
    }
    T si{};
    T ci{};
    keel::sincos(z.im, si, ci);
    const T sh = keel::sin(as<T>(0.5) * z.im);
    return {keel::expm1(z.re) - as<T>(2) * er * sh * sh, er * si};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> clog2_scalar(Complex<T> z) noexcept {
    constexpr T kInvLn2 = as<T>(1) / ln2<T>;
    return {keel::log2(keel::hypot(z.re, z.im)), keel::atan2(z.im, z.re) * kInvLn2};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> clog1p_scalar(Complex<T> z) noexcept {
    const T ax = keel::abs(z.re);
    const T ay = keel::abs(z.im);
    const T im = keel::atan2(z.im, as<T>(1) + z.re);
    if (ax < as<T>(0.5) && ay < as<T>(0.5)) {
        return {as<T>(0.5) * keel::log1p(as<T>(2) * z.re + (z.re * z.re + z.im * z.im)), im};
    }
    return {keel::log(keel::hypot(as<T>(1) + z.re, z.im)), im};
}

template <RealScalar T>
[[nodiscard]] inline bool in_domain_unit(T v) noexcept {
    return !(v < as<T>(-1) || v > as<T>(1));
}

template <RealScalar T>
[[nodiscard]] inline bool in_domain_ge_one(T v) noexcept {
    return !(v < as<T>(1));
}

template <RealScalar T>
[[nodiscard]] inline bool in_domain_nonneg(T v) noexcept {
    return !(v < as<T>(0));
}

template <RealScalar T>
[[nodiscard]] inline bool in_domain_ge_neg_one(T v) noexcept {
    return !(v < as<T>(-1));
}

// asec/acsc real domain: |v| >= 1 or v == 0 (±Inf). Open (-1, 1) \ {0} is complex in MATLAB;
// for asec, 0 -> acos(Inf) -> complex too (|v| < 1).
template <RealScalar T>
[[nodiscard]] inline bool in_domain_asec(T v) noexcept {
    return !(v > as<T>(-1) && v < as<T>(1));
}

template <RealScalar T>
[[nodiscard]] inline bool in_domain_acsc(T v) noexcept {
    return !(v > as<T>(-1) && v < as<T>(1) && v != as<T>(0));
}

// asech real domain in MATLAB: (0, 1] union {0 -> +Inf}. Wait: asech(0) = +Inf in MATLAB,
// while v < 0 or v > 1 is complex! Note in old trig_recip_highway.cpp:515 `v <= 0 || v > 1`:
// actually 1/0 = +Inf and acosh(+Inf) = +Inf (real!), whereas v < 0 -> acosh(neg) = complex!
template <RealScalar T>
[[nodiscard]] inline bool in_domain_asech(T v) noexcept {
    return !(v < as<T>(0) || v > as<T>(1));
}

// acoth real domain in MATLAB: |v| >= 1 (at ±1 -> ±Inf real; (-1, 1) -> complex, except 0 -> ±i*pi/2).
template <RealScalar T>
[[nodiscard]] inline bool in_domain_acoth(T v) noexcept {
    return !(v > as<T>(-1) && v < as<T>(1));
}

template <RealScalar T>
[[nodiscard]] inline T eval_unary_op_scalar(UnaryOp op, T v) noexcept {
    switch (op) {
        case UnaryOp::Sin:   return keel::sin(v);
        case UnaryOp::Cos:   return keel::cos(v);
        case UnaryOp::Tan:   return keel::tan(v);
        case UnaryOp::Asin:  return keel::asin(v);
        case UnaryOp::Acos:  return keel::acos(v);
        case UnaryOp::Atan:  return keel::atan(v);
        case UnaryOp::Sinh:  return keel::sinh(v);
        case UnaryOp::Cosh:  return keel::cosh(v);
        case UnaryOp::Tanh:  return keel::tanh(v);
        case UnaryOp::Asinh: return keel::asinh(v);
        case UnaryOp::Acosh: return keel::acosh(v);
        case UnaryOp::Atanh: return keel::atanh(v);
        case UnaryOp::Exp:   return keel::exp(v);
        case UnaryOp::Expm1: return keel::expm1(v);
        case UnaryOp::Log:   return keel::log(v);
        case UnaryOp::Log2:  return keel::log2(v);
        case UnaryOp::Log10: return keel::log10(v);
        case UnaryOp::Log1p: return keel::log1p(v);
        case UnaryOp::Sqrt:  return keel::sqrt(v);
        case UnaryOp::Abs:   return keel::abs(v);
        case UnaryOp::Floor: return keel::floor(v);
        case UnaryOp::Ceil:  return keel::ceil(v);
        case UnaryOp::Trunc: return keel::trunc(v);
        case UnaryOp::Round: return keel::round(v);
        case UnaryOp::Exp10: return exp10_scalar(v);
    }
    return v;
}

template <RealScalar T>
[[nodiscard]] inline bool check_unary_op_domain_scalar(UnaryOp op, T v) noexcept {
    switch (op) {
        case UnaryOp::Asin:
        case UnaryOp::Acos:
        case UnaryOp::Atanh:
            return in_domain_unit(v);
        case UnaryOp::Acosh:
            return in_domain_ge_one(v);
        case UnaryOp::Log:
        case UnaryOp::Log2:
        case UnaryOp::Log10:
        case UnaryOp::Sqrt:
            return in_domain_nonneg(v);
        case UnaryOp::Log1p:
            return in_domain_ge_neg_one(v);
        default:
            return true;
    }
}

// ── Fast Branchless DSP Minimax Scalar Helpers (~17-20 bits accuracy) ────────

template <RealScalar T>
[[nodiscard]] inline T fast_sin_poly_halfpi(T u) noexcept {
    const T u2 = u * u;
    T p = as<T>(-0.00018522539324609225);
    p = keel::fma(p, u2, as<T>(0.008313191414376381));
    p = keel::fma(p, u2, as<T>(-0.16665676500413837));
    p = keel::fma(p, u2, as<T>(0.9999992370615312));
    return u * p;
}

template <RealScalar T>
[[nodiscard]] inline T fast_reduce_mod_tau(T x) noexcept {
    if constexpr (IsSame<T, f32>) {
        constexpr f32 kInvTau = 0.15915493667125702f;
        constexpr f32 kTauHi = 6.28125f;
        constexpr f32 kTauLo = 0.0019353071693331003f;
        const f32 q = keel::round(x * kInvTau);
        return keel::fma(-q, kTauLo, keel::fma(-q, kTauHi, x));
    } else {
        constexpr f64 kInvTau = 0.15915494309189535;
        constexpr f64 kTauHi = 6.283185307169333;
        constexpr f64 kTauLo = 1.0253376606378076e-11;
        const f64 q = keel::round(x * kInvTau);
        return keel::fma(-q, kTauLo, keel::fma(-q, kTauHi, x));
    }
}

template <RealScalar T>
[[nodiscard]] inline T fast_sin_scalar(T x) noexcept {
    if (!keel::is_finite(x)) return keel::Limits<T>::quiet_nan();
    constexpr T half_p = pi<T> * as<T>(0.5);
    const T xr = fast_reduce_mod_tau(x);
    const T ax = keel::abs(xr);
    const T u = keel::copysign(half_p - keel::abs(ax - half_p), xr);
    return fast_sin_poly_halfpi(u);
}

template <RealScalar T>
[[nodiscard]] inline T fast_cos_scalar(T x) noexcept {
    if (!keel::is_finite(x)) return keel::Limits<T>::quiet_nan();
    constexpr T half_p = pi<T> * as<T>(0.5);
    const T xr = fast_reduce_mod_tau(x);
    const T u = half_p - keel::abs(xr);
    return fast_sin_poly_halfpi(u);
}

template <RealScalar T>
inline void fast_sincos_scalar(T x, T& out_s, T& out_c) noexcept {
    if (!keel::is_finite(x)) {
        out_s = keel::Limits<T>::quiet_nan();
        out_c = keel::Limits<T>::quiet_nan();
        return;
    }
    constexpr T half_p = pi<T> * as<T>(0.5);
    const T xr = fast_reduce_mod_tau(x);
    const T ax = keel::abs(xr);
    const T us = keel::copysign(half_p - keel::abs(ax - half_p), xr);
    const T uc = half_p - ax;
    out_s = fast_sin_poly_halfpi(us);
    out_c = fast_sin_poly_halfpi(uc);
}

template <RealScalar T>
[[nodiscard]] inline T fast_exp2_scalar(T x) noexcept {
    if (keel::is_nan(x)) return x;
    if constexpr (IsSame<T, f32>) {
        const f32 xc = keel::min(keel::max(x, -127.0f), 128.0f);
        const f32 qf = keel::floor(xc);
        const f32 f = xc - qf;
        f32 p = 0.013697663659301125f;
        p = keel::fma(p, f, 0.051927431529981624f);
        p = keel::fma(p, f, 0.24128369180887058f);
        p = keel::fma(p, f, 0.6930912130018467f);
        p = keel::fma(p, f, 1.0f);
        const u32 pow2_bits = as<u32>(as<i32>(qf) + 127) << 23u;
        return p * keel::bit_cast<f32>(pow2_bits);
    } else {
        const f64 xc = keel::min(keel::max(x, -1023.0), 1024.0);
        const f64 qf = keel::floor(xc);
        const f64 f = xc - qf;
        f64 p = 0.013697663659301125;
        p = keel::fma(p, f, 0.051927431529981624);
        p = keel::fma(p, f, 0.24128369180887058);
        p = keel::fma(p, f, 0.6930912130018467);
        p = keel::fma(p, f, 1.0);
        const u64 pow2_bits = as<u64>(as<i64>(qf) + i64{1023}) << 52u;
        return p * keel::bit_cast<f64>(pow2_bits);
    }
}

template <RealScalar T>
[[nodiscard]] inline T fast_log2_scalar(T x) noexcept {
    if (keel::is_nan(x)) return x;
    if (x < as<T>(0)) return keel::Limits<T>::quiet_nan();
    if (x == as<T>(0)) return -keel::Limits<T>::infinity();
    if (keel::is_inf(x)) return x;
    if constexpr (IsSame<T, f32>) {
        const i32 bits = keel::bit_cast<i32>(x);
        const i32 exp_bits = (bits - i32{0x3f3504f3}) & as<i32>(0xff800000u);
        const f32 e = as<f32>(exp_bits >> 23);
        const f32 m = keel::bit_cast<f32>(bits - exp_bits);
        const f32 t = m - 1.0f;
        f32 p = -0.20228926373036127f;
        p = keel::fma(p, t, 0.3168981871569371f);
        p = keel::fma(p, t, -0.36692577095740264f);
        p = keel::fma(p, t, 0.47992557347073744f);
        p = keel::fma(p, t, -0.7211957523938712f);
        p = keel::fma(p, t, 1.442700440013496f);
        return keel::fma(t, p, e);
    } else {
        const i64 bits = keel::bit_cast<i64>(x);
        const i64 exp_bits = (bits - i64{0x3fe6a09e667f3bcdLL}) & as<i64>(0xfff0000000000000ULL);
        const f64 e = as<f64>(exp_bits >> 52);
        const f64 m = keel::bit_cast<f64>(bits - exp_bits);
        const f64 t = m - 1.0;
        f64 p = -0.20228926373036127;
        p = keel::fma(p, t, 0.3168981871569371);
        p = keel::fma(p, t, -0.36692577095740264);
        p = keel::fma(p, t, 0.47992557347073744);
        p = keel::fma(p, t, -0.7211957523938712);
        p = keel::fma(p, t, 1.442700440013496);
        return keel::fma(t, p, e);
    }
}

// Binary carry-cascade accumulator providing exact binary-tree O(eps * log N)
// pairwise summation accuracy with O(1) amortized overhead and zero recursion.
template <typename T>
struct PairwiseCascade {
    T carry[64]{};
    u64 count = 0;

    inline void push(T block_sum) noexcept {
        T cur = block_sum;
        u32 lvl = 0;
        for (u64 b = count; (b & u64{1}) != u64{0}; b >>= 1u, ++lvl) {
            cur = cur + carry[lvl];
        }
        carry[lvl] = cur;
        ++count;
    }

    [[nodiscard]] inline T finish(T tail_sum, bool has_tail) const noexcept {
        if (count == 0) {
            return tail_sum;
        }
        T total{};
        bool init = has_tail;
        if (has_tail) {
            total = tail_sum;
        }
        u64 b = count;
        for (u32 lvl = 0; b != u64{0}; b >>= 1u, ++lvl) {
            if ((b & u64{1}) != u64{0}) {
                if (!init) {
                    total = carry[lvl];
                    init = true;
                } else {
                    total = total + carry[lvl];
                }
            }
        }
        return total;
    }
};

} // namespace keel::vmath::detail
