#pragma once

#include "keel/atomic.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath.h"

#if defined(KEEL_VMATH_WITH_THREADS)
#include "keel/thread_pool.h"
#endif

namespace keel::vmath::detail {

inline constexpr usize kTranscendentalThreshold = 4 * 1024;
#if defined(__EMSCRIPTEN__)
inline constexpr usize kCheapThreshold = 4 * 1024 * 1024;
#else
inline constexpr usize kCheapThreshold = 256 * 1024;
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
    T sr = as<T>(0), cr = as<T>(0);
    keel::sincos(z.re, sr, cr);
    return {sr * keel::cosh(z.im), cr * keel::sinh(z.im)};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> ccos_scalar(Complex<T> z) noexcept {
    T sr = as<T>(0), cr = as<T>(0);
    keel::sincos(z.re, sr, cr);
    return {cr * keel::cosh(z.im), -sr * keel::sinh(z.im)};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> cexp_scalar(Complex<T> z) noexcept {
    if (z.im == as<T>(0)) {
        return {keel::exp(z.re), as<T>(0)};
    }
    const T er = keel::exp(z.re);
    T si = as<T>(0), ci = as<T>(0);
    keel::sincos(z.im, si, ci);
    return {er * ci, er * si};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> csinh_scalar(Complex<T> z) noexcept {
    T si = as<T>(0), ci = as<T>(0);
    keel::sincos(z.im, si, ci);
    return {keel::sinh(z.re) * ci, keel::cosh(z.re) * si};
}

template <RealScalar T>
[[nodiscard]] inline Complex<T> ccosh_scalar(Complex<T> z) noexcept {
    T si = as<T>(0), ci = as<T>(0);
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
    T si = as<T>(0);
    T ci = as<T>(0);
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

} // namespace keel::vmath::detail
