#include "keel/algo.h"
#include "keel/bits.h"
#include "keel/vmath.h"
#include "vmath_internal.h"

namespace keel::vmath {

namespace {

template <RealScalar T, class Fn>
void run_unary(const T* in, T* out, usize n, usize thr, Fn fn, u32 max_w = 0u) noexcept {
    detail::parallel_run(n, thr, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            out[i] = fn(in[i]);
        }
    }, max_w);
}

template <RealScalar T, class Fn>
void run_binary(const T* a, const T* b, T* out, usize n, usize thr, Fn fn, u32 max_w = 0u) noexcept {
    detail::parallel_run(n, thr, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            out[i] = fn(a[i], b[i]);
        }
    }, max_w);
}

template <RealScalar T, class DomFn, class Fn>
bool run_try_unary(const T* in, T* out, usize n, DomFn dom, Fn fn) noexcept {
    if (n == 0) return true;
    Atomic<bool> aborted{false};
    detail::parallel_run(n, detail::kTranscendentalThreshold, [&](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            if ((i & 255u) == 0u && aborted.load(MemoryOrder::Relaxed)) return;
            const T v = in[i];
            if (!dom(v)) {
                aborted.store(true, MemoryOrder::Relaxed);
                return;
            }
            out[i] = fn(v);
        }
    });
    return !aborted.load(MemoryOrder::Relaxed);
}

template <RealScalar T, bool Divide>
void fused_portable_impl(UnaryOp op, const T* x, T p0, T p1, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            const T iv = Divide ? ((x[i] - p0) / p1) : (x[i] * p0 + p1);
            out[i] = detail::eval_unary_op_scalar(op, iv);
        }
    });
}

template <RealScalar T, bool Divide>
bool try_fused_portable_impl(UnaryOp op, const T* x, T p0, T p1, T* out, usize n) noexcept {
    if (n == 0) return true;
    Atomic<bool> aborted{false};
    detail::parallel_run(n, detail::kTranscendentalThreshold, [&](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            if ((i & 255u) == 0u && aborted.load(MemoryOrder::Relaxed)) return;
            const T iv = Divide ? ((x[i] - p0) / p1) : (x[i] * p0 + p1);
            if (!detail::check_unary_op_domain_scalar(op, iv)) {
                aborted.store(true, MemoryOrder::Relaxed);
                return;
            }
            out[i] = detail::eval_unary_op_scalar(op, iv);
        }
    });
    return !aborted.load(MemoryOrder::Relaxed);
}

} // namespace

// ── 1. Real Trigonometry ─────────────────────────────────────────────────────

template <RealScalar T>
void sin(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) {
        if constexpr (IsSame<T, f32>) return as<f32>(keel::sin(as<f64>(v)));
        else return keel::sin(v);
    });
}

template <RealScalar T>
void cos(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) {
        if constexpr (IsSame<T, f32>) return as<f32>(keel::cos(as<f64>(v)));
        else return keel::cos(v);
    });
}

template <RealScalar T>
void tan(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) {
        if constexpr (IsSame<T, f32>) return as<f32>(keel::tan(as<f64>(v)));
        else return keel::tan(v);
    });
}

template <RealScalar T>
void asin(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::asin(v); });
}

template <RealScalar T>
void acos(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::acos(v); });
}

template <RealScalar T>
void atan(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::atan(v); });
}

template <RealScalar T>
void atan2(const T* y, const T* x, T* out, usize n) noexcept {
    run_binary(y, x, out, n, detail::kTranscendentalThreshold, [](T a, T b) { return keel::atan2(a, b); });
}

template <RealScalar T>
void hypot(const T* a, const T* b, T* out, usize n) noexcept {
    run_binary(a, b, out, n, detail::kTranscendentalThreshold, [](T x, T y) { return keel::hypot(x, y); });
}

template <RealScalar T>
void sincos(const T* in, T* out_sin, T* out_cos, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) keel::sincos(in[i], out_sin[i], out_cos[i]);
    });
}

template <RealScalar T>
void sind(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::sind(v); });
}

template <RealScalar T>
void cosd(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::cosd(v); });
}

template <RealScalar T>
void tand(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::tand(v); });
}

template <RealScalar T>
void asind(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::asind(v); });
}

template <RealScalar T>
void acosd(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::acosd(v); });
}

template <RealScalar T>
void atand(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::atand(v); });
}

template <RealScalar T>
void atan2d(const T* y, const T* x, T* out, usize n) noexcept {
    run_binary(y, x, out, n, detail::kTranscendentalThreshold, [](T a, T b) { return keel::atan2d(a, b); });
}

template <RealScalar T>
void sinpi(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::sinpi(v); });
}

template <RealScalar T>
void cospi(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::cospi(v); });
}

template <RealScalar T>
void sec(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return as<T>(1) / keel::cos(v); });
}

template <RealScalar T>
void csc(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return as<T>(1) / keel::sin(v); });
}

template <RealScalar T>
void cot(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::cos(v) / keel::sin(v); });
}

template <RealScalar T>
void sech(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return as<T>(1) / keel::cosh(v); });
}

template <RealScalar T>
void csch(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return as<T>(1) / keel::sinh(v); });
}

template <RealScalar T>
void coth(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::cosh(v) / keel::sinh(v); });
}

template <RealScalar T>
void secd(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return as<T>(1) / keel::cosd(v); });
}

template <RealScalar T>
void cscd(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return as<T>(1) / keel::sind(v); });
}

template <RealScalar T>
void cotd(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::cosd(v) / keel::sind(v); });
}

template <RealScalar T>
void asec(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::acos(as<T>(1) / v); });
}

template <RealScalar T>
void acsc(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::asin(as<T>(1) / v); });
}

template <RealScalar T>
void acot(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::atan(as<T>(1) / v); });
}

template <RealScalar T>
void asech(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::acosh(as<T>(1) / v); });
}

template <RealScalar T>
void acsch(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::asinh(as<T>(1) / v); });
}

template <RealScalar T>
void acoth(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::atanh(as<T>(1) / v); });
}

template <RealScalar T>
void asecd(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::acosd(as<T>(1) / v); });
}

template <RealScalar T>
void acscd(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::asind(as<T>(1) / v); });
}

template <RealScalar T>
void acotd(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::atand(as<T>(1) / v); });
}

// ── 2. Hyperbolic, Exp, Log, Power, Rounding & Modulo ────────────────────────

template <RealScalar T>
void sinh(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::sinh(v); });
}

template <RealScalar T>
void cosh(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::cosh(v); });
}

template <RealScalar T>
void tanh(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::tanh(v); });
}

template <RealScalar T>
void asinh(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::asinh(v); });
}

template <RealScalar T>
void acosh(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::acosh(v); });
}

template <RealScalar T>
void atanh(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::atanh(v); });
}

template <RealScalar T>
void exp(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::exp(v); });
}

template <RealScalar T>
void exp2(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::exp2(v); });
}

template <RealScalar T>
void exp10(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return detail::exp10_scalar(v); });
}

template <RealScalar T>
void expm1(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::expm1(v); });
}

template <RealScalar T>
void log(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::log(v); });
}

template <RealScalar T>
void log2(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::log2(v); });
}

template <RealScalar T>
void log10(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::log10(v); });
}

template <RealScalar T>
void log1p(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::log1p(v); });
}

template <RealScalar T>
void sqrt(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::sqrt(v); });
}

template <RealScalar T>
void cbrt(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kTranscendentalThreshold, [](T v) { return keel::cbrt(v); });
}

template <RealScalar T>
void pow(const T* a, const T* b, T* out, usize n) noexcept {
    run_binary(a, b, out, n, detail::kTranscendentalThreshold, [](T x, T y) { return keel::pow(x, y); });
}

template <RealScalar T>
void pow_scalar(const T* a, ScalarOf<T> b, T* out, usize n) noexcept {
    run_unary(a, out, n, detail::kTranscendentalThreshold, [=](T v) { return keel::pow(v, b); });
}

template <RealScalar T>
void scalar_pow(ScalarOf<T> a, const T* b, T* out, usize n) noexcept {
    run_unary(b, out, n, detail::kTranscendentalThreshold, [=](T v) { return keel::pow(a, v); });
}

template <RealScalar T>
void abs(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::abs(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void sign(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return detail::sign_scalar(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void ceil(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::ceil(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void floor(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::floor(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void trunc(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::trunc(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void round(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::round(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void mod(const T* a, const T* b, T* out, usize n) noexcept {
    run_binary(a, b, out, n, detail::kCheapThreshold,
               [](T x, T y) { return (y != as<T>(0)) ? (x - keel::floor(x / y) * y) : x; },
               detail::kCheapMaxWorkers);
}

template <RealScalar T>
void rem(const T* a, const T* b, T* out, usize n) noexcept {
    run_binary(a, b, out, n, detail::kTranscendentalThreshold, [](T x, T y) { return detail::rem_scalar_op(x, y); });
}

template <RealScalar T>
void mod_scalar(const T* a, ScalarOf<T> m, T* out, usize n) noexcept {
    run_unary(a, out, n, detail::kCheapThreshold,
              [=](T v) { return (m != as<T>(0)) ? (v - keel::floor(v / m) * m) : v; },
              detail::kCheapMaxWorkers);
}

template <RealScalar T>
void scalar_mod(ScalarOf<T> a, const T* b, T* out, usize n) noexcept {
    run_unary(b, out, n, detail::kCheapThreshold,
              [=](T v) { return (v != as<T>(0)) ? (a - keel::floor(a / v) * v) : a; },
              detail::kCheapMaxWorkers);
}

template <RealScalar T>
void rem_scalar(const T* a, ScalarOf<T> m, T* out, usize n) noexcept {
    run_unary(a, out, n, detail::kTranscendentalThreshold, [=](T v) { return detail::rem_scalar_op(v, m); });
}

template <RealScalar T>
void scalar_rem(ScalarOf<T> a, const T* b, T* out, usize n) noexcept {
    run_unary(b, out, n, detail::kTranscendentalThreshold, [=](T v) { return detail::rem_scalar_op(a, v); });
}

template <RealScalar T>
void deg_to_rad(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::deg_to_rad(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void rad_to_deg(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::rad_to_deg(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void wrap_to_pi(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::wrap_to_pi(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void wrap_to_2pi(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::wrap_to_2pi(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void wrap_to_180(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::wrap_to_180(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void wrap_to_360(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return keel::wrap_to_360(v); }, detail::kCheapMaxWorkers);
}

// ── 3. Domain-Checked Real Kernels ───────────────────────────────────────────

template <RealScalar T>
bool try_asin(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_unit(v); }, [](T v) { return keel::asin(v); });
}

template <RealScalar T>
bool try_acos(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_unit(v); }, [](T v) { return keel::acos(v); });
}

template <RealScalar T>
bool try_atanh(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_unit(v); }, [](T v) { return keel::atanh(v); });
}

template <RealScalar T>
bool try_acosh(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_ge_one(v); }, [](T v) { return keel::acosh(v); });
}

template <RealScalar T>
bool try_sqrt(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_nonneg(v); }, [](T v) { return keel::sqrt(v); });
}

template <RealScalar T>
bool try_log(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_nonneg(v); }, [](T v) { return keel::log(v); });
}

template <RealScalar T>
bool try_log2(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_nonneg(v); }, [](T v) { return keel::log2(v); });
}

template <RealScalar T>
bool try_log10(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_nonneg(v); }, [](T v) { return keel::log10(v); });
}

template <RealScalar T>
bool try_log1p(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_ge_neg_one(v); }, [](T v) { return keel::log1p(v); });
}

template <RealScalar T>
bool try_asec(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_asec(v); }, [](T v) { return keel::acos(as<T>(1) / v); });
}

template <RealScalar T>
bool try_acsc(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_acsc(v); }, [](T v) { return keel::asin(as<T>(1) / v); });
}

template <RealScalar T>
bool try_asech(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_asech(v); }, [](T v) { return keel::acosh(as<T>(1) / v); });
}

template <RealScalar T>
bool try_acoth(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_acoth(v); }, [](T v) { return keel::atanh(as<T>(1) / v); });
}

template <RealScalar T>
bool try_asecd(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_asec(v); }, [](T v) { return keel::acosd(as<T>(1) / v); });
}

template <RealScalar T>
bool try_acscd(const T* in, T* out, usize n) noexcept {
    return run_try_unary(in, out, n, [](T v) { return detail::in_domain_acsc(v); }, [](T v) { return keel::asind(as<T>(1) / v); });
}

// ── 4. Complex & Polar / Cartesian ───────────────────────────────────────────

template <ComplexScalar C>
void sin(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::csin_scalar(in[i]);
    });
}

template <ComplexScalar C>
void cos(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::ccos_scalar(in[i]);
    });
}

template <ComplexScalar C>
void tan(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::tan(in[i]);
    });
}

template <ComplexScalar C>
void asin(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::asin(in[i]);
    });
}

template <ComplexScalar C>
void acos(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::acos(in[i]);
    });
}

template <ComplexScalar C>
void atan(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::atan(in[i]);
    });
}

template <ComplexScalar C>
void sinh(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::csinh_scalar(in[i]);
    });
}

template <ComplexScalar C>
void cosh(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::ccosh_scalar(in[i]);
    });
}

template <ComplexScalar C>
void tanh(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::tanh(in[i]);
    });
}

template <ComplexScalar C>
void asinh(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::asinh(in[i]);
    });
}

template <ComplexScalar C>
void acosh(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::acosh(in[i]);
    });
}

template <ComplexScalar C>
void atanh(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::atanh(in[i]);
    });
}

template <ComplexScalar C>
void exp(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::cexp_scalar(in[i]);
    });
}

template <ComplexScalar C>
void exp10(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::cexp10_scalar(in[i]);
    });
}

template <ComplexScalar C>
void expm1(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::cexpm1_scalar(in[i]);
    });
}

template <ComplexScalar C>
void log(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::log(in[i]);
    });
}

template <ComplexScalar C>
void log2(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::clog2_scalar(in[i]);
    });
}

template <ComplexScalar C>
void log10(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::log10(in[i]);
    });
}

template <ComplexScalar C>
void log1p(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::clog1p_scalar(in[i]);
    });
}

template <ComplexScalar C>
void sqrt(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::sqrt(in[i]);
    });
}

template <ComplexScalar C>
void pow(const C* a, const C* b, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::pow(a[i], b[i]);
    });
}

template <ComplexScalar C>
void pow_scalar(const C* a, ScalarOf<C> b, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::pow(a[i], b);
    });
}

template <ComplexScalar C>
void scalar_pow(ScalarOf<C> a, const C* b, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::pow(a, b[i]);
    });
}

template <ComplexScalar C>
void real(const C* in, RealOf<C>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = in[i].re;
    }, detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void imag(const C* in, RealOf<C>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = in[i].im;
    }, detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void conj(const C* in, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::conj(in[i]);
    });
}

template <ComplexScalar C>
void abs(const C* in, RealOf<C>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::abs(in[i]);
    });
}

template <ComplexScalar C>
void arg(const C* in, RealOf<C>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::atan2(in[i].im, in[i].re);
    });
}

template <ComplexScalar C>
bool all_imag_zero(const C* in, usize n) noexcept {
    using R = RealOf<C>;
    for (usize i = 0; i < n; ++i) {
        if (!(in[i].im == as<R>(0))) return false;
    }
    return true;
}

template <RealScalar T>
void pol2cart(const T* theta, const T* rho, T* out_x, T* out_y, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            T sn = as<T>(0);
            T cs = as<T>(0);
            keel::sincos(theta[i], sn, cs);
            out_x[i] = rho[i] * cs;
            out_y[i] = rho[i] * sn;
        }
    });
}

template <RealScalar T>
void cart2pol(const T* x, const T* y, T* out_theta, T* out_rho, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            out_theta[i] = keel::atan2(y[i], x[i]);
            out_rho[i] = keel::hypot(x[i], y[i]);
        }
    });
}

// ── 5. Fused Portable ────────────────────────────────────────────────────────

template <RealScalar T>
void unary_affine(UnaryOp op, const T* x, ScalarOf<T> scale, ScalarOf<T> offset, T* out, usize n) noexcept {
    fused_portable_impl<T, false>(op, x, scale, offset, out, n);
}

template <RealScalar T>
void unary_shift_div(UnaryOp op, const T* x, ScalarOf<T> sub, ScalarOf<T> div, T* out, usize n) noexcept {
    fused_portable_impl<T, true>(op, x, sub, div, out, n);
}

template <RealScalar T>
bool try_unary_affine(UnaryOp op, const T* x, ScalarOf<T> scale, ScalarOf<T> offset, T* out, usize n) noexcept {
    return try_fused_portable_impl<T, false>(op, x, scale, offset, out, n);
}

template <RealScalar T>
bool try_unary_shift_div(UnaryOp op, const T* x, ScalarOf<T> sub, ScalarOf<T> div, T* out, usize n) noexcept {
    return try_fused_portable_impl<T, true>(op, x, sub, div, out, n);
}

// ── 6. Fast Approximations (Portable) ────────────────────────────────────────

template <RealScalar T>
void fast_sin(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return detail::fast_sin_scalar(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void fast_cos(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return detail::fast_cos_scalar(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void fast_sincos(const T* in, T* out_sin, T* out_cos, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            detail::fast_sincos_scalar(in[i], out_sin[i], out_cos[i]);
        }
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void fast_exp2(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return detail::fast_exp2_scalar(v); }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void fast_log2(const T* in, T* out, usize n) noexcept {
    run_unary(in, out, n, detail::kCheapThreshold, [](T v) { return detail::fast_log2_scalar(v); }, detail::kCheapMaxWorkers);
}

// ── 7. Fused DSP Kernels (Portable) ──────────────────────────────────────────

template <VmathScalar T>
void fma(const T* a, const T* b, const T* c, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            if constexpr (RealScalar<T>) {
                out[i] = keel::fma(a[i], b[i], c[i]);
            } else {
                out[i] = {keel::fma(-a[i].im, b[i].im, keel::fma(a[i].re, b[i].re, c[i].re)),
                          keel::fma(a[i].im, b[i].re, keel::fma(a[i].re, b[i].im, c[i].im))};
            }
        }
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void linear_comb(ScalarOf<T> alpha, const T* a, ScalarOf<T> beta, const T* b, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            if constexpr (RealScalar<T>) {
                out[i] = keel::fma(alpha, a[i], beta * b[i]);
            } else {
                out[i] = alpha * a[i] + beta * b[i];
            }
        }
    }, detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void mul_conj(const C* a, const C* b, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            out[i] = {keel::fma(a[i].im, b[i].im, a[i].re * b[i].re),
                      keel::fma(-a[i].re, b[i].im, a[i].im * b[i].re)};
        }
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void add_mul(const T* a, const T* b, T* acc, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            if constexpr (RealScalar<T>) {
                acc[i] = keel::fma(a[i], b[i], acc[i]);
            } else {
                acc[i] = {keel::fma(-a[i].im, b[i].im, keel::fma(a[i].re, b[i].re, acc[i].re)),
                          keel::fma(a[i].im, b[i].re, keel::fma(a[i].re, b[i].im, acc[i].im))};
            }
        }
    }, detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void add_mul_conj(const C* a, const C* b, C* acc, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            acc[i] = {keel::fma(a[i].im, b[i].im, keel::fma(a[i].re, b[i].re, acc[i].re)),
                      keel::fma(-a[i].re, b[i].im, keel::fma(a[i].im, b[i].re, acc[i].im))};
        }
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void mag_sqr(const T* in, RealOf<T>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            if constexpr (RealScalar<T>) {
                out[i] = in[i] * in[i];
            } else {
                out[i] = keel::fma(in[i].im, in[i].im, in[i].re * in[i].re);
            }
        }
    }, detail::kCheapMaxWorkers);
}

// ── 8. Pairwise-Accurate Reductions (Portable) ───────────────────────────────

namespace {

template <typename OutT, class ElemFn>
[[nodiscard]] OutT pairwise_reduce_portable(usize n, ElemFn elem_fn) noexcept {
    if (n == 0) return OutT{};
    constexpr usize kLeaf = 32;
    detail::PairwiseCascade<OutT> cascade;
    usize i = 0;
    for (; i + kLeaf <= n; i += kLeaf) {
        OutT s0 = elem_fn(i + 0);
        OutT s1 = elem_fn(i + 1);
        OutT s2 = elem_fn(i + 2);
        OutT s3 = elem_fn(i + 3);
        for (usize k = 4; k < kLeaf; k += 4) {
            s0 = s0 + elem_fn(i + k + 0);
            s1 = s1 + elem_fn(i + k + 1);
            s2 = s2 + elem_fn(i + k + 2);
            s3 = s3 + elem_fn(i + k + 3);
        }
        cascade.push((s0 + s1) + (s2 + s3));
    }
    bool has_tail = false;
    OutT tail{};
    if (i < n) {
        tail = elem_fn(i++);
        has_tail = true;
        for (; i < n; ++i) {
            tail = tail + elem_fn(i);
        }
    }
    return cascade.finish(tail, has_tail);
}

} // namespace

template <RealScalar T>
T sum(const T* in, usize n) noexcept {
    return pairwise_reduce_portable<T>(n, [=](usize i) { return in[i]; });
}

template <RealScalar T>
T mean(const T* in, usize n) noexcept {
    if (n == 0) return as<T>(0);
    return sum<T>(in, n) / as<T>(n);
}

template <VmathScalar T>
RealOf<T> sum_sqr(const T* in, usize n) noexcept {
    using R = RealOf<T>;
    if constexpr (RealScalar<T>) {
        return pairwise_reduce_portable<R>(n, [=](usize i) { return in[i] * in[i]; });
    } else {
        return pairwise_reduce_portable<R>(n, [=](usize i) {
            return keel::fma(in[i].im, in[i].im, in[i].re * in[i].re);
        });
    }
}

template <VmathScalar T>
RealOf<T> rms(const T* in, usize n) noexcept {
    using R = RealOf<T>;
    if (n == 0) return as<R>(0);
    return keel::sqrt(sum_sqr<T>(in, n) / as<R>(n));
}

template <RealScalar T>
T min_value(const T* in, usize n) noexcept {
    T best = Limits<T>::infinity();
    for (usize i = 0; i < n; ++i) {
        const T v = in[i];
        if (keel::is_nan(v)) return Limits<T>::quiet_nan();
        if (v < best) best = v;
    }
    return best;
}

template <RealScalar T>
T max_value(const T* in, usize n) noexcept {
    T best = -Limits<T>::infinity();
    for (usize i = 0; i < n; ++i) {
        const T v = in[i];
        if (keel::is_nan(v)) return Limits<T>::quiet_nan();
        if (v > best) best = v;
    }
    return best;
}

template <VmathScalar T>
RealOf<T> abs_max(const T* in, usize n) noexcept {
    using R = RealOf<T>;
    R best = as<R>(0);
    for (usize i = 0; i < n; ++i) {
        if constexpr (RealScalar<T>) {
            const R a = keel::abs(in[i]);
            if (keel::is_nan(a)) return Limits<R>::quiet_nan();
            if (a > best) best = a;
        } else {
            if (keel::is_nan(in[i].re) || keel::is_nan(in[i].im)) return Limits<R>::quiet_nan();
            const R a = keel::hypot(in[i].re, in[i].im);
            if (a > best) best = a;
        }
    }
    return best;
}

template <VmathScalar T>
T dot(const T* a, const T* b, usize n) noexcept {
    return pairwise_reduce_portable<T>(n, [=](usize i) {
        if constexpr (RealScalar<T>) {
            return a[i] * b[i];
        } else {
            return T{keel::fma(-a[i].im, b[i].im, a[i].re * b[i].re),
                     keel::fma(a[i].im, b[i].re, a[i].re * b[i].im)};
        }
    });
}

template <ComplexScalar C>
C dot_conj(const C* a, const C* b, usize n) noexcept {
    return pairwise_reduce_portable<C>(n, [=](usize i) {
        return C{keel::fma(a[i].im, b[i].im, a[i].re * b[i].re),
                 keel::fma(-a[i].re, b[i].im, a[i].im * b[i].re)};
    });
}

template <VmathScalar T>
void add(const T* a, const T* b, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) out[i] = a[i] + b[i];
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void sub(const T* a, const T* b, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) out[i] = a[i] - b[i];
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void mul(const T* a, const T* b, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) out[i] = a[i] * b[i];
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void div(const T* a, const T* b, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) out[i] = a[i] / b[i];
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void broadcast_2d_colmajor(
    BinaryOp op,
    const T* a, usize ar, usize ac,
    const T* b, usize br, usize bc,
    T* out, usize out_r, usize out_c) noexcept {
    if (out_r == 0 || out_c == 0) return;
    for (usize c = 0; c < out_c; ++c) {
        const T* a_col = a + ((ac == 1) ? 0 : c * ar);
        const T* b_col = b + ((bc == 1) ? 0 : c * br);
        T* d_col = out + c * out_r;
        for (usize r = 0; r < out_r; ++r) {
            const T av = a_col[(ar == 1) ? 0 : r];
            const T bv = b_col[(br == 1) ? 0 : r];
            switch (op) {
                case BinaryOp::Add: d_col[r] = av + bv; break;
                case BinaryOp::Sub: d_col[r] = av - bv; break;
                case BinaryOp::Mul: d_col[r] = av * bv; break;
                case BinaryOp::Div: d_col[r] = av / bv; break;
            }
        }
    }
}

template <RealScalar T>
void cumsum(const T* in, T* out, usize n) noexcept {
    T s = as<T>(0);
    for (usize i = 0; i < n; ++i) {
        s += in[i];
        out[i] = s;
    }
}

template <RealScalar T>
void cumprod(const T* in, T* out, usize n) noexcept {
    T s = as<T>(1);
    for (usize i = 0; i < n; ++i) {
        s *= in[i];
        out[i] = s;
    }
}

template <RealScalar T>
void cummax_nan(const T* in, T* out, usize n) noexcept {
    usize i = 0;
    for (; i < n && keel::is_nan(in[i]); ++i) out[i] = Limits<T>::quiet_nan();
    if (i == n) return;
    T best = in[i];
    out[i++] = best;
    for (; i < n; ++i) {
        if (!keel::is_nan(in[i]) && in[i] > best) best = in[i];
        out[i] = best;
    }
}

template <RealScalar T>
void cummin_nan(const T* in, T* out, usize n) noexcept {
    usize i = 0;
    for (; i < n && keel::is_nan(in[i]); ++i) out[i] = Limits<T>::quiet_nan();
    if (i == n) return;
    T best = in[i];
    out[i++] = best;
    for (; i < n; ++i) {
        if (!keel::is_nan(in[i]) && in[i] < best) best = in[i];
        out[i] = best;
    }
}

template <RealScalar T>
T nan_sum(const T* in, usize n) noexcept {
    T s = as<T>(0);
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_nan(in[i])) s += in[i];
    }
    return s;
}

template <RealScalar T>
NanSumCount<T> nan_sum_count(const T* in, usize n) noexcept {
    T s = as<T>(0);
    usize c = 0;
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_nan(in[i])) {
            s += in[i];
            ++c;
        }
    }
    return {s, c};
}

template <RealScalar T>
T nan_min(const T* in, usize n) noexcept {
    T best = Limits<T>::infinity();
    bool any_valid = false;
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_nan(in[i])) {
            any_valid = true;
            if (in[i] < best) best = in[i];
        }
    }
    return any_valid ? best : Limits<T>::quiet_nan();
}

template <RealScalar T>
T nan_max(const T* in, usize n) noexcept {
    T best = -Limits<T>::infinity();
    bool any_valid = false;
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_nan(in[i])) {
            any_valid = true;
            if (in[i] > best) best = in[i];
        }
    }
    return any_valid ? best : Limits<T>::quiet_nan();
}

template <RealScalar T>
T sum_sq_dev(const T* in, usize n, T mean) noexcept {
    T ss = as<T>(0);
    for (usize i = 0; i < n; ++i) {
        const T dv = in[i] - mean;
        ss += dv * dv;
    }
    return ss;
}

template <RealScalar T>
T nan_sum_sq_dev(const T* in, usize n, T mean) noexcept {
    T ss = as<T>(0);
    for (usize i = 0; i < n; ++i) {
        if (!keel::is_nan(in[i])) {
            const T dv = in[i] - mean;
            ss += dv * dv;
        }
    }
    return ss;
}

template <VmathScalar T>
void is_nan_mask(const T* in, u8* out, usize n) noexcept {
    if constexpr (ComplexScalar<T>) {
        for (usize i = 0; i < n; ++i)
            out[i] = (keel::is_nan(in[i].re) || keel::is_nan(in[i].im)) ? u8{1} : u8{0};
    } else {
        for (usize i = 0; i < n; ++i) out[i] = keel::is_nan(in[i]) ? u8{1} : u8{0};
    }
}

template <VmathScalar T>
void is_inf_mask(const T* in, u8* out, usize n) noexcept {
    if constexpr (ComplexScalar<T>) {
        for (usize i = 0; i < n; ++i)
            out[i] = (keel::is_inf(in[i].re) || keel::is_inf(in[i].im)) ? u8{1} : u8{0};
    } else {
        for (usize i = 0; i < n; ++i) out[i] = keel::is_inf(in[i]) ? u8{1} : u8{0};
    }
}

template <VmathScalar T>
void is_finite_mask(const T* in, u8* out, usize n) noexcept {
    if constexpr (ComplexScalar<T>) {
        for (usize i = 0; i < n; ++i)
            out[i] = (keel::is_finite(in[i].re) && keel::is_finite(in[i].im)) ? u8{1} : u8{0};
    } else {
        for (usize i = 0; i < n; ++i) out[i] = keel::is_finite(in[i]) ? u8{1} : u8{0};
    }
}

template <VmathScalar T>
bool all_finite(const T* in, usize n) noexcept {
    if constexpr (ComplexScalar<T>) {
        for (usize i = 0; i < n; ++i) {
            if (!keel::is_finite(in[i].re) || !keel::is_finite(in[i].im)) return false;
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            if (!keel::is_finite(in[i])) return false;
        }
    }
    return true;
}

template <VmathScalar T>
bool any_nan(const T* in, usize n) noexcept {
    if constexpr (ComplexScalar<T>) {
        for (usize i = 0; i < n; ++i) {
            if (keel::is_nan(in[i].re) || keel::is_nan(in[i].im)) return true;
        }
    } else {
        for (usize i = 0; i < n; ++i) {
            if (keel::is_nan(in[i])) return true;
        }
    }
    return false;
}

template <RealScalar T>
bool all_nonnegative(const T* in, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        if (!(in[i] >= as<T>(0))) return false;
    }
    return true;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64> || IsSame<T, u8>)
bool any_nonzero(const T* in, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        if constexpr (IsFloatingPoint<T>) {
            if (!keel::is_nan(in[i]) && in[i] != as<T>(0)) return true;
        } else {
            if (in[i] != as<T>(0)) return true;
        }
    }
    return false;
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64> || IsSame<T, u8>)
bool all_nonzero(const T* in, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        if (in[i] == as<T>(0)) return false;
    }
    return true;
}

// ── Explicit Template Instantiations ─────────────────────────────────────────

template void sin<f32>(const f32*, f32*, usize) noexcept;
template void sin<f64>(const f64*, f64*, usize) noexcept;
template void sin<c32>(const c32*, c32*, usize) noexcept;
template void sin<c64>(const c64*, c64*, usize) noexcept;

template void cos<f32>(const f32*, f32*, usize) noexcept;
template void cos<f64>(const f64*, f64*, usize) noexcept;
template void cos<c32>(const c32*, c32*, usize) noexcept;
template void cos<c64>(const c64*, c64*, usize) noexcept;

template void tan<f32>(const f32*, f32*, usize) noexcept;
template void tan<f64>(const f64*, f64*, usize) noexcept;
template void tan<c32>(const c32*, c32*, usize) noexcept;
template void tan<c64>(const c64*, c64*, usize) noexcept;
template void asin<f32>(const f32*, f32*, usize) noexcept;
template void asin<f64>(const f64*, f64*, usize) noexcept;
template void asin<c32>(const c32*, c32*, usize) noexcept;
template void asin<c64>(const c64*, c64*, usize) noexcept;
template void acos<f32>(const f32*, f32*, usize) noexcept;
template void acos<f64>(const f64*, f64*, usize) noexcept;
template void acos<c32>(const c32*, c32*, usize) noexcept;
template void acos<c64>(const c64*, c64*, usize) noexcept;
template void atan<f32>(const f32*, f32*, usize) noexcept;
template void atan<f64>(const f64*, f64*, usize) noexcept;
template void atan<c32>(const c32*, c32*, usize) noexcept;
template void atan<c64>(const c64*, c64*, usize) noexcept;
template void atan2<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void atan2<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void hypot<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void hypot<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void sincos<f32>(const f32*, f32*, f32*, usize) noexcept;
template void sincos<f64>(const f64*, f64*, f64*, usize) noexcept;

template void sind<f32>(const f32*, f32*, usize) noexcept;
template void sind<f64>(const f64*, f64*, usize) noexcept;
template void cosd<f32>(const f32*, f32*, usize) noexcept;
template void cosd<f64>(const f64*, f64*, usize) noexcept;
template void tand<f32>(const f32*, f32*, usize) noexcept;
template void tand<f64>(const f64*, f64*, usize) noexcept;
template void asind<f32>(const f32*, f32*, usize) noexcept;
template void asind<f64>(const f64*, f64*, usize) noexcept;
template void acosd<f32>(const f32*, f32*, usize) noexcept;
template void acosd<f64>(const f64*, f64*, usize) noexcept;
template void atand<f32>(const f32*, f32*, usize) noexcept;
template void atand<f64>(const f64*, f64*, usize) noexcept;
template void atan2d<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void atan2d<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void sinpi<f32>(const f32*, f32*, usize) noexcept;
template void sinpi<f64>(const f64*, f64*, usize) noexcept;
template void cospi<f32>(const f32*, f32*, usize) noexcept;
template void cospi<f64>(const f64*, f64*, usize) noexcept;

template void sec<f32>(const f32*, f32*, usize) noexcept;
template void sec<f64>(const f64*, f64*, usize) noexcept;
template void csc<f32>(const f32*, f32*, usize) noexcept;
template void csc<f64>(const f64*, f64*, usize) noexcept;
template void cot<f32>(const f32*, f32*, usize) noexcept;
template void cot<f64>(const f64*, f64*, usize) noexcept;
template void sech<f32>(const f32*, f32*, usize) noexcept;
template void sech<f64>(const f64*, f64*, usize) noexcept;
template void csch<f32>(const f32*, f32*, usize) noexcept;
template void csch<f64>(const f64*, f64*, usize) noexcept;
template void coth<f32>(const f32*, f32*, usize) noexcept;
template void coth<f64>(const f64*, f64*, usize) noexcept;
template void secd<f32>(const f32*, f32*, usize) noexcept;
template void secd<f64>(const f64*, f64*, usize) noexcept;
template void cscd<f32>(const f32*, f32*, usize) noexcept;
template void cscd<f64>(const f64*, f64*, usize) noexcept;
template void cotd<f32>(const f32*, f32*, usize) noexcept;
template void cotd<f64>(const f64*, f64*, usize) noexcept;
template void asec<f32>(const f32*, f32*, usize) noexcept;
template void asec<f64>(const f64*, f64*, usize) noexcept;
template void acsc<f32>(const f32*, f32*, usize) noexcept;
template void acsc<f64>(const f64*, f64*, usize) noexcept;
template void acot<f32>(const f32*, f32*, usize) noexcept;
template void acot<f64>(const f64*, f64*, usize) noexcept;
template void asech<f32>(const f32*, f32*, usize) noexcept;
template void asech<f64>(const f64*, f64*, usize) noexcept;
template void acsch<f32>(const f32*, f32*, usize) noexcept;
template void acsch<f64>(const f64*, f64*, usize) noexcept;
template void acoth<f32>(const f32*, f32*, usize) noexcept;
template void acoth<f64>(const f64*, f64*, usize) noexcept;
template void asecd<f32>(const f32*, f32*, usize) noexcept;
template void asecd<f64>(const f64*, f64*, usize) noexcept;
template void acscd<f32>(const f32*, f32*, usize) noexcept;
template void acscd<f64>(const f64*, f64*, usize) noexcept;
template void acotd<f32>(const f32*, f32*, usize) noexcept;
template void acotd<f64>(const f64*, f64*, usize) noexcept;

template void sinh<f32>(const f32*, f32*, usize) noexcept;
template void sinh<f64>(const f64*, f64*, usize) noexcept;
template void sinh<c32>(const c32*, c32*, usize) noexcept;
template void sinh<c64>(const c64*, c64*, usize) noexcept;

template void cosh<f32>(const f32*, f32*, usize) noexcept;
template void cosh<f64>(const f64*, f64*, usize) noexcept;
template void cosh<c32>(const c32*, c32*, usize) noexcept;
template void cosh<c64>(const c64*, c64*, usize) noexcept;

template void tanh<f32>(const f32*, f32*, usize) noexcept;
template void tanh<f64>(const f64*, f64*, usize) noexcept;
template void tanh<c32>(const c32*, c32*, usize) noexcept;
template void tanh<c64>(const c64*, c64*, usize) noexcept;
template void asinh<f32>(const f32*, f32*, usize) noexcept;
template void asinh<f64>(const f64*, f64*, usize) noexcept;
template void asinh<c32>(const c32*, c32*, usize) noexcept;
template void asinh<c64>(const c64*, c64*, usize) noexcept;
template void acosh<f32>(const f32*, f32*, usize) noexcept;
template void acosh<f64>(const f64*, f64*, usize) noexcept;
template void acosh<c32>(const c32*, c32*, usize) noexcept;
template void acosh<c64>(const c64*, c64*, usize) noexcept;
template void atanh<f32>(const f32*, f32*, usize) noexcept;
template void atanh<f64>(const f64*, f64*, usize) noexcept;
template void atanh<c32>(const c32*, c32*, usize) noexcept;
template void atanh<c64>(const c64*, c64*, usize) noexcept;

template void exp<f32>(const f32*, f32*, usize) noexcept;
template void exp<f64>(const f64*, f64*, usize) noexcept;
template void exp<c32>(const c32*, c32*, usize) noexcept;
template void exp<c64>(const c64*, c64*, usize) noexcept;

template void exp2<f32>(const f32*, f32*, usize) noexcept;
template void exp2<f64>(const f64*, f64*, usize) noexcept;
template void exp10<f32>(const f32*, f32*, usize) noexcept;
template void exp10<f64>(const f64*, f64*, usize) noexcept;
template void exp10<c32>(const c32*, c32*, usize) noexcept;
template void exp10<c64>(const c64*, c64*, usize) noexcept;
template void expm1<f32>(const f32*, f32*, usize) noexcept;
template void expm1<f64>(const f64*, f64*, usize) noexcept;
template void expm1<c32>(const c32*, c32*, usize) noexcept;
template void expm1<c64>(const c64*, c64*, usize) noexcept;
template void log<f32>(const f32*, f32*, usize) noexcept;
template void log<f64>(const f64*, f64*, usize) noexcept;
template void log<c32>(const c32*, c32*, usize) noexcept;
template void log<c64>(const c64*, c64*, usize) noexcept;
template void log2<f32>(const f32*, f32*, usize) noexcept;
template void log2<f64>(const f64*, f64*, usize) noexcept;
template void log2<c32>(const c32*, c32*, usize) noexcept;
template void log2<c64>(const c64*, c64*, usize) noexcept;
template void log10<f32>(const f32*, f32*, usize) noexcept;
template void log10<f64>(const f64*, f64*, usize) noexcept;
template void log10<c32>(const c32*, c32*, usize) noexcept;
template void log10<c64>(const c64*, c64*, usize) noexcept;
template void log1p<f32>(const f32*, f32*, usize) noexcept;
template void log1p<f64>(const f64*, f64*, usize) noexcept;
template void log1p<c32>(const c32*, c32*, usize) noexcept;
template void log1p<c64>(const c64*, c64*, usize) noexcept;

template void sqrt<f32>(const f32*, f32*, usize) noexcept;
template void sqrt<f64>(const f64*, f64*, usize) noexcept;
template void sqrt<c32>(const c32*, c32*, usize) noexcept;
template void sqrt<c64>(const c64*, c64*, usize) noexcept;
template void cbrt<f32>(const f32*, f32*, usize) noexcept;
template void cbrt<f64>(const f64*, f64*, usize) noexcept;
template void pow<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void pow<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void pow<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void pow<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void pow_scalar<f32>(const f32*, f32, f32*, usize) noexcept;
template void pow_scalar<f64>(const f64*, f64, f64*, usize) noexcept;
template void pow_scalar<c32>(const c32*, c32, c32*, usize) noexcept;
template void pow_scalar<c64>(const c64*, c64, c64*, usize) noexcept;
template void scalar_pow<f32>(f32, const f32*, f32*, usize) noexcept;
template void scalar_pow<f64>(f64, const f64*, f64*, usize) noexcept;
template void scalar_pow<c32>(c32, const c32*, c32*, usize) noexcept;
template void scalar_pow<c64>(c64, const c64*, c64*, usize) noexcept;

template void abs<f32>(const f32*, f32*, usize) noexcept;
template void abs<f64>(const f64*, f64*, usize) noexcept;
template void abs<c32>(const c32*, f32*, usize) noexcept;
template void abs<c64>(const c64*, f64*, usize) noexcept;

template void sign<f32>(const f32*, f32*, usize) noexcept;
template void sign<f64>(const f64*, f64*, usize) noexcept;
template void ceil<f32>(const f32*, f32*, usize) noexcept;
template void ceil<f64>(const f64*, f64*, usize) noexcept;
template void floor<f32>(const f32*, f32*, usize) noexcept;
template void floor<f64>(const f64*, f64*, usize) noexcept;
template void trunc<f32>(const f32*, f32*, usize) noexcept;
template void trunc<f64>(const f64*, f64*, usize) noexcept;
template void round<f32>(const f32*, f32*, usize) noexcept;
template void round<f64>(const f64*, f64*, usize) noexcept;

template void mod<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void mod<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void rem<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void rem<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void mod_scalar<f32>(const f32*, f32, f32*, usize) noexcept;
template void mod_scalar<f64>(const f64*, f64, f64*, usize) noexcept;
template void scalar_mod<f32>(f32, const f32*, f32*, usize) noexcept;
template void scalar_mod<f64>(f64, const f64*, f64*, usize) noexcept;
template void rem_scalar<f32>(const f32*, f32, f32*, usize) noexcept;
template void rem_scalar<f64>(const f64*, f64, f64*, usize) noexcept;
template void scalar_rem<f32>(f32, const f32*, f32*, usize) noexcept;
template void scalar_rem<f64>(f64, const f64*, f64*, usize) noexcept;

template void deg_to_rad<f32>(const f32*, f32*, usize) noexcept;
template void deg_to_rad<f64>(const f64*, f64*, usize) noexcept;
template void rad_to_deg<f32>(const f32*, f32*, usize) noexcept;
template void rad_to_deg<f64>(const f64*, f64*, usize) noexcept;
template void wrap_to_pi<f32>(const f32*, f32*, usize) noexcept;
template void wrap_to_pi<f64>(const f64*, f64*, usize) noexcept;
template void wrap_to_2pi<f32>(const f32*, f32*, usize) noexcept;
template void wrap_to_2pi<f64>(const f64*, f64*, usize) noexcept;
template void wrap_to_180<f32>(const f32*, f32*, usize) noexcept;
template void wrap_to_180<f64>(const f64*, f64*, usize) noexcept;
template void wrap_to_360<f32>(const f32*, f32*, usize) noexcept;
template void wrap_to_360<f64>(const f64*, f64*, usize) noexcept;

template bool try_asin<f32>(const f32*, f32*, usize) noexcept;
template bool try_asin<f64>(const f64*, f64*, usize) noexcept;
template bool try_acos<f32>(const f32*, f32*, usize) noexcept;
template bool try_acos<f64>(const f64*, f64*, usize) noexcept;
template bool try_atanh<f32>(const f32*, f32*, usize) noexcept;
template bool try_atanh<f64>(const f64*, f64*, usize) noexcept;
template bool try_acosh<f32>(const f32*, f32*, usize) noexcept;
template bool try_acosh<f64>(const f64*, f64*, usize) noexcept;
template bool try_sqrt<f32>(const f32*, f32*, usize) noexcept;
template bool try_sqrt<f64>(const f64*, f64*, usize) noexcept;
template bool try_log<f32>(const f32*, f32*, usize) noexcept;
template bool try_log<f64>(const f64*, f64*, usize) noexcept;
template bool try_log2<f32>(const f32*, f32*, usize) noexcept;
template bool try_log2<f64>(const f64*, f64*, usize) noexcept;
template bool try_log10<f32>(const f32*, f32*, usize) noexcept;
template bool try_log10<f64>(const f64*, f64*, usize) noexcept;
template bool try_log1p<f32>(const f32*, f32*, usize) noexcept;
template bool try_log1p<f64>(const f64*, f64*, usize) noexcept;
template bool try_asec<f32>(const f32*, f32*, usize) noexcept;
template bool try_asec<f64>(const f64*, f64*, usize) noexcept;
template bool try_acsc<f32>(const f32*, f32*, usize) noexcept;
template bool try_acsc<f64>(const f64*, f64*, usize) noexcept;
template bool try_asech<f32>(const f32*, f32*, usize) noexcept;
template bool try_asech<f64>(const f64*, f64*, usize) noexcept;
template bool try_acoth<f32>(const f32*, f32*, usize) noexcept;
template bool try_acoth<f64>(const f64*, f64*, usize) noexcept;
template bool try_asecd<f32>(const f32*, f32*, usize) noexcept;
template bool try_asecd<f64>(const f64*, f64*, usize) noexcept;
template bool try_acscd<f32>(const f32*, f32*, usize) noexcept;
template bool try_acscd<f64>(const f64*, f64*, usize) noexcept;

template void real<c32>(const c32*, f32*, usize) noexcept;
template void real<c64>(const c64*, f64*, usize) noexcept;
template void imag<c32>(const c32*, f32*, usize) noexcept;
template void imag<c64>(const c64*, f64*, usize) noexcept;
template void conj<c32>(const c32*, c32*, usize) noexcept;
template void conj<c64>(const c64*, c64*, usize) noexcept;
template void arg<c32>(const c32*, f32*, usize) noexcept;
template void arg<c64>(const c64*, f64*, usize) noexcept;
template bool all_imag_zero<c32>(const c32*, usize) noexcept;
template bool all_imag_zero<c64>(const c64*, usize) noexcept;
template void pol2cart<f32>(const f32*, const f32*, f32*, f32*, usize) noexcept;
template void pol2cart<f64>(const f64*, const f64*, f64*, f64*, usize) noexcept;
template void cart2pol<f32>(const f32*, const f32*, f32*, f32*, usize) noexcept;
template void cart2pol<f64>(const f64*, const f64*, f64*, f64*, usize) noexcept;

template void unary_affine<f32>(UnaryOp, const f32*, f32, f32, f32*, usize) noexcept;
template void unary_affine<f64>(UnaryOp, const f64*, f64, f64, f64*, usize) noexcept;
template void unary_shift_div<f32>(UnaryOp, const f32*, f32, f32, f32*, usize) noexcept;
template void unary_shift_div<f64>(UnaryOp, const f64*, f64, f64, f64*, usize) noexcept;
template bool try_unary_affine<f32>(UnaryOp, const f32*, f32, f32, f32*, usize) noexcept;
template bool try_unary_affine<f64>(UnaryOp, const f64*, f64, f64, f64*, usize) noexcept;
template bool try_unary_shift_div<f32>(UnaryOp, const f32*, f32, f32, f32*, usize) noexcept;
template bool try_unary_shift_div<f64>(UnaryOp, const f64*, f64, f64, f64*, usize) noexcept;

template void fast_sin<f32>(const f32*, f32*, usize) noexcept;
template void fast_sin<f64>(const f64*, f64*, usize) noexcept;
template void fast_cos<f32>(const f32*, f32*, usize) noexcept;
template void fast_cos<f64>(const f64*, f64*, usize) noexcept;
template void fast_sincos<f32>(const f32*, f32*, f32*, usize) noexcept;
template void fast_sincos<f64>(const f64*, f64*, f64*, usize) noexcept;
template void fast_exp2<f32>(const f32*, f32*, usize) noexcept;
template void fast_exp2<f64>(const f64*, f64*, usize) noexcept;
template void fast_log2<f32>(const f32*, f32*, usize) noexcept;
template void fast_log2<f64>(const f64*, f64*, usize) noexcept;

template void fma<f32>(const f32*, const f32*, const f32*, f32*, usize) noexcept;
template void fma<f64>(const f64*, const f64*, const f64*, f64*, usize) noexcept;
template void fma<c32>(const c32*, const c32*, const c32*, c32*, usize) noexcept;
template void fma<c64>(const c64*, const c64*, const c64*, c64*, usize) noexcept;

template void linear_comb<f32>(f32, const f32*, f32, const f32*, f32*, usize) noexcept;
template void linear_comb<f64>(f64, const f64*, f64, const f64*, f64*, usize) noexcept;
template void linear_comb<c32>(c32, const c32*, c32, const c32*, c32*, usize) noexcept;
template void linear_comb<c64>(c64, const c64*, c64, const c64*, c64*, usize) noexcept;

template void mul_conj<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void mul_conj<c64>(const c64*, const c64*, c64*, usize) noexcept;

template void add_mul<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void add_mul<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void add_mul<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void add_mul<c64>(const c64*, const c64*, c64*, usize) noexcept;

template void add_mul_conj<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void add_mul_conj<c64>(const c64*, const c64*, c64*, usize) noexcept;

template void mag_sqr<f32>(const f32*, f32*, usize) noexcept;
template void mag_sqr<f64>(const f64*, f64*, usize) noexcept;
template void mag_sqr<c32>(const c32*, f32*, usize) noexcept;
template void mag_sqr<c64>(const c64*, f64*, usize) noexcept;

template f32 sum<f32>(const f32*, usize) noexcept;
template f64 sum<f64>(const f64*, usize) noexcept;
template f32 mean<f32>(const f32*, usize) noexcept;
template f64 mean<f64>(const f64*, usize) noexcept;
template f32 sum_sqr<f32>(const f32*, usize) noexcept;
template f64 sum_sqr<f64>(const f64*, usize) noexcept;
template f32 sum_sqr<c32>(const c32*, usize) noexcept;
template f64 sum_sqr<c64>(const c64*, usize) noexcept;
template f32 rms<f32>(const f32*, usize) noexcept;
template f64 rms<f64>(const f64*, usize) noexcept;
template f32 rms<c32>(const c32*, usize) noexcept;
template f64 rms<c64>(const c64*, usize) noexcept;
template f32 min_value<f32>(const f32*, usize) noexcept;
template f64 min_value<f64>(const f64*, usize) noexcept;
template f32 max_value<f32>(const f32*, usize) noexcept;
template f64 max_value<f64>(const f64*, usize) noexcept;
template f32 abs_max<f32>(const f32*, usize) noexcept;
template f64 abs_max<f64>(const f64*, usize) noexcept;
template f32 abs_max<c32>(const c32*, usize) noexcept;
template f64 abs_max<c64>(const c64*, usize) noexcept;
template f32 dot<f32>(const f32*, const f32*, usize) noexcept;
template f64 dot<f64>(const f64*, const f64*, usize) noexcept;
template c32 dot<c32>(const c32*, const c32*, usize) noexcept;
template c64 dot<c64>(const c64*, const c64*, usize) noexcept;
template c32 dot_conj<c32>(const c32*, const c32*, usize) noexcept;
template c64 dot_conj<c64>(const c64*, const c64*, usize) noexcept;

template void add<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void add<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void add<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void add<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void sub<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void sub<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void sub<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void sub<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void mul<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void mul<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void mul<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void mul<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void div<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void div<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void div<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void div<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void broadcast_2d_colmajor<f32>(BinaryOp, const f32*, usize, usize, const f32*, usize, usize, f32*, usize, usize) noexcept;
template void broadcast_2d_colmajor<f64>(BinaryOp, const f64*, usize, usize, const f64*, usize, usize, f64*, usize, usize) noexcept;

template void cumsum<f32>(const f32*, f32*, usize) noexcept;
template void cumsum<f64>(const f64*, f64*, usize) noexcept;
template void cumprod<f32>(const f32*, f32*, usize) noexcept;
template void cumprod<f64>(const f64*, f64*, usize) noexcept;
template void cummax_nan<f32>(const f32*, f32*, usize) noexcept;
template void cummax_nan<f64>(const f64*, f64*, usize) noexcept;
template void cummin_nan<f32>(const f32*, f32*, usize) noexcept;
template void cummin_nan<f64>(const f64*, f64*, usize) noexcept;

template f32 nan_sum<f32>(const f32*, usize) noexcept;
template f64 nan_sum<f64>(const f64*, usize) noexcept;
template NanSumCount<f32> nan_sum_count<f32>(const f32*, usize) noexcept;
template NanSumCount<f64> nan_sum_count<f64>(const f64*, usize) noexcept;
template f32 nan_min<f32>(const f32*, usize) noexcept;
template f64 nan_min<f64>(const f64*, usize) noexcept;
template f32 nan_max<f32>(const f32*, usize) noexcept;
template f64 nan_max<f64>(const f64*, usize) noexcept;
template f32 sum_sq_dev<f32>(const f32*, usize, f32) noexcept;
template f64 sum_sq_dev<f64>(const f64*, usize, f64) noexcept;
template f32 nan_sum_sq_dev<f32>(const f32*, usize, f32) noexcept;
template f64 nan_sum_sq_dev<f64>(const f64*, usize, f64) noexcept;

template void is_nan_mask<f32>(const f32*, u8*, usize) noexcept;
template void is_nan_mask<f64>(const f64*, u8*, usize) noexcept;
template void is_nan_mask<c32>(const c32*, u8*, usize) noexcept;
template void is_nan_mask<c64>(const c64*, u8*, usize) noexcept;
template void is_inf_mask<f32>(const f32*, u8*, usize) noexcept;
template void is_inf_mask<f64>(const f64*, u8*, usize) noexcept;
template void is_inf_mask<c32>(const c32*, u8*, usize) noexcept;
template void is_inf_mask<c64>(const c64*, u8*, usize) noexcept;
template void is_finite_mask<f32>(const f32*, u8*, usize) noexcept;
template void is_finite_mask<f64>(const f64*, u8*, usize) noexcept;
template void is_finite_mask<c32>(const c32*, u8*, usize) noexcept;
template void is_finite_mask<c64>(const c64*, u8*, usize) noexcept;
template bool all_finite<f32>(const f32*, usize) noexcept;
template bool all_finite<f64>(const f64*, usize) noexcept;
template bool all_finite<c32>(const c32*, usize) noexcept;
template bool all_finite<c64>(const c64*, usize) noexcept;
template bool any_nan<f32>(const f32*, usize) noexcept;
template bool any_nan<f64>(const f64*, usize) noexcept;
template bool any_nan<c32>(const c32*, usize) noexcept;
template bool any_nan<c64>(const c64*, usize) noexcept;
template bool all_nonnegative<f32>(const f32*, usize) noexcept;
template bool all_nonnegative<f64>(const f64*, usize) noexcept;

template bool any_nonzero<f32>(const f32*, usize) noexcept;
template bool any_nonzero<f64>(const f64*, usize) noexcept;
template bool any_nonzero<u8>(const u8*, usize) noexcept;
template bool all_nonzero<f32>(const f32*, usize) noexcept;
template bool all_nonzero<f64>(const f64*, usize) noexcept;
template bool all_nonzero<u8>(const u8*, usize) noexcept;

namespace {
inline constexpr usize kConvertThreshold = 32u * 1024u;

template <typename Src, typename Dst>
void convert_portable_loop(const Src* in, Dst* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<Dst>(in[i]);
    }, detail::kCheapMaxWorkers);
}

template <typename DstInt>
void sat_round_portable_loop(const f64* in, DstInt* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        constexpr f64 lo = as<f64>(Limits<DstInt>::kMin);
        constexpr f64 hi = as<f64>(Limits<DstInt>::kMax);
        for (usize i = s; i < e; ++i) {
            f64 v = in[i];
            if (keel::is_nan(v)) {
                out[i] = as<DstInt>(0);
            } else {
                v = keel::round(v);
                if (v <= lo) out[i] = Limits<DstInt>::kMin;
                else if (v >= hi) out[i] = Limits<DstInt>::kMax;
                else out[i] = as<DstInt>(v);
            }
        }
    }, detail::kCheapMaxWorkers);
}
} // namespace

template <> void convert<f32, f64>(const f32* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<f64, f32>(const f64* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<i8, f64>(const i8* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<i16, f64>(const i16* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<i32, f64>(const i32* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<i64, f64>(const i64* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<u8, f64>(const u8* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<u16, f64>(const u16* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<u32, f64>(const u32* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<u64, f64>(const u64* in, f64* out, usize n) noexcept { convert_portable_loop(in, out, n); }

void indices_0_to_1_f64_i32(const i32* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f64>(in[i]) + 1.0;
    }, detail::kCheapMaxWorkers);
}
void indices_0_to_1_f64_u32(const u32* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f64>(in[i]) + 1.0;
    }, detail::kCheapMaxWorkers);
}
void indices_0_to_1_f64_u64(const u64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f64>(in[i]) + 1.0;
    }, detail::kCheapMaxWorkers);
}
template <> void convert<i8, f32>(const i8* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<i16, f32>(const i16* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<i32, f32>(const i32* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<i64, f32>(const i64* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<u8, f32>(const u8* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<u16, f32>(const u16* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<u32, f32>(const u32* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }
template <> void convert<u64, f32>(const u64* in, f32* out, usize n) noexcept { convert_portable_loop(in, out, n); }

template <> void logical_to_float<f32>(const u8* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = (in[i] != 0u) ? 1.0f : 0.0f;
    }, detail::kCheapMaxWorkers);
}
template <> void logical_to_float<f64>(const u8* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = (in[i] != 0u) ? 1.0 : 0.0;
    }, detail::kCheapMaxWorkers);
}

template <> void convert_saturate_round<i8>(const f64* in, i8* out, usize n) noexcept { sat_round_portable_loop(in, out, n); }
template <> void convert_saturate_round<u8>(const f64* in, u8* out, usize n) noexcept { sat_round_portable_loop(in, out, n); }
template <> void convert_saturate_round<i16>(const f64* in, i16* out, usize n) noexcept { sat_round_portable_loop(in, out, n); }
template <> void convert_saturate_round<u16>(const f64* in, u16* out, usize n) noexcept { sat_round_portable_loop(in, out, n); }
template <> void convert_saturate_round<i32>(const f64* in, i32* out, usize n) noexcept { sat_round_portable_loop(in, out, n); }
template <> void convert_saturate_round<u32>(const f64* in, u32* out, usize n) noexcept { sat_round_portable_loop(in, out, n); }
template <> void convert_saturate_round<i64>(const f64* in, i64* out, usize n) noexcept { sat_round_portable_loop(in, out, n); }
template <> void convert_saturate_round<u64>(const f64* in, u64* out, usize n) noexcept { sat_round_portable_loop(in, out, n); }

template <> void pack_complex<f32>(const f32* re, const f32* im, c32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = c32(re[i], im[i]);
    }, detail::kCheapMaxWorkers);
}
template <> void pack_complex<f64>(const f64* re, const f64* im, c64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = c64(re[i], im[i]);
    }, detail::kCheapMaxWorkers);
}
template <> void pack_complex_real<f32>(const f32* re, c32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = c32(re[i], 0.0f);
    }, detail::kCheapMaxWorkers);
}
template <> void pack_complex_real<f64>(const f64* re, c64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = c64(re[i], 0.0);
    }, detail::kCheapMaxWorkers);
}
template <> void unpack_complex<f32>(const c32* in, f32* out_re, f32* out_im, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) { out_re[i] = in[i].re; out_im[i] = in[i].im; }
    }, detail::kCheapMaxWorkers);
}
template <> void unpack_complex<f64>(const c64* in, f64* out_re, f64* out_im, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) { out_re[i] = in[i].re; out_im[i] = in[i].im; }
    }, detail::kCheapMaxWorkers);
}

void u8_to_unit_f64(const u8* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f64>(in[i]) / 255.0;
    }, detail::kCheapMaxWorkers);
}
void u16_to_unit_f64(const u16* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f64>(in[i]) / 65535.0;
    }, detail::kCheapMaxWorkers);
}
void i16_to_unit_f64(const i16* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = (as<f64>(in[i]) + 32768.0) / 65535.0;
    }, detail::kCheapMaxWorkers);
}

namespace {
template <typename DstInt, typename SrcFloat>
void trunc_clamp_portable_loop(const SrcFloat* in, DstInt* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        constexpr f64 lo = as<f64>(Limits<DstInt>::kMin);
        constexpr f64 hi = as<f64>(Limits<DstInt>::kMax);
        for (usize i = s; i < e; ++i) {
            if (keel::is_nan(in[i])) {
                out[i] = as<DstInt>(0);
            } else {
                const f64 t = keel::trunc(as<f64>(in[i]));
                if (t <= lo) out[i] = Limits<DstInt>::kMin;
                else if (t >= hi) out[i] = Limits<DstInt>::kMax;
                else out[i] = as<DstInt>(t);
            }
        }
    }, detail::kCheapMaxWorkers);
}
} // namespace

template <> void convert<f64, i32>(const f64* in, i32* out, usize n) noexcept { trunc_clamp_portable_loop(in, out, n); }
template <> void convert<f64, u32>(const f64* in, u32* out, usize n) noexcept { trunc_clamp_portable_loop(in, out, n); }
template <> void convert<f64, i64>(const f64* in, i64* out, usize n) noexcept { trunc_clamp_portable_loop(in, out, n); }
template <> void convert<f64, u64>(const f64* in, u64* out, usize n) noexcept { trunc_clamp_portable_loop(in, out, n); }
template <> void convert<f32, i32>(const f32* in, i32* out, usize n) noexcept { trunc_clamp_portable_loop(in, out, n); }
template <> void convert<f32, u32>(const f32* in, u32* out, usize n) noexcept { trunc_clamp_portable_loop(in, out, n); }

template <> void nonzero_to_u8<f32>(const f32* in, u8* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = (in[i] != 0.0f) ? 1u : 0u;
    }, detail::kCheapMaxWorkers);
}
template <> void nonzero_to_u8<f64>(const f64* in, u8* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = (in[i] != 0.0) ? 1u : 0u;
    }, detail::kCheapMaxWorkers);
}

template <> f32 max_abs_imag<c32>(const c32* in, usize n) noexcept {
    f32 mx = 0.0f;
    for (usize i = 0; i < n; ++i) {
        const f32 a = keel::abs(in[i].im);
        if (keel::is_nan(a)) return a;
        if (a > mx) mx = a;
    }
    return mx;
}
template <> f64 max_abs_imag<c64>(const c64* in, usize n) noexcept {
    f64 mx = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 a = keel::abs(in[i].im);
        if (keel::is_nan(a)) return a;
        if (a > mx) mx = a;
    }
    return mx;
}

template <> void conj_scale<c32>(const c32* in, f32 scale, c32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = c32(in[i].re * scale, -in[i].im * scale);
    }, detail::kCheapMaxWorkers);
}
template <> void conj_scale<c64>(const c64* in, f64 scale, c64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = c64(in[i].re * scale, -in[i].im * scale);
    }, detail::kCheapMaxWorkers);
}

template <> f32 sum_sq_diff<f32>(const f32* a, const f32* b, usize n) noexcept {
    f32 acc = 0.0f;
    for (usize i = 0; i < n; ++i) { const f32 d = a[i] - b[i]; acc += d * d; }
    return acc;
}
template <> f64 sum_sq_diff<f64>(const f64* a, const f64* b, usize n) noexcept {
    f64 acc = 0.0;
    for (usize i = 0; i < n; ++i) { const f64 d = a[i] - b[i]; acc += d * d; }
    return acc;
}
template <> f32 sum_sq_diff<c32>(const c32* a, const c32* b, usize n) noexcept {
    f32 acc = 0.0f;
    for (usize i = 0; i < n; ++i) {
        const f32 dr = a[i].re - b[i].re;
        const f32 di = a[i].im - b[i].im;
        acc += dr * dr + di * di;
    }
    return acc;
}
template <> f64 sum_sq_diff<c64>(const c64* a, const c64* b, usize n) noexcept {
    f64 acc = 0.0;
    for (usize i = 0; i < n; ++i) {
        const f64 dr = a[i].re - b[i].re;
        const f64 di = a[i].im - b[i].im;
        acc += dr * dr + di * di;
    }
    return acc;
}

template <> void next_pow2_exp<f32>(const f32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::next_pow2_exp(in[i]);
    }, detail::kCheapMaxWorkers);
}
template <> void next_pow2_exp<f64>(const f64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::next_pow2_exp(in[i]);
    }, detail::kCheapMaxWorkers);
}
template <> void next_pow2_exp<c32>(const c32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::next_pow2_exp(in[i]);
    }, detail::kCheapMaxWorkers);
}
template <> void next_pow2_exp<c64>(const c64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::next_pow2_exp(in[i]);
    }, detail::kCheapMaxWorkers);
}
void next_pow2_exp_c64_to_f32(const c64* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            out[i] = keel::next_pow2_exp(keel::hypot(as<f32>(in[i].re), as<f32>(in[i].im)));
        }
    }, detail::kCheapMaxWorkers);
}

namespace {
template <typename IntT>
inline void next_pow2_exp_int_portable(const IntT* in, IntT* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::next_pow2_exp(in[i]);
    }, detail::kCheapMaxWorkers);
}
} // namespace

template <> void next_pow2_exp<i8>(const i8* in, i8* out, usize n) noexcept { next_pow2_exp_int_portable(in, out, n); }
template <> void next_pow2_exp<i16>(const i16* in, i16* out, usize n) noexcept { next_pow2_exp_int_portable(in, out, n); }
template <> void next_pow2_exp<i32>(const i32* in, i32* out, usize n) noexcept { next_pow2_exp_int_portable(in, out, n); }
template <> void next_pow2_exp<i64>(const i64* in, i64* out, usize n) noexcept { next_pow2_exp_int_portable(in, out, n); }
template <> void next_pow2_exp<u8>(const u8* in, u8* out, usize n) noexcept { next_pow2_exp_int_portable(in, out, n); }
template <> void next_pow2_exp<u16>(const u16* in, u16* out, usize n) noexcept { next_pow2_exp_int_portable(in, out, n); }
template <> void next_pow2_exp<u32>(const u32* in, u32* out, usize n) noexcept { next_pow2_exp_int_portable(in, out, n); }
template <> void next_pow2_exp<u64>(const u64* in, u64* out, usize n) noexcept { next_pow2_exp_int_portable(in, out, n); }

// ── 12. Relational Comparisons & Mixed Real-Complex Binary (Portable) ────────

namespace {

template <typename T>
[[nodiscard]] inline u8 eval_cmp_scalar(CmpOp op, T a, T b) noexcept {
    switch (op) {
        case CmpOp::Eq: return (a == b) ? u8{1} : u8{0};
        case CmpOp::Ne: return (a != b) ? u8{1} : u8{0};
        case CmpOp::Lt: return (a < b) ? u8{1} : u8{0};
        case CmpOp::Gt: return (a > b) ? u8{1} : u8{0};
        case CmpOp::Le: return (a <= b) ? u8{1} : u8{0};
        case CmpOp::Ge: return (a >= b) ? u8{1} : u8{0};
    }
    return u8{0};
}

inline c64 read_complex_elem_portable(const void* p, MixedOperandTag t, usize idx) noexcept {
    switch (t) {
        case MixedOperandTag::Complex:   return static_cast<const c64*>(p)[idx];
        case MixedOperandTag::Double:    return c64(static_cast<const f64*>(p)[idx], 0.0);
        case MixedOperandTag::Single:    return c64(as<f64>(static_cast<const f32*>(p)[idx]), 0.0);
        case MixedOperandTag::Complex32: {
            const c32 z = static_cast<const c32*>(p)[idx];
            return c64(as<f64>(z.real()), as<f64>(z.imag()));
        }
    }
    return c64(0.0, 0.0);
}

inline c32 read_complex32_elem_portable(const void* p, MixedOperandTag t, usize idx) noexcept {
    switch (t) {
        case MixedOperandTag::Complex32: return static_cast<const c32*>(p)[idx];
        case MixedOperandTag::Single:    return c32(static_cast<const f32*>(p)[idx], 0.0f);
        case MixedOperandTag::Double:    return c32(as<f32>(static_cast<const f64*>(p)[idx]), 0.0f);
        case MixedOperandTag::Complex: {
            const c64 z = static_cast<const c64*>(p)[idx];
            return c32(as<f32>(z.real()), as<f32>(z.imag()));
        }
    }
    return c32(0.0f, 0.0f);
}

inline const void* advance_complex_ptr_portable(const void* p, MixedOperandTag t, usize off) noexcept {
    switch (t) {
        case MixedOperandTag::Complex:   return static_cast<const c64*>(p) + off;
        case MixedOperandTag::Double:    return static_cast<const f64*>(p) + off;
        case MixedOperandTag::Single:    return static_cast<const f32*>(p) + off;
        case MixedOperandTag::Complex32: return static_cast<const c32*>(p) + off;
    }
    return p;
}

template <ComplexScalar C>
inline C eval_complex_binop_portable(BinaryOp op, C x, C y) noexcept {
    using R = RealOf<C>;
    switch (op) {
        case BinaryOp::Add: return x + y;
        case BinaryOp::Sub: return x - y;
        case BinaryOp::Mul: return x * y;
        case BinaryOp::Div: return x / y;
    }
    return C(as<R>(0), as<R>(0));
}

} // namespace

template <typename T>
    requires(IsSame<T, f64> || IsSame<T, f32> || IsSame<T, i32> || IsSame<T, u8>)
void cmp_vv(CmpOp op, const T* a, const T* b, u8* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        out[i] = eval_cmp_scalar(op, a[i], b[i]);
    }
}

template <typename T>
    requires(IsSame<T, f64> || IsSame<T, f32> || IsSame<T, i32> || IsSame<T, u8>)
void cmp_vs(CmpOp op, const T* a, T s, u8* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        out[i] = eval_cmp_scalar(op, a[i], s);
    }
}

template <typename T>
    requires(IsSame<T, u8> || IsSame<T, i32>)
void cmp_int_vs_f64(CmpOp op, const T* a, f64 s, u8* out, usize n) noexcept {
    if (n == 0u) return;
    if (keel::is_nan(s)) {
        keel::fill_n(out, n, (op == CmpOp::Ne) ? u8{1} : u8{0});
        return;
    }
    constexpr f64 kMinD = as<f64>(Limits<T>::kMin);
    constexpr f64 kMaxD = as<f64>(Limits<T>::kMax);

    switch (op) {
        case CmpOp::Eq:
        case CmpOp::Ne:
            if (s < kMinD || s > kMaxD || keel::floor(s) != s) {
                keel::fill_n(out, n, (op == CmpOp::Ne) ? u8{1} : u8{0});
                return;
            }
            cmp_vs<T>(op, a, as<T>(s), out, n);
            return;
        case CmpOp::Lt:
        case CmpOp::Ge: {
            const bool is_lt = (op == CmpOp::Lt);
            if (s <= kMinD) {
                keel::fill_n(out, n, is_lt ? u8{0} : u8{1});
                return;
            }
            if (s > kMaxD) {
                keel::fill_n(out, n, is_lt ? u8{1} : u8{0});
                return;
            }
            const T thresh = as<T>(keel::ceil(s) - 1.0);
            cmp_vs<T>(is_lt ? CmpOp::Le : CmpOp::Gt, a, thresh, out, n);
            return;
        }
        case CmpOp::Le:
        case CmpOp::Gt: {
            const bool is_le = (op == CmpOp::Le);
            if (s < kMinD) {
                keel::fill_n(out, n, is_le ? u8{0} : u8{1});
                return;
            }
            if (s >= kMaxD) {
                keel::fill_n(out, n, is_le ? u8{1} : u8{0});
                return;
            }
            const T thresh = as<T>(keel::floor(s));
            cmp_vs<T>(is_le ? CmpOp::Le : CmpOp::Gt, a, thresh, out, n);
            return;
        }
    }
}

template void cmp_vv<f64>(CmpOp, const f64*, const f64*, u8*, usize) noexcept;
template void cmp_vv<f32>(CmpOp, const f32*, const f32*, u8*, usize) noexcept;
template void cmp_vv<i32>(CmpOp, const i32*, const i32*, u8*, usize) noexcept;
template void cmp_vv<u8>(CmpOp, const u8*, const u8*, u8*, usize) noexcept;

template void cmp_vs<f64>(CmpOp, const f64*, f64, u8*, usize) noexcept;
template void cmp_vs<f32>(CmpOp, const f32*, f32, u8*, usize) noexcept;
template void cmp_vs<i32>(CmpOp, const i32*, i32, u8*, usize) noexcept;
template void cmp_vs<u8>(CmpOp, const u8*, u8, u8*, usize) noexcept;

template void cmp_int_vs_f64<u8>(CmpOp, const u8*, f64, u8*, usize) noexcept;
template void cmp_int_vs_f64<i32>(CmpOp, const i32*, f64, u8*, usize) noexcept;

bool mixed_complex_span(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize stride_a,
    const void* b, MixedOperandTag tb, usize stride_b,
    c64* out, usize n) noexcept {
    bool has_imag = false;
    for (usize i = 0u; i < n; ++i) {
        const c64 va = read_complex_elem_portable(a, ta, stride_a == 0u ? 0u : i);
        const c64 vb = read_complex_elem_portable(b, tb, stride_b == 0u ? 0u : i);
        const c64 v  = eval_complex_binop_portable(op, va, vb);
        if (v.imag() != 0.0) has_imag = true;
        out[i] = v;
    }
    return has_imag;
}

bool mixed_complex32_span(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize stride_a,
    const void* b, MixedOperandTag tb, usize stride_b,
    c32* out, usize n) noexcept {
    bool has_imag = false;
    for (usize i = 0u; i < n; ++i) {
        const c32 va = read_complex32_elem_portable(a, ta, stride_a == 0u ? 0u : i);
        const c32 vb = read_complex32_elem_portable(b, tb, stride_b == 0u ? 0u : i);
        const c32 v  = eval_complex_binop_portable(op, va, vb);
        if (v.imag() != 0.0f) has_imag = true;
        out[i] = v;
    }
    return has_imag;
}

bool broadcast_mixed_complex_2d(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize ar, usize ac,
    const void* b, MixedOperandTag tb, usize br, usize bc,
    c64* out, usize out_r, usize out_c) noexcept {
    const usize total = out_r * out_c;
    if (total == 0u) return false;
    const bool a_scalar = (ar == 1u && ac == 1u);
    const bool b_scalar = (br == 1u && bc == 1u);
    constexpr usize kParThreshold = detail::kCheapThreshold / 2u;
    if ((ar == out_r && ac == out_c && br == out_r && bc == out_c) || a_scalar || b_scalar) {
        Atomic<u8> any_imag{0u};
        detail::parallel_run(total, kParThreshold,
            [&](usize s, usize e) noexcept {
                const void* a_sub = a_scalar ? a : advance_complex_ptr_portable(a, ta, s);
                const void* b_sub = b_scalar ? b : advance_complex_ptr_portable(b, tb, s);
                const bool chunk_imag = mixed_complex_span(
                    op, a_sub, ta, a_scalar ? 0u : 1u, b_sub, tb, b_scalar ? 0u : 1u, out + s, e - s);
                if (chunk_imag && any_imag.load(MemoryOrder::Relaxed) == u8{0}) {
                    any_imag.store(u8{1}, MemoryOrder::Relaxed);
                }
            },
            detail::kCheapMaxWorkers);
        return any_imag.load(MemoryOrder::Relaxed) != u8{0};
    }
    Atomic<u8> any_imag{0u};
    const usize thresh = (total >= kParThreshold && out_c >= 4u) ? usize{2} : (out_c + 1u);
    detail::parallel_run(out_c, thresh,
        [&](usize c0, usize c1) noexcept {
            bool local_imag = false;
            for (usize c = c0; c < c1; ++c) {
                const usize a_col_off = (ac == 1u) ? 0u : (c * ar);
                const usize b_col_off = (bc == 1u) ? 0u : (c * br);
                const void* a_col = advance_complex_ptr_portable(a, ta, a_col_off);
                const void* b_col = advance_complex_ptr_portable(b, tb, b_col_off);
                if (mixed_complex_span(op, a_col, ta, (ar == 1u && out_r > 1u) ? 0u : 1u,
                                       b_col, tb, (br == 1u && out_r > 1u) ? 0u : 1u,
                                       out + c * out_r, out_r)) {
                    local_imag = true;
                }
            }
            if (local_imag && any_imag.load(MemoryOrder::Relaxed) == u8{0}) {
                any_imag.store(u8{1}, MemoryOrder::Relaxed);
            }
        },
        detail::kCheapMaxWorkers);
    return any_imag.load(MemoryOrder::Relaxed) != u8{0};
}

} // namespace keel::vmath
