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

} // namespace

#define VMATH_PORTABLE_UNARY(PubName, Expr, Thr)                                      \
    void PubName(const f32* in, f32* out, usize n) noexcept {                         \
        run_unary(in, out, n, Thr, [](f32 v) -> f32 { return Expr; });                \
    }                                                                                 \
    void PubName(const f64* in, f64* out, usize n) noexcept {                         \
        run_unary(in, out, n, Thr, [](f64 v) -> f64 { return Expr; });                \
    }

#define VMATH_PORTABLE_BINARY(PubName, Expr, Thr)                                     \
    void PubName(const f32* a, const f32* b, f32* out, usize n) noexcept {            \
        run_binary(a, b, out, n, Thr, [](f32 x, f32 y) -> f32 { return Expr; });      \
    }                                                                                 \
    void PubName(const f64* a, const f64* b, f64* out, usize n) noexcept {            \
        run_binary(a, b, out, n, Thr, [](f64 x, f64 y) -> f64 { return Expr; });      \
    }

VMATH_PORTABLE_UNARY(sin,   keel::sin(v),   detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(cos,   keel::cos(v),   detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(tan,   keel::tan(v),   detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(asin,  keel::asin(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acos,  keel::acos(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(atan,  keel::atan(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_BINARY(atan2, keel::atan2(x, y), detail::kTranscendentalThreshold)
VMATH_PORTABLE_BINARY(hypot, keel::hypot(x, y), detail::kTranscendentalThreshold)

void sincos(const f32* in, f32* out_sin, f32* out_cos, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) keel::sincos(in[i], out_sin[i], out_cos[i]);
    });
}
void sincos(const f64* in, f64* out_sin, f64* out_cos, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) keel::sincos(in[i], out_sin[i], out_cos[i]);
    });
}

VMATH_PORTABLE_UNARY(sind,  keel::sind(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(cosd,  keel::cosd(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(tand,  keel::tand(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(asind, keel::asind(v), detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acosd, keel::acosd(v), detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(atand, keel::atand(v), detail::kTranscendentalThreshold)
VMATH_PORTABLE_BINARY(atan2d, keel::atan2d(x, y), detail::kTranscendentalThreshold)

VMATH_PORTABLE_UNARY(sinpi, keel::sinpi(v), detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(cospi, keel::cospi(v), detail::kTranscendentalThreshold)

VMATH_PORTABLE_UNARY(sec,   as<decltype(v)>(1) / keel::cos(v),        detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(csc,   as<decltype(v)>(1) / keel::sin(v),        detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(cot,   keel::cos(v) / keel::sin(v),              detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(sech,  as<decltype(v)>(1) / keel::cosh(v),       detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(csch,  as<decltype(v)>(1) / keel::sinh(v),       detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(coth,  keel::cosh(v) / keel::sinh(v),            detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(secd,  as<decltype(v)>(1) / keel::cosd(v),       detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(cscd,  as<decltype(v)>(1) / keel::sind(v),       detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(cotd,  keel::cosd(v) / keel::sind(v),            detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(asec,  keel::acos(as<decltype(v)>(1) / v),       detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acsc,  keel::asin(as<decltype(v)>(1) / v),       detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acot,  keel::atan(as<decltype(v)>(1) / v),       detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(asech, keel::acosh(as<decltype(v)>(1) / v),      detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acsch, keel::asinh(as<decltype(v)>(1) / v),      detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acoth, keel::atanh(as<decltype(v)>(1) / v),      detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(asecd, keel::acosd(as<decltype(v)>(1) / v),      detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acscd, keel::asind(as<decltype(v)>(1) / v),      detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acotd, keel::atand(as<decltype(v)>(1) / v),      detail::kTranscendentalThreshold)

VMATH_PORTABLE_UNARY(sinh,  keel::sinh(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(cosh,  keel::cosh(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(tanh,  keel::tanh(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(asinh, keel::asinh(v), detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(acosh, keel::acosh(v), detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(atanh, keel::atanh(v), detail::kTranscendentalThreshold)

VMATH_PORTABLE_UNARY(exp,   keel::exp(v),   detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(exp2,  keel::exp2(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(expm1, keel::expm1(v), detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(log,   keel::log(v),   detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(log2,  keel::log2(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(log10, keel::log10(v), detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(log1p, keel::log1p(v), detail::kTranscendentalThreshold)

VMATH_PORTABLE_UNARY(sqrt,  keel::sqrt(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_UNARY(cbrt,  keel::cbrt(v),  detail::kTranscendentalThreshold)
VMATH_PORTABLE_BINARY(pow,  keel::pow(x, y), detail::kTranscendentalThreshold)

void pow_scalar(const f32* a, f32 b, f32* out, usize n) noexcept {
    run_unary(a, out, n, detail::kTranscendentalThreshold, [=](f32 v) { return keel::pow(v, b); });
}
void pow_scalar(const f64* a, f64 b, f64* out, usize n) noexcept {
    run_unary(a, out, n, detail::kTranscendentalThreshold, [=](f64 v) { return keel::pow(v, b); });
}
void scalar_pow(f32 a, const f32* b, f32* out, usize n) noexcept {
    run_unary(b, out, n, detail::kTranscendentalThreshold, [=](f32 v) { return keel::pow(a, v); });
}
void scalar_pow(f64 a, const f64* b, f64* out, usize n) noexcept {
    run_unary(b, out, n, detail::kTranscendentalThreshold, [=](f64 v) { return keel::pow(a, v); });
}

VMATH_PORTABLE_UNARY(abs,   keel::abs(v),            detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(sign,  detail::sign_scalar(v),  detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(ceil,  keel::ceil(v),           detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(floor, keel::floor(v),          detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(trunc, keel::trunc(v),          detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(round, keel::round(v),          detail::kCheapThreshold)

VMATH_PORTABLE_BINARY(mod, (y != as<decltype(x)>(0)) ? (x - keel::floor(x / y) * y) : x, detail::kCheapThreshold)
VMATH_PORTABLE_BINARY(rem, detail::rem_scalar_op(x, y), detail::kTranscendentalThreshold)

void mod_scalar(const f32* a, f32 m, f32* out, usize n) noexcept {
    run_unary(a, out, n, detail::kCheapThreshold, [=](f32 v) { return (m != 0.0f) ? (v - keel::floor(v / m) * m) : v; });
}
void mod_scalar(const f64* a, f64 m, f64* out, usize n) noexcept {
    run_unary(a, out, n, detail::kCheapThreshold, [=](f64 v) { return (m != 0.0) ? (v - keel::floor(v / m) * m) : v; });
}
void scalar_mod(f32 a, const f32* b, f32* out, usize n) noexcept {
    run_unary(b, out, n, detail::kCheapThreshold, [=](f32 v) { return (v != 0.0f) ? (a - keel::floor(a / v) * v) : a; });
}
void scalar_mod(f64 a, const f64* b, f64* out, usize n) noexcept {
    run_unary(b, out, n, detail::kCheapThreshold, [=](f64 v) { return (v != 0.0) ? (a - keel::floor(a / v) * v) : a; });
}

void rem_scalar(const f32* a, f32 m, f32* out, usize n) noexcept {
    run_unary(a, out, n, detail::kTranscendentalThreshold, [=](f32 v) { return detail::rem_scalar_op(v, m); });
}
void rem_scalar(const f64* a, f64 m, f64* out, usize n) noexcept {
    run_unary(a, out, n, detail::kTranscendentalThreshold, [=](f64 v) { return detail::rem_scalar_op(v, m); });
}
void scalar_rem(f32 a, const f32* b, f32* out, usize n) noexcept {
    run_unary(b, out, n, detail::kTranscendentalThreshold, [=](f32 v) { return detail::rem_scalar_op(a, v); });
}
void scalar_rem(f64 a, const f64* b, f64* out, usize n) noexcept {
    run_unary(b, out, n, detail::kTranscendentalThreshold, [=](f64 v) { return detail::rem_scalar_op(a, v); });
}

VMATH_PORTABLE_UNARY(deg_to_rad,  keel::deg_to_rad(v),  detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(rad_to_deg,  keel::rad_to_deg(v),  detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(wrap_to_pi,  keel::wrap_to_pi(v),  detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(wrap_to_2pi, keel::wrap_to_2pi(v), detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(wrap_to_180, keel::wrap_to_180(v), detail::kCheapThreshold)
VMATH_PORTABLE_UNARY(wrap_to_360, keel::wrap_to_360(v), detail::kCheapThreshold)

#define VMATH_PORTABLE_TRY(PubName, DomFn, Expr)                                      \
    bool PubName(const f32* in, f32* out, usize n) noexcept {                         \
        return run_try_unary(in, out, n, [](f32 v) { return DomFn(v); }, [](f32 v) -> f32 { return Expr; }); \
    }                                                                                 \
    bool PubName(const f64* in, f64* out, usize n) noexcept {                         \
        return run_try_unary(in, out, n, [](f64 v) { return DomFn(v); }, [](f64 v) -> f64 { return Expr; }); \
    }

VMATH_PORTABLE_TRY(try_asin,  detail::in_domain_unit,       keel::asin(v))
VMATH_PORTABLE_TRY(try_acos,  detail::in_domain_unit,       keel::acos(v))
VMATH_PORTABLE_TRY(try_atanh, detail::in_domain_unit,       keel::atanh(v))
VMATH_PORTABLE_TRY(try_acosh, detail::in_domain_ge_one,     keel::acosh(v))
VMATH_PORTABLE_TRY(try_sqrt,  detail::in_domain_nonneg,     keel::sqrt(v))
VMATH_PORTABLE_TRY(try_log,   detail::in_domain_nonneg,     keel::log(v))
VMATH_PORTABLE_TRY(try_log2,  detail::in_domain_nonneg,     keel::log2(v))
VMATH_PORTABLE_TRY(try_log10, detail::in_domain_nonneg,     keel::log10(v))
VMATH_PORTABLE_TRY(try_log1p, detail::in_domain_ge_neg_one, keel::log1p(v))
VMATH_PORTABLE_TRY(try_asec,  detail::in_domain_asec,       keel::acos(as<decltype(v)>(1) / v))
VMATH_PORTABLE_TRY(try_acsc,  detail::in_domain_acsc,       keel::asin(as<decltype(v)>(1) / v))
VMATH_PORTABLE_TRY(try_asech, detail::in_domain_asech,      keel::acosh(as<decltype(v)>(1) / v))
VMATH_PORTABLE_TRY(try_acoth, detail::in_domain_acoth,      keel::atanh(as<decltype(v)>(1) / v))

#undef VMATH_PORTABLE_UNARY
#undef VMATH_PORTABLE_BINARY
#undef VMATH_PORTABLE_TRY

// ── Complex & Polar/Cartesian ────────────────────────────────────────────────

#define VMATH_PORTABLE_COMPLEX(PubName, Fn)                                           \
    void PubName(const c32* in, c32* out, usize n) noexcept {                         \
        detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) { \
            for (usize i = s; i < e; ++i) out[i] = Fn(in[i]);                         \
        });                                                                           \
    }                                                                                 \
    void PubName(const c64* in, c64* out, usize n) noexcept {                         \
        detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) { \
            for (usize i = s; i < e; ++i) out[i] = Fn(in[i]);                         \
        });                                                                           \
    }

VMATH_PORTABLE_COMPLEX(sin,  detail::csin_scalar)
VMATH_PORTABLE_COMPLEX(cos,  detail::ccos_scalar)
VMATH_PORTABLE_COMPLEX(exp,  detail::cexp_scalar)
VMATH_PORTABLE_COMPLEX(sinh, detail::csinh_scalar)
VMATH_PORTABLE_COMPLEX(cosh, detail::ccosh_scalar)
VMATH_PORTABLE_COMPLEX(conj, keel::conj)

#undef VMATH_PORTABLE_COMPLEX

void abs(const c32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::abs(in[i]);
    });
}
void abs(const c64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::abs(in[i]);
    });
}

void arg(const c32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::atan2(in[i].im, in[i].re);
    });
}
void arg(const c64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::atan2(in[i].im, in[i].re);
    });
}

bool all_imag_zero(const c32* in, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        if (!(in[i].im == 0.0f)) return false;
    }
    return true;
}
bool all_imag_zero(const c64* in, usize n) noexcept {
    for (usize i = 0; i < n; ++i) {
        if (!(in[i].im == 0.0)) return false;
    }
    return true;
}

void pol2cart(const f32* theta, const f32* rho, f32* out_x, f32* out_y, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            f32 sn = 0.0f, cs = 0.0f;
            keel::sincos(theta[i], sn, cs);
            out_x[i] = rho[i] * cs;
            out_y[i] = rho[i] * sn;
        }
    });
}
void pol2cart(const f64* theta, const f64* rho, f64* out_x, f64* out_y, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            f64 sn = 0.0, cs = 0.0;
            keel::sincos(theta[i], sn, cs);
            out_x[i] = rho[i] * cs;
            out_y[i] = rho[i] * sn;
        }
    });
}

void cart2pol(const f32* x, const f32* y, f32* out_theta, f32* out_rho, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            out_theta[i] = keel::atan2(y[i], x[i]);
            out_rho[i] = keel::hypot(x[i], y[i]);
        }
    });
}
void cart2pol(const f64* x, const f64* y, f64* out_theta, f64* out_rho, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            out_theta[i] = keel::atan2(y[i], x[i]);
            out_rho[i] = keel::hypot(x[i], y[i]);
        }
    });
}

// ── Fused Portable ───────────────────────────────────────────────────────────

template <RealScalar T, bool Divide>
static void fused_portable_impl(UnaryOp op, const T* x, T p0, T p1, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) {
            const T iv = Divide ? ((x[i] - p0) / p1) : (x[i] * p0 + p1);
            out[i] = detail::eval_unary_op_scalar(op, iv);
        }
    });
}

template <RealScalar T, bool Divide>
static bool try_fused_portable_impl(UnaryOp op, const T* x, T p0, T p1, T* out, usize n) noexcept {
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

void unary_affine(UnaryOp op, const f32* x, f32 scale, f32 offset, f32* out, usize n) noexcept {
    fused_portable_impl<f32, false>(op, x, scale, offset, out, n);
}
void unary_affine(UnaryOp op, const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    fused_portable_impl<f64, false>(op, x, scale, offset, out, n);
}
void unary_shift_div(UnaryOp op, const f32* x, f32 sub, f32 div, f32* out, usize n) noexcept {
    fused_portable_impl<f32, true>(op, x, sub, div, out, n);
}
void unary_shift_div(UnaryOp op, const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    fused_portable_impl<f64, true>(op, x, sub, div, out, n);
}
bool try_unary_affine(UnaryOp op, const f32* x, f32 scale, f32 offset, f32* out, usize n) noexcept {
    return try_fused_portable_impl<f32, false>(op, x, scale, offset, out, n);
}
bool try_unary_affine(UnaryOp op, const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    return try_fused_portable_impl<f64, false>(op, x, scale, offset, out, n);
}
bool try_unary_shift_div(UnaryOp op, const f32* x, f32 sub, f32 div, f32* out, usize n) noexcept {
    return try_fused_portable_impl<f32, true>(op, x, sub, div, out, n);
}
bool try_unary_shift_div(UnaryOp op, const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    return try_fused_portable_impl<f64, true>(op, x, sub, div, out, n);
}

} // namespace keel::vmath
