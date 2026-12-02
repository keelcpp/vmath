#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_complex_highway.cpp"
#include <hwy/foreach_target.h>
#include "vmath_simd_kernels.h"

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// sin(x + i*y) = sin(x)*cosh(y) + i * cos(x)*sinh(y)
template <typename T>
void ComplexSinImpl(const Complex<T>* in, Complex<T>* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        if (HWY_LIKELY(hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))))) {
            hn::VFromD<decltype(d)> sr, cr;
            EvalSinCosBlock(d, vr, sr, cr);
            const auto chy = SafeCoshVec(d, vi);
            const auto shy = SafeSinhVec(d, vi);
            hn::StoreInterleaved2(hn::Mul(sr, chy), hn::Mul(cr, shy), d, dst + 2 * i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = detail::csin_scalar(in[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = detail::csin_scalar(in[i]);
    }
}

// cos(x + i*y) = cos(x)*cosh(y) - i * sin(x)*sinh(y)
template <typename T>
void ComplexCosImpl(const Complex<T>* in, Complex<T>* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        if (HWY_LIKELY(hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))))) {
            hn::VFromD<decltype(d)> sr, cr;
            EvalSinCosBlock(d, vr, sr, cr);
            const auto chy = SafeCoshVec(d, vi);
            const auto shy = SafeSinhVec(d, vi);
            hn::StoreInterleaved2(hn::Mul(cr, chy), hn::Neg(hn::Mul(sr, shy)), d, dst + 2 * i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = detail::ccos_scalar(in[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = detail::ccos_scalar(in[i]);
    }
}

// exp(x + i*y) = exp(x) * (cos(y) + i * sin(y)), preserving exact 0 imag when y == 0.
template <typename T>
void ComplexExpImpl(const Complex<T>* in, Complex<T>* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    T* dst = reinterpret_cast<T*>(out);
    const auto zero = hn::Zero(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        if (HWY_LIKELY(hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))))) {
            const auto er = SafeExpVec(d, vr);
            hn::VFromD<decltype(d)> si, ci;
            EvalSinCosBlock(d, vi, si, ci);
            const auto out_re = hn::Mul(er, ci);
            const auto out_im = hn::IfThenZeroElse(hn::Eq(vi, zero), hn::Mul(er, si));
            hn::StoreInterleaved2(out_re, out_im, d, dst + 2 * i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = detail::cexp_scalar(in[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = detail::cexp_scalar(in[i]);
    }
}

template <typename T>
void ComplexSinhImpl(const Complex<T>* in, Complex<T>* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        if (HWY_LIKELY(hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))))) {
            hn::VFromD<decltype(d)> si, ci;
            EvalSinCosBlock(d, vi, si, ci);
            const auto shr = SafeSinhVec(d, vr);
            const auto chr = SafeCoshVec(d, vr);
            hn::StoreInterleaved2(hn::Mul(shr, ci), hn::Mul(chr, si), d, dst + 2 * i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = detail::csinh_scalar(in[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = detail::csinh_scalar(in[i]);
    }
}

template <typename T>
void ComplexCoshImpl(const Complex<T>* in, Complex<T>* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        if (HWY_LIKELY(hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))))) {
            hn::VFromD<decltype(d)> si, ci;
            EvalSinCosBlock(d, vi, si, ci);
            const auto shr = SafeSinhVec(d, vr);
            const auto chr = SafeCoshVec(d, vr);
            hn::StoreInterleaved2(hn::Mul(chr, ci), hn::Mul(shr, si), d, dst + 2 * i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = detail::ccosh_scalar(in[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = detail::ccosh_scalar(in[i]);
    }
}

template <typename T>
void ComplexConjImpl(const Complex<T>* in, Complex<T>* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        hn::StoreInterleaved2(vr, hn::Neg(vi), d, dst + 2 * i);
    }
    for (; i < n; ++i) {
        out[i] = keel::conj(in[i]);
    }
}

template <typename T>
void ComplexAbsImpl(const Complex<T>* in, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        hn::StoreU(hn::Hypot(d, vr, vi), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::abs(in[i]);
    }
}

template <typename T>
void ComplexArgImpl(const Complex<T>* in, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        hn::StoreU(hn::Atan2(d, vi, vr), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::atan2(in[i].im, in[i].re);
    }
}

template <typename T>
bool AllImagZeroImpl(const Complex<T>* in, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    const auto zero = hn::Zero(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr, vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        (void)vr;
        if (!hn::AllTrue(d, hn::Eq(vi, zero))) {
            return false;
        }
    }
    for (; i < n; ++i) {
        if (!(in[i].im == as<T>(0))) {
            return false;
        }
    }
    return true;
}

template <typename T>
void Pol2CartImpl(const T* theta, const T* rho, T* out_x, T* out_y, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vt = hn::LoadU(d, theta + i);
        const auto vr = hn::LoadU(d, rho + i);
        hn::VFromD<decltype(d)> vs, vc;
        EvalSinCosBlock(d, vt, vs, vc);
        hn::StoreU(hn::Mul(vr, vc), d, out_x + i);
        hn::StoreU(hn::Mul(vr, vs), d, out_y + i);
    }
    for (; i < n; ++i) {
        T s = as<T>(0), c = as<T>(0);
        keel::sincos(theta[i], s, c);
        out_x[i] = rho[i] * c;
        out_y[i] = rho[i] * s;
    }
}

template <typename T>
void Cart2PolImpl(const T* x, const T* y, T* out_theta, T* out_rho, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vx = hn::LoadU(d, x + i);
        const auto vy = hn::LoadU(d, y + i);
        hn::StoreU(hn::Atan2(d, vy, vx), d, out_theta + i);
        hn::StoreU(hn::Hypot(d, vx, vy), d, out_rho + i);
    }
    for (; i < n; ++i) {
        out_theta[i] = keel::atan2(y[i], x[i]);
        out_rho[i] = keel::hypot(x[i], y[i]);
    }
}

void ComplexSinC32(const c32* in, c32* out, usize n) { ComplexSinImpl<f32>(in, out, n); }
void ComplexSinC64(const c64* in, c64* out, usize n) { ComplexSinImpl<f64>(in, out, n); }
void ComplexCosC32(const c32* in, c32* out, usize n) { ComplexCosImpl<f32>(in, out, n); }
void ComplexCosC64(const c64* in, c64* out, usize n) { ComplexCosImpl<f64>(in, out, n); }
void ComplexExpC32(const c32* in, c32* out, usize n) { ComplexExpImpl<f32>(in, out, n); }
void ComplexExpC64(const c64* in, c64* out, usize n) { ComplexExpImpl<f64>(in, out, n); }
void ComplexSinhC32(const c32* in, c32* out, usize n) { ComplexSinhImpl<f32>(in, out, n); }
void ComplexSinhC64(const c64* in, c64* out, usize n) { ComplexSinhImpl<f64>(in, out, n); }
void ComplexCoshC32(const c32* in, c32* out, usize n) { ComplexCoshImpl<f32>(in, out, n); }
void ComplexCoshC64(const c64* in, c64* out, usize n) { ComplexCoshImpl<f64>(in, out, n); }
void ComplexConjC32(const c32* in, c32* out, usize n) { ComplexConjImpl<f32>(in, out, n); }
void ComplexConjC64(const c64* in, c64* out, usize n) { ComplexConjImpl<f64>(in, out, n); }
void ComplexAbsC32(const c32* in, f32* out, usize n) { ComplexAbsImpl<f32>(in, out, n); }
void ComplexAbsC64(const c64* in, f64* out, usize n) { ComplexAbsImpl<f64>(in, out, n); }
void ComplexArgC32(const c32* in, f32* out, usize n) { ComplexArgImpl<f32>(in, out, n); }
void ComplexArgC64(const c64* in, f64* out, usize n) { ComplexArgImpl<f64>(in, out, n); }
bool AllImagZeroC32(const c32* in, usize n) { return AllImagZeroImpl<f32>(in, n); }
bool AllImagZeroC64(const c64* in, usize n) { return AllImagZeroImpl<f64>(in, n); }
void Pol2CartF32(const f32* t, const f32* r, f32* x, f32* y, usize n) { Pol2CartImpl<f32>(t, r, x, y, n); }
void Pol2CartF64(const f64* t, const f64* r, f64* x, f64* y, usize n) { Pol2CartImpl<f64>(t, r, x, y, n); }
void Cart2PolF32(const f32* x, const f32* y, f32* t, f32* r, usize n) { Cart2PolImpl<f32>(x, y, t, r, n); }
void Cart2PolF64(const f64* x, const f64* y, f64* t, f64* r, usize n) { Cart2PolImpl<f64>(x, y, t, r, n); }

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

#define VMATH_EXPORT_COMPLEX_UNARY(PubName, Sym, Thr)                                 \
    HWY_EXPORT(Sym##C32);                                                             \
    HWY_EXPORT(Sym##C64);                                                             \
    void PubName(const c32* in, c32* out, usize n) noexcept {                         \
        detail::parallel_run(n, Thr, [=](usize s, usize e) {                          \
            HWY_DYNAMIC_DISPATCH(Sym##C32)(in + s, out + s, e - s);                   \
        });                                                                           \
    }                                                                                 \
    void PubName(const c64* in, c64* out, usize n) noexcept {                         \
        detail::parallel_run(n, Thr, [=](usize s, usize e) {                          \
            HWY_DYNAMIC_DISPATCH(Sym##C64)(in + s, out + s, e - s);                   \
        });                                                                           \
    }

VMATH_EXPORT_COMPLEX_UNARY(sin,  ComplexSin,  detail::kTranscendentalThreshold)
VMATH_EXPORT_COMPLEX_UNARY(cos,  ComplexCos,  detail::kTranscendentalThreshold)
VMATH_EXPORT_COMPLEX_UNARY(exp,  ComplexExp,  detail::kTranscendentalThreshold)
VMATH_EXPORT_COMPLEX_UNARY(sinh, ComplexSinh, detail::kTranscendentalThreshold)
VMATH_EXPORT_COMPLEX_UNARY(cosh, ComplexCosh, detail::kTranscendentalThreshold)
VMATH_EXPORT_COMPLEX_UNARY(conj, ComplexConj, detail::kCheapThreshold)

#undef VMATH_EXPORT_COMPLEX_UNARY

HWY_EXPORT(ComplexAbsC32);
HWY_EXPORT(ComplexAbsC64);
HWY_EXPORT(ComplexArgC32);
HWY_EXPORT(ComplexArgC64);
HWY_EXPORT(AllImagZeroC32);
HWY_EXPORT(AllImagZeroC64);
HWY_EXPORT(Pol2CartF32);
HWY_EXPORT(Pol2CartF64);
HWY_EXPORT(Cart2PolF32);
HWY_EXPORT(Cart2PolF64);

void abs(const c32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ComplexAbsC32)(in + s, out + s, e - s);
    });
}
void abs(const c64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ComplexAbsC64)(in + s, out + s, e - s);
    });
}

void arg(const c32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ComplexArgC32)(in + s, out + s, e - s);
    });
}
void arg(const c64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ComplexArgC64)(in + s, out + s, e - s);
    });
}

bool all_imag_zero(const c32* in, usize n) noexcept {
    if (n == 0) return true;
    return HWY_DYNAMIC_DISPATCH(AllImagZeroC32)(in, n);
}
bool all_imag_zero(const c64* in, usize n) noexcept {
    if (n == 0) return true;
    return HWY_DYNAMIC_DISPATCH(AllImagZeroC64)(in, n);
}

void pol2cart(const f32* theta, const f32* rho, f32* out_x, f32* out_y, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(Pol2CartF32)(theta + s, rho + s, out_x + s, out_y + s, e - s);
    });
}
void pol2cart(const f64* theta, const f64* rho, f64* out_x, f64* out_y, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(Pol2CartF64)(theta + s, rho + s, out_x + s, out_y + s, e - s);
    });
}

void cart2pol(const f32* x, const f32* y, f32* out_theta, f32* out_rho, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(Cart2PolF32)(x + s, y + s, out_theta + s, out_rho + s, e - s);
    });
}
void cart2pol(const f64* x, const f64* y, f64* out_theta, f64* out_rho, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(Cart2PolF64)(x + s, y + s, out_theta + s, out_rho + s, e - s);
    });
}

} // namespace keel::vmath

#endif // HWY_ONCE
