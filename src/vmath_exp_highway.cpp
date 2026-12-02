#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_exp_highway.cpp"
#include <hwy/foreach_target.h>
#include "vmath_simd_kernels.h"

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T, class VecFn, class ScalarFn>
HWY_INLINE void UnaryLoopE(const T* in, T* out, usize n, VecFn vfn, ScalarFn sfn) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        hn::StoreU(vfn(d, v), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = sfn(in[i]);
    }
}

template <typename T, class BadMaskFn, class VecFn, class ScalarDomainFn, class ScalarFn>
HWY_INLINE bool TryUnaryLoopE(const T* in, T* out, usize n, const Atomic<bool>& aborted,
                              BadMaskFn bad_mask, VecFn vfn,
                              ScalarDomainFn sdom, ScalarFn sfn) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        if ((i & 1023u) == 0u && aborted.load(MemoryOrder::Relaxed)) {
            return false;
        }
        const auto v = hn::LoadU(d, in + i);
        if (HWY_UNLIKELY(!hn::AllFalse(d, bad_mask(d, v)))) {
            return false;
        }
        hn::StoreU(vfn(d, v), d, out + i);
    }
    for (; i < n; ++i) {
        const T v = in[i];
        if (!sdom(v)) {
            return false;
        }
        out[i] = sfn(v);
    }
    return true;
}

// ── Hyperbolic ───────────────────────────────────────────────────────────────

template <typename T>
void SinhImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeSinhVec(d, v); },
               [](T v) { return keel::sinh(v); });
}

template <typename T>
void CoshImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeCoshVec(d, v); },
               [](T v) { return keel::cosh(v); });
}

template <typename T>
void TanhImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return hn::Tanh(d, v); },
               [](T v) { return keel::tanh(v); });
}

template <typename T>
void AsinhImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeAsinhVec(d, v); },
               [](T v) { return keel::asinh(v); });
}

template <typename T>
void AcoshImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeAcoshVec(d, v); },
               [](T v) { return keel::acosh(v); });
}

template <typename T>
void AtanhImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeAtanhVec(d, v); },
               [](T v) { return keel::atanh(v); });
}

// ── Exp / Log / Roots / Powers ───────────────────────────────────────────────

template <typename T>
void ExpImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeExpVec(d, v); },
               [](T v) { return keel::exp(v); });
}

template <typename T>
void Exp2Impl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return Exp2Vec(d, v); },
               [](T v) { return keel::exp2(v); });
}

template <typename T>
void Expm1Impl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeExpm1Vec(d, v); },
               [](T v) { return keel::expm1(v); });
}

template <typename T>
void LogImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log(td, tv); }); },
               [](T v) { return keel::log(v); });
}

template <typename T>
void Log2Impl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log2(td, tv); }); },
               [](T v) { return keel::log2(v); });
}

template <typename T>
void Log10Impl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log10(td, tv); }); },
               [](T v) { return keel::log10(v); });
}

template <typename T>
void Log1pImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeLog1pVec(d, v); },
               [](T v) { return keel::log1p(v); });
}

template <typename T>
void SqrtImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto /*d*/, auto v) { return hn::Sqrt(v); },
               [](T v) { return keel::sqrt(v); });
}

// Pow for positive bases via Exp(b * Log(a)), falling back per block when a <= 0 or non-finite.
template <typename T>
void PowVVImpl(const T* a, const T* b, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto zero = hn::Zero(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto va = hn::LoadU(d, a + i);
        const auto vb = hn::LoadU(d, b + i);
        if (hn::AllTrue(d, hn::And(hn::Gt(va, zero), hn::And(hn::IsFinite(va), hn::IsFinite(vb))))) {
            hn::StoreU(SafeExpVec(d, hn::Mul(vb, hn::Log(d, va))), d, out + i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = keel::pow(a[i + j], b[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = keel::pow(a[i], b[i]);
    }
}

template <typename T>
void PowVSImpl(const T* a, T b, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    if (b == as<T>(2)) {
        usize i = 0;
        for (; i + lanes <= n; i += lanes) {
            const auto va = hn::LoadU(d, a + i);
            hn::StoreU(hn::Mul(va, va), d, out + i);
        }
        for (; i < n; ++i) out[i] = a[i] * a[i];
        return;
    }
    if (b == as<T>(0.5)) {
        usize i = 0;
        for (; i + lanes <= n; i += lanes) {
            const auto va = hn::LoadU(d, a + i);
            if (hn::AllTrue(d, hn::Ge(va, hn::Zero(d)))) {
                hn::StoreU(hn::Sqrt(va), d, out + i);
            } else {
                for (usize j = 0; j < lanes; ++j) out[i + j] = keel::pow(a[i + j], b);
            }
        }
        for (; i < n; ++i) out[i] = keel::pow(a[i], b);
        return;
    }
    if (b == as<T>(-1)) {
        const auto one = hn::Set(d, as<T>(1));
        usize i = 0;
        for (; i + lanes <= n; i += lanes) {
            hn::StoreU(hn::Div(one, hn::LoadU(d, a + i)), d, out + i);
        }
        for (; i < n; ++i) out[i] = as<T>(1) / a[i];
        return;
    }
    const auto vb = hn::Set(d, b);
    const auto zero = hn::Zero(d);
    usize i = 0;
    if (keel::is_finite(b)) {
        for (; i + lanes <= n; i += lanes) {
            const auto va = hn::LoadU(d, a + i);
            if (hn::AllTrue(d, hn::And(hn::Gt(va, zero), hn::IsFinite(va)))) {
                hn::StoreU(SafeExpVec(d, hn::Mul(vb, hn::Log(d, va))), d, out + i);
            } else {
                for (usize j = 0; j < lanes; ++j) out[i + j] = keel::pow(a[i + j], b);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = keel::pow(a[i], b);
    }
}

template <typename T>
void PowSVImpl(T a, const T* b, T* out, usize n) noexcept {
    if (a > as<T>(0) && keel::is_finite(a)) {
        const hn::ScalableTag<T> d;
        const usize lanes = hn::Lanes(d);
        const auto vla = hn::Set(d, keel::log(a));
        usize i = 0;
        for (; i + lanes <= n; i += lanes) {
            const auto vb = hn::LoadU(d, b + i);
            if (hn::AllTrue(d, hn::IsFinite(vb))) {
                hn::StoreU(SafeExpVec(d, hn::Mul(vb, vla)), d, out + i);
            } else {
                for (usize j = 0; j < lanes; ++j) out[i + j] = keel::pow(a, b[i + j]);
            }
        }
        for (; i < n; ++i) out[i] = keel::pow(a, b[i]);
        return;
    }
    for (usize i = 0; i < n; ++i) {
        out[i] = keel::pow(a, b[i]);
    }
}

// ── Magnitude, Sign, Rounding, Modulo & Wrapping ─────────────────────────────

template <typename T>
void AbsImpl(const T* in, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        hn::StoreU(hn::Abs(hn::LoadU(d, in + i + 0 * lanes)), d, out + i + 0 * lanes);
        hn::StoreU(hn::Abs(hn::LoadU(d, in + i + 1 * lanes)), d, out + i + 1 * lanes);
        hn::StoreU(hn::Abs(hn::LoadU(d, in + i + 2 * lanes)), d, out + i + 2 * lanes);
        hn::StoreU(hn::Abs(hn::LoadU(d, in + i + 3 * lanes)), d, out + i + 3 * lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::Abs(hn::LoadU(d, in + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::abs(in[i]);
    }
}

template <typename T>
void SignImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SignVec(d, v); },
               [](T v) { return detail::sign_scalar(v); });
}

template <typename T>
void CeilImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto /*d*/, auto v) { return hn::Ceil(v); },
               [](T v) { return keel::ceil(v); });
}

template <typename T>
void FloorImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto /*d*/, auto v) { return hn::Floor(v); },
               [](T v) { return keel::floor(v); });
}

template <typename T>
void TruncImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto /*d*/, auto v) { return hn::Trunc(v); },
               [](T v) { return keel::trunc(v); });
}

template <typename T>
void RoundImpl(const T* in, T* out, usize n) noexcept {
    // Match MATLAB's Trunc(v + CopySign(0.5, v)) on normal inputs, with integer guard >= 2^mantissa.
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return RoundHalfAwayVec(d, v); },
               [](T v) { return keel::round(v); });
}

// Separate mul/sub (no FMA) to stay bit-identical with scalar `(b != 0) ? a - floor(a/b)*b : a`.
template <class D, class V>
HWY_INLINE V ModFastVec(D d, V va, V vb) noexcept {
    const auto q = hn::Floor(hn::Div(va, vb));
    const auto r = hn::Sub(va, hn::Mul(q, vb));
    return hn::IfThenElse(hn::Eq(vb, hn::Zero(d)), va, r);
}

template <typename T>
void ModVVImpl(const T* a, const T* b, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(ModFastVec(d, hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = (b[i] != as<T>(0)) ? (a[i] - keel::floor(a[i] / b[i]) * b[i]) : a[i];
    }
}

template <typename T>
void ModVSImpl(const T* a, T m, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto vm = hn::Set(d, m);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(ModFastVec(d, hn::LoadU(d, a + i), vm), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = (m != as<T>(0)) ? (a[i] - keel::floor(a[i] / m) * m) : a[i];
    }
}

template <typename T>
void ModSVImpl(T a, const T* b, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto va = hn::Set(d, a);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(ModFastVec(d, va, hn::LoadU(d, b + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = (b[i] != as<T>(0)) ? (a - keel::floor(a / b[i]) * b[i]) : a;
    }
}

template <typename T>
void DegToRadImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return hn::Mul(v, hn::Set(d, SimdMathConsts<T>::kDeg2Rad)); },
               [](T v) { return keel::deg_to_rad(v); });
}

template <typename T>
void RadToDegImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return hn::Mul(v, hn::Set(d, SimdMathConsts<T>::kRad2Deg)); },
               [](T v) { return keel::rad_to_deg(v); });
}

template <class D, class V>
HWY_INLINE V WrapUpperVec(D d, V v, hn::TFromD<D> period_s) noexcept {
    const V zero = hn::Zero(d);
    const V period = hn::Set(d, period_s);
    const auto pos = hn::Gt(v, zero);
    const V q = hn::Floor(hn::Div(v, period));
    const V m = hn::Sub(v, hn::Mul(q, period));
    return hn::IfThenElse(hn::And(hn::Eq(m, zero), pos), period, m);
}

template <class D, class V>
HWY_INLINE V WrapSymVec(D d, V v, hn::TFromD<D> half_s, hn::TFromD<D> period_s) noexcept {
    const V half = hn::Set(d, half_s);
    const auto outside = hn::Gt(hn::Abs(v), half);
    const V wrapped = hn::Sub(WrapUpperVec(d, hn::Add(v, half), period_s), half);
    return hn::IfThenElse(outside, wrapped, v);
}

template <typename T>
void WrapToPiImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return WrapSymVec(d, v, pi<T>, tau<T>); },
               [](T v) { return keel::wrap_to_pi(v); });
}

template <typename T>
void WrapTo2PiImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return WrapUpperVec(d, v, tau<T>); },
               [](T v) { return keel::wrap_to_2pi(v); });
}

template <typename T>
void WrapTo180Impl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return WrapSymVec(d, v, as<T>(180), as<T>(360)); },
               [](T v) { return keel::wrap_to_180(v); });
}

template <typename T>
void WrapTo360Impl(const T* in, T* out, usize n) noexcept {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return WrapUpperVec(d, v, as<T>(360)); },
               [](T v) { return keel::wrap_to_360(v); });
}

// ── Domain-Checked Exp/Log/Hyp/Sqrt Kernels ──────────────────────────────────

template <typename T>
bool TryAtanhImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return SafeAtanhVec(d, v); },
        [](T v) { return detail::in_domain_unit(v); },
        [](T v) { return keel::atanh(v); });
}

template <typename T>
bool TryAcoshImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return SafeAcoshVec(d, v); },
        [](T v) { return detail::in_domain_ge_one(v); },
        [](T v) { return keel::acosh(v); });
}

template <typename T>
bool TrySqrtImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
        [](auto /*d*/, auto v) { return hn::Sqrt(v); },
        [](T v) { return detail::in_domain_nonneg(v); },
        [](T v) { return keel::sqrt(v); });
}

template <typename T>
bool TryLogImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
        [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log(td, tv); }); },
        [](T v) { return detail::in_domain_nonneg(v); },
        [](T v) { return keel::log(v); });
}

template <typename T>
bool TryLog2Impl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
        [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log2(td, tv); }); },
        [](T v) { return detail::in_domain_nonneg(v); },
        [](T v) { return keel::log2(v); });
}

template <typename T>
bool TryLog10Impl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
        [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log10(td, tv); }); },
        [](T v) { return detail::in_domain_nonneg(v); },
        [](T v) { return keel::log10(v); });
}

template <typename T>
bool TryLog1pImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Set(d, as<T>(-1))); },
        [](auto d, auto v) { return SafeLog1pVec(d, v); },
        [](T v) { return detail::in_domain_ge_neg_one(v); },
        [](T v) { return keel::log1p(v); });
}

#define VMATH_WRAP_UNARY(Name)                                                        \
    void Name##F32(const f32* in, f32* out, usize n) { Name##Impl<f32>(in, out, n); } \
    void Name##F64(const f64* in, f64* out, usize n) { Name##Impl<f64>(in, out, n); }

#define VMATH_WRAP_TRY(Name)                                                          \
    bool Name##F32(const f32* in, f32* out, usize n, const Atomic<bool>& ab) { return Name##Impl<f32>(in, out, n, ab); } \
    bool Name##F64(const f64* in, f64* out, usize n, const Atomic<bool>& ab) { return Name##Impl<f64>(in, out, n, ab); }

VMATH_WRAP_UNARY(Sinh)
VMATH_WRAP_UNARY(Cosh)
VMATH_WRAP_UNARY(Tanh)
VMATH_WRAP_UNARY(Asinh)
VMATH_WRAP_UNARY(Acosh)
VMATH_WRAP_UNARY(Atanh)

VMATH_WRAP_UNARY(Exp)
VMATH_WRAP_UNARY(Exp2)
VMATH_WRAP_UNARY(Expm1)
VMATH_WRAP_UNARY(Log)
VMATH_WRAP_UNARY(Log2)
VMATH_WRAP_UNARY(Log10)
VMATH_WRAP_UNARY(Log1p)
VMATH_WRAP_UNARY(Sqrt)

void PowVVF32(const f32* a, const f32* b, f32* out, usize n) { PowVVImpl<f32>(a, b, out, n); }
void PowVVF64(const f64* a, const f64* b, f64* out, usize n) { PowVVImpl<f64>(a, b, out, n); }
void PowVSF32(const f32* a, f32 b, f32* out, usize n) { PowVSImpl<f32>(a, b, out, n); }
void PowVSF64(const f64* a, f64 b, f64* out, usize n) { PowVSImpl<f64>(a, b, out, n); }
void PowSVF32(f32 a, const f32* b, f32* out, usize n) { PowSVImpl<f32>(a, b, out, n); }
void PowSVF64(f64 a, const f64* b, f64* out, usize n) { PowSVImpl<f64>(a, b, out, n); }

VMATH_WRAP_UNARY(Abs)
VMATH_WRAP_UNARY(Sign)
VMATH_WRAP_UNARY(Ceil)
VMATH_WRAP_UNARY(Floor)
VMATH_WRAP_UNARY(Trunc)
VMATH_WRAP_UNARY(Round)

void ModVVF32(const f32* a, const f32* b, f32* out, usize n) { ModVVImpl<f32>(a, b, out, n); }
void ModVVF64(const f64* a, const f64* b, f64* out, usize n) { ModVVImpl<f64>(a, b, out, n); }
void ModVSF32(const f32* a, f32 m, f32* out, usize n) { ModVSImpl<f32>(a, m, out, n); }
void ModVSF64(const f64* a, f64 m, f64* out, usize n) { ModVSImpl<f64>(a, m, out, n); }
void ModSVF32(f32 a, const f32* b, f32* out, usize n) { ModSVImpl<f32>(a, b, out, n); }
void ModSVF64(f64 a, const f64* b, f64* out, usize n) { ModSVImpl<f64>(a, b, out, n); }

VMATH_WRAP_UNARY(DegToRad)
VMATH_WRAP_UNARY(RadToDeg)
VMATH_WRAP_UNARY(WrapToPi)
VMATH_WRAP_UNARY(WrapTo2Pi)
VMATH_WRAP_UNARY(WrapTo180)
VMATH_WRAP_UNARY(WrapTo360)

VMATH_WRAP_TRY(TryAtanh)
VMATH_WRAP_TRY(TryAcosh)
VMATH_WRAP_TRY(TrySqrt)
VMATH_WRAP_TRY(TryLog)
VMATH_WRAP_TRY(TryLog2)
VMATH_WRAP_TRY(TryLog10)
VMATH_WRAP_TRY(TryLog1p)

#undef VMATH_WRAP_UNARY
#undef VMATH_WRAP_TRY

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

#define VMATH_EXPORT_UNARY_TRANS(PubName, Sym)                                        \
    HWY_EXPORT(Sym##F32);                                                             \
    HWY_EXPORT(Sym##F64);                                                             \
    void PubName(const f32* in, f32* out, usize n) noexcept {                         \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [=](usize s, usize e) {                                  \
                                 HWY_DYNAMIC_DISPATCH(Sym##F32)(in + s, out + s, e - s); \
                             });                                                      \
    }                                                                                 \
    void PubName(const f64* in, f64* out, usize n) noexcept {                         \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [=](usize s, usize e) {                                  \
                                 HWY_DYNAMIC_DISPATCH(Sym##F64)(in + s, out + s, e - s); \
                             });                                                      \
    }

#define VMATH_EXPORT_UNARY_CHEAP(PubName, Sym)                                        \
    HWY_EXPORT(Sym##F32);                                                             \
    HWY_EXPORT(Sym##F64);                                                             \
    void PubName(const f32* in, f32* out, usize n) noexcept {                         \
        detail::parallel_run(n, detail::kCheapThreshold,                              \
                             [=](usize s, usize e) {                                  \
                                 HWY_DYNAMIC_DISPATCH(Sym##F32)(in + s, out + s, e - s); \
                             }, detail::kCheapMaxWorkers);                            \
    }                                                                                 \
    void PubName(const f64* in, f64* out, usize n) noexcept {                         \
        detail::parallel_run(n, detail::kCheapThreshold,                              \
                             [=](usize s, usize e) {                                  \
                                 HWY_DYNAMIC_DISPATCH(Sym##F64)(in + s, out + s, e - s); \
                             }, detail::kCheapMaxWorkers);                            \
    }

#define VMATH_EXPORT_TRY(PubName, Sym)                                                \
    HWY_EXPORT(Sym##F32);                                                             \
    HWY_EXPORT(Sym##F64);                                                             \
    bool PubName(const f32* in, f32* out, usize n) noexcept {                         \
        if (n == 0) return true;                                                      \
        Atomic<bool> aborted{false};                                                  \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [&](usize s, usize e) {                                  \
                                 if (aborted.load(MemoryOrder::Relaxed)) return;      \
                                 if (!HWY_DYNAMIC_DISPATCH(Sym##F32)(in + s, out + s, e - s, aborted)) { \
                                     aborted.store(true, MemoryOrder::Relaxed);       \
                                 }                                                    \
                             });                                                      \
        return !aborted.load(MemoryOrder::Relaxed);                                   \
    }                                                                                 \
    bool PubName(const f64* in, f64* out, usize n) noexcept {                         \
        if (n == 0) return true;                                                      \
        Atomic<bool> aborted{false};                                                  \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [&](usize s, usize e) {                                  \
                                 if (aborted.load(MemoryOrder::Relaxed)) return;      \
                                 if (!HWY_DYNAMIC_DISPATCH(Sym##F64)(in + s, out + s, e - s, aborted)) { \
                                     aborted.store(true, MemoryOrder::Relaxed);       \
                                 }                                                    \
                             });                                                      \
        return !aborted.load(MemoryOrder::Relaxed);                                   \
    }

VMATH_EXPORT_UNARY_TRANS(sinh,  Sinh)
VMATH_EXPORT_UNARY_TRANS(cosh,  Cosh)
VMATH_EXPORT_UNARY_TRANS(tanh,  Tanh)
VMATH_EXPORT_UNARY_TRANS(asinh, Asinh)
VMATH_EXPORT_UNARY_TRANS(acosh, Acosh)
VMATH_EXPORT_UNARY_TRANS(atanh, Atanh)

VMATH_EXPORT_UNARY_TRANS(exp,   Exp)
VMATH_EXPORT_UNARY_TRANS(exp2,  Exp2)
VMATH_EXPORT_UNARY_TRANS(expm1, Expm1)
VMATH_EXPORT_UNARY_TRANS(log,   Log)
VMATH_EXPORT_UNARY_TRANS(log2,  Log2)
VMATH_EXPORT_UNARY_TRANS(log10, Log10)
VMATH_EXPORT_UNARY_TRANS(log1p, Log1p)
VMATH_EXPORT_UNARY_TRANS(sqrt,  Sqrt)

void cbrt(const f32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::cbrt(in[i]);
    });
}

void cbrt(const f64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::cbrt(in[i]);
    });
}

HWY_EXPORT(PowVVF32);
HWY_EXPORT(PowVVF64);
HWY_EXPORT(PowVSF32);
HWY_EXPORT(PowVSF64);
HWY_EXPORT(PowSVF32);
HWY_EXPORT(PowSVF64);

void pow(const f32* a, const f32* b, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PowVVF32)(a + s, b + s, out + s, e - s);
    });
}
void pow(const f64* a, const f64* b, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PowVVF64)(a + s, b + s, out + s, e - s);
    });
}
void pow_scalar(const f32* a, f32 b, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PowVSF32)(a + s, b, out + s, e - s);
    });
}
void pow_scalar(const f64* a, f64 b, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PowVSF64)(a + s, b, out + s, e - s);
    });
}
void scalar_pow(f32 a, const f32* b, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PowSVF32)(a, b + s, out + s, e - s);
    });
}
void scalar_pow(f64 a, const f64* b, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PowSVF64)(a, b + s, out + s, e - s);
    });
}

VMATH_EXPORT_UNARY_CHEAP(abs,   Abs)
VMATH_EXPORT_UNARY_CHEAP(sign,  Sign)
VMATH_EXPORT_UNARY_CHEAP(ceil,  Ceil)
VMATH_EXPORT_UNARY_CHEAP(floor, Floor)
VMATH_EXPORT_UNARY_CHEAP(trunc, Trunc)
VMATH_EXPORT_UNARY_CHEAP(round, Round)

HWY_EXPORT(ModVVF32);
HWY_EXPORT(ModVVF64);
HWY_EXPORT(ModVSF32);
HWY_EXPORT(ModVSF64);
HWY_EXPORT(ModSVF32);
HWY_EXPORT(ModSVF64);

void mod(const f32* a, const f32* b, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ModVVF32)(a + s, b + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
void mod(const f64* a, const f64* b, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ModVVF64)(a + s, b + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
void mod_scalar(const f32* a, f32 m, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ModVSF32)(a + s, m, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
void mod_scalar(const f64* a, f64 m, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ModVSF64)(a + s, m, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
void scalar_mod(f32 a, const f32* b, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ModSVF32)(a, b + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
void scalar_mod(f64 a, const f64* b, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ModSVF64)(a, b + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

void rem(const f32* a, const f32* b, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a[i], b[i]);
    });
}
void rem(const f64* a, const f64* b, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a[i], b[i]);
    });
}
void rem_scalar(const f32* a, f32 m, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a[i], m);
    });
}
void rem_scalar(const f64* a, f64 m, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a[i], m);
    });
}
void scalar_rem(f32 a, const f32* b, f32* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a, b[i]);
    });
}
void scalar_rem(f64 a, const f64* b, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a, b[i]);
    });
}

VMATH_EXPORT_UNARY_CHEAP(deg_to_rad,  DegToRad)
VMATH_EXPORT_UNARY_CHEAP(rad_to_deg,  RadToDeg)
VMATH_EXPORT_UNARY_CHEAP(wrap_to_pi,  WrapToPi)
VMATH_EXPORT_UNARY_CHEAP(wrap_to_2pi, WrapTo2Pi)
VMATH_EXPORT_UNARY_CHEAP(wrap_to_180, WrapTo180)
VMATH_EXPORT_UNARY_CHEAP(wrap_to_360, WrapTo360)

VMATH_EXPORT_TRY(try_atanh, TryAtanh)
VMATH_EXPORT_TRY(try_acosh, TryAcosh)
VMATH_EXPORT_TRY(try_sqrt,  TrySqrt)
VMATH_EXPORT_TRY(try_log,   TryLog)
VMATH_EXPORT_TRY(try_log2,  TryLog2)
VMATH_EXPORT_TRY(try_log10, TryLog10)
VMATH_EXPORT_TRY(try_log1p, TryLog1p)

#undef VMATH_EXPORT_UNARY_TRANS
#undef VMATH_EXPORT_UNARY_CHEAP
#undef VMATH_EXPORT_TRY

} // namespace keel::vmath

#endif // HWY_ONCE
