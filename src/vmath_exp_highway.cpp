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
    keel::unused(sfn);
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        hn::StoreU(vfn(d, v), d, out + i);
    }
    if (i < n) {
        const usize rem = n - i;
        const auto v = hn::LoadN(d, in + i, rem);
        hn::StoreN(vfn(d, v), d, out + i, rem);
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

template <typename T>
void SinhImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeSinhVec(d, v); },
               [](T v) { return keel::sinh(v); });
}

template <typename T>
void CoshImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeCoshVec(d, v); },
               [](T v) { return keel::cosh(v); });
}

template <typename T>
void TanhImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return hn::Tanh(d, v); },
               [](T v) { return keel::tanh(v); });
}

template <typename T>
void AsinhImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeAsinhVec(d, v); },
               [](T v) { return keel::asinh(v); });
}

template <typename T>
void AcoshImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeAcoshVec(d, v); },
               [](T v) { return keel::acosh(v); });
}

template <typename T>
void AtanhImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeAtanhVec(d, v); },
               [](T v) { return keel::atanh(v); });
}

template <typename T>
void ExpImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeExpVec(d, v); },
               [](T v) { return keel::exp(v); });
}

template <typename T>
void Exp2Impl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return Exp2Vec(d, v); },
               [](T v) { return keel::exp2(v); });
}

template <typename T>
void Exp10Impl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return Exp10Vec(d, v); },
               [](T v) { return detail::exp10_scalar(v); });
}

template <typename T>
void Expm1Impl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeExpm1Vec(d, v); },
               [](T v) { return keel::expm1(v); });
}

template <typename T>
void LogImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log(td, tv); }); },
               [](T v) { return keel::log(v); });
}

template <typename T>
void Log2Impl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log2(td, tv); }); },
               [](T v) { return keel::log2(v); });
}

template <typename T>
void Log10Impl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log10(td, tv); }); },
               [](T v) { return keel::log10(v); });
}

template <typename T>
void Log1pImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SafeLog1pVec(d, v); },
               [](T v) { return keel::log1p(v); });
}

template <typename T>
void SqrtImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto /*d*/, auto v) { return hn::Sqrt(v); },
               [](T v) { return keel::sqrt(v); });
}

template <typename T>
void PowVVImpl(const T* a, const T* b, T* out, usize n) {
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
void PowVSImpl(const T* a, T b, T* out, usize n) {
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
void PowSVImpl(T a, const T* b, T* out, usize n) {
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

template <typename T>
void AbsImpl(const T* in, T* out, usize n) {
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
void SignImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return SignVec(d, v); },
               [](T v) { return detail::sign_scalar(v); });
}

template <typename T>
void CeilImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto /*d*/, auto v) { return hn::Ceil(v); },
               [](T v) { return keel::ceil(v); });
}

template <typename T>
void FloorImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto /*d*/, auto v) { return hn::Floor(v); },
               [](T v) { return keel::floor(v); });
}

template <typename T>
void TruncImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto /*d*/, auto v) { return hn::Trunc(v); },
               [](T v) { return keel::trunc(v); });
}

template <typename T>
void RoundImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return RoundHalfAwayVec(d, v); },
               [](T v) { return keel::round(v); });
}

template <class D, class V>
HWY_INLINE V ModFastVec(D d, V va, V vb) noexcept {
    const auto q = hn::Floor(hn::Div(va, vb));
    const auto r = hn::Sub(va, hn::Mul(q, vb));
    return hn::IfThenElse(hn::Eq(vb, hn::Zero(d)), va, r);
}

template <typename T>
void ModVVImpl(const T* a, const T* b, T* out, usize n) {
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
void ModVSImpl(const T* a, T m, T* out, usize n) {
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
void ModSVImpl(T a, const T* b, T* out, usize n) {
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
void DegToRadImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return hn::Mul(v, hn::Set(d, SimdMathConsts<T>::kDeg2Rad)); },
               [](T v) { return keel::deg_to_rad(v); });
}

template <typename T>
void RadToDegImpl(const T* in, T* out, usize n) {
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
void WrapToPiImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return WrapSymVec(d, v, pi<T>, tau<T>); },
               [](T v) { return keel::wrap_to_pi(v); });
}

template <typename T>
void WrapTo2PiImpl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return WrapUpperVec(d, v, tau<T>); },
               [](T v) { return keel::wrap_to_2pi(v); });
}

template <typename T>
void WrapTo180Impl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return WrapSymVec(d, v, as<T>(180), as<T>(360)); },
               [](T v) { return keel::wrap_to_180(v); });
}

template <typename T>
void WrapTo360Impl(const T* in, T* out, usize n) {
    UnaryLoopE(in, out, n,
               [](auto d, auto v) { return WrapUpperVec(d, v, as<T>(360)); },
               [](T v) { return keel::wrap_to_360(v); });
}

template <typename T>
bool TryAtanhImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return SafeAtanhVec(d, v); },
        [](T v) { return detail::in_domain_unit(v); },
        [](T v) { return keel::atanh(v); });
}

template <typename T>
bool TryAcoshImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return SafeAcoshVec(d, v); },
        [](T v) { return detail::in_domain_ge_one(v); },
        [](T v) { return keel::acosh(v); });
}

template <typename T>
bool TrySqrtImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
        [](auto /*d*/, auto v) { return hn::Sqrt(v); },
        [](T v) { return detail::in_domain_nonneg(v); },
        [](T v) { return keel::sqrt(v); });
}

template <typename T>
bool TryLogImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
        [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log(td, tv); }); },
        [](T v) { return detail::in_domain_nonneg(v); },
        [](T v) { return keel::log(v); });
}

template <typename T>
bool TryLog2Impl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
        [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log2(td, tv); }); },
        [](T v) { return detail::in_domain_nonneg(v); },
        [](T v) { return keel::log2(v); });
}

template <typename T>
bool TryLog10Impl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
        [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log10(td, tv); }); },
        [](T v) { return detail::in_domain_nonneg(v); },
        [](T v) { return keel::log10(v); });
}

template <typename T>
bool TryLog1pImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoopE(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(v, hn::Set(d, as<T>(-1))); },
        [](auto d, auto v) { return SafeLog1pVec(d, v); },
        [](T v) { return detail::in_domain_ge_neg_one(v); },
        [](T v) { return keel::log1p(v); });
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

namespace {

template <typename T>
inline void dispatch_unary_trans_e(const T* in, T* out, usize n, void (*kernel)(const T*, T*, usize)) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    });
}

template <typename T>
inline void dispatch_unary_cheap_e(const T* in, T* out, usize n, void (*kernel)(const T*, T*, usize)) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <typename T>
inline bool dispatch_try_e(
    const T* in, T* out, usize n, bool (*kernel)(const T*, T*, usize, const Atomic<bool>&)) noexcept {
    if (n == 0) return true;
    Atomic<bool> aborted{false};
    detail::parallel_run(n, detail::kTranscendentalThreshold, [&](usize s, usize e) {
        if (aborted.load(MemoryOrder::Relaxed)) return;
        if (!kernel(in + s, out + s, e - s, aborted)) {
            aborted.store(true, MemoryOrder::Relaxed);
        }
    });
    return !aborted.load(MemoryOrder::Relaxed);
}

} // namespace

template <RealScalar T>
void sinh(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SinhTable, SinhImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(SinhTable));
}

template <RealScalar T>
void cosh(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CoshTable, CoshImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(CoshTable));
}

template <RealScalar T>
void tanh(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TanhTable, TanhImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(TanhTable));
}

template <RealScalar T>
void asinh(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AsinhTable, AsinhImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(AsinhTable));
}

template <RealScalar T>
void acosh(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcoshTable, AcoshImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(AcoshTable));
}

template <RealScalar T>
void atanh(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AtanhTable, AtanhImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(AtanhTable));
}

template <RealScalar T>
void exp(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(ExpTable, ExpImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(ExpTable));
}

template <RealScalar T>
void exp2(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(Exp2Table, Exp2Impl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(Exp2Table));
}

template <RealScalar T>
void exp10(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(Exp10Table, Exp10Impl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(Exp10Table));
}

template <RealScalar T>
void expm1(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(Expm1Table, Expm1Impl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(Expm1Table));
}

template <RealScalar T>
void log(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(LogTable, LogImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(LogTable));
}

template <RealScalar T>
void log2(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(Log2Table, Log2Impl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(Log2Table));
}

template <RealScalar T>
void log10(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(Log10Table, Log10Impl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(Log10Table));
}

template <RealScalar T>
void log1p(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(Log1pTable, Log1pImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(Log1pTable));
}

template <RealScalar T>
void sqrt(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SqrtTable, SqrtImpl<T>);
    dispatch_unary_trans_e(in, out, n, HWY_DYNAMIC_POINTER_T(SqrtTable));
}

template <RealScalar T>
void cbrt(const T* in, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = keel::cbrt(in[i]);
    });
}

template <RealScalar T>
void pow(const T* a, const T* b, T* out, usize n) noexcept {
    HWY_EXPORT_T(PowVVTable, PowVVImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(PowVVTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(a + s, b + s, out + s, e - s);
    });
}

template <RealScalar T>
void pow_scalar(const T* a, ScalarOf<T> b, T* out, usize n) noexcept {
    HWY_EXPORT_T(PowVSTable, PowVSImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(PowVSTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(a + s, b, out + s, e - s);
    });
}

template <RealScalar T>
void scalar_pow(ScalarOf<T> a, const T* b, T* out, usize n) noexcept {
    HWY_EXPORT_T(PowSVTable, PowSVImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(PowSVTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(a, b + s, out + s, e - s);
    });
}

template <RealScalar T>
void abs(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AbsTable, AbsImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(AbsTable));
}

template <RealScalar T>
void sign(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SignTable, SignImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(SignTable));
}

template <RealScalar T>
void ceil(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CeilTable, CeilImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(CeilTable));
}

template <RealScalar T>
void floor(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(FloorTable, FloorImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(FloorTable));
}

template <RealScalar T>
void trunc(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TruncTable, TruncImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(TruncTable));
}

template <RealScalar T>
void round(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(RoundTable, RoundImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(RoundTable));
}

template <RealScalar T>
void mod(const T* a, const T* b, T* out, usize n) noexcept {
    HWY_EXPORT_T(ModVVTable, ModVVImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ModVVTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(a + s, b + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void mod_scalar(const T* a, ScalarOf<T> m, T* out, usize n) noexcept {
    HWY_EXPORT_T(ModVSTable, ModVSImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ModVSTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(a + s, m, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void scalar_mod(ScalarOf<T> a, const T* b, T* out, usize n) noexcept {
    HWY_EXPORT_T(ModSVTable, ModSVImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ModSVTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(a, b + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void rem(const T* a, const T* b, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a[i], b[i]);
    });
}

template <RealScalar T>
void rem_scalar(const T* a, ScalarOf<T> m, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a[i], m);
    });
}

template <RealScalar T>
void scalar_rem(ScalarOf<T> a, const T* b, T* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = detail::rem_scalar_op(a, b[i]);
    });
}

template <RealScalar T>
void deg_to_rad(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(DegToRadTable, DegToRadImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(DegToRadTable));
}

template <RealScalar T>
void rad_to_deg(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(RadToDegTable, RadToDegImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(RadToDegTable));
}

template <RealScalar T>
void wrap_to_pi(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(WrapToPiTable, WrapToPiImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(WrapToPiTable));
}

template <RealScalar T>
void wrap_to_2pi(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(WrapTo2PiTable, WrapTo2PiImpl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(WrapTo2PiTable));
}

template <RealScalar T>
void wrap_to_180(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(WrapTo180Table, WrapTo180Impl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(WrapTo180Table));
}

template <RealScalar T>
void wrap_to_360(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(WrapTo360Table, WrapTo360Impl<T>);
    dispatch_unary_cheap_e(in, out, n, HWY_DYNAMIC_POINTER_T(WrapTo360Table));
}

template <RealScalar T>
bool try_atanh(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAtanhTable, TryAtanhImpl<T>);
    return dispatch_try_e(in, out, n, HWY_DYNAMIC_POINTER_T(TryAtanhTable));
}

template <RealScalar T>
bool try_acosh(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAcoshTable, TryAcoshImpl<T>);
    return dispatch_try_e(in, out, n, HWY_DYNAMIC_POINTER_T(TryAcoshTable));
}

template <RealScalar T>
bool try_sqrt(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TrySqrtTable, TrySqrtImpl<T>);
    return dispatch_try_e(in, out, n, HWY_DYNAMIC_POINTER_T(TrySqrtTable));
}

template <RealScalar T>
bool try_log(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryLogTable, TryLogImpl<T>);
    return dispatch_try_e(in, out, n, HWY_DYNAMIC_POINTER_T(TryLogTable));
}

template <RealScalar T>
bool try_log2(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryLog2Table, TryLog2Impl<T>);
    return dispatch_try_e(in, out, n, HWY_DYNAMIC_POINTER_T(TryLog2Table));
}

template <RealScalar T>
bool try_log10(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryLog10Table, TryLog10Impl<T>);
    return dispatch_try_e(in, out, n, HWY_DYNAMIC_POINTER_T(TryLog10Table));
}

template <RealScalar T>
bool try_log1p(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryLog1pTable, TryLog1pImpl<T>);
    return dispatch_try_e(in, out, n, HWY_DYNAMIC_POINTER_T(TryLog1pTable));
}

template void sinh<f32>(const f32*, f32*, usize) noexcept;
template void sinh<f64>(const f64*, f64*, usize) noexcept;
template void cosh<f32>(const f32*, f32*, usize) noexcept;
template void cosh<f64>(const f64*, f64*, usize) noexcept;
template void tanh<f32>(const f32*, f32*, usize) noexcept;
template void tanh<f64>(const f64*, f64*, usize) noexcept;
template void asinh<f32>(const f32*, f32*, usize) noexcept;
template void asinh<f64>(const f64*, f64*, usize) noexcept;
template void acosh<f32>(const f32*, f32*, usize) noexcept;
template void acosh<f64>(const f64*, f64*, usize) noexcept;
template void atanh<f32>(const f32*, f32*, usize) noexcept;
template void atanh<f64>(const f64*, f64*, usize) noexcept;

template void exp<f32>(const f32*, f32*, usize) noexcept;
template void exp<f64>(const f64*, f64*, usize) noexcept;
template void exp2<f32>(const f32*, f32*, usize) noexcept;
template void exp2<f64>(const f64*, f64*, usize) noexcept;
template void exp10<f32>(const f32*, f32*, usize) noexcept;
template void exp10<f64>(const f64*, f64*, usize) noexcept;
template void expm1<f32>(const f32*, f32*, usize) noexcept;
template void expm1<f64>(const f64*, f64*, usize) noexcept;
template void log<f32>(const f32*, f32*, usize) noexcept;
template void log<f64>(const f64*, f64*, usize) noexcept;
template void log2<f32>(const f32*, f32*, usize) noexcept;
template void log2<f64>(const f64*, f64*, usize) noexcept;
template void log10<f32>(const f32*, f32*, usize) noexcept;
template void log10<f64>(const f64*, f64*, usize) noexcept;
template void log1p<f32>(const f32*, f32*, usize) noexcept;
template void log1p<f64>(const f64*, f64*, usize) noexcept;
template void sqrt<f32>(const f32*, f32*, usize) noexcept;
template void sqrt<f64>(const f64*, f64*, usize) noexcept;
template void cbrt<f32>(const f32*, f32*, usize) noexcept;
template void cbrt<f64>(const f64*, f64*, usize) noexcept;

template void pow<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void pow<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void pow_scalar<f32>(const f32*, f32, f32*, usize) noexcept;
template void pow_scalar<f64>(const f64*, f64, f64*, usize) noexcept;
template void scalar_pow<f32>(f32, const f32*, f32*, usize) noexcept;
template void scalar_pow<f64>(f64, const f64*, f64*, usize) noexcept;

template void abs<f32>(const f32*, f32*, usize) noexcept;
template void abs<f64>(const f64*, f64*, usize) noexcept;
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
template void mod_scalar<f32>(const f32*, f32, f32*, usize) noexcept;
template void mod_scalar<f64>(const f64*, f64, f64*, usize) noexcept;
template void scalar_mod<f32>(f32, const f32*, f32*, usize) noexcept;
template void scalar_mod<f64>(f64, const f64*, f64*, usize) noexcept;
template void rem<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void rem<f64>(const f64*, const f64*, f64*, usize) noexcept;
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

} // namespace keel::vmath

#endif // HWY_ONCE
