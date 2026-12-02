#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_highway.cpp"
#include <hwy/foreach_target.h>
#include "vmath_simd_kernels.h"

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T, bool Divide, class VecFn, class ScalarFn>
HWY_INLINE void FusedInnerVecLoop(const T* x, T p0, T p1, T* out, usize n,
                                  VecFn vfn, ScalarFn sfn) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto vp0 = hn::Set(d, p0);
    const auto vp1 = hn::Set(d, p1);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto xv = hn::LoadU(d, x + i);
        const auto inner = Divide ? hn::Div(hn::Sub(xv, vp0), vp1)
                                  : hn::Add(hn::Mul(xv, vp0), vp1);
        hn::StoreU(vfn(d, inner), d, out + i);
    }
    for (; i < n; ++i) {
        const T iv = Divide ? ((x[i] - p0) / p1) : (x[i] * p0 + p1);
        out[i] = sfn(iv);
    }
}

template <typename T, bool Divide, class BlockFn, class ScalarFn>
HWY_INLINE void FusedInnerBlockLoop(const T* x, T p0, T p1, T* out, usize n,
                                    BlockFn bfn, ScalarFn sfn) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto vp0 = hn::Set(d, p0);
    const auto vp1 = hn::Set(d, p1);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto xv = hn::LoadU(d, x + i);
        const auto inner = Divide ? hn::Div(hn::Sub(xv, vp0), vp1)
                                  : hn::Add(hn::Mul(xv, vp0), vp1);
        bfn(d, inner, out + i);
    }
    for (; i < n; ++i) {
        const T iv = Divide ? ((x[i] - p0) / p1) : (x[i] * p0 + p1);
        out[i] = sfn(iv);
    }
}

template <typename T, bool Divide, class BadMaskFn, class VecFn, class ScalarDomainFn, class ScalarFn>
HWY_INLINE bool TryFusedInnerVecLoop(const T* x, T p0, T p1, T* out, usize n,
                                     const Atomic<bool>& aborted,
                                     BadMaskFn bad_mask, VecFn vfn,
                                     ScalarDomainFn sdom, ScalarFn sfn) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto vp0 = hn::Set(d, p0);
    const auto vp1 = hn::Set(d, p1);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        if ((i & 1023u) == 0u && aborted.load(MemoryOrder::Relaxed)) {
            return false;
        }
        const auto xv = hn::LoadU(d, x + i);
        const auto inner = Divide ? hn::Div(hn::Sub(xv, vp0), vp1)
                                  : hn::Add(hn::Mul(xv, vp0), vp1);
        if (HWY_UNLIKELY(!hn::AllFalse(d, bad_mask(d, inner)))) {
            return false;
        }
        hn::StoreU(vfn(d, inner), d, out + i);
    }
    for (; i < n; ++i) {
        const T iv = Divide ? ((x[i] - p0) / p1) : (x[i] * p0 + p1);
        if (!sdom(iv)) {
            return false;
        }
        out[i] = sfn(iv);
    }
    return true;
}

template <typename T, bool Divide>
void FusedUnaryDispatch(UnaryOp op, const T* x, T p0, T p1, T* out, usize n) noexcept {
    switch (op) {
        case UnaryOp::Sin:
            FusedInnerBlockLoop<T, Divide>(x, p0, p1, out, n,
                                           [](auto d, auto v, T* o) { StoreSinBlock(d, v, o); },
                                           [](T v) { return keel::sin(v); });
            return;
        case UnaryOp::Cos:
            FusedInnerBlockLoop<T, Divide>(x, p0, p1, out, n,
                                           [](auto d, auto v, T* o) { StoreCosBlock(d, v, o); },
                                           [](T v) { return keel::cos(v); });
            return;
        case UnaryOp::Tan:
            FusedInnerBlockLoop<T, Divide>(x, p0, p1, out, n,
                                           [](auto d, auto v, T* o) { StoreTanBlock(d, v, o); },
                                           [](T v) { return keel::tan(v); });
            return;
        case UnaryOp::Asin:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return hn::Asin(d, v); },
                                         [](T v) { return keel::asin(v); });
            return;
        case UnaryOp::Acos:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return hn::Acos(d, v); },
                                         [](T v) { return keel::acos(v); });
            return;
        case UnaryOp::Atan:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return hn::Atan(d, v); },
                                         [](T v) { return keel::atan(v); });
            return;
        case UnaryOp::Sinh:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeSinhVec(d, v); },
                                         [](T v) { return keel::sinh(v); });
            return;
        case UnaryOp::Cosh:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeCoshVec(d, v); },
                                         [](T v) { return keel::cosh(v); });
            return;
        case UnaryOp::Tanh:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return hn::Tanh(d, v); },
                                         [](T v) { return keel::tanh(v); });
            return;
        case UnaryOp::Asinh:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeAsinhVec(d, v); },
                                         [](T v) { return keel::asinh(v); });
            return;
        case UnaryOp::Acosh:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeAcoshVec(d, v); },
                                         [](T v) { return keel::acosh(v); });
            return;
        case UnaryOp::Atanh:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeAtanhVec(d, v); },
                                         [](T v) { return keel::atanh(v); });
            return;
        case UnaryOp::Exp:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeExpVec(d, v); },
                                         [](T v) { return keel::exp(v); });
            return;
        case UnaryOp::Expm1:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeExpm1Vec(d, v); },
                                         [](T v) { return keel::expm1(v); });
            return;
        case UnaryOp::Log:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log(td, tv); }); },
                                         [](T v) { return keel::log(v); });
            return;
        case UnaryOp::Log2:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log2(td, tv); }); },
                                         [](T v) { return keel::log2(v); });
            return;
        case UnaryOp::Log10:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log10(td, tv); }); },
                                         [](T v) { return keel::log10(v); });
            return;
        case UnaryOp::Log1p:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return SafeLog1pVec(d, v); },
                                         [](T v) { return keel::log1p(v); });
            return;
        case UnaryOp::Sqrt:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto /*d*/, auto v) { return hn::Sqrt(v); },
                                         [](T v) { return keel::sqrt(v); });
            return;
        case UnaryOp::Abs:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto /*d*/, auto v) { return hn::Abs(v); },
                                         [](T v) { return keel::abs(v); });
            return;
        case UnaryOp::Floor:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto /*d*/, auto v) { return hn::Floor(v); },
                                         [](T v) { return keel::floor(v); });
            return;
        case UnaryOp::Ceil:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto /*d*/, auto v) { return hn::Ceil(v); },
                                         [](T v) { return keel::ceil(v); });
            return;
        case UnaryOp::Trunc:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto /*d*/, auto v) { return hn::Trunc(v); },
                                         [](T v) { return keel::trunc(v); });
            return;
        case UnaryOp::Round:
            FusedInnerVecLoop<T, Divide>(x, p0, p1, out, n,
                                         [](auto d, auto v) { return RoundHalfAwayVec(d, v); },
                                         [](T v) { return keel::round(v); });
            return;
    }
}

template <typename T, bool Divide>
bool TryFusedUnaryDispatch(UnaryOp op, const T* x, T p0, T p1, T* out, usize n,
                           const Atomic<bool>& aborted) noexcept {
    switch (op) {
        case UnaryOp::Asin:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
                [](auto d, auto v) { return hn::Asin(d, v); },
                [](T v) { return detail::in_domain_unit(v); },
                [](T v) { return keel::asin(v); });
        case UnaryOp::Acos:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
                [](auto d, auto v) { return hn::Acos(d, v); },
                [](T v) { return detail::in_domain_unit(v); },
                [](T v) { return keel::acos(v); });
        case UnaryOp::Atanh:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
                [](auto d, auto v) { return SafeAtanhVec(d, v); },
                [](T v) { return detail::in_domain_unit(v); },
                [](T v) { return keel::atanh(v); });
        case UnaryOp::Acosh:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Lt(v, hn::Set(d, as<T>(1))); },
                [](auto d, auto v) { return SafeAcoshVec(d, v); },
                [](T v) { return detail::in_domain_ge_one(v); },
                [](T v) { return keel::acosh(v); });
        case UnaryOp::Log:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
                [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log(td, tv); }); },
                [](T v) { return detail::in_domain_nonneg(v); },
                [](T v) { return keel::log(v); });
        case UnaryOp::Log2:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
                [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log2(td, tv); }); },
                [](T v) { return detail::in_domain_nonneg(v); },
                [](T v) { return keel::log2(v); });
        case UnaryOp::Log10:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
                [](auto d, auto v) { return SafeLogVec(d, v, [](auto td, auto tv) { return hn::Log10(td, tv); }); },
                [](T v) { return detail::in_domain_nonneg(v); },
                [](T v) { return keel::log10(v); });
        case UnaryOp::Log1p:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Lt(v, hn::Set(d, as<T>(-1))); },
                [](auto d, auto v) { return SafeLog1pVec(d, v); },
                [](T v) { return detail::in_domain_ge_neg_one(v); },
                [](T v) { return keel::log1p(v); });
        case UnaryOp::Sqrt:
            return TryFusedInnerVecLoop<T, Divide>(
                x, p0, p1, out, n, aborted,
                [](auto d, auto v) { return hn::Lt(v, hn::Zero(d)); },
                [](auto /*d*/, auto v) { return hn::Sqrt(v); },
                [](T v) { return detail::in_domain_nonneg(v); },
                [](T v) { return keel::sqrt(v); });
        default:
            FusedUnaryDispatch<T, Divide>(op, x, p0, p1, out, n);
            return true;
    }
}

void FusedAffineF32(UnaryOp op, const f32* x, f32 s, f32 o, f32* out, usize n) {
    FusedUnaryDispatch<f32, false>(op, x, s, o, out, n);
}
void FusedAffineF64(UnaryOp op, const f64* x, f64 s, f64 o, f64* out, usize n) {
    FusedUnaryDispatch<f64, false>(op, x, s, o, out, n);
}
void FusedShiftDivF32(UnaryOp op, const f32* x, f32 sub, f32 div, f32* out, usize n) {
    FusedUnaryDispatch<f32, true>(op, x, sub, div, out, n);
}
void FusedShiftDivF64(UnaryOp op, const f64* x, f64 sub, f64 div, f64* out, usize n) {
    FusedUnaryDispatch<f64, true>(op, x, sub, div, out, n);
}

bool TryFusedAffineF32(UnaryOp op, const f32* x, f32 s, f32 o, f32* out, usize n, const Atomic<bool>& ab) {
    return TryFusedUnaryDispatch<f32, false>(op, x, s, o, out, n, ab);
}
bool TryFusedAffineF64(UnaryOp op, const f64* x, f64 s, f64 o, f64* out, usize n, const Atomic<bool>& ab) {
    return TryFusedUnaryDispatch<f64, false>(op, x, s, o, out, n, ab);
}
bool TryFusedShiftDivF32(UnaryOp op, const f32* x, f32 sub, f32 div, f32* out, usize n, const Atomic<bool>& ab) {
    return TryFusedUnaryDispatch<f32, true>(op, x, sub, div, out, n, ab);
}
bool TryFusedShiftDivF64(UnaryOp op, const f64* x, f64 sub, f64 div, f64* out, usize n, const Atomic<bool>& ab) {
    return TryFusedUnaryDispatch<f64, true>(op, x, sub, div, out, n, ab);
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

namespace {

inline usize threshold_for_unary_op(UnaryOp op) noexcept {
    switch (op) {
        case UnaryOp::Abs:
        case UnaryOp::Floor:
        case UnaryOp::Ceil:
        case UnaryOp::Trunc:
        case UnaryOp::Round:
            return detail::kCheapThreshold;
        default:
            return detail::kTranscendentalThreshold;
    }
}

inline u32 max_workers_for_unary_op(UnaryOp op) noexcept {
    switch (op) {
        case UnaryOp::Abs:
        case UnaryOp::Floor:
        case UnaryOp::Ceil:
        case UnaryOp::Trunc:
        case UnaryOp::Round:
            return detail::kCheapMaxWorkers;
        default:
            return 0u;
    }
}

} // namespace

HWY_EXPORT(FusedAffineF32);
HWY_EXPORT(FusedAffineF64);
HWY_EXPORT(FusedShiftDivF32);
HWY_EXPORT(FusedShiftDivF64);
HWY_EXPORT(TryFusedAffineF32);
HWY_EXPORT(TryFusedAffineF64);
HWY_EXPORT(TryFusedShiftDivF32);
HWY_EXPORT(TryFusedShiftDivF64);

void unary_affine(UnaryOp op, const f32* x, f32 scale, f32 offset, f32* out, usize n) noexcept {
    detail::parallel_run(n, threshold_for_unary_op(op), [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(FusedAffineF32)(op, x + s, scale, offset, out + s, e - s);
    }, max_workers_for_unary_op(op));
}

void unary_affine(UnaryOp op, const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    detail::parallel_run(n, threshold_for_unary_op(op), [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(FusedAffineF64)(op, x + s, scale, offset, out + s, e - s);
    }, max_workers_for_unary_op(op));
}

void unary_shift_div(UnaryOp op, const f32* x, f32 sub, f32 div, f32* out, usize n) noexcept {
    detail::parallel_run(n, threshold_for_unary_op(op), [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(FusedShiftDivF32)(op, x + s, sub, div, out + s, e - s);
    }, max_workers_for_unary_op(op));
}

void unary_shift_div(UnaryOp op, const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    detail::parallel_run(n, threshold_for_unary_op(op), [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(FusedShiftDivF64)(op, x + s, sub, div, out + s, e - s);
    }, max_workers_for_unary_op(op));
}

bool try_unary_affine(UnaryOp op, const f32* x, f32 scale, f32 offset, f32* out, usize n) noexcept {
    if (n == 0) return true;
    Atomic<bool> aborted{false};
    detail::parallel_run(n, threshold_for_unary_op(op), [&](usize s, usize e) {
        if (aborted.load(MemoryOrder::Relaxed)) return;
        if (!HWY_DYNAMIC_DISPATCH(TryFusedAffineF32)(op, x + s, scale, offset, out + s, e - s, aborted)) {
            aborted.store(true, MemoryOrder::Relaxed);
        }
    }, max_workers_for_unary_op(op));
    return !aborted.load(MemoryOrder::Relaxed);
}

bool try_unary_affine(UnaryOp op, const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    if (n == 0) return true;
    Atomic<bool> aborted{false};
    detail::parallel_run(n, threshold_for_unary_op(op), [&](usize s, usize e) {
        if (aborted.load(MemoryOrder::Relaxed)) return;
        if (!HWY_DYNAMIC_DISPATCH(TryFusedAffineF64)(op, x + s, scale, offset, out + s, e - s, aborted)) {
            aborted.store(true, MemoryOrder::Relaxed);
        }
    }, max_workers_for_unary_op(op));
    return !aborted.load(MemoryOrder::Relaxed);
}

bool try_unary_shift_div(UnaryOp op, const f32* x, f32 sub, f32 div, f32* out, usize n) noexcept {
    if (n == 0) return true;
    Atomic<bool> aborted{false};
    detail::parallel_run(n, threshold_for_unary_op(op), [&](usize s, usize e) {
        if (aborted.load(MemoryOrder::Relaxed)) return;
        if (!HWY_DYNAMIC_DISPATCH(TryFusedShiftDivF32)(op, x + s, sub, div, out + s, e - s, aborted)) {
            aborted.store(true, MemoryOrder::Relaxed);
        }
    }, max_workers_for_unary_op(op));
    return !aborted.load(MemoryOrder::Relaxed);
}

bool try_unary_shift_div(UnaryOp op, const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    if (n == 0) return true;
    Atomic<bool> aborted{false};
    detail::parallel_run(n, threshold_for_unary_op(op), [&](usize s, usize e) {
        if (aborted.load(MemoryOrder::Relaxed)) return;
        if (!HWY_DYNAMIC_DISPATCH(TryFusedShiftDivF64)(op, x + s, sub, div, out + s, e - s, aborted)) {
            aborted.store(true, MemoryOrder::Relaxed);
        }
    }, max_workers_for_unary_op(op));
    return !aborted.load(MemoryOrder::Relaxed);
}

} // namespace keel::vmath

#endif // HWY_ONCE
