#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_affine_clamp_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class V>
HWY_INLINE V FMin(V a, V b) noexcept {
    return hn::IfThenElse(hn::IsNaN(a), b, hn::IfThenElse(hn::IsNaN(b), a, hn::Min(a, b)));
}

template <class V>
HWY_INLINE V FMax(V a, V b) noexcept {
    return hn::IfThenElse(hn::IsNaN(a), b, hn::IfThenElse(hn::IsNaN(b), a, hn::Max(a, b)));
}

void AffineClampImpl(const f64* x, f64 p0, f64 p1, bool divide,
                     f64 lo, f64 hi, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vp0 = hn::Set(d, p0);
    const auto vp1 = hn::Set(d, p1);
    const auto vlo = hn::Set(d, lo);
    const auto vhi = hn::Set(d, hi);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        const auto xv = hn::LoadU(d, x + i);
        auto v = divide ? hn::Div(hn::Sub(xv, vp0), vp1)
                        : hn::Add(hn::Mul(xv, vp0), vp1);
        v = FMax(vlo, FMin(vhi, v));
        hn::StoreU(v, d, out + i);
    }
    for (; i < n; ++i) {
        const f64 v = divide ? (x[i] - p0) / p1 : p0 * x[i] + p1;
        out[i] = keel::fmax(lo, keel::fmin(hi, v));
    }
}

void AffineClampMinOuterImpl(const f64* x, f64 p0, f64 p1, bool divide,
                             f64 lo, f64 hi, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vp0 = hn::Set(d, p0);
    const auto vp1 = hn::Set(d, p1);
    const auto vlo = hn::Set(d, lo);
    const auto vhi = hn::Set(d, hi);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        const auto xv = hn::LoadU(d, x + i);
        auto v = divide ? hn::Div(hn::Sub(xv, vp0), vp1)
                        : hn::Add(hn::Mul(xv, vp0), vp1);
        v = FMin(vhi, FMax(vlo, v));
        hn::StoreU(v, d, out + i);
    }
    for (; i < n; ++i) {
        const f64 v = divide ? (x[i] - p0) / p1 : p0 * x[i] + p1;
        out[i] = keel::fmin(hi, keel::fmax(lo, v));
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(AffineClampImpl);
HWY_EXPORT(AffineClampMinOuterImpl);

void fused_affine_clamp(const f64* x, f64 scale, f64 offset,
                        f64 lo, f64 hi, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [&](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(AffineClampImpl)(x + s, scale, offset, false, lo, hi, out + s, e - s);
    });
}

void fused_affine_clamp_min_outer(const f64* x, f64 scale, f64 offset,
                                  f64 lo, f64 hi, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [&](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(AffineClampMinOuterImpl)(x + s, scale, offset, false, lo, hi, out + s, e - s);
    });
}

void fused_affine_clamp_shift_div(const f64* x, f64 sub, f64 div,
                                  f64 lo, f64 hi, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [&](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(AffineClampImpl)(x + s, sub, div, true, lo, hi, out + s, e - s);
    });
}

void fused_affine_clamp_min_outer_shift_div(const f64* x, f64 sub, f64 div,
                                            f64 lo, f64 hi, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [&](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(AffineClampMinOuterImpl)(x + s, sub, div, true, lo, hi, out + s, e - s);
    });
}

} // namespace keel::vmath
#endif // HWY_ONCE
