#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_sq_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void SqAffineImpl(const f64* x, f64 p0, f64 p1, bool divide, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vp0 = hn::Set(d, p0);
    const auto vp1 = hn::Set(d, p1);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        const auto xv = hn::LoadU(d, x + i);
        const auto v = divide ? hn::Div(hn::Sub(xv, vp0), vp1)
                              : hn::Add(hn::Mul(xv, vp0), vp1);
        hn::StoreU(hn::Mul(v, v), d, out + i);
    }
    for (; i < n; ++i) {
        const f64 v = divide ? (x[i] - p0) / p1 : p0 * x[i] + p1;
        out[i] = v * v;
    }
}

void SqDiffImpl(const f64* x, const f64* y, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        const auto v = hn::Sub(hn::LoadU(d, x + i), hn::LoadU(d, y + i));
        hn::StoreU(hn::Mul(v, v), d, out + i);
    }
    for (; i < n; ++i) {
        const f64 v = x[i] - y[i];
        out[i] = v * v;
    }
}

void SqrtSumSqImpl(const f64* x, const f64* y, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        const auto vx = hn::LoadU(d, x + i);
        const auto vy = hn::LoadU(d, y + i);
        hn::StoreU(hn::Sqrt(hn::Add(hn::Mul(vx, vx), hn::Mul(vy, vy))), d, out + i);
    }
    for (; i < n; ++i) out[i] = keel::sqrt(x[i] * x[i] + y[i] * y[i]);
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(SqAffineImpl);
HWY_EXPORT(SqDiffImpl);
HWY_EXPORT(SqrtSumSqImpl);

void fused_sq_affine(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    if (n == 0u) return;
    if (n < detail::kSimdInlineThreshold) {
        detail::fused_sq_affine_scalar(x, scale, offset, out, n);
        return;
    }
    detail::parallel_run(n, usize{1} << 16, [=](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(SqAffineImpl)(x + s, scale, offset, false, out + s, e - s);
    });
}

void fused_sq_shift_div(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    if (n == 0u) return;
    if (n < detail::kSimdInlineThreshold) {
        detail::fused_sq_shift_div_scalar(x, sub, div, out, n);
        return;
    }
    detail::parallel_run(n, usize{1} << 16, [=](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(SqAffineImpl)(x + s, sub, div, true, out + s, e - s);
    });
}

void fused_sq_diff(const f64* x, const f64* y, f64* out, usize n) noexcept {
    if (n == 0u) return;
    if (n < detail::kSimdInlineThreshold) {
        detail::fused_sq_diff_scalar(x, y, out, n);
        return;
    }
    detail::parallel_run(n, usize{1} << 16, [=](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(SqDiffImpl)(x + s, y + s, out + s, e - s);
    });
}

void fused_sqrt_sum_sq(const f64* x, const f64* y, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [=](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(SqrtSumSqImpl)(x + s, y + s, out + s, e - s);
    });
}

} // namespace keel::vmath
#endif // HWY_ONCE
