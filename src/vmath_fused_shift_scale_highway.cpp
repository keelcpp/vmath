#include "keel/core.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_shift_scale_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void ShiftScaleMulImpl(const f64* x, f64 sub, f64 mul, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vsub = hn::Set(d, sub);
    const auto vmul = hn::Set(d, mul);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        hn::StoreU(hn::Mul(hn::Sub(hn::LoadU(d, x + i), vsub), vmul), d, out + i);
    }
    for (; i < n; ++i) out[i] = (x[i] - sub) * mul;
}

void ShiftScaleDivImpl(const f64* x, f64 sub, f64 div, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vsub = hn::Set(d, sub);
    const auto vdiv = hn::Set(d, div);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        hn::StoreU(hn::Div(hn::Sub(hn::LoadU(d, x + i), vsub), vdiv), d, out + i);
    }
    for (; i < n; ++i) out[i] = (x[i] - sub) / div;
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(ShiftScaleMulImpl);
HWY_EXPORT(ShiftScaleDivImpl);

void fused_shift_scale_mul(const f64* x, f64 sub, f64 mul, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [&](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(ShiftScaleMulImpl)(x + s, sub, mul, out + s, e - s);
    });
}

void fused_shift_scale_div(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [&](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(ShiftScaleDivImpl)(x + s, sub, div, out + s, e - s);
    });
}

} // namespace keel::vmath
#endif // HWY_ONCE
