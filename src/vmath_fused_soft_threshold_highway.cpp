#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_soft_threshold_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void SoftThresholdImpl(const f64* x, f64 t, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vt = hn::Set(d, t);
    const auto zero = hn::Zero(d);
    const auto one = hn::Set(d, 1.0);
    const auto neg1 = hn::Set(d, -1.0);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        const auto v = hn::LoadU(d, x + i);
        auto s = hn::IfThenElse(hn::Gt(v, zero), one,
                                hn::IfThenElse(hn::Lt(v, zero), neg1, zero));
        s = hn::IfThenElse(hn::IsNaN(v), v, s);
        const auto dd = hn::Sub(hn::Abs(v), vt);
        const auto m = hn::IfThenElse(hn::IsNaN(dd), zero, hn::Max(zero, dd));
        hn::StoreU(hn::Mul(s, m), d, out + i);
    }
    for (; i < n; ++i) {
        const f64 v = x[i];
        const f64 s = keel::is_nan(v) ? v : (v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0));
        out[i] = s * keel::fmax(0.0, keel::abs(v) - t);
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(SoftThresholdImpl);

void fused_soft_threshold(const f64* x, f64 t, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [&](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(SoftThresholdImpl)(x + s, t, out + s, e - s);
    });
}

} // namespace keel::vmath
#endif // HWY_ONCE
