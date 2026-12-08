#include "keel/core.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_axpby_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void AxpbyImpl(const f64* x, f64 a, const f64* y, f64 b, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto va = hn::Set(d, a);
    const auto vb = hn::Set(d, b);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        const auto px = hn::Mul(hn::LoadU(d, x + i), va);
        const auto py = hn::Mul(hn::LoadU(d, y + i), vb);
        hn::StoreU(hn::Add(px, py), d, out + i);
    }
    for (; i < n; ++i) out[i] = a * x[i] + b * y[i];
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(AxpbyImpl);

void fused_axpby(const f64* x, f64 a, const f64* y, f64 b, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{1} << 16, [&](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(AxpbyImpl)(x + s, a, y + s, b, out + s, e - s);
    });
}

} // namespace keel::vmath
#endif // HWY_ONCE
