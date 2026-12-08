#include "keel/core.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_affine_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void AffineImpl(const f64* x, f64 scale, f64 offset, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vs = hn::Set(d, scale);
    const auto vt = hn::Set(d, offset);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        const auto v = hn::Add(hn::Mul(hn::LoadU(d, x + i), vs), vt);
        hn::StoreU(v, d, out + i);
    }
    for (; i < n; ++i) out[i] = scale * x[i] + offset;
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(AffineImpl);

void fused_affine(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    if (n == 0u) return;
    if (n < detail::kSimdInlineThreshold) {
        detail::fused_affine_scalar(x, scale, offset, out, n);
        return;
    }
    detail::parallel_run(n, usize{1} << 16, [=](usize s, usize e) noexcept {
        HWY_DYNAMIC_DISPATCH(AffineImpl)(x + s, scale, offset, out + s, e - s);
    });
}

} // namespace keel::vmath
#endif // HWY_ONCE
