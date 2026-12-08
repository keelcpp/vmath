#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

namespace keel::vmath::detail {

KEEL_VMATH_NOINLINE void fused_affine_scalar(
    const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = scale * x[i] + offset;
}

KEEL_VMATH_NOINLINE void fused_abs_affine_scalar(
    const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = keel::abs(scale * x[i] + offset);
}

KEEL_VMATH_NOINLINE void fused_abs_shift_div_scalar(
    const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = keel::abs((x[i] - sub) / div);
}

KEEL_VMATH_NOINLINE void fused_abs_diff_scalar(
    const f64* x, const f64* y, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = keel::abs(x[i] - y[i]);
}

KEEL_VMATH_NOINLINE void fused_sq_affine_scalar(
    const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = scale * x[i] + offset;
        out[i] = v * v;
    }
}

KEEL_VMATH_NOINLINE void fused_sq_shift_div_scalar(
    const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = (x[i] - sub) / div;
        out[i] = v * v;
    }
}

KEEL_VMATH_NOINLINE void fused_sq_diff_scalar(
    const f64* x, const f64* y, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = x[i] - y[i];
        out[i] = v * v;
    }
}

} // namespace keel::vmath::detail
