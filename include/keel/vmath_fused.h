#pragma once

#include "keel/complex.h"
#include "keel/core.h"
#include "keel/vmath.h"

namespace keel::vmath {

// ============================================================================
// Single-Pass Fused Elementwise, Complex, Inner-Product & Stage 3 Kernels
// ============================================================================

// out[i] = max(lo, min(hi, scale * x[i] + offset))
void fused_affine_clamp(const f64* x, f64 scale, f64 offset, f64 lo, f64 hi, f64* out, usize n) noexcept;

// out[i] = min(hi, max(lo, scale * x[i] + offset))
void fused_affine_clamp_min_outer(const f64* x, f64 scale, f64 offset, f64 lo, f64 hi, f64* out, usize n) noexcept;

// out[i] = max(lo, min(hi, (x[i] - sub) / div))
void fused_affine_clamp_shift_div(const f64* x, f64 sub, f64 div, f64 lo, f64 hi, f64* out, usize n) noexcept;

// out[i] = min(hi, max(lo, (x[i] - sub) / div))
void fused_affine_clamp_min_outer_shift_div(const f64* x, f64 sub, f64 div, f64 lo, f64 hi, f64* out, usize n) noexcept;

// out[i] = scale * x[i] + offset (NaN-preserving, two IEEE roundings)
void fused_affine(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept;

// out[i] = a * x[i] + b * y[i] (three IEEE roundings, no FMA)
void fused_axpby(const f64* x, f64 a, const f64* y, f64 b, f64* out, usize n) noexcept;

// out[i] = (x[i] - sub) * mul
void fused_shift_scale_mul(const f64* x, f64 sub, f64 mul, f64* out, usize n) noexcept;

// out[i] = (x[i] - sub) / div
void fused_shift_scale_div(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept;

// out[i] = (c - x[i]) * mul
void fused_rev_shift_scale_mul(const f64* x, f64 c, f64 mul, f64* out, usize n) noexcept;

// out[i] = |scale * x[i] + offset|
void fused_abs_affine(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept;

// out[i] = |x[i] - y[i]|
void fused_abs_diff(const f64* x, const f64* y, f64* out, usize n) noexcept;

// out[i] = |(x[i] - sub) / div|
void fused_abs_shift_div(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept;

// out[i] = (scale * x[i] + offset)^2
void fused_sq_affine(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept;

// out[i] = (x[i] - y[i])^2
void fused_sq_diff(const f64* x, const f64* y, f64* out, usize n) noexcept;

// out[i] = ((x[i] - sub) / div)^2
void fused_sq_shift_div(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept;

// out[i] = sqrt(x[i] * x[i] + y[i] * y[i])
void fused_sqrt_sum_sq(const f64* x, const f64* y, f64* out, usize n) noexcept;

// out[i] = sign(x[i]) * max(0, |x[i]| - t)
void fused_soft_threshold(const f64* x, f64 t, f64* out, usize n) noexcept;

// ── Complex-Input Fused Kernels ──────────────────────────────────────────────

void fused_affine_cx(const c64* x, c64 scale, c64 offset, c64* out, usize n) noexcept;
void fused_axpby_cx(const c64* x, c64 a, const c64* y, c64 b, c64* out, usize n) noexcept;
void fused_shift_scale_mul_cx(const c64* x, c64 sub, c64 mul, c64* out, usize n) noexcept;
void fused_shift_scale_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept;

void fused_sq_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, c64* out, usize n) noexcept;
void fused_sq_diff_cx(const c64* x, const c64* y, c64* out, usize n) noexcept;
void fused_sq_diff_scalar_cx(const c64* z, c64 c, bool rev, c64* out, usize n) noexcept;
void fused_sqrt_sum_sq_cx(const c64* x, const c64* y, c64* out, usize n) noexcept;
void fused_sq_shift_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept;

void fused_sqrt_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, c64* out, usize n) noexcept;
void fused_sqrt_shift_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept;

// Component-wise Floor, Ceil, Trunc (fix), Round
void fused_round_like_affine_cx(
    const c64* x, c64 scale, c64 offset, bool affine, UnaryOp fn, c64* out, usize n) noexcept;
void fused_round_like_shift_div_cx(
    const c64* x, c64 sub, c64 div, UnaryOp fn, c64* out, usize n) noexcept;

void fused_trans_affine_cx(
    const c64* x, c64 scale, c64 offset, bool affine, UnaryOp fn, c64* out, usize n) noexcept;
void fused_trans_shift_div_cx(
    const c64* x, c64 sub, c64 div, UnaryOp fn, c64* out, usize n) noexcept;

void fused_abs_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, f64* out, usize n) noexcept;
void fused_abs_shift_div_cx(const c64* x, c64 sub, c64 div, f64* out, usize n) noexcept;
void fused_abs_diff_cx(const c64* x, const c64* y, f64* out, usize n) noexcept;
void fused_abs_diff_scalar_cx(const c64* z, c64 c, f64* out, usize n) noexcept;

void fused_soft_threshold_cx(const c64* x, f64 t, c64* out, usize n) noexcept;

// ── Squared Magnitude & Column/Row Inner-Product Reductions ──────────────────

void fused_abs_sq_cx(const c64* z, f64* out, usize n) noexcept;
void fused_abs_sq_real(const f64* x, f64* out, usize n) noexcept;

void fused_real_dot_conj_dim1(const c64* a, const c64* b, f64* out, usize r, usize c) noexcept;
void fused_real_dot_conj_dim2(const c64* a, const c64* b, f64* out, usize r, usize c) noexcept;
void fused_real_dot_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept;

// ── Stage 3 2D Reductions, Broadcast Blends & Narrowing Cast Fusions ─────────

void fused_mul_sum_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept;
void fused_mul_sum_dim2(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept;
void fused_sq_mul_sum_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept;
void fused_sq_mul_sum_dim2(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept;

void fused_ratio_shift_clamp_scale(
    const f64* x, const f64* y,
    f64 shift, f64 lo, f64 hi, f64 scale, bool min_outer,
    f64* out, usize n) noexcept;

void fused_blend_2d(
    const f64* x, usize xr, usize xc,
    const f64* w1, usize w1r, usize w1c,
    const f64* y, usize yr, usize yc,
    const f64* w2, usize w2r, usize w2c,
    const f64* den, usize dr, usize dc,
    f64 sign2, f64* out, usize out_r, usize out_c) noexcept;

void fused_affine_to_u8(const f64* x, f64 scale, f64 offset, u8* out, usize n) noexcept;
void fused_rev_shift_scale_to_u8(const f64* x, f64 c, f64 mul, u8* out, usize n) noexcept;
void fused_affine_floor_to_u16(const f64* x, f64 scale, f64 offset, u16* out, usize n) noexcept;
void fused_clamp_floor_to_u16(const f64* x, f64 lo, f64 hi, bool min_outer, u16* out, usize n) noexcept;

// ── Internal Shared Scalar Bodies (small-N gate <-> portable fallback) ─────

namespace detail {

void fused_affine_scalar(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept;
void fused_abs_affine_scalar(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept;
void fused_abs_shift_div_scalar(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept;
void fused_abs_diff_scalar(const f64* x, const f64* y, f64* out, usize n) noexcept;
void fused_sq_affine_scalar(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept;
void fused_sq_shift_div_scalar(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept;
void fused_sq_diff_scalar(const f64* x, const f64* y, f64* out, usize n) noexcept;

} // namespace detail

} // namespace keel::vmath
