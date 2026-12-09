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

// ── Single-Precision Real & Complex Stage 1-3 + VM Kernels ───────────────────

void fused_clamp_f32(const f32* x, f32 lo, f32 hi, bool min_outer, f32* out, usize n) noexcept;
void fused_affine_f32(const f32* x, f32 scale, f32 offset, f32* out, usize n) noexcept;
void fused_scale_add_sub_f32(const f32* x, f32 scale, const f32* y, bool is_sub, f32* out, usize n) noexcept;
void fused_axpby_f32(const f32* x, f32 a, const f32* y, f32 b, f32* out, usize n) noexcept;
void fused_shift_scale_mul_f32(const f32* x, f32 sub, f32 mul, f32* out, usize n) noexcept;
void fused_shift_scale_div_f32(const f32* x, f32 sub, f32 div, f32* out, usize n) noexcept;
void fused_rev_shift_scale_mul_f32(const f32* x, f32 c, f32 mul, f32* out, usize n) noexcept;
void fused_sqrt_sum_sq_f32(const f32* x, const f32* y, f32* out, usize n) noexcept;

void fused_affine_cx(const c32* x, c32 scale, c32 offset, c32* out, usize n) noexcept;
void fused_axpby_cx(const c32* x, c32 a, const c32* y, c32 b, c32* out, usize n) noexcept;
void fused_shift_scale_mul_cx(const c32* x, c32 sub, c32 mul, c32* out, usize n) noexcept;
void fused_shift_scale_div_cx(const c32* x, c32 sub, c32 div, c32* out, usize n) noexcept;
void fused_sq_affine_cx(const c32* x, c32 scale, c32 offset, bool affine, c32* out, usize n) noexcept;
void fused_sq_diff_cx(const c32* x, const c32* y, c32* out, usize n) noexcept;
void fused_sq_diff_scalar_cx(const c32* z, c32 c, bool rev, c32* out, usize n) noexcept;
void fused_sqrt_sum_sq_cx(const c32* x, const c32* y, c32* out, usize n) noexcept;
void fused_sq_shift_div_cx(const c32* x, c32 sub, c32 div, c32* out, usize n) noexcept;
void fused_sqrt_affine_cx(const c32* x, c32 scale, c32 offset, bool affine, c32* out, usize n) noexcept;
void fused_sqrt_shift_div_cx(const c32* x, c32 sub, c32 div, c32* out, usize n) noexcept;
void fused_round_like_affine_cx(
    const c32* x, c32 scale, c32 offset, bool affine, UnaryOp fn, c32* out, usize n) noexcept;
void fused_round_like_shift_div_cx(
    const c32* x, c32 sub, c32 div, UnaryOp fn, c32* out, usize n) noexcept;
void fused_trans_affine_cx(
    const c32* x, c32 scale, c32 offset, bool affine, UnaryOp fn, c32* out, usize n) noexcept;
void fused_trans_shift_div_cx(
    const c32* x, c32 sub, c32 div, UnaryOp fn, c32* out, usize n) noexcept;
void fused_abs_affine_cx(const c32* x, c32 scale, c32 offset, bool affine, f32* out, usize n) noexcept;
void fused_abs_shift_div_cx(const c32* x, c32 sub, c32 div, f32* out, usize n) noexcept;
void fused_abs_diff_cx(const c32* x, const c32* y, f32* out, usize n) noexcept;
void fused_abs_diff_scalar_cx(const c32* z, c32 c, f32* out, usize n) noexcept;
void fused_soft_threshold_cx(const c32* x, f32 t, c32* out, usize n) noexcept;

void fused_abs_sq_cx(const c32* z, f32* out, usize n) noexcept;
void fused_abs_sq_real(const f32* x, f32* out, usize n) noexcept;

// Stage 2 Euler / conj-multiply / dot2 / Stage 3 complex mul-sum / self-filter / VM FMA kernels
template <RealScalar R>
void fused_exp_complex_affine_real(
    const R* x, Complex<R> scale, Complex<R> offset, Complex<R>* out, usize n) noexcept;

extern template void fused_exp_complex_affine_real<f32>(const f32*, c32, c32, c32*, usize) noexcept;
extern template void fused_exp_complex_affine_real<f64>(const f64*, c64, c64, c64*, usize) noexcept;

template <ComplexScalar C>
void fused_exp_outer_prod_2d(
    const C* a_cx, const RealOf<C>* a_re,
    const C* b_cx, const RealOf<C>* b_re,
    C* out, usize m, usize n) noexcept;

extern template void fused_exp_outer_prod_2d<c32>(const c32*, const f32*, const c32*, const f32*, c32*, usize, usize) noexcept;
extern template void fused_exp_outer_prod_2d<c64>(const c64*, const f64*, const c64*, const f64*, c64*, usize, usize) noexcept;

template <ComplexScalar C>
void fused_mul_conj_2d(
    const C* u_cx, const RealOf<C>* u_re, usize ur, usize uc,
    const C* v_cx, usize vr, usize vc,
    bool conj_u, C* out, usize out_r, usize out_c) noexcept;

extern template void fused_mul_conj_2d<c32>(
    const c32*, const f32*, usize, usize, const c32*, usize, usize, bool, c32*, usize, usize) noexcept;
extern template void fused_mul_conj_2d<c64>(
    const c64*, const f64*, usize, usize, const c64*, usize, usize, bool, c64*, usize, usize) noexcept;

template <RealScalar R>
void fused_dot2_real(
    const R* a0, R s0, const R* b0, R t0,
    const R* a1, R s1, const R* b1, R t1,
    bool is_sub, R* out, usize n) noexcept;

extern template void fused_dot2_real<f32>(
    const f32*, f32, const f32*, f32, const f32*, f32, const f32*, f32, bool, f32*, usize) noexcept;
extern template void fused_dot2_real<f64>(
    const f64*, f64, const f64*, f64, const f64*, f64, const f64*, f64, bool, f64*, usize) noexcept;

template <ComplexScalar C>
bool fused_dot2_mixed_cx(
    const C* ca0, const RealOf<C>* ra0, C sa0,
    const C* cb0, const RealOf<C>* rb0, C sb0,
    const C* ca1, const RealOf<C>* ra1, C sa1,
    const C* cb1, const RealOf<C>* rb1, C sb1,
    bool is_sub, C* out, usize n) noexcept;

extern template bool fused_dot2_mixed_cx<c32>(
    const c32*, const f32*, c32, const c32*, const f32*, c32,
    const c32*, const f32*, c32, const c32*, const f32*, c32, bool, c32*, usize) noexcept;
extern template bool fused_dot2_mixed_cx<c64>(
    const c64*, const f64*, c64, const c64*, const f64*, c64,
    const c64*, const f64*, c64, const c64*, const f64*, c64, bool, c64*, usize) noexcept;

template <ComplexScalar C>
void fused_mul_sum_dim_mixed_cx(
    const C* ac, const RealOf<C>* ar,
    const C* bc, const RealOf<C>* br,
    C* out, usize r, usize c, i32 dim) noexcept;

extern template void fused_mul_sum_dim_mixed_cx<c32>(
    const c32*, const f32*, const c32*, const f32*, c32*, usize, usize, i32) noexcept;
extern template void fused_mul_sum_dim_mixed_cx<c64>(
    const c64*, const f64*, const c64*, const f64*, c64*, usize, usize, i32) noexcept;

enum class FilterCmpOp : u8 { Gt = 0, Ge = 1, Lt = 2, Le = 3, Eq = 4, Ne = 5 };

template <RealScalar R>
usize fused_filter_count(
    const R* x, usize n, f64 thr, FilterCmpOp op,
    usize* chunk_counts, usize chunk_size, usize n_chunks) noexcept;

extern template usize fused_filter_count<f32>(
    const f32*, usize, f64, FilterCmpOp, usize*, usize, usize) noexcept;
extern template usize fused_filter_count<f64>(
    const f64*, usize, f64, FilterCmpOp, usize*, usize, usize) noexcept;

template <RealScalar R>
void fused_filter_scatter(
    const R* x, usize n, f64 thr, FilterCmpOp op,
    const usize* chunk_counts, const usize* chunk_offsets, usize chunk_size, usize n_chunks,
    R* out) noexcept;

extern template void fused_filter_scatter<f32>(
    const f32*, usize, f64, FilterCmpOp, const usize*, const usize*, usize, usize, f32*) noexcept;
extern template void fused_filter_scatter<f64>(
    const f64*, usize, f64, FilterCmpOp, const usize*, const usize*, usize, usize, f64*) noexcept;

template <RealScalar R>
void fused_fma_sign(
    const R* acc, R acc_s,
    const R* a, R a_s,
    const R* b, R b_s,
    bool is_plus, R* out, usize n) noexcept;

extern template void fused_fma_sign<f32>(
    const f32*, f32, const f32*, f32, const f32*, f32, bool, f32*, usize) noexcept;
extern template void fused_fma_sign<f64>(
    const f64*, f64, const f64*, f64, const f64*, f64, bool, f64*, usize) noexcept;

template <ComplexScalar C>
bool fused_fma_mixed_cx(
    const C* acc_cx, const RealOf<C>* acc_re, C acc_s,
    const C* a_cx, const RealOf<C>* a_re, C a_s,
    const C* b_cx, const RealOf<C>* b_re, C b_s,
    bool is_plus, C* out, usize n) noexcept;

extern template bool fused_fma_mixed_cx<c32>(
    const c32*, const f32*, c32, const c32*, const f32*, c32, const c32*, const f32*, c32, bool, c32*, usize) noexcept;
extern template bool fused_fma_mixed_cx<c64>(
    const c64*, const f64*, c64, const c64*, const f64*, c64, const c64*, const f64*, c64, bool, c64*, usize) noexcept;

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
