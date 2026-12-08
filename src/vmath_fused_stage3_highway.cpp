#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_stage3_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class V>
HWY_INLINE V FMinVec(V a, V b) noexcept {
    return hn::IfThenElse(hn::IsNaN(a), b, hn::IfThenElse(hn::IsNaN(b), a, hn::Min(a, b)));
}

template <class V>
HWY_INLINE V FMaxVec(V a, V b) noexcept {
    return hn::IfThenElse(hn::IsNaN(a), b, hn::IfThenElse(hn::IsNaN(b), a, hn::Max(a, b)));
}

template <typename T>
inline T saturate_cast_scalar(f64 v) noexcept {
    if (keel::is_nan(v)) return as<T>(0);
    v = keel::round(v);
    constexpr f64 lo = as<f64>(Limits<T>::kMin);
    constexpr f64 hi = as<f64>(Limits<T>::kMax);
    if (v <= lo) return Limits<T>::kMin;
    if (v >= hi) return Limits<T>::kMax;
    return as<T>(v);
}

#if HWY_TARGET != HWY_SCALAR
template <class D, class V>
HWY_INLINE V round_half_away_nonneg(D d, V v) noexcept {
    const auto half = hn::Set(d, 0.5);
    const auto one  = hn::Set(d, 1.0);
    const auto t    = hn::Floor(v);
    return hn::IfThenElse(hn::Ge(hn::Sub(v, t), half), hn::Add(t, one), t);
}
#endif

// ---- 1. sum(A .* B, dim) & sum((A.^2) .* B, dim) ---------------------------

f64 MulSumColImpl(const f64* a, const f64* b, usize r, bool square_a) {
    if (r < 64u) {
        f64 acc = 0.0;
        if (square_a) {
            for (usize i = 0u; i < r; ++i) acc += (a[i] * a[i]) * b[i];
        } else {
            for (usize i = 0u; i < r; ++i) acc += a[i] * b[i];
        }
        return acc;
    }

    const hn::ScalableTag<f64> d;
    const usize N = hn::Lanes(d);
    auto a0 = hn::Zero(d);
    auto a1 = hn::Zero(d);
    auto a2 = hn::Zero(d);
    auto a3 = hn::Zero(d);
    usize i = 0u;
    if (square_a) {
        for (; i + 4u * N <= r; i += 4u * N) {
            const auto x0 = hn::LoadU(d, a + i + 0u * N);
            const auto x1 = hn::LoadU(d, a + i + 1u * N);
            const auto x2 = hn::LoadU(d, a + i + 2u * N);
            const auto x3 = hn::LoadU(d, a + i + 3u * N);
            a0 = hn::Add(a0, hn::Mul(hn::Mul(x0, x0), hn::LoadU(d, b + i + 0u * N)));
            a1 = hn::Add(a1, hn::Mul(hn::Mul(x1, x1), hn::LoadU(d, b + i + 1u * N)));
            a2 = hn::Add(a2, hn::Mul(hn::Mul(x2, x2), hn::LoadU(d, b + i + 2u * N)));
            a3 = hn::Add(a3, hn::Mul(hn::Mul(x3, x3), hn::LoadU(d, b + i + 3u * N)));
        }
        for (; i + N <= r; i += N) {
            const auto xv = hn::LoadU(d, a + i);
            a0 = hn::Add(a0, hn::Mul(hn::Mul(xv, xv), hn::LoadU(d, b + i)));
        }
        f64 s = hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
        for (; i < r; ++i) s += (a[i] * a[i]) * b[i];
        return s;
    }

    for (; i + 4u * N <= r; i += 4u * N) {
        a0 = hn::Add(a0, hn::Mul(hn::LoadU(d, a + i + 0u * N), hn::LoadU(d, b + i + 0u * N)));
        a1 = hn::Add(a1, hn::Mul(hn::LoadU(d, a + i + 1u * N), hn::LoadU(d, b + i + 1u * N)));
        a2 = hn::Add(a2, hn::Mul(hn::LoadU(d, a + i + 2u * N), hn::LoadU(d, b + i + 2u * N)));
        a3 = hn::Add(a3, hn::Mul(hn::LoadU(d, a + i + 3u * N), hn::LoadU(d, b + i + 3u * N)));
    }
    for (; i + N <= r; i += N) {
        a0 = hn::Add(a0, hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i)));
    }
    f64 s = hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
    for (; i < r; ++i) s += a[i] * b[i];
    return s;
}

void MulAddIntoRowStripImpl(f64* HWY_RESTRICT dst,
                            const f64* a, const f64* b,
                            usize r, usize c,
                            usize r0, usize len, bool square_a) {
    const hn::ScalableTag<f64> d;
    const usize N = hn::Lanes(d);

    for (usize k = 0u; k < len; ++k) dst[k] = 0.0;

    for (usize col = 0u; col < c; ++col) {
        const f64* ac = a + col * r + r0;
        const f64* bc = b + col * r + r0;
        usize i = 0u;
        if (square_a) {
            for (; i + 4u * N <= len; i += 4u * N) {
                const auto x0 = hn::LoadU(d, ac + i + 0u * N);
                const auto x1 = hn::LoadU(d, ac + i + 1u * N);
                const auto x2 = hn::LoadU(d, ac + i + 2u * N);
                const auto x3 = hn::LoadU(d, ac + i + 3u * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 0u * N), hn::Mul(hn::Mul(x0, x0), hn::LoadU(d, bc + i + 0u * N))), d, dst + i + 0u * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 1u * N), hn::Mul(hn::Mul(x1, x1), hn::LoadU(d, bc + i + 1u * N))), d, dst + i + 1u * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 2u * N), hn::Mul(hn::Mul(x2, x2), hn::LoadU(d, bc + i + 2u * N))), d, dst + i + 2u * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 3u * N), hn::Mul(hn::Mul(x3, x3), hn::LoadU(d, bc + i + 3u * N))), d, dst + i + 3u * N);
            }
            for (; i + N <= len; i += N) {
                const auto xv = hn::LoadU(d, ac + i);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i), hn::Mul(hn::Mul(xv, xv), hn::LoadU(d, bc + i))), d, dst + i);
            }
            for (; i < len; ++i) dst[i] += (ac[i] * ac[i]) * bc[i];
        } else {
            for (; i + 4u * N <= len; i += 4u * N) {
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 0u * N), hn::Mul(hn::LoadU(d, ac + i + 0u * N), hn::LoadU(d, bc + i + 0u * N))), d, dst + i + 0u * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 1u * N), hn::Mul(hn::LoadU(d, ac + i + 1u * N), hn::LoadU(d, bc + i + 1u * N))), d, dst + i + 1u * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 2u * N), hn::Mul(hn::LoadU(d, ac + i + 2u * N), hn::LoadU(d, bc + i + 2u * N))), d, dst + i + 2u * N);
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i + 3u * N), hn::Mul(hn::LoadU(d, ac + i + 3u * N), hn::LoadU(d, bc + i + 3u * N))), d, dst + i + 3u * N);
            }
            for (; i + N <= len; i += N) {
                hn::StoreU(hn::Add(hn::LoadU(d, dst + i), hn::Mul(hn::LoadU(d, ac + i), hn::LoadU(d, bc + i))), d, dst + i);
            }
            for (; i < len; ++i) dst[i] += ac[i] * bc[i];
        }
    }
}

// ---- 2. Ratio-shift-clamp-scale & reversed shift-scale ----------------------

void RatioShiftClampScaleImpl(const f64* x, const f64* y,
                              f64 shift, f64 lo, f64 hi,
                              f64 scale, bool min_outer,
                              f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vsh = hn::Set(d, shift);
    const auto vlo = hn::Set(d, lo);
    const auto vhi = hn::Set(d, hi);
    const auto vsc = hn::Set(d, scale);
    const bool has_shift = (shift != 0.0);
    const bool has_scale = (scale != 1.0);

    usize i = 0u;
    for (; i + L <= n; i += L) {
        auto v = hn::Div(hn::LoadU(d, x + i), hn::LoadU(d, y + i));
        if (has_shift) v = hn::Add(v, vsh);
        v = min_outer ? FMinVec(vhi, FMaxVec(vlo, v)) : FMaxVec(vlo, FMinVec(vhi, v));
        if (has_scale) v = hn::Mul(v, vsc);
        hn::StoreU(v, d, out + i);
    }
    for (; i < n; ++i) {
        f64 v = x[i] / y[i];
        if (has_shift) v += shift;
        v = min_outer ? keel::fmin(hi, keel::fmax(lo, v)) : keel::fmax(lo, keel::fmin(hi, v));
        if (has_scale) v *= scale;
        out[i] = v;
    }
}

void RevShiftScaleMulImpl(const f64* x, f64 c, f64 mul, f64* out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const auto vc = hn::Set(d, c);
    const auto vm = hn::Set(d, mul);
    usize i = 0u;
    for (; i + L <= n; i += L) {
        hn::StoreU(hn::Mul(hn::Sub(vc, hn::LoadU(d, x + i)), vm), d, out + i);
    }
    for (; i < n; ++i) out[i] = (c - x[i]) * mul;
}

// ---- 3. 2D Broadcast Linear Blend: (x .* w1 +- y .* w2) [./ den] ------------

void Blend2DColsImpl(const f64* x, usize xr, usize xc,
                     const f64* w1, usize w1r, usize w1c,
                     const f64* y, usize yr, usize yc,
                     const f64* w2, usize w2r, usize w2c,
                     const f64* den, usize dr, usize dc,
                     f64 sign2, f64* out,
                     usize out_r, usize c0, usize c1) {
    const hn::ScalableTag<f64> d;
    const usize L = hn::Lanes(d);
    const bool is_sub = (sign2 < 0.0);
    const bool has_den = (den != nullptr);

    const bool x_row_vec   = (xr == out_r);
    const bool w1_row_vec  = (w1r == out_r);
    const bool y_row_vec   = (yr == out_r);
    const bool w2_row_vec  = (w2r == out_r);
    const bool den_row_vec = has_den && (dr == out_r);

    for (usize c = c0; c < c1; ++c) {
        const f64* x_col   = x   + ((xc  == 1u) ? 0u : c * xr);
        const f64* w1_col  = w1  + ((w1c == 1u) ? 0u : c * w1r);
        const f64* y_col   = y   + ((yc  == 1u) ? 0u : c * yr);
        const f64* w2_col  = w2  + ((w2c == 1u) ? 0u : c * w2r);
        const f64* den_col = has_den ? (den + ((dc == 1u) ? 0u : c * dr)) : nullptr;
        f64* o_col = out + c * out_r;

        const auto vx_const   = x_row_vec   ? hn::Zero(d) : hn::Set(d, x_col[0]);
        const auto vw1_const  = w1_row_vec  ? hn::Zero(d) : hn::Set(d, w1_col[0]);
        const auto vy_const   = y_row_vec   ? hn::Zero(d) : hn::Set(d, y_col[0]);
        const auto vw2_const  = w2_row_vec  ? hn::Zero(d) : hn::Set(d, w2_col[0]);
        const auto vden_const = (!has_den || den_row_vec) ? hn::Zero(d) : hn::Set(d, den_col[0]);

        usize i = 0u;
        for (; i + L <= out_r; i += L) {
            const auto vx  = x_row_vec  ? hn::LoadU(d, x_col + i)  : vx_const;
            const auto vw1 = w1_row_vec ? hn::LoadU(d, w1_col + i) : vw1_const;
            const auto vy  = y_row_vec  ? hn::LoadU(d, y_col + i)  : vy_const;
            const auto vw2 = w2_row_vec ? hn::LoadU(d, w2_col + i) : vw2_const;

            const auto p1 = hn::Mul(vx, vw1);
            const auto p2 = hn::Mul(vy, vw2);
            auto v = is_sub ? hn::Sub(p1, p2) : hn::Add(p1, p2);
            if (has_den) {
                const auto vd = den_row_vec ? hn::LoadU(d, den_col + i) : vden_const;
                v = hn::Div(v, vd);
            }
            hn::StoreU(v, d, o_col + i);
        }
        for (; i < out_r; ++i) {
            const f64 sx  = x_row_vec  ? x_col[i]  : x_col[0];
            const f64 sw1 = w1_row_vec ? w1_col[i] : w1_col[0];
            const f64 sy  = y_row_vec  ? y_col[i]  : y_col[0];
            const f64 sw2 = w2_row_vec ? w2_col[i] : w2_col[0];
            f64 v = is_sub ? (sx * sw1 - sy * sw2) : (sx * sw1 + sy * sw2);
            if (has_den) {
                const f64 sd = den_row_vec ? den_col[i] : den_col[0];
                v /= sd;
            }
            o_col[i] = v;
        }
    }
}

// ---- 4. Narrowing Cast Fusions (u8 / u16) -----------------------------------

void AffineToUInt8Impl(const f64* HWY_RESTRICT x, f64 p0, f64 p1,
                       bool rev_sub_mul, u8* HWY_RESTRICT out, usize n) {
    usize i = 0u;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<u32, decltype(d)> du32;
    const hn::Rebind<u8,  decltype(d)> du8;
    const auto vp0  = hn::Set(d, p0);
    const auto vp1  = hn::Set(d, p1);
    const auto zero = hn::Zero(d);
    const auto hi   = hn::Set(d, 255.0);
    const usize L = hn::Lanes(d);
    for (; i + L <= n; i += L) {
        const auto xv = hn::LoadU(d, x + i);
        auto v = rev_sub_mul ? hn::Mul(hn::Sub(vp0, xv), vp1)
                             : hn::Add(hn::Mul(xv, vp0), vp1);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        v = round_half_away_nonneg(d, v);
        hn::StoreU(hn::DemoteTo(du8, hn::DemoteTo(du32, v)), du8, out + i);
    }
#endif
    for (; i < n; ++i) {
        const f64 v = rev_sub_mul ? ((p0 - x[i]) * p1) : (x[i] * p0 + p1);
        out[i] = saturate_cast_scalar<u8>(v);
    }
}

void AffineFloorToUInt16Impl(const f64* HWY_RESTRICT x, f64 scale, f64 offset,
                             u16* HWY_RESTRICT out, usize n) {
    usize i = 0u;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<u32, decltype(d)> du32;
    const hn::Rebind<u16, decltype(d)> du16;
    const auto vsc  = hn::Set(d, scale);
    const auto voff = hn::Set(d, offset);
    const auto zero = hn::Zero(d);
    const auto hi   = hn::Set(d, 65535.0);
    const usize L = hn::Lanes(d);
    const bool unit_scale = (scale == 1.0);
    for (; i + L <= n; i += L) {
        const auto xv = hn::LoadU(d, x + i);
        auto v = unit_scale ? hn::Add(xv, voff) : hn::Add(hn::Mul(xv, vsc), voff);
        v = hn::Floor(v);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        hn::StoreU(hn::DemoteTo(du16, hn::DemoteTo(du32, v)), du16, out + i);
    }
#endif
    for (; i < n; ++i) {
        const f64 v = keel::floor((scale == 1.0) ? (x[i] + offset) : (x[i] * scale + offset));
        out[i] = saturate_cast_scalar<u16>(v);
    }
}

void ClampFloorToUInt16Impl(const f64* HWY_RESTRICT x, f64 lo, f64 hi,
                            bool min_outer, u16* HWY_RESTRICT out, usize n) {
    usize i = 0u;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<u32, decltype(d)> du32;
    const hn::Rebind<u16, decltype(d)> du16;
    const auto vlo  = hn::Set(d, lo);
    const auto vhi  = hn::Set(d, hi);
    const auto zero = hn::Zero(d);
    const auto umax = hn::Set(d, 65535.0);
    const usize L = hn::Lanes(d);
    for (; i + L <= n; i += L) {
        auto v = hn::LoadU(d, x + i);
        v = min_outer ? FMinVec(vhi, FMaxVec(vlo, v)) : FMaxVec(vlo, FMinVec(vhi, v));
        v = hn::Floor(v);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), umax);
        hn::StoreU(hn::DemoteTo(du16, hn::DemoteTo(du32, v)), du16, out + i);
    }
#endif
    for (; i < n; ++i) {
        f64 v = min_outer ? keel::fmin(hi, keel::fmax(lo, x[i]))
                          : keel::fmax(lo, keel::fmin(hi, x[i]));
        v = keel::floor(v);
        out[i] = saturate_cast_scalar<u16>(v);
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(MulSumColImpl);
HWY_EXPORT(MulAddIntoRowStripImpl);
HWY_EXPORT(RatioShiftClampScaleImpl);
HWY_EXPORT(RevShiftScaleMulImpl);
HWY_EXPORT(Blend2DColsImpl);
HWY_EXPORT(AffineToUInt8Impl);
HWY_EXPORT(AffineFloorToUInt16Impl);
HWY_EXPORT(ClampFloorToUInt16Impl);

void fused_mul_sum_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    if (c == 0u) return;
    if (r == 0u) {
        for (usize col = 0u; col < c; ++col) out[col] = 0.0;
        return;
    }
    const usize thresh = (r * c >= 65536u && c >= 2u) ? 2u : (c + 1u);
    detail::parallel_run(c, thresh,
        [=](usize c0, usize c1) noexcept {
            for (usize col = c0; col < c1; ++col) {
                out[col] = HWY_DYNAMIC_DISPATCH(MulSumColImpl)(a + col * r, b + col * r, r, false);
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_sq_mul_sum_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    if (c == 0u) return;
    if (r == 0u) {
        for (usize col = 0u; col < c; ++col) out[col] = 0.0;
        return;
    }
    const usize thresh = (r * c >= 65536u && c >= 2u) ? 2u : (c + 1u);
    detail::parallel_run(c, thresh,
        [=](usize c0, usize c1) noexcept {
            for (usize col = c0; col < c1; ++col) {
                out[col] = HWY_DYNAMIC_DISPATCH(MulSumColImpl)(a + col * r, b + col * r, r, true);
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_mul_sum_dim2(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    if (r == 0u) return;
    if (c == 0u) {
        for (usize row = 0u; row < r; ++row) out[row] = 0.0;
        return;
    }
    constexpr usize kRowStrip = 128u;
    const usize n_strips = (r + kRowStrip - 1u) / kRowStrip;
    const usize thresh = (r * c >= 65536u && n_strips >= 2u) ? 2u : (n_strips + 1u);
    detail::parallel_run(n_strips, thresh,
        [=](usize s0, usize s1) noexcept {
            const usize r0 = s0 * kRowStrip;
            const usize r1 = keel::min(r, s1 * kRowStrip);
            HWY_DYNAMIC_DISPATCH(MulAddIntoRowStripImpl)(out + r0, a, b, r, c, r0, r1 - r0, false);
        },
        detail::kCheapMaxWorkers);
}

void fused_sq_mul_sum_dim2(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    if (r == 0u) return;
    if (c == 0u) {
        for (usize row = 0u; row < r; ++row) out[row] = 0.0;
        return;
    }
    constexpr usize kRowStrip = 128u;
    const usize n_strips = (r + kRowStrip - 1u) / kRowStrip;
    const usize thresh = (r * c >= 65536u && n_strips >= 2u) ? 2u : (n_strips + 1u);
    detail::parallel_run(n_strips, thresh,
        [=](usize s0, usize s1) noexcept {
            const usize r0 = s0 * kRowStrip;
            const usize r1 = keel::min(r, s1 * kRowStrip);
            HWY_DYNAMIC_DISPATCH(MulAddIntoRowStripImpl)(out + r0, a, b, r, c, r0, r1 - r0, true);
        },
        detail::kCheapMaxWorkers);
}

void fused_ratio_shift_clamp_scale(const f64* x, const f64* y,
                                   f64 shift, f64 lo, f64 hi,
                                   f64 scale, bool min_outer,
                                   f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{65536},
        [=](usize s, usize e) noexcept {
            HWY_DYNAMIC_DISPATCH(RatioShiftClampScaleImpl)(
                x + s, y + s, shift, lo, hi, scale, min_outer, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

void fused_rev_shift_scale_mul(const f64* x, f64 c, f64 mul, f64* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{65536},
        [=](usize s, usize e) noexcept {
            HWY_DYNAMIC_DISPATCH(RevShiftScaleMulImpl)(x + s, c, mul, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

void fused_blend_2d(const f64* x, usize xr, usize xc,
                    const f64* w1, usize w1r, usize w1c,
                    const f64* y, usize yr, usize yc,
                    const f64* w2, usize w2r, usize w2c,
                    const f64* den, usize dr, usize dc,
                    f64 sign2, f64* out, usize out_r, usize out_c) noexcept {
    if (out_r == 0u || out_c == 0u) return;
    const usize thresh = (out_r * out_c >= 65536u && out_c >= 2u) ? 2u : (out_c + 1u);
    detail::parallel_run(out_c, thresh,
        [=](usize c0, usize c1) noexcept {
            HWY_DYNAMIC_DISPATCH(Blend2DColsImpl)(
                x, xr, xc, w1, w1r, w1c, y, yr, yc, w2, w2r, w2c,
                den, dr, dc, sign2, out, out_r, c0, c1);
        },
        detail::kCheapMaxWorkers);
}

void fused_affine_to_u8(const f64* x, f64 scale, f64 offset, u8* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{32768},
        [=](usize s, usize e) noexcept {
            HWY_DYNAMIC_DISPATCH(AffineToUInt8Impl)(x + s, scale, offset, false, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

void fused_rev_shift_scale_to_u8(const f64* x, f64 c, f64 mul, u8* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{32768},
        [=](usize s, usize e) noexcept {
            HWY_DYNAMIC_DISPATCH(AffineToUInt8Impl)(x + s, c, mul, true, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

void fused_affine_floor_to_u16(const f64* x, f64 scale, f64 offset, u16* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{32768},
        [=](usize s, usize e) noexcept {
            HWY_DYNAMIC_DISPATCH(AffineFloorToUInt16Impl)(x + s, scale, offset, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

void fused_clamp_floor_to_u16(const f64* x, f64 lo, f64 hi, bool min_outer, u16* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, usize{32768},
        [=](usize s, usize e) noexcept {
            HWY_DYNAMIC_DISPATCH(ClampFloorToUInt16Impl)(x + s, lo, hi, min_outer, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

} // namespace keel::vmath
#endif // HWY_ONCE
