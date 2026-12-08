#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath_fused.h"

namespace keel::vmath {

void fused_affine_clamp(const f64* x, f64 scale, f64 offset,
                        f64 lo, f64 hi, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = scale * x[i] + offset;
        out[i] = keel::fmax(lo, keel::fmin(hi, v));
    }
}

void fused_affine_clamp_min_outer(const f64* x, f64 scale, f64 offset,
                                  f64 lo, f64 hi, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = scale * x[i] + offset;
        out[i] = keel::fmin(hi, keel::fmax(lo, v));
    }
}

void fused_affine_clamp_shift_div(const f64* x, f64 sub, f64 div,
                                  f64 lo, f64 hi, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = (x[i] - sub) / div;
        out[i] = keel::fmax(lo, keel::fmin(hi, v));
    }
}

void fused_affine_clamp_min_outer_shift_div(const f64* x, f64 sub, f64 div,
                                            f64 lo, f64 hi, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = (x[i] - sub) / div;
        out[i] = keel::fmin(hi, keel::fmax(lo, v));
    }
}

void fused_affine(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    detail::fused_affine_scalar(x, scale, offset, out, n);
}

void fused_axpby(const f64* x, f64 a, const f64* y, f64 b, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = a * x[i] + b * y[i];
}

void fused_shift_scale_mul(const f64* x, f64 sub, f64 mul, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = (x[i] - sub) * mul;
}

void fused_shift_scale_div(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = (x[i] - sub) / div;
}

void fused_abs_affine(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    detail::fused_abs_affine_scalar(x, scale, offset, out, n);
}

void fused_abs_diff(const f64* x, const f64* y, f64* out, usize n) noexcept {
    detail::fused_abs_diff_scalar(x, y, out, n);
}

void fused_abs_shift_div(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    detail::fused_abs_shift_div_scalar(x, sub, div, out, n);
}

void fused_sq_affine(const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept {
    detail::fused_sq_affine_scalar(x, scale, offset, out, n);
}

void fused_sq_diff(const f64* x, const f64* y, f64* out, usize n) noexcept {
    detail::fused_sq_diff_scalar(x, y, out, n);
}

void fused_sq_shift_div(const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept {
    detail::fused_sq_shift_div_scalar(x, sub, div, out, n);
}

void fused_sqrt_sum_sq(const f64* x, const f64* y, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = keel::sqrt(x[i] * x[i] + y[i] * y[i]);
}

void fused_soft_threshold(const f64* x, f64 t, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = x[i];
        const f64 s = keel::is_nan(v) ? v : (v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0));
        out[i] = s * keel::fmax(0.0, keel::abs(v) - t);
    }
}

void fused_abs_sq_cx(const c64* z, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 re = z[i].real();
        const f64 im = z[i].imag();
        if (keel::is_inf(re) || keel::is_inf(im)) {
            out[i] = Limits<f64>::infinity();
        } else {
            out[i] = re * re + im * im;
        }
    }
}

void fused_abs_sq_real(const f64* x, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = x[i] * x[i];
}

void fused_real_dot_conj_dim1(const c64* a, const c64* b, f64* out, usize r, usize c) noexcept {
    for (usize j = 0u; j < c; ++j) {
        const c64* aj = a + j * r;
        const c64* bj = b + j * r;
        f64 s = 0.0;
        for (usize i = 0u; i < r; ++i) {
            s += aj[i].real() * bj[i].real() + aj[i].imag() * bj[i].imag();
        }
        out[j] = s;
    }
}

void fused_real_dot_conj_dim2(const c64* a, const c64* b, f64* out, usize r, usize c) noexcept {
    for (usize row = 0u; row < r; ++row) out[row] = 0.0;
    for (usize j = 0u; j < c; ++j) {
        const c64* aj = a + j * r;
        const c64* bj = b + j * r;
        for (usize row = 0u; row < r; ++row) {
            out[row] += aj[row].real() * bj[row].real() + aj[row].imag() * bj[row].imag();
        }
    }
}

void fused_real_dot_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    for (usize j = 0u; j < c; ++j) {
        const f64* aj = a + j * r;
        const f64* bj = b + j * r;
        f64 s = 0.0;
        for (usize i = 0u; i < r; ++i) s += aj[i] * bj[i];
        out[j] = s;
    }
}

namespace {
template <typename T>
inline T saturate_cast_portable(f64 v) noexcept {
    if (keel::is_nan(v)) return as<T>(0);
    v = keel::round(v);
    constexpr f64 lo = as<f64>(Limits<T>::kMin);
    constexpr f64 hi = as<f64>(Limits<T>::kMax);
    if (v <= lo) return Limits<T>::kMin;
    if (v >= hi) return Limits<T>::kMax;
    return as<T>(v);
}
} // namespace

void fused_mul_sum_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    fused_real_dot_dim1(a, b, out, r, c);
}

void fused_sq_mul_sum_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    for (usize j = 0u; j < c; ++j) {
        const f64* aj = a + j * r;
        const f64* bj = b + j * r;
        f64 s = 0.0;
        for (usize i = 0u; i < r; ++i) s += (aj[i] * aj[i]) * bj[i];
        out[j] = s;
    }
}

void fused_mul_sum_dim2(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    for (usize row = 0u; row < r; ++row) out[row] = 0.0;
    for (usize col = 0u; col < c; ++col) {
        const f64* ac = a + col * r;
        const f64* bc = b + col * r;
        for (usize row = 0u; row < r; ++row) out[row] += ac[row] * bc[row];
    }
}

void fused_sq_mul_sum_dim2(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    for (usize row = 0u; row < r; ++row) out[row] = 0.0;
    for (usize col = 0u; col < c; ++col) {
        const f64* ac = a + col * r;
        const f64* bc = b + col * r;
        for (usize row = 0u; row < r; ++row) out[row] += (ac[row] * ac[row]) * bc[row];
    }
}

void fused_ratio_shift_clamp_scale(const f64* x, const f64* y,
                                   f64 shift, f64 lo, f64 hi,
                                   f64 scale, bool min_outer,
                                   f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        f64 v = x[i] / y[i];
        if (shift != 0.0) v += shift;
        v = min_outer ? keel::fmin(hi, keel::fmax(lo, v)) : keel::fmax(lo, keel::fmin(hi, v));
        if (scale != 1.0) v *= scale;
        out[i] = v;
    }
}

void fused_rev_shift_scale_mul(const f64* x, f64 c, f64 mul, f64* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) out[i] = (c - x[i]) * mul;
}

void fused_blend_2d(const f64* x, usize xr, usize xc,
                    const f64* w1, usize w1r, usize w1c,
                    const f64* y, usize yr, usize yc,
                    const f64* w2, usize w2r, usize w2c,
                    const f64* den, usize dr, usize dc,
                    f64 sign2, f64* out, usize out_r, usize out_c) noexcept {
    if (out_r == 0u || out_c == 0u) return;
    const bool is_sub = (sign2 < 0.0);
    for (usize c = 0u; c < out_c; ++c) {
        const f64* x_col   = x   + ((xc  == 1u) ? 0u : c * xr);
        const f64* w1_col  = w1  + ((w1c == 1u) ? 0u : c * w1r);
        const f64* y_col   = y   + ((yc  == 1u) ? 0u : c * yr);
        const f64* w2_col  = w2  + ((w2c == 1u) ? 0u : c * w2r);
        const f64* den_col = den ? (den + ((dc == 1u) ? 0u : c * dr)) : nullptr;
        f64* o_col = out + c * out_r;
        for (usize i = 0u; i < out_r; ++i) {
            const f64 sx  = (xr  == out_r) ? x_col[i]  : x_col[0];
            const f64 sw1 = (w1r == out_r) ? w1_col[i] : w1_col[0];
            const f64 sy  = (yr  == out_r) ? y_col[i]  : y_col[0];
            const f64 sw2 = (w2r == out_r) ? w2_col[i] : w2_col[0];
            f64 v = is_sub ? (sx * sw1 - sy * sw2) : (sx * sw1 + sy * sw2);
            if (den_col) v /= ((dr == out_r) ? den_col[i] : den_col[0]);
            o_col[i] = v;
        }
    }
}

void fused_affine_to_u8(const f64* x, f64 scale, f64 offset, u8* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        out[i] = saturate_cast_portable<u8>(x[i] * scale + offset);
    }
}

void fused_rev_shift_scale_to_u8(const f64* x, f64 c, f64 mul, u8* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        out[i] = saturate_cast_portable<u8>((c - x[i]) * mul);
    }
}

void fused_affine_floor_to_u16(const f64* x, f64 scale, f64 offset, u16* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        out[i] = saturate_cast_portable<u16>(
            keel::floor((scale == 1.0) ? (x[i] + offset) : (x[i] * scale + offset)));
    }
}

void fused_clamp_floor_to_u16(const f64* x, f64 lo, f64 hi, bool min_outer, u16* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        const f64 v = min_outer ? keel::fmin(hi, keel::fmax(lo, x[i]))
                                : keel::fmax(lo, keel::fmin(hi, x[i]));
        out[i] = saturate_cast_portable<u16>(keel::floor(v));
    }
}

} // namespace keel::vmath
