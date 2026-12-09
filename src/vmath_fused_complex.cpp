#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

namespace keel::vmath {

namespace {

constexpr usize kCxTile = 256u;

template <ComplexScalar C>
inline C cx_inner(const C& z, const C& scale, const C& offset, bool affine) noexcept {
    using R = RealOf<C>;
    if (affine) return scale * z + offset;
    return (scale.real() > as<R>(0) ? z : -z) + offset;
}

template <ComplexScalar C>
inline void apply_trans_cx_tile(UnaryOp fn, const C* in, C* out, usize blk) noexcept {
    switch (fn) {
        case UnaryOp::Exp:   exp<C>(in, out, blk);   return;
        case UnaryOp::Exp10: exp10<C>(in, out, blk); return;
        case UnaryOp::Expm1: expm1<C>(in, out, blk); return;
        case UnaryOp::Log:   log<C>(in, out, blk);   return;
        case UnaryOp::Log2:  log2<C>(in, out, blk);  return;
        case UnaryOp::Log10: log10<C>(in, out, blk); return;
        case UnaryOp::Log1p: log1p<C>(in, out, blk); return;
        case UnaryOp::Sin:   sin<C>(in, out, blk);   return;
        case UnaryOp::Cos:   cos<C>(in, out, blk);   return;
        case UnaryOp::Tan:   tan<C>(in, out, blk);   return;
        case UnaryOp::Tanh:  tanh<C>(in, out, blk);  return;
        case UnaryOp::Sinh:  sinh<C>(in, out, blk);  return;
        case UnaryOp::Cosh:  cosh<C>(in, out, blk);  return;
        case UnaryOp::Atan:  atan<C>(in, out, blk);  return;
        case UnaryOp::Asinh: asinh<C>(in, out, blk); return;
        case UnaryOp::Asin:  asin<C>(in, out, blk);  return;
        case UnaryOp::Acos:  acos<C>(in, out, blk);  return;
        case UnaryOp::Acosh: acosh<C>(in, out, blk); return;
        case UnaryOp::Atanh: atanh<C>(in, out, blk); return;
        case UnaryOp::Sqrt:  sqrt<C>(in, out, blk);  return;
        default:             return;
    }
}

template <RealScalar R>
inline R round_like_cx_scalar(UnaryOp fn, R d) noexcept {
    switch (fn) {
        case UnaryOp::Floor: return keel::floor(d);
        case UnaryOp::Ceil:  return keel::ceil(d);
        case UnaryOp::Trunc: return keel::trunc(d);
        case UnaryOp::Round: return keel::round(d);
        default:             break;
    }
    return d;
}

template <ComplexScalar C>
void fused_affine_cx_impl(const C* x, C scale, C offset, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) out[i] = scale * x[i] + offset;
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_axpby_cx_impl(const C* x, C a, const C* y, C b, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            linear_comb<C>(a, x + s, b, y + s, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_shift_scale_mul_cx_impl(const C* x, C sub, C mul, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) out[i] = (x[i] - sub) * mul;
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_shift_scale_div_cx_impl(const C* x, C sub, C div, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) out[i] = (x[i] - sub) / div;
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_sq_affine_cx_impl(const C* x, C scale, C offset, bool affine, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const C v = cx_inner(x[i], scale, offset, affine);
                out[i] = v * v;
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_sq_diff_cx_impl(const C* x, const C* y, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const C v = x[i] - y[i];
                out[i] = v * v;
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_sq_diff_scalar_cx_impl(const C* z, C c, bool rev, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const C v = rev ? (c - z[i]) : (z[i] - c);
                out[i] = v * v;
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_sqrt_sum_sq_cx_impl(const C* x, const C* y, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    const C vx = x[base + k];
                    const C vy = y[base + k];
                    tile[k] = vx * vx + vy * vy;
                }
                sqrt<C>(tile, out + base, blk);
            }
        });
}

template <ComplexScalar C>
void fused_sq_shift_div_cx_impl(const C* x, C sub, C div, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const C v = (x[i] - sub) / div;
                out[i] = v * v;
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_sqrt_affine_cx_impl(const C* x, C scale, C offset, bool affine, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = cx_inner(x[base + k], scale, offset, affine);
                }
                sqrt<C>(tile, out + base, blk);
            }
        });
}

template <ComplexScalar C>
void fused_sqrt_shift_div_cx_impl(const C* x, C sub, C div, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = (x[base + k] - sub) / div;
                }
                sqrt<C>(tile, out + base, blk);
            }
        });
}

template <ComplexScalar C>
void fused_round_like_affine_cx_impl(
    const C* x, C scale, C offset, bool affine, UnaryOp fn, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const C v = cx_inner(x[i], scale, offset, affine);
                out[i] = C(round_like_cx_scalar(fn, v.real()), round_like_cx_scalar(fn, v.imag()));
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_round_like_shift_div_cx_impl(
    const C* x, C sub, C div, UnaryOp fn, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const C v = (x[i] - sub) / div;
                out[i] = C(round_like_cx_scalar(fn, v.real()), round_like_cx_scalar(fn, v.imag()));
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_trans_affine_cx_impl(
    const C* x, C scale, C offset, bool affine, UnaryOp fn, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = cx_inner(x[base + k], scale, offset, affine);
                }
                apply_trans_cx_tile(fn, tile, out + base, blk);
            }
        });
}

template <ComplexScalar C>
void fused_trans_shift_div_cx_impl(
    const C* x, C sub, C div, UnaryOp fn, C* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = (x[base + k] - sub) / div;
                }
                apply_trans_cx_tile(fn, tile, out + base, blk);
            }
        });
}

template <ComplexScalar C>
void fused_abs_affine_cx_impl(
    const C* x, C scale, C offset, bool affine, RealOf<C>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = cx_inner(x[base + k], scale, offset, affine);
                }
                abs<C>(tile, out + base, blk);
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_abs_shift_div_cx_impl(const C* x, C sub, C div, RealOf<C>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = (x[base + k] - sub) / div;
                }
                abs<C>(tile, out + base, blk);
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_abs_diff_cx_impl(const C* x, const C* y, RealOf<C>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = x[base + k] - y[base + k];
                }
                abs<C>(tile, out + base, blk);
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_abs_diff_scalar_cx_impl(const C* z, C c, RealOf<C>* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = z[base + k] - c;
                }
                abs<C>(tile, out + base, blk);
            }
        },
        detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void fused_soft_threshold_cx_impl(const C* x, RealOf<C> t, C* out, usize n) noexcept {
    using R = RealOf<C>;
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const C z = x[i];
                const R m = keel::abs(z);
                const C sg = (m == as<R>(0)) ? C(as<R>(0), as<R>(0)) : z / m;
                out[i] = sg * C(keel::fmax(as<R>(0), m - t), as<R>(0));
            }
        },
        detail::kCheapMaxWorkers);
}

inline bool eval_filter_cmp(f64 xv, f64 thr, FilterCmpOp op) noexcept {
    switch (op) {
        case FilterCmpOp::Gt: return xv > thr;
        case FilterCmpOp::Ge: return xv >= thr;
        case FilterCmpOp::Lt: return xv < thr;
        case FilterCmpOp::Le: return xv <= thr;
        case FilterCmpOp::Eq: return xv == thr;
        case FilterCmpOp::Ne: return xv != thr;
    }
    return false;
}

} // namespace

void fused_affine_cx(const c64* x, c64 scale, c64 offset, c64* out, usize n) noexcept { fused_affine_cx_impl(x, scale, offset, out, n); }
void fused_affine_cx(const c32* x, c32 scale, c32 offset, c32* out, usize n) noexcept { fused_affine_cx_impl(x, scale, offset, out, n); }
void fused_axpby_cx(const c64* x, c64 a, const c64* y, c64 b, c64* out, usize n) noexcept { fused_axpby_cx_impl(x, a, y, b, out, n); }
void fused_axpby_cx(const c32* x, c32 a, const c32* y, c32 b, c32* out, usize n) noexcept { fused_axpby_cx_impl(x, a, y, b, out, n); }
void fused_shift_scale_mul_cx(const c64* x, c64 sub, c64 mul, c64* out, usize n) noexcept { fused_shift_scale_mul_cx_impl(x, sub, mul, out, n); }
void fused_shift_scale_mul_cx(const c32* x, c32 sub, c32 mul, c32* out, usize n) noexcept { fused_shift_scale_mul_cx_impl(x, sub, mul, out, n); }
void fused_shift_scale_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept { fused_shift_scale_div_cx_impl(x, sub, div, out, n); }
void fused_shift_scale_div_cx(const c32* x, c32 sub, c32 div, c32* out, usize n) noexcept { fused_shift_scale_div_cx_impl(x, sub, div, out, n); }
void fused_sq_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, c64* out, usize n) noexcept { fused_sq_affine_cx_impl(x, scale, offset, affine, out, n); }
void fused_sq_affine_cx(const c32* x, c32 scale, c32 offset, bool affine, c32* out, usize n) noexcept { fused_sq_affine_cx_impl(x, scale, offset, affine, out, n); }
void fused_sq_diff_cx(const c64* x, const c64* y, c64* out, usize n) noexcept { fused_sq_diff_cx_impl(x, y, out, n); }
void fused_sq_diff_cx(const c32* x, const c32* y, c32* out, usize n) noexcept { fused_sq_diff_cx_impl(x, y, out, n); }
void fused_sq_diff_scalar_cx(const c64* z, c64 c, bool rev, c64* out, usize n) noexcept { fused_sq_diff_scalar_cx_impl(z, c, rev, out, n); }
void fused_sq_diff_scalar_cx(const c32* z, c32 c, bool rev, c32* out, usize n) noexcept { fused_sq_diff_scalar_cx_impl(z, c, rev, out, n); }
void fused_sqrt_sum_sq_cx(const c64* x, const c64* y, c64* out, usize n) noexcept { fused_sqrt_sum_sq_cx_impl(x, y, out, n); }
void fused_sqrt_sum_sq_cx(const c32* x, const c32* y, c32* out, usize n) noexcept { fused_sqrt_sum_sq_cx_impl(x, y, out, n); }
void fused_sq_shift_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept { fused_sq_shift_div_cx_impl(x, sub, div, out, n); }
void fused_sq_shift_div_cx(const c32* x, c32 sub, c32 div, c32* out, usize n) noexcept { fused_sq_shift_div_cx_impl(x, sub, div, out, n); }
void fused_sqrt_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, c64* out, usize n) noexcept { fused_sqrt_affine_cx_impl(x, scale, offset, affine, out, n); }
void fused_sqrt_affine_cx(const c32* x, c32 scale, c32 offset, bool affine, c32* out, usize n) noexcept { fused_sqrt_affine_cx_impl(x, scale, offset, affine, out, n); }
void fused_sqrt_shift_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept { fused_sqrt_shift_div_cx_impl(x, sub, div, out, n); }
void fused_sqrt_shift_div_cx(const c32* x, c32 sub, c32 div, c32* out, usize n) noexcept { fused_sqrt_shift_div_cx_impl(x, sub, div, out, n); }
void fused_round_like_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, UnaryOp fn, c64* out, usize n) noexcept { fused_round_like_affine_cx_impl(x, scale, offset, affine, fn, out, n); }
void fused_round_like_affine_cx(const c32* x, c32 scale, c32 offset, bool affine, UnaryOp fn, c32* out, usize n) noexcept { fused_round_like_affine_cx_impl(x, scale, offset, affine, fn, out, n); }
void fused_round_like_shift_div_cx(const c64* x, c64 sub, c64 div, UnaryOp fn, c64* out, usize n) noexcept { fused_round_like_shift_div_cx_impl(x, sub, div, fn, out, n); }
void fused_round_like_shift_div_cx(const c32* x, c32 sub, c32 div, UnaryOp fn, c32* out, usize n) noexcept { fused_round_like_shift_div_cx_impl(x, sub, div, fn, out, n); }
void fused_trans_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, UnaryOp fn, c64* out, usize n) noexcept { fused_trans_affine_cx_impl(x, scale, offset, affine, fn, out, n); }
void fused_trans_affine_cx(const c32* x, c32 scale, c32 offset, bool affine, UnaryOp fn, c32* out, usize n) noexcept { fused_trans_affine_cx_impl(x, scale, offset, affine, fn, out, n); }
void fused_trans_shift_div_cx(const c64* x, c64 sub, c64 div, UnaryOp fn, c64* out, usize n) noexcept { fused_trans_shift_div_cx_impl(x, sub, div, fn, out, n); }
void fused_trans_shift_div_cx(const c32* x, c32 sub, c32 div, UnaryOp fn, c32* out, usize n) noexcept { fused_trans_shift_div_cx_impl(x, sub, div, fn, out, n); }
void fused_abs_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, f64* out, usize n) noexcept { fused_abs_affine_cx_impl(x, scale, offset, affine, out, n); }
void fused_abs_affine_cx(const c32* x, c32 scale, c32 offset, bool affine, f32* out, usize n) noexcept { fused_abs_affine_cx_impl(x, scale, offset, affine, out, n); }
void fused_abs_shift_div_cx(const c64* x, c64 sub, c64 div, f64* out, usize n) noexcept { fused_abs_shift_div_cx_impl(x, sub, div, out, n); }
void fused_abs_shift_div_cx(const c32* x, c32 sub, c32 div, f32* out, usize n) noexcept { fused_abs_shift_div_cx_impl(x, sub, div, out, n); }
void fused_abs_diff_cx(const c64* x, const c64* y, f64* out, usize n) noexcept { fused_abs_diff_cx_impl(x, y, out, n); }
void fused_abs_diff_cx(const c32* x, const c32* y, f32* out, usize n) noexcept { fused_abs_diff_cx_impl(x, y, out, n); }
void fused_abs_diff_scalar_cx(const c64* z, c64 c, f64* out, usize n) noexcept { fused_abs_diff_scalar_cx_impl(z, c, out, n); }
void fused_abs_diff_scalar_cx(const c32* z, c32 c, f32* out, usize n) noexcept { fused_abs_diff_scalar_cx_impl(z, c, out, n); }
void fused_soft_threshold_cx(const c64* x, f64 t, c64* out, usize n) noexcept { fused_soft_threshold_cx_impl(x, t, out, n); }
void fused_soft_threshold_cx(const c32* x, f32 t, c32* out, usize n) noexcept { fused_soft_threshold_cx_impl(x, t, out, n); }

void fused_clamp_f32(const f32* x, f32 lo, f32 hi, bool min_outer, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
            if (min_outer) {
                for (usize i = s; i < e; ++i) {
                    const f32 v = x[i];
                    const f32 mx = keel::is_nan(v) ? lo : (v > lo ? v : lo);
                    out[i] = (mx < hi) ? mx : hi;
                }
            } else {
                for (usize i = s; i < e; ++i) {
                    const f32 v = x[i];
                    const f32 mn = keel::is_nan(v) ? hi : (v < hi ? v : hi);
                    out[i] = (mn > lo) ? mn : lo;
                }
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_affine_f32(const f32* x, f32 scale, f32 offset, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            for (usize i = s; i < e; ++i) out[i] = scale * x[i] + offset;
        },
        detail::kCheapMaxWorkers);
}

void fused_scale_add_sub_f32(const f32* x, f32 scale, const f32* y, bool is_sub, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            if (is_sub) {
                for (usize i = s; i < e; ++i) out[i] = scale * x[i] - y[i];
            } else {
                for (usize i = s; i < e; ++i) out[i] = scale * x[i] + y[i];
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_axpby_f32(const f32* x, f32 a, const f32* y, f32 b, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            for (usize i = s; i < e; ++i) out[i] = a * x[i] + b * y[i];
        },
        detail::kCheapMaxWorkers);
}

void fused_shift_scale_mul_f32(const f32* x, f32 sub, f32 mul, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            for (usize i = s; i < e; ++i) out[i] = (x[i] - sub) * mul;
        },
        detail::kCheapMaxWorkers);
}

void fused_shift_scale_div_f32(const f32* x, f32 sub, f32 div, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) out[i] = (x[i] - sub) / div;
        },
        detail::kCheapMaxWorkers);
}

void fused_rev_shift_scale_mul_f32(const f32* x, f32 c, f32 mul, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            for (usize i = s; i < e; ++i) out[i] = (c - x[i]) * mul;
        },
        detail::kCheapMaxWorkers);
}

void fused_sqrt_sum_sq_f32(const f32* x, const f32* y, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            for (usize i = s; i < e; ++i) {
                const f32 vx = x[i];
                const f32 vy = y[i];
                out[i] = keel::sqrt(vx * vx + vy * vy);
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_abs_sq_cx(const c32* z, f32* out, usize n) noexcept {
    if (n == 0u) return;
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const f32 re = z[i].real();
                const f32 im = z[i].imag();
                if (keel::is_inf(re) || keel::is_inf(im)) {
                    out[i] = Limits<f32>::infinity();
                } else {
                    out[i] = re * re + im * im;
                }
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_abs_sq_real(const f32* x, f32* out, usize n) noexcept {
    if (n == 0u) return;
    mul<f32>(x, x, out, n);
}

template <RealScalar R>
void fused_exp_complex_affine_real(
    const R* x, Complex<R> scale, Complex<R> offset, Complex<R>* out, usize n) noexcept {
    using C = Complex<R>;
    if (n == 0u || x == nullptr || out == nullptr) return;
    constexpr usize kEulerTile = 512u;

    if (scale.real() == as<R>(0) && offset.real() == as<R>(0)) {
        const R w = scale.imag();
        const R b0 = offset.imag();
        detail::parallel_run(n, detail::kTranscendentalThreshold,
            [=](usize s, usize e) noexcept {
                R th[kEulerTile], sn[kEulerTile], cs[kEulerTile];
                for (usize base = s; base < e; base += kEulerTile) {
                    const usize blk = keel::min<usize>(kEulerTile, e - base);
                    bool all_fin = true;
                    for (usize k = 0u; k < blk; ++k) {
                        const R t = w * x[base + k] + b0;
                        th[k] = t;
                        if (!keel::is_finite(t)) all_fin = false;
                    }
                    if (all_fin) {
                        sincos<R>(th, sn, cs, blk);
                        pack_complex<R>(cs, sn, out + base, blk);
                    } else {
                        for (usize k = 0u; k < blk; ++k) {
                            out[base + k] = keel::exp(C(as<R>(0), th[k]));
                        }
                    }
                }
            },
            detail::kCheapMaxWorkers);
        return;
    }

    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            C tile[kEulerTile];
            for (usize base = s; base < e; base += kEulerTile) {
                const usize blk = keel::min<usize>(kEulerTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    const R xv = x[base + k];
                    tile[k] = C(scale.real() * xv + offset.real(),
                                scale.imag() * xv + offset.imag());
                }
                exp<C>(tile, out + base, blk);
            }
        });
}

template void fused_exp_complex_affine_real<f32>(const f32*, c32, c32, c32*, usize) noexcept;
template void fused_exp_complex_affine_real<f64>(const f64*, c64, c64, c64*, usize) noexcept;

template <ComplexScalar C>
void fused_exp_outer_prod_2d(
    const C* a_cx, const RealOf<C>* a_re,
    const C* b_cx, const RealOf<C>* b_re,
    C* out, usize m, usize n) noexcept {
    using R = RealOf<C>;
    if (m == 0u || n == 0u || out == nullptr) return;
    constexpr usize kEulerTile = 512u;

    bool pure_imag = (a_cx != nullptr && b_cx == nullptr && b_re != nullptr);
    if (pure_imag) {
        for (usize i = 0u; i < m; ++i) {
            if (a_cx[i].real() != as<R>(0)) {
                pure_imag = false;
                break;
            }
        }
    }

    if (pure_imag) {
        const usize total = m * n;
        const usize thresh = (total >= detail::kTranscendentalThreshold && n >= 2u) ? usize{1} : (n + usize{1});
        detail::parallel_run(n, thresh,
            [=](usize j0, usize j1) noexcept {
                R th[kEulerTile], sn[kEulerTile], cs[kEulerTile];
                for (usize j = j0; j < j1; ++j) {
                    const R rj = b_re[j];
                    C* col = out + j * m;
                    for (usize base = 0u; base < m; base += kEulerTile) {
                        const usize blk = keel::min<usize>(kEulerTile, m - base);
                        bool all_fin = true;
                        for (usize k = 0u; k < blk; ++k) {
                            const R t = a_cx[base + k].imag() * rj;
                            th[k] = t;
                            if (!keel::is_finite(t)) all_fin = false;
                        }
                        if (all_fin) {
                            sincos<R>(th, sn, cs, blk);
                            pack_complex<R>(cs, sn, col + base, blk);
                        } else {
                            for (usize k = 0u; k < blk; ++k) {
                                col[base + k] = keel::exp(C(as<R>(0), th[k]));
                            }
                        }
                    }
                }
            });
        return;
    }

    const usize total = m * n;
    const usize thresh = (total >= detail::kTranscendentalThreshold && n >= 2u) ? usize{1} : (n + usize{1});
    detail::parallel_run(n, thresh,
        [=](usize j0, usize j1) noexcept {
            C tile[kEulerTile];
            for (usize j = j0; j < j1; ++j) {
                const C bj = b_cx ? b_cx[j] : C(b_re[j], as<R>(0));
                C* col = out + j * m;
                for (usize base = 0u; base < m; base += kEulerTile) {
                    const usize blk = keel::min<usize>(kEulerTile, m - base);
                    for (usize k = 0u; k < blk; ++k) {
                        const C ai = a_cx ? a_cx[base + k] : C(a_re[base + k], as<R>(0));
                        tile[k] = ai * bj;
                    }
                    exp<C>(tile, col + base, blk);
                }
            }
        });
}

template void fused_exp_outer_prod_2d<c32>(const c32*, const f32*, const c32*, const f32*, c32*, usize, usize) noexcept;
template void fused_exp_outer_prod_2d<c64>(const c64*, const f64*, const c64*, const f64*, c64*, usize, usize) noexcept;

template <ComplexScalar C>
void fused_mul_conj_2d(
    const C* u_cx, const RealOf<C>* u_re, usize ur, usize uc,
    const C* v_cx, usize vr, usize vc,
    bool conj_u, C* out, usize out_r, usize out_c) noexcept {
    using R = RealOf<C>;
    if (out_r == 0u || out_c == 0u || out == nullptr) return;
    const usize len = out_r * out_c;

    if (ur == vr && uc == vc && u_cx != nullptr) {
        detail::parallel_run(len, detail::kElementwiseThreshold,
            [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                for (usize i = s; i < e; ++i) {
                    const R urv = u_cx[i].real();
                    const R uiv = u_cx[i].imag();
                    const R vrv = v_cx[i].real();
                    const R viv = v_cx[i].imag();
                    if (conj_u) {
                        out[i] = C(urv * vrv + uiv * viv, urv * viv - uiv * vrv);
                    } else {
                        out[i] = C(urv * vrv + uiv * viv, uiv * vrv - urv * viv);
                    }
                }
            },
            detail::kCheapMaxWorkers);
        return;
    }

    const usize thresh = (len >= detail::kElementwiseThreshold && out_c >= 2u) ? usize{1} : (out_c + usize{1});
    detail::parallel_run(out_c, thresh,
        [=](usize c0, usize c1) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            for (usize c = c0; c < c1; ++c) {
                const usize u_col = (uc == 1u) ? 0u : c;
                const usize v_col = (vc == 1u) ? 0u : c;
                const C* vc_ptr = v_cx + v_col * vr;
                C* dc = out + c * out_r;
                if (u_cx != nullptr) {
                    const C* uc_ptr = u_cx + u_col * ur;
                    for (usize i = 0u; i < out_r; ++i) {
                        const C u_el = (ur == 1u) ? uc_ptr[0] : uc_ptr[i];
                        const C v_el = (vr == 1u) ? vc_ptr[0] : vc_ptr[i];
                        if (conj_u) {
                            dc[i] = C(u_el.real() * v_el.real() + u_el.imag() * v_el.imag(),
                                      u_el.real() * v_el.imag() - u_el.imag() * v_el.real());
                        } else {
                            dc[i] = C(u_el.real() * v_el.real() + u_el.imag() * v_el.imag(),
                                      u_el.imag() * v_el.real() - u_el.real() * v_el.imag());
                        }
                    }
                } else {
                    const R* ur_ptr = u_re + u_col * ur;
                    for (usize i = 0u; i < out_r; ++i) {
                        const R urv = (ur == 1u) ? ur_ptr[0] : ur_ptr[i];
                        const C v_el = (vr == 1u) ? vc_ptr[0] : vc_ptr[i];
                        dc[i] = conj_u ? C(urv * v_el.real(), urv * v_el.imag())
                                       : C(urv * v_el.real(), -urv * v_el.imag());
                    }
                }
            }
        });
}

template void fused_mul_conj_2d<c32>(
    const c32*, const f32*, usize, usize, const c32*, usize, usize, bool, c32*, usize, usize) noexcept;
template void fused_mul_conj_2d<c64>(
    const c64*, const f64*, usize, usize, const c64*, usize, usize, bool, c64*, usize, usize) noexcept;

template <RealScalar R>
void fused_dot2_real(
    const R* a0, R s0, const R* b0, R t0,
    const R* a1, R s1, const R* b1, R t1,
    bool is_sub, R* out, usize n) noexcept {
    if (n == 0u || out == nullptr) return;
    detail::parallel_run(n, detail::kCheapThreshold,
        [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            for (usize i = s; i < e; ++i) {
                const R u0 = a0 ? a0[i] : s0;
                const R v0 = b0 ? b0[i] : t0;
                const R u1 = a1 ? a1[i] : s1;
                const R v1 = b1 ? b1[i] : t1;
                const R p0 = u0 * v0;
                const R p1 = u1 * v1;
                out[i] = is_sub ? (p0 - p1) : (p0 + p1);
            }
        },
        detail::kCheapMaxWorkers);
}

template void fused_dot2_real<f32>(
    const f32*, f32, const f32*, f32, const f32*, f32, const f32*, f32, bool, f32*, usize) noexcept;
template void fused_dot2_real<f64>(
    const f64*, f64, const f64*, f64, const f64*, f64, const f64*, f64, bool, f64*, usize) noexcept;

template <ComplexScalar C>
bool fused_dot2_mixed_cx(
    const C* ca0, const RealOf<C>* ra0, C sa0,
    const C* cb0, const RealOf<C>* rb0, C sb0,
    const C* ca1, const RealOf<C>* ra1, C sa1,
    const C* cb1, const RealOf<C>* rb1, C sb1,
    bool is_sub, C* out, usize n) noexcept {
    using R = RealOf<C>;
    if (n == 0u || out == nullptr) return false;
    Atomic<u8> any_imag{0u};
    detail::parallel_run(n, detail::kCheapThreshold,
        [&](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            bool local_imag = false;
            for (usize i = s; i < e; ++i) {
                const C u0 = ca0 ? ca0[i] : (ra0 ? C(ra0[i], as<R>(0)) : sa0);
                const C v0 = cb0 ? cb0[i] : (rb0 ? C(rb0[i], as<R>(0)) : sb0);
                const C u1 = ca1 ? ca1[i] : (ra1 ? C(ra1[i], as<R>(0)) : sa1);
                const C v1 = cb1 ? cb1[i] : (rb1 ? C(rb1[i], as<R>(0)) : sb1);
                const C p0 = u0 * v0;
                const C p1 = u1 * v1;
                const C r  = is_sub ? (p0 - p1) : (p0 + p1);
                out[i] = r;
                if (r.imag() != as<R>(0)) local_imag = true;
            }
            if (local_imag && any_imag.load(MemoryOrder::Relaxed) == u8{0}) {
                any_imag.store(u8{1}, MemoryOrder::Relaxed);
            }
        },
        detail::kCheapMaxWorkers);
    return any_imag.load(MemoryOrder::Relaxed) != u8{0};
}

template bool fused_dot2_mixed_cx<c32>(
    const c32*, const f32*, c32, const c32*, const f32*, c32,
    const c32*, const f32*, c32, const c32*, const f32*, c32, bool, c32*, usize) noexcept;
template bool fused_dot2_mixed_cx<c64>(
    const c64*, const f64*, c64, const c64*, const f64*, c64,
    const c64*, const f64*, c64, const c64*, const f64*, c64, bool, c64*, usize) noexcept;

template <ComplexScalar C>
void fused_mul_sum_dim_mixed_cx(
    const C* ac, const RealOf<C>* ar,
    const C* bc, const RealOf<C>* br,
    C* out, usize r, usize c, i32 dim) noexcept {
    using R = RealOf<C>;
    if (r == 0u || c == 0u || out == nullptr) return;
    if (dim == 1) {
        const usize thresh = (r * c >= detail::kElementwiseThreshold && c >= 2u) ? usize{1} : (c + usize{1});
        detail::parallel_run(c, thresh,
            [=](usize c0, usize c1) noexcept {
                for (usize col = c0; col < c1; ++col) {
                    const usize base = col * r;
                    C s0{}, s1{};
                    usize i = 0u;
                    if (ac && bc) {
                        for (; i + 2u <= r; i += 2u) {
                            s0 += ac[base + i] * bc[base + i];
                            s1 += ac[base + i + 1u] * bc[base + i + 1u];
                        }
                        for (; i < r; ++i) s0 += ac[base + i] * bc[base + i];
                    } else {
                        for (; i < r; ++i) {
                            const C va = ac ? ac[base + i] : C(ar[base + i], as<R>(0));
                            const C vb = bc ? bc[base + i] : C(br[base + i], as<R>(0));
                            s0 += va * vb;
                        }
                    }
                    out[col] = s0 + s1;
                }
            });
        return;
    }

    if (r == 1u) {
        C s{};
        for (usize j = 0u; j < c; ++j) {
            const C va = ac ? ac[j] : C(ar[j], as<R>(0));
            const C vb = bc ? bc[j] : C(br[j], as<R>(0));
            s += va * vb;
        }
        out[0] = s;
        return;
    }

    constexpr usize kStrip = 128u;
    const usize num_strips = (r + kStrip - 1u) / kStrip;
    const usize thresh = (r * c >= detail::kElementwiseThreshold && num_strips >= 2u) ? usize{1} : (num_strips + usize{1});
    detail::parallel_run(num_strips, thresh,
        [=](usize s0, usize s1) noexcept {
            for (usize si = s0; si < s1; ++si) {
                const usize r0 = si * kStrip;
                const usize blk_r = keel::min<usize>(kStrip, r - r0);
                C acc[kStrip];
                for (usize i = 0u; i < blk_r; ++i) acc[i] = C{};
                if (ac && bc) {
                    for (usize j = 0u; j < c; ++j) {
                        const C* aj = ac + j * r + r0;
                        const C* bj = bc + j * r + r0;
                        for (usize i = 0u; i < blk_r; ++i) acc[i] += aj[i] * bj[i];
                    }
                } else {
                    for (usize j = 0u; j < c; ++j) {
                        const usize off = j * r + r0;
                        for (usize i = 0u; i < blk_r; ++i) {
                            const C va = ac ? ac[off + i] : C(ar[off + i], as<R>(0));
                            const C vb = bc ? bc[off + i] : C(br[off + i], as<R>(0));
                            acc[i] += va * vb;
                        }
                    }
                }
                for (usize i = 0u; i < blk_r; ++i) out[r0 + i] = acc[i];
            }
        });
}

template void fused_mul_sum_dim_mixed_cx<c32>(
    const c32*, const f32*, const c32*, const f32*, c32*, usize, usize, i32) noexcept;
template void fused_mul_sum_dim_mixed_cx<c64>(
    const c64*, const f64*, const c64*, const f64*, c64*, usize, usize, i32) noexcept;

template <RealScalar R>
usize fused_filter_count(
    const R* x, usize n, f64 thr, FilterCmpOp op,
    usize* chunk_counts, usize chunk_size, usize n_chunks) noexcept {
    if (n == 0u || x == nullptr || chunk_counts == nullptr || n_chunks == 0u) return 0u;
    detail::parallel_run(n_chunks, usize{2},
        [=](usize c0, usize c1) noexcept {
            for (usize c = c0; c < c1; ++c) {
                const usize s = c * chunk_size;
                const usize e = keel::min(n, s + chunk_size);
                usize cnt = 0u;
                for (usize i = s; i < e; ++i) {
                    cnt += as<usize>(eval_filter_cmp(as<f64>(x[i]), thr, op));
                }
                chunk_counts[c] = cnt;
            }
        },
        u32{8});
    usize total_selected = 0u;
    for (usize c = 0u; c < n_chunks; ++c) total_selected += chunk_counts[c];
    return total_selected;
}

template usize fused_filter_count<f32>(const f32*, usize, f64, FilterCmpOp, usize*, usize, usize) noexcept;
template usize fused_filter_count<f64>(const f64*, usize, f64, FilterCmpOp, usize*, usize, usize) noexcept;

template <RealScalar R>
void fused_filter_scatter(
    const R* x, usize n, f64 thr, FilterCmpOp op,
    const usize* chunk_counts, const usize* chunk_offsets, usize chunk_size, usize n_chunks,
    R* out) noexcept {
    if (n == 0u || x == nullptr || out == nullptr || n_chunks == 0u) return;
    detail::parallel_run(n_chunks, usize{2},
        [=](usize c0, usize c1) noexcept {
            for (usize c = c0; c < c1; ++c) {
                if (chunk_counts[c] == 0u) continue;
                const usize s = c * chunk_size;
                const usize e = keel::min(n, s + chunk_size);
                R* out_chunk = out + chunk_offsets[c];
                usize wp = 0u;
                for (usize i = s; i < e; ++i) {
                    const R v = x[i];
                    if (eval_filter_cmp(as<f64>(v), thr, op)) out_chunk[wp++] = v;
                }
            }
        },
        u32{8});
}

template void fused_filter_scatter<f32>(
    const f32*, usize, f64, FilterCmpOp, const usize*, const usize*, usize, usize, f32*) noexcept;
template void fused_filter_scatter<f64>(
    const f64*, usize, f64, FilterCmpOp, const usize*, const usize*, usize, usize, f64*) noexcept;

template <RealScalar R>
void fused_fma_sign(
    const R* acc, R acc_s,
    const R* a, R a_s,
    const R* b, R b_s,
    bool is_plus, R* out, usize n) noexcept {
    if (n == 0u || out == nullptr) return;
    const usize thresh = detail::kCheapThreshold;
    detail::parallel_run(n, thresh,
        [=](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            if (acc && !a && b) {
                if (is_plus) {
                    for (usize i = s; i < e; ++i) out[i] = acc[i] + (a_s * b[i]);
                } else {
                    for (usize i = s; i < e; ++i) out[i] = acc[i] - (a_s * b[i]);
                }
            } else if (acc && a && !b) {
                if (is_plus) {
                    for (usize i = s; i < e; ++i) out[i] = acc[i] + (a[i] * b_s);
                } else {
                    for (usize i = s; i < e; ++i) out[i] = acc[i] - (a[i] * b_s);
                }
            } else if (acc && a && b) {
                if (is_plus) {
                    for (usize i = s; i < e; ++i) out[i] = acc[i] + (a[i] * b[i]);
                } else {
                    for (usize i = s; i < e; ++i) out[i] = acc[i] - (a[i] * b[i]);
                }
            } else {
                const R prod_const = a_s * b_s;
                for (usize i = s; i < e; ++i) {
                    const R av = acc ? acc[i] : acc_s;
                    const R pr = (a && b) ? (a[i] * b[i])
                                          : (a ? (a[i] * b_s)
                                               : (b ? (a_s * b[i]) : prod_const));
                    out[i] = is_plus ? (av + pr) : (av - pr);
                }
            }
        },
        detail::kCheapMaxWorkers);
}

template void fused_fma_sign<f32>(
    const f32*, f32, const f32*, f32, const f32*, f32, bool, f32*, usize) noexcept;
template void fused_fma_sign<f64>(
    const f64*, f64, const f64*, f64, const f64*, f64, bool, f64*, usize) noexcept;

template <ComplexScalar C>
bool fused_fma_mixed_cx(
    const C* acc_cx, const RealOf<C>* acc_re, C acc_s,
    const C* a_cx, const RealOf<C>* a_re, C a_s,
    const C* b_cx, const RealOf<C>* b_re, C b_s,
    bool is_plus, C* out, usize n) noexcept {
    using R = RealOf<C>;
    if (n == 0u || out == nullptr) return false;
    Atomic<u8> any_imag{0u};
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [&](usize s, usize e) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            bool local_imag = false;
            if (acc_cx && a_cx && b_cx) {
                if (is_plus) {
                    for (usize i = s; i < e; ++i) {
                        const C r = acc_cx[i] + (a_cx[i] * b_cx[i]);
                        out[i] = r;
                        if (r.imag() != as<R>(0)) local_imag = true;
                    }
                } else {
                    for (usize i = s; i < e; ++i) {
                        const C r = acc_cx[i] - (a_cx[i] * b_cx[i]);
                        out[i] = r;
                        if (r.imag() != as<R>(0)) local_imag = true;
                    }
                }
            } else if (acc_cx && !a_cx && !a_re && b_cx) {
                if (is_plus) {
                    for (usize i = s; i < e; ++i) {
                        const C r = acc_cx[i] + (a_s * b_cx[i]);
                        out[i] = r;
                        if (r.imag() != as<R>(0)) local_imag = true;
                    }
                } else {
                    for (usize i = s; i < e; ++i) {
                        const C r = acc_cx[i] - (a_s * b_cx[i]);
                        out[i] = r;
                        if (r.imag() != as<R>(0)) local_imag = true;
                    }
                }
            } else {
                for (usize i = s; i < e; ++i) {
                    const C av = acc_cx ? acc_cx[i] : (acc_re ? C(acc_re[i], as<R>(0)) : acc_s);
                    const C xv = a_cx ? a_cx[i] : (a_re ? C(a_re[i], as<R>(0)) : a_s);
                    const C yv = b_cx ? b_cx[i] : (b_re ? C(b_re[i], as<R>(0)) : b_s);
                    const C r  = is_plus ? (av + (xv * yv)) : (av - (xv * yv));
                    out[i] = r;
                    if (r.imag() != as<R>(0)) local_imag = true;
                }
            }
            if (local_imag && any_imag.load(MemoryOrder::Relaxed) == u8{0}) {
                any_imag.store(u8{1}, MemoryOrder::Relaxed);
            }
        },
        detail::kCheapMaxWorkers);
    return any_imag.load(MemoryOrder::Relaxed) != u8{0};
}

template bool fused_fma_mixed_cx<c32>(
    const c32*, const f32*, c32, const c32*, const f32*, c32, const c32*, const f32*, c32, bool, c32*, usize) noexcept;
template bool fused_fma_mixed_cx<c64>(
    const c64*, const f64*, c64, const c64*, const f64*, c64, const c64*, const f64*, c64, bool, c64*, usize) noexcept;

} // namespace keel::vmath
