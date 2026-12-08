#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

namespace keel::vmath {

namespace {

constexpr usize kCxTile = 256u;

inline c64 cx_inner(const c64& z, const c64& scale, const c64& offset, bool affine) noexcept {
    if (affine) return scale * z + offset;
    return (scale.real() > 0.0 ? z : -z) + offset;
}

inline void apply_trans_cx_tile(UnaryOp fn, const c64* in, c64* out, usize blk) noexcept {
    switch (fn) {
        case UnaryOp::Exp:   exp<c64>(in, out, blk);   return;
        case UnaryOp::Exp10: exp10<c64>(in, out, blk); return;
        case UnaryOp::Expm1: expm1<c64>(in, out, blk); return;
        case UnaryOp::Log:   log<c64>(in, out, blk);   return;
        case UnaryOp::Log2:  log2<c64>(in, out, blk);  return;
        case UnaryOp::Log10: log10<c64>(in, out, blk); return;
        case UnaryOp::Log1p: log1p<c64>(in, out, blk); return;
        case UnaryOp::Sin:   sin<c64>(in, out, blk);   return;
        case UnaryOp::Cos:   cos<c64>(in, out, blk);   return;
        case UnaryOp::Tan:   tan<c64>(in, out, blk);   return;
        case UnaryOp::Tanh:  tanh<c64>(in, out, blk);  return;
        case UnaryOp::Sinh:  sinh<c64>(in, out, blk);  return;
        case UnaryOp::Cosh:  cosh<c64>(in, out, blk);  return;
        case UnaryOp::Atan:  atan<c64>(in, out, blk);  return;
        case UnaryOp::Asinh: asinh<c64>(in, out, blk); return;
        case UnaryOp::Asin:  asin<c64>(in, out, blk);  return;
        case UnaryOp::Acos:  acos<c64>(in, out, blk);  return;
        case UnaryOp::Acosh: acosh<c64>(in, out, blk); return;
        case UnaryOp::Atanh: atanh<c64>(in, out, blk); return;
        case UnaryOp::Sqrt:  sqrt<c64>(in, out, blk);  return;
        default:             return;
    }
}

inline f64 round_like_cx_scalar(UnaryOp fn, f64 d) noexcept {
    switch (fn) {
        case UnaryOp::Floor: return keel::floor(d);
        case UnaryOp::Ceil:  return keel::ceil(d);
        case UnaryOp::Trunc: return keel::trunc(d);
        case UnaryOp::Round: return keel::round(d);
        default:             break;
    }
    return d;
}

} // namespace

void fused_affine_cx(const c64* x, c64 scale, c64 offset, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) out[i] = scale * x[i] + offset;
        },
        detail::kCheapMaxWorkers);
}

void fused_axpby_cx(const c64* x, c64 a, const c64* y, c64 b, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            linear_comb<c64>(a, x + s, b, y + s, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

void fused_shift_scale_mul_cx(const c64* x, c64 sub, c64 mul, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) out[i] = (x[i] - sub) * mul;
        },
        detail::kCheapMaxWorkers);
}

void fused_shift_scale_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) out[i] = (x[i] - sub) / div;
        },
        detail::kCheapMaxWorkers);
}

void fused_sq_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const c64 v = cx_inner(x[i], scale, offset, affine);
                out[i] = v * v;
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_sq_diff_cx(const c64* x, const c64* y, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const c64 v = x[i] - y[i];
                out[i] = v * v;
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_sq_diff_scalar_cx(const c64* z, c64 c, bool rev, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const c64 v = rev ? (c - z[i]) : (z[i] - c);
                out[i] = v * v;
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_sqrt_sum_sq_cx(const c64* x, const c64* y, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    const c64 vx = x[base + k];
                    const c64 vy = y[base + k];
                    tile[k] = vx * vx + vy * vy;
                }
                sqrt<c64>(tile, out + base, blk);
            }
        });
}

void fused_sq_shift_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const c64 v = (x[i] - sub) / div;
                out[i] = v * v;
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_sqrt_affine_cx(const c64* x, c64 scale, c64 offset, bool affine, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = cx_inner(x[base + k], scale, offset, affine);
                }
                sqrt<c64>(tile, out + base, blk);
            }
        });
}

void fused_sqrt_shift_div_cx(const c64* x, c64 sub, c64 div, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = (x[base + k] - sub) / div;
                }
                sqrt<c64>(tile, out + base, blk);
            }
        });
}

void fused_round_like_affine_cx(
    const c64* x, c64 scale, c64 offset, bool affine, UnaryOp fn, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const c64 v = cx_inner(x[i], scale, offset, affine);
                out[i] = c64(round_like_cx_scalar(fn, v.real()), round_like_cx_scalar(fn, v.imag()));
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_round_like_shift_div_cx(
    const c64* x, c64 sub, c64 div, UnaryOp fn, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const c64 v = (x[i] - sub) / div;
                out[i] = c64(round_like_cx_scalar(fn, v.real()), round_like_cx_scalar(fn, v.imag()));
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_trans_affine_cx(
    const c64* x, c64 scale, c64 offset, bool affine, UnaryOp fn, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = cx_inner(x[base + k], scale, offset, affine);
                }
                apply_trans_cx_tile(fn, tile, out + base, blk);
            }
        });
}

void fused_trans_shift_div_cx(
    const c64* x, c64 sub, c64 div, UnaryOp fn, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = (x[base + k] - sub) / div;
                }
                apply_trans_cx_tile(fn, tile, out + base, blk);
            }
        });
}

void fused_abs_affine_cx(
    const c64* x, c64 scale, c64 offset, bool affine, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = cx_inner(x[base + k], scale, offset, affine);
                }
                abs<c64>(tile, out + base, blk);
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_abs_shift_div_cx(const c64* x, c64 sub, c64 div, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = (x[base + k] - sub) / div;
                }
                abs<c64>(tile, out + base, blk);
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_abs_diff_cx(const c64* x, const c64* y, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = x[base + k] - y[base + k];
                }
                abs<c64>(tile, out + base, blk);
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_abs_diff_scalar_cx(const c64* z, c64 c, f64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            c64 tile[kCxTile];
            for (usize base = s; base < e; base += kCxTile) {
                const usize blk = keel::min<usize>(kCxTile, e - base);
                for (usize k = 0u; k < blk; ++k) {
                    tile[k] = z[base + k] - c;
                }
                abs<c64>(tile, out + base, blk);
            }
        },
        detail::kCheapMaxWorkers);
}

void fused_soft_threshold_cx(const c64* x, f64 t, c64* out, usize n) noexcept {
    detail::parallel_run(n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const c64 z = x[i];
                const f64 m = keel::abs(z);
                const c64 sg = (m == 0.0) ? c64(0.0, 0.0) : z / m;
                out[i] = sg * c64(keel::fmax(0.0, m - t), 0.0);
            }
        },
        detail::kCheapMaxWorkers);
}

} // namespace keel::vmath
