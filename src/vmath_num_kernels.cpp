#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/vmath.h"

namespace keel::vmath {
namespace {

template <ComplexScalar C>
[[nodiscard]] inline bool cx_is_nan(C z) noexcept {
    return keel::is_nan(z.re) || keel::is_nan(z.im);
}

[[nodiscard]] inline bool cx_mag_angle_less(c64 a, c64 b) noexcept {
    const f64 ma = a.re * a.re + a.im * a.im;
    const f64 mb = b.re * b.re + b.im * b.im;
    if (ma != mb) return ma < mb;
    return keel::atan2(a.im, a.re) < keel::atan2(b.im, b.re);
}

template <ComplexScalar C>
[[nodiscard]] inline bool cmp_one_cx(CmpOp op, C x, C y) noexcept {
    switch (op) {
        case CmpOp::Eq: return x.re == y.re && x.im == y.im;
        case CmpOp::Ne: return !(x.re == y.re && x.im == y.im);
        case CmpOp::Lt: return x.re < y.re;
        case CmpOp::Gt: return x.re > y.re;
        case CmpOp::Le: return x.re <= y.re;
        case CmpOp::Ge: return x.re >= y.re;
    }
    return false;
}

template <ComplexScalar C>
inline bool cplxpair_slice_c(const C* src, usize stride, usize len, f64 tol, C* dst,
                             Allocator* alloc) noexcept {
    if (len == 0u) return true;
    if (len == 1u) {
        const C z = src[0];
        if (keel::abs(as<f64>(z.im)) > tol * keel::abs(c64(as<f64>(z.re), as<f64>(z.im)))) {
            return false;
        }
        dst[0] = C{z.re, RealOf<C>(0)};
        return true;
    }

    Array<C> reals(alloc);
    Array<C> cx(alloc);
    reals.reserve(len);
    cx.reserve(len);
    for (usize k = 0u; k < len; ++k) {
        const C z = src[k * stride];
        const f64 az = keel::abs(c64(as<f64>(z.re), as<f64>(z.im)));
        if (keel::abs(as<f64>(z.im)) <= tol * az) {
            reals.push_back(C{z.re, RealOf<C>(0)});
        } else {
            cx.push_back(z);
        }
    }
    if ((cx.size() % 2u) != 0u) return false;

    keel::sort(reals.begin(), reals.end(), [](const C& a, const C& b) noexcept {
        return a.re < b.re;
    });
    keel::sort(cx.begin(), cx.end(), [](const C& a, const C& b) noexcept {
        if (a.re != b.re) return a.re < b.re;
        const auto aa = keel::abs(a.im);
        const auto ab = keel::abs(b.im);
        if (aa != ab) return aa < ab;
        return a.im < b.im;
    });

    Array<u8> used(cx.size(), u8{0u}, alloc);
    usize out_pos = 0u;
    for (usize i = 0u; i < cx.size(); ++i) {
        if (used[i] != u8{0u}) continue;
        const C zi = cx[i];
        const c64 zi64(as<f64>(zi.re), as<f64>(zi.im));
        const f64 azi = keel::abs(zi64);
        usize match = cx.size();
        for (usize j = i + 1u; j < cx.size(); ++j) {
            if (used[j] != u8{0u}) continue;
            const C zj = cx[j];
            const c64 zjc(as<f64>(zj.re), as<f64>(-zj.im));
            if (keel::abs(zi64 - zjc) <= tol * azi) {
                match = j;
                break;
            }
        }
        if (match == cx.size()) return false;
        used[i] = u8{1u};
        used[match] = u8{1u};
        const C zj = cx[match];
        const C z_pos = (zi.im >= zj.im) ? zi : zj;
        dst[out_pos * stride] = C{z_pos.re, -z_pos.im};
        dst[(out_pos + 1u) * stride] = z_pos;
        out_pos += 2u;
    }
    for (usize k = 0u; k < reals.size(); ++k) {
        dst[(out_pos + k) * stride] = reals[k];
    }
    return true;
}

template <ComplexScalar C>
inline void cum_propagate_nan_cx_impl(const C* src, usize b_inner, usize n_slice, usize o_outer,
                                      C* dst) noexcept {
    using R = RealOf<C>;
    const R qnan = Limits<R>::quiet_nan();
    for (usize oc = 0u; oc < o_outer; ++oc) {
        for (usize b = 0u; b < b_inner; ++b) {
            const usize base = oc * b_inner * n_slice + b;
            bool seen_nan = false;
            C fill{qnan, qnan};
            for (usize k = 0u; k < n_slice; ++k) {
                const C z = src[base + k * b_inner];
                if (!seen_nan && cx_is_nan(z)) {
                    seen_nan = true;
                    fill = z;
                }
                if (seen_nan) dst[base + k * b_inner] = fill;
            }
        }
    }
}

template <RealScalar R>
inline void mask_binary_includenan_impl(const R* a, ArrayRef<usize> dims_a,
                                        const R* b, ArrayRef<usize> dims_b,
                                        R* dst, ArrayRef<usize> out_dims) noexcept {
    const usize nd = out_dims.size();
    if (nd == 0u || dst == nullptr) return;
    usize total = 1u;
    for (usize d = 0u; d < nd; ++d) {
        total *= out_dims[d];
    }
    if (total == 0u) return;

    usize sa[32]{};
    usize sb[32]{};
    const usize capped_nd = nd <= 32u ? nd : 32u;
    usize stride_a = 1u;
    usize stride_b = 1u;
    for (usize d = 0u; d < capped_nd; ++d) {
        const usize da = (d < dims_a.size()) ? dims_a[d] : 1u;
        const usize db = (d < dims_b.size()) ? dims_b[d] : 1u;
        sa[d] = (da > 1u) ? stride_a : 0u;
        sb[d] = (db > 1u) ? stride_b : 0u;
        stride_a *= da;
        stride_b *= db;
    }

    const R qnan = Limits<R>::quiet_nan();
    for (usize lin = 0u; lin < total; ++lin) {
        usize rem = lin;
        usize off_a = 0u;
        usize off_b = 0u;
        for (usize d = 0u; d < capped_nd; ++d) {
            const usize osz = out_dims[d];
            const usize coord = (osz > 0u) ? (rem % osz) : 0u;
            rem = (osz > 0u) ? (rem / osz) : 0u;
            off_a += coord * sa[d];
            off_b += coord * sb[d];
        }
        const bool nan_a = (a != nullptr) && keel::is_nan(a[off_a]);
        const bool nan_b = (b != nullptr) && keel::is_nan(b[off_b]);
        if (nan_a || nan_b) dst[lin] = qnan;
    }
}

} // namespace

template <ComplexScalar C>
void cmp_complex_vv(CmpOp op, const C* a, usize stride_a,
                    const C* b, usize stride_b, u8* out, usize n) noexcept {
    if (n == 0u || a == nullptr || b == nullptr || out == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        out[i] = cmp_one_cx(op, a[i * stride_a], b[i * stride_b]) ? u8{1u} : u8{0u};
    }
}

template void cmp_complex_vv<c32>(CmpOp, const c32*, usize, const c32*, usize, u8*, usize) noexcept;
template void cmp_complex_vv<c64>(CmpOp, const c64*, usize, const c64*, usize, u8*, usize) noexcept;

void logical_not_u8(const u8* src, u8* dst, usize n) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        dst[i] = (src[i] != u8{0u}) ? u8{0u} : u8{1u};
    }
}

bool logical_not_f64(const f64* src, u8* dst, usize n) noexcept {
    if (n == 0u) return true;
    if (src == nullptr || dst == nullptr) return false;
    for (usize i = 0u; i < n; ++i) {
        const f64 v = src[i];
        if (keel::is_nan(v)) return false;
        dst[i] = (v == 0.0) ? u8{1u} : u8{0u};
    }
    return true;
}

bool logical_not_c64(const c64* src, u8* dst, usize n) noexcept {
    if (n == 0u) return true;
    if (src == nullptr || dst == nullptr) return false;
    for (usize i = 0u; i < n; ++i) {
        const c64 z = src[i];
        if (cx_is_nan(z)) return false;
        dst[i] = (z.re == 0.0 && z.im == 0.0) ? u8{1u} : u8{0u};
    }
    return true;
}

bool logical_not_c32(const c32* src, u8* dst, usize n) noexcept {
    if (n == 0u) return true;
    if (src == nullptr || dst == nullptr) return false;
    for (usize i = 0u; i < n; ++i) {
        const c32 z = src[i];
        if (cx_is_nan(z)) return false;
        dst[i] = (z.re == 0.0f && z.im == 0.0f) ? u8{1u} : u8{0u};
    }
    return true;
}

bool logical_truth_c64(const c64* src, u8* dst, usize n) noexcept {
    if (n == 0u) return true;
    if (src == nullptr || dst == nullptr) return false;
    for (usize i = 0u; i < n; ++i) {
        const c64 z = src[i];
        if (cx_is_nan(z)) return false;
        dst[i] = (z.re != 0.0 || z.im != 0.0) ? u8{1u} : u8{0u};
    }
    return true;
}

bool logical_truth_c32(const c32* src, u8* dst, usize n) noexcept {
    if (n == 0u) return true;
    if (src == nullptr || dst == nullptr) return false;
    for (usize i = 0u; i < n; ++i) {
        const c32 z = src[i];
        if (cx_is_nan(z)) return false;
        dst[i] = (z.re != 0.0f || z.im != 0.0f) ? u8{1u} : u8{0u};
    }
    return true;
}

void logical_binary_u8(LogicalBinOp op, const u8* a, usize stride_a,
                       const u8* b, usize stride_b, u8* dst, usize n) noexcept {
    if (n == 0u || a == nullptr || b == nullptr || dst == nullptr) return;
    switch (op) {
        case LogicalBinOp::And:
            for (usize i = 0u; i < n; ++i) {
                dst[i] = (a[i * stride_a] != u8{0u} && b[i * stride_b] != u8{0u}) ? u8{1u} : u8{0u};
            }
            break;
        case LogicalBinOp::Or:
            for (usize i = 0u; i < n; ++i) {
                dst[i] = (a[i * stride_a] != u8{0u} || b[i * stride_b] != u8{0u}) ? u8{1u} : u8{0u};
            }
            break;
        case LogicalBinOp::Xor:
            for (usize i = 0u; i < n; ++i) {
                const bool ax = (a[i * stride_a] != u8{0u});
                const bool bx = (b[i * stride_b] != u8{0u});
                dst[i] = (ax != bx) ? u8{1u} : u8{0u};
            }
            break;
    }
}

bool any_pow_complex_f64(const f64* a, usize stride_a,
                         const f64* b, usize stride_b, usize n) noexcept {
    if (n == 0u || a == nullptr || b == nullptr) return false;
    for (usize i = 0u; i < n; ++i) {
        const f64 base = a[i * stride_a];
        if (base < 0.0) {
            const f64 exp_v = b[i * stride_b];
            if (exp_v != keel::floor(exp_v)) return true;
        }
    }
    return false;
}

void frexp_f64(const f64* src, f64* mant, f64* exp_f64, usize n) noexcept {
    if (n == 0u || src == nullptr || mant == nullptr || exp_f64 == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        const f64 v = src[i];
        i32 ei = 0;
        mant[i] = keel::is_finite(v) ? keel::frexp(v, &ei) : v;
        exp_f64[i] = as<f64>(ei);
    }
}

void frexp_f32(const f32* src, f32* mant, f64* exp_f64, usize n) noexcept {
    if (n == 0u || src == nullptr || mant == nullptr || exp_f64 == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        const f32 v = src[i];
        i32 ei = 0;
        mant[i] = keel::is_finite(v) ? keel::frexp(v, &ei) : v;
        exp_f64[i] = as<f64>(ei);
    }
}

void frexp_c64(const c64* src, c64* mant, f64* exp_f64, usize n) noexcept {
    if (n == 0u || src == nullptr || mant == nullptr || exp_f64 == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        const c64 z = src[i];
        const f64 m = keel::max(keel::abs(z.re), keel::abs(z.im));
        if (!keel::is_finite(m)) {
            mant[i] = z;
            exp_f64[i] = 0.0;
        } else if (m == 0.0) {
            mant[i] = z;
            exp_f64[i] = 0.0;
        } else {
            i32 ei = 0;
            keel::discard(keel::frexp(m, &ei));
            mant[i] = c64(keel::ldexp(z.re, -ei), keel::ldexp(z.im, -ei));
            exp_f64[i] = as<f64>(ei);
        }
    }
}

void frexp_c32(const c32* src, c32* mant, f64* exp_f64, usize n) noexcept {
    if (n == 0u || src == nullptr || mant == nullptr || exp_f64 == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        const c32 z = src[i];
        const f32 m = keel::max(keel::abs(z.re), keel::abs(z.im));
        if (!keel::is_finite(m)) {
            mant[i] = z;
            exp_f64[i] = 0.0;
        } else if (m == 0.0f) {
            mant[i] = z;
            exp_f64[i] = 0.0;
        } else {
            i32 ei = 0;
            keel::discard(keel::frexp(m, &ei));
            mant[i] = c32(keel::ldexp(z.re, -ei), keel::ldexp(z.im, -ei));
            exp_f64[i] = as<f64>(ei);
        }
    }
}

void subplus_f64(const f64* src, f64* dst, usize n) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        const f64 v = src[i];
        dst[i] = keel::is_nan(v) ? v : keel::max(v, 0.0);
    }
}

void atan2_zero_num_f64(const f64* src, f64* dst, usize n) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        dst[i] = keel::atan2(0.0, src[i]);
    }
}

void atan2_zero_num_f32(const f32* src, f32* dst, usize n) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        dst[i] = keel::atan2(0.0f, src[i]);
    }
}

void pack_complex_f64_to_c32(const f64* re, usize stride_re,
                             const f64* im, usize stride_im, c32* dst, usize n) noexcept {
    if (n == 0u || re == nullptr || im == nullptr || dst == nullptr) return;
    for (usize i = 0u; i < n; ++i) {
        dst[i] = c32(as<f32>(re[i * stride_re]), as<f32>(im[i * stride_im]));
    }
}

void unwrap_1d_f64(f64* data, usize n, f64 tol) noexcept {
    if (n <= 1u || data == nullptr) return;
    f64 dp_corr = 0.0;
    f64 prev = data[0];
    for (usize i = 1u; i < n; ++i) {
        const f64 cur = data[i];
        const f64 d = cur - prev;
        prev = cur;
        if (d > tol) {
            const f64 jumps = keel::floor((d + tol) / kTau);
            dp_corr -= jumps * kTau;
        } else if (d < -tol) {
            const f64 jumps = keel::floor((-d + tol) / kTau);
            dp_corr += jumps * kTau;
        }
        data[i] = cur + dp_corr;
    }
}

void unwrap_bno_f64(f64* data, usize B, usize N, usize O, f64 tol) noexcept {
    if (data == nullptr || B == 0u || N <= 1u || O == 0u) return;
    if (B == 1u && O == 1u) {
        unwrap_1d_f64(data, N, tol);
        return;
    }
    for (usize o = 0u; o < O; ++o) {
        for (usize b = 0u; b < B; ++b) {
            f64* fiber = data + o * B * N + b;
            f64 dp_corr = 0.0;
            f64 prev = fiber[0];
            for (usize i = 1u; i < N; ++i) {
                const usize idx = i * B;
                const f64 cur = fiber[idx];
                const f64 d = cur - prev;
                prev = cur;
                if (d > tol) {
                    const f64 jumps = keel::floor((d + tol) / kTau);
                    dp_corr -= jumps * kTau;
                } else if (d < -tol) {
                    const f64 jumps = keel::floor((-d + tol) / kTau);
                    dp_corr += jumps * kTau;
                }
                fiber[idx] = cur + dp_corr;
            }
        }
    }
}

f64 prod_f64(const f64* in, usize n) noexcept {
    f64 acc = 1.0;
    if (in == nullptr) return acc;
    for (usize i = 0u; i < n; ++i) acc *= in[i];
    return acc;
}

c64 sum_c64(const c64* in, usize n) noexcept {
    c64 acc(0.0, 0.0);
    if (in == nullptr) return acc;
    for (usize i = 0u; i < n; ++i) acc += in[i];
    return acc;
}

c64 prod_c64(const c64* in, usize n) noexcept {
    c64 acc(1.0, 0.0);
    if (in == nullptr) return acc;
    for (usize i = 0u; i < n; ++i) acc *= in[i];
    return acc;
}

void ndgrid_nd_f64(ArrayRef<ArrayRef<f64>> axes, ArrayRef<f64*> outs) noexcept {
    const usize d_count = axes.size();
    if (d_count == 0u || outs.empty()) return;
    ArenaTemp scratch = get_scratch();
    Array<usize> strides(d_count, usize{1u}, scratch.allocator());
    usize total = 1u;
    for (usize k = 0u; k < d_count; ++k) {
        strides[k] = total;
        total *= axes[k].size();
    }
    const usize out_count = keel::min(outs.size(), d_count);
    for (usize m = 0u; m < out_count; ++m) {
        f64* dst = outs[m];
        if (dst == nullptr || total == 0u) continue;
        const usize len_m = axes[m].size();
        const usize stride_m = strides[m];
        const f64* ax = axes[m].data();
        for (usize lin = 0u; lin < total; ++lin) {
            const usize coord = (lin / stride_m) % len_m;
            dst[lin] = ax[coord];
        }
    }
}

bool cplxpair_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                      f64 tol, c64* dst, Allocator* scratch_alloc) noexcept {
    if (b_inner == 0u || n_slice == 0u || o_outer == 0u) return true;
    if (src == nullptr || dst == nullptr) return false;
    ArenaTemp scratch = get_scratch(scratch_alloc);
    for (usize oc = 0u; oc < o_outer; ++oc) {
        for (usize b = 0u; b < b_inner; ++b) {
            const usize base = oc * b_inner * n_slice + b;
            if (!cplxpair_slice_c(src + base, b_inner, n_slice, tol, dst + base, scratch.allocator())) {
                return false;
            }
        }
    }
    return true;
}

void cum_propagate_nan_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                               f64* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;
    const f64 qnan = Limits<f64>::quiet_nan();
    for (usize oc = 0u; oc < o_outer; ++oc) {
        for (usize b = 0u; b < b_inner; ++b) {
            const usize base = oc * b_inner * n_slice + b;
            bool seen_nan = false;
            for (usize k = 0u; k < n_slice; ++k) {
                if (!seen_nan && keel::is_nan(src[base + k * b_inner])) {
                    seen_nan = true;
                }
                if (seen_nan) dst[base + k * b_inner] = qnan;
            }
        }
    }
}

void cum_propagate_nan_bno_c32(const c32* src, usize b_inner, usize n_slice, usize o_outer,
                               c32* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;
    cum_propagate_nan_cx_impl(src, b_inner, n_slice, o_outer, dst);
}

void cum_propagate_nan_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                               c64* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;
    cum_propagate_nan_cx_impl(src, b_inner, n_slice, o_outer, dst);
}

void cum_extrema_indices_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                                 bool is_max, bool reverse, bool include_nan,
                                 f64* out_idx_1based) noexcept {
    if (src == nullptr || out_idx_1based == nullptr ||
        b_inner == 0u || n_slice == 0u || o_outer == 0u) {
        return;
    }
    for (usize oc = 0u; oc < o_outer; ++oc) {
        for (usize b = 0u; b < b_inner; ++b) {
            const usize base = oc * b_inner * n_slice + b;
            f64 best = 0.0;
            f64 best_idx = 1.0;
            bool seen_non_nan = false;
            bool seen_nan = false;
            for (usize step = 0u; step < n_slice; ++step) {
                const usize k = reverse ? (n_slice - 1u - step) : step;
                const f64 pos1 = index_0_to_1_f64(k);
                const f64 v = src[base + k * b_inner];
                const bool v_nan = keel::is_nan(v);
                if (step == 0u) {
                    best = v;
                    best_idx = pos1;
                    seen_non_nan = !v_nan;
                    seen_nan = v_nan;
                } else if (include_nan) {
                    if (!seen_nan) {
                        if (v_nan) {
                            seen_nan = true;
                            best_idx = pos1;
                        } else if (is_max ? (v > best) : (v < best)) {
                            best = v;
                            best_idx = pos1;
                        }
                    }
                } else if (!v_nan && (!seen_non_nan || (is_max ? (v > best) : (v < best)))) {
                    best = v;
                    best_idx = pos1;
                    seen_non_nan = true;
                }
                out_idx_1based[base + k * b_inner] = best_idx;
            }
        }
    }
}

void cum_extrema_indices_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                                 bool is_max, bool reverse, bool include_nan,
                                 f64* out_idx_1based) noexcept {
    if (src == nullptr || out_idx_1based == nullptr ||
        b_inner == 0u || n_slice == 0u || o_outer == 0u) {
        return;
    }
    auto is_better = [is_max](c64 cand, c64 best) noexcept {
        return is_max ? cx_mag_angle_less(best, cand) : cx_mag_angle_less(cand, best);
    };
    for (usize oc = 0u; oc < o_outer; ++oc) {
        for (usize b = 0u; b < b_inner; ++b) {
            const usize base = oc * b_inner * n_slice + b;
            c64 best{};
            f64 best_idx = 1.0;
            bool seen_non_nan = false;
            bool seen_nan = false;
            for (usize step = 0u; step < n_slice; ++step) {
                const usize k = reverse ? (n_slice - 1u - step) : step;
                const f64 pos1 = index_0_to_1_f64(k);
                const c64 z = src[base + k * b_inner];
                const bool z_nan = cx_is_nan(z);
                if (step == 0u) {
                    best = z;
                    best_idx = pos1;
                    seen_non_nan = !z_nan;
                    seen_nan = z_nan;
                } else if (include_nan) {
                    if (!seen_nan) {
                        if (z_nan) {
                            seen_nan = true;
                            best_idx = pos1;
                        } else if (is_better(z, best)) {
                            best = z;
                            best_idx = pos1;
                        }
                    }
                } else if (!z_nan && (!seen_non_nan || is_better(z, best))) {
                    best = z;
                    best_idx = pos1;
                    seen_non_nan = true;
                }
                out_idx_1based[base + k * b_inner] = best_idx;
            }
        }
    }
}

void remap_linear_minmax_index_f64(f64* idx_1based, usize total,
                                   ArrayRef<usize> non_listed_dims, ArrayRef<usize> non_listed_strides,
                                   ArrayRef<usize> listed_dims, ArrayRef<usize> listed_strides) noexcept {
    if (idx_1based == nullptr || total == 0u) return;
    const usize n_non = non_listed_dims.size();
    const usize n_list = listed_dims.size();
    for (usize q = 0u; q < total; ++q) {
        const f64 v = idx_1based[q];
        if (!keel::is_finite(v) || v < 1.0) continue;
        const usize k = as<usize>(v) - 1u;
        usize rem_q = q;
        usize base_off = 0u;
        for (usize i = 0u; i < n_non; ++i) {
            const usize dsz = non_listed_dims[i];
            const usize coord = (dsz > 0u) ? (rem_q % dsz) : 0u;
            rem_q = (dsz > 0u) ? (rem_q / dsz) : 0u;
            base_off += coord * non_listed_strides[i];
        }
        usize rem_k = k;
        usize red_off = 0u;
        for (usize i = 0u; i < n_list; ++i) {
            const usize dsz = listed_dims[i];
            const usize coord = (dsz > 0u) ? (rem_k % dsz) : 0u;
            rem_k = (dsz > 0u) ? (rem_k / dsz) : 0u;
            red_off += coord * listed_strides[i];
        }
        idx_1based[q] = index_0_to_1_f64(base_off + red_off);
    }
}

void mask_binary_includenan_f64(const f64* a, ArrayRef<usize> dims_a,
                                const f64* b, ArrayRef<usize> dims_b,
                                f64* dst, ArrayRef<usize> out_dims) noexcept {
    mask_binary_includenan_impl<f64>(a, dims_a, b, dims_b, dst, out_dims);
}

void mask_binary_includenan_f32(const f32* a, ArrayRef<usize> dims_a,
                                const f32* b, ArrayRef<usize> dims_b,
                                f32* dst, ArrayRef<usize> out_dims) noexcept {
    mask_binary_includenan_impl<f32>(a, dims_a, b, dims_b, dst, out_dims);
}

} // namespace keel::vmath
