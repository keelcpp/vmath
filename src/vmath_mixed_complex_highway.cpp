#include "keel/atomic.h"
#include "keel/core.h"
#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_mixed_complex_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

namespace {

HWY_INLINE c64 read_complex_elem_hwy(const void* p, MixedOperandTag t, usize idx) noexcept {
    switch (t) {
        case MixedOperandTag::Complex: return static_cast<const c64*>(p)[idx];
        case MixedOperandTag::Double:  return c64(static_cast<const f64*>(p)[idx], 0.0);
        case MixedOperandTag::Single:  return c64(as<f64>(static_cast<const f32*>(p)[idx]), 0.0);
    }
    return c64(0.0, 0.0);
}

HWY_INLINE c64 eval_complex_scalar_hwy(BinaryOp op, c64 x, c64 y) noexcept {
    switch (op) {
        case BinaryOp::Add: return x + y;
        case BinaryOp::Sub: return x - y;
        case BinaryOp::Mul: return x * y;
        case BinaryOp::Div: return x / y;
    }
    return c64(0.0, 0.0);
}

template <class D>
HWY_INLINE void complex_div_vec_hwy(D d,
                                    hn::Vec<D> ar, hn::Vec<D> ai,
                                    hn::Vec<D> br, hn::Vec<D> bi,
                                    usize stride_a, usize stride_b,
                                    const void* a_raw, MixedOperandTag ta,
                                    const void* b_raw, MixedOperandTag tb,
                                    usize base_idx,
                                    hn::Vec<D>& orv, hn::Vec<D>& oiv) noexcept {
    const auto abs_br = hn::Abs(br);
    const auto abs_bi = hn::Abs(bi);
    const auto max_b  = hn::Max(abs_br, abs_bi);
    const auto normal_mask = hn::And(hn::Ge(max_b, hn::Set(d, 1e-150)),
                                     hn::Lt(max_b, hn::Set(d, 1e+150)));
    const auto finite_a = hn::And(hn::Lt(hn::Abs(ar), hn::Set(d, 1e+300)),
                                  hn::Lt(hn::Abs(ai), hn::Set(d, 1e+300)));
    if (HWY_LIKELY(hn::AllTrue(d, hn::And(normal_mask, finite_a)))) {
        const auto m_ge  = hn::Ge(abs_br, abs_bi);
        const auto num   = hn::IfThenElse(m_ge, bi, br);
        const auto den   = hn::IfThenElse(m_ge, br, bi);
        const auto ratio = hn::Div(num, den);
        const auto denom = hn::Add(den, hn::Mul(num, ratio));
        const auto nr    = hn::IfThenElse(m_ge,
                                          hn::Add(ar, hn::Mul(ai, ratio)),
                                          hn::Add(hn::Mul(ar, ratio), ai));
        const auto ni    = hn::IfThenElse(m_ge,
                                          hn::Sub(ai, hn::Mul(ar, ratio)),
                                          hn::Sub(hn::Mul(ai, ratio), ar));
        orv = hn::Div(nr, denom);
        oiv = hn::Div(ni, denom);
        return;
    }
    const usize N = hn::Lanes(d);
    HWY_ALIGN f64 tmp_r[HWY_MAX_LANES_D(D)];
    HWY_ALIGN f64 tmp_i[HWY_MAX_LANES_D(D)];
    for (usize k = 0; k < N; ++k) {
        const c64 va = read_complex_elem_hwy(a_raw, ta, stride_a == 0u ? 0u : (base_idx + k));
        const c64 vb = read_complex_elem_hwy(b_raw, tb, stride_b == 0u ? 0u : (base_idx + k));
        const c64 q  = va / vb;
        tmp_r[k] = q.real();
        tmp_i[k] = q.imag();
    }
    orv = hn::Load(d, tmp_r);
    oiv = hn::Load(d, tmp_i);
}

template <MixedOperandTag Tag, bool UnitStride, class D>
HWY_INLINE void load_operand_vec_hwy(D d, const void* ptr, usize i,
                                     hn::Vec<D> s_re, hn::Vec<D> s_im,
                                     hn::Vec<D>& vr, hn::Vec<D>& vi) noexcept {
    if constexpr (!UnitStride) {
        vr = s_re;
        vi = s_im;
    } else if constexpr (Tag == MixedOperandTag::Complex) {
        hn::LoadInterleaved2(d, reinterpret_cast<const f64*>(ptr) + 2u * i, vr, vi);
    } else if constexpr (Tag == MixedOperandTag::Double) {
        vr = hn::LoadU(d, static_cast<const f64*>(ptr) + i);
        vi = hn::Zero(d);
    } else {
        const hn::Rebind<f32, D> df32;
        vr = hn::PromoteTo(d, hn::LoadU(df32, static_cast<const f32*>(ptr) + i));
        vi = hn::Zero(d);
    }
}

template <BinaryOp Op,
          MixedOperandTag TagA, bool UnitA,
          MixedOperandTag TagB, bool UnitB>
bool complex_span_typed_hwy(const void* a, const void* b, c64* out, usize n) noexcept {
    static_assert(sizeof(c64) == 2 * sizeof(f64));
    const hn::ScalableTag<f64> d;
    const usize N = hn::Lanes(d);
    const auto v_zero = hn::Zero(d);
    auto any_im = hn::MaskFalse(d);
    f64* of = reinterpret_cast<f64*>(out);

    hn::Vec<decltype(d)> sa_re = v_zero;
    hn::Vec<decltype(d)> sa_im = v_zero;
    hn::Vec<decltype(d)> sb_re = v_zero;
    hn::Vec<decltype(d)> sb_im = v_zero;
    if constexpr (!UnitA) {
        const c64 sa = read_complex_elem_hwy(a, TagA, 0u);
        sa_re = hn::Set(d, sa.real());
        sa_im = hn::Set(d, sa.imag());
    }
    if constexpr (!UnitB) {
        const c64 sb = read_complex_elem_hwy(b, TagB, 0u);
        sb_re = hn::Set(d, sb.real());
        sb_im = hn::Set(d, sb.imag());
    }

    constexpr bool kAIsReal = (TagA != MixedOperandTag::Complex);
    constexpr bool kBIsReal = (TagB != MixedOperandTag::Complex);

    usize i = 0u;
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> ar;
        hn::Vec<decltype(d)> ai;
        hn::Vec<decltype(d)> br;
        hn::Vec<decltype(d)> bi;
        load_operand_vec_hwy<TagA, UnitA>(d, a, i, sa_re, sa_im, ar, ai);
        load_operand_vec_hwy<TagB, UnitB>(d, b, i, sb_re, sb_im, br, bi);

        hn::Vec<decltype(d)> orv;
        hn::Vec<decltype(d)> oiv;
        if constexpr (Op == BinaryOp::Add) {
            orv = hn::Add(ar, br);
            oiv = kAIsReal ? bi : (kBIsReal ? ai : hn::Add(ai, bi));
        } else if constexpr (Op == BinaryOp::Sub) {
            orv = hn::Sub(ar, br);
            oiv = kAIsReal ? hn::Neg(bi) : (kBIsReal ? ai : hn::Sub(ai, bi));
        } else if constexpr (Op == BinaryOp::Mul) {
            if constexpr (kBIsReal) {
                orv = hn::Mul(ar, br);
                oiv = hn::Mul(ai, br);
            } else if constexpr (kAIsReal) {
                orv = hn::Mul(ar, br);
                oiv = hn::Mul(ar, bi);
            } else {
                // Symmetric Mul+Sub/Add (no FMA) so conj(z) * z yields exact 0.0 imag.
                orv = hn::Sub(hn::Mul(ar, br), hn::Mul(ai, bi));
                oiv = hn::Add(hn::Mul(ar, bi), hn::Mul(ai, br));
            }
        } else {
            if constexpr (kBIsReal) {
                orv = hn::Div(ar, br);
                oiv = hn::Div(ai, br);
            } else {
                complex_div_vec_hwy(d, ar, ai, br, bi,
                                    UnitA ? 1u : 0u, UnitB ? 1u : 0u,
                                    a, TagA, b, TagB, i, orv, oiv);
            }
        }
        any_im = hn::Or(any_im, hn::Not(hn::Eq(oiv, v_zero)));
        hn::StoreInterleaved2(orv, oiv, d, of + 2u * i);
    }
    bool has_imag = !hn::AllFalse(d, any_im);
    for (; i < n; ++i) {
        const c64 va = read_complex_elem_hwy(a, TagA, UnitA ? i : 0u);
        const c64 vb = read_complex_elem_hwy(b, TagB, UnitB ? i : 0u);
        const c64 v  = eval_complex_scalar_hwy(Op, va, vb);
        if (v.imag() != 0.0) has_imag = true;
        out[i] = v;
    }
    return has_imag;
}

template <BinaryOp Op, MixedOperandTag TagA, MixedOperandTag TagB>
bool dispatch_span_stride_hwy(const void* a, usize stride_a,
                              const void* b, usize stride_b,
                              c64* out, usize n) noexcept {
    if (stride_a != 0u && stride_b != 0u)
        return complex_span_typed_hwy<Op, TagA, true, TagB, true>(a, b, out, n);
    if (stride_a != 0u && stride_b == 0u)
        return complex_span_typed_hwy<Op, TagA, true, TagB, false>(a, b, out, n);
    if (stride_a == 0u && stride_b != 0u)
        return complex_span_typed_hwy<Op, TagA, false, TagB, true>(a, b, out, n);
    return complex_span_typed_hwy<Op, TagA, false, TagB, false>(a, b, out, n);
}

template <BinaryOp Op>
bool dispatch_span_types_hwy(const void* a, MixedOperandTag ta, usize stride_a,
                             const void* b, MixedOperandTag tb, usize stride_b,
                             c64* out, usize n) noexcept {
    if (ta == MixedOperandTag::Complex && tb == MixedOperandTag::Complex)
        return dispatch_span_stride_hwy<Op, MixedOperandTag::Complex, MixedOperandTag::Complex>(a, stride_a, b, stride_b, out, n);
    if (ta == MixedOperandTag::Complex && tb == MixedOperandTag::Double)
        return dispatch_span_stride_hwy<Op, MixedOperandTag::Complex, MixedOperandTag::Double>(a, stride_a, b, stride_b, out, n);
    if (ta == MixedOperandTag::Double && tb == MixedOperandTag::Complex)
        return dispatch_span_stride_hwy<Op, MixedOperandTag::Double, MixedOperandTag::Complex>(a, stride_a, b, stride_b, out, n);
    if (ta == MixedOperandTag::Complex && tb == MixedOperandTag::Single)
        return dispatch_span_stride_hwy<Op, MixedOperandTag::Complex, MixedOperandTag::Single>(a, stride_a, b, stride_b, out, n);
    if (ta == MixedOperandTag::Single && tb == MixedOperandTag::Complex)
        return dispatch_span_stride_hwy<Op, MixedOperandTag::Single, MixedOperandTag::Complex>(a, stride_a, b, stride_b, out, n);
    bool has_imag = false;
    for (usize i = 0u; i < n; ++i) {
        const c64 va = read_complex_elem_hwy(a, ta, stride_a == 0u ? 0u : i);
        const c64 vb = read_complex_elem_hwy(b, tb, stride_b == 0u ? 0u : i);
        const c64 v  = eval_complex_scalar_hwy(Op, va, vb);
        if (v.imag() != 0.0) has_imag = true;
        out[i] = v;
    }
    return has_imag;
}

} // namespace

bool MixedComplexSpanKernel(BinaryOp op,
                            const void* a, MixedOperandTag ta, usize stride_a,
                            const void* b, MixedOperandTag tb, usize stride_b,
                            c64* out, usize n) {
    switch (op) {
        case BinaryOp::Add:
            return dispatch_span_types_hwy<BinaryOp::Add>(a, ta, stride_a, b, tb, stride_b, out, n);
        case BinaryOp::Sub:
            return dispatch_span_types_hwy<BinaryOp::Sub>(a, ta, stride_a, b, tb, stride_b, out, n);
        case BinaryOp::Mul:
            return dispatch_span_types_hwy<BinaryOp::Mul>(a, ta, stride_a, b, tb, stride_b, out, n);
        case BinaryOp::Div:
            return dispatch_span_types_hwy<BinaryOp::Div>(a, ta, stride_a, b, tb, stride_b, out, n);
    }
    return false;
}

void RealToF32Kernel(const c64* HWY_RESTRICT x, f32* HWY_RESTRICT out, usize n) {
    static_assert(sizeof(c64) == 2 * sizeof(f64));
    const hn::ScalableTag<f64> d;
    const hn::Rebind<f32, decltype(d)> df32;
    const usize N = hn::Lanes(d);
    const f64* xf = reinterpret_cast<const f64*>(x);
    usize i = 0u;
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> xr;
        hn::Vec<decltype(d)> xi;
        hn::LoadInterleaved2(d, xf + 2u * i, xr, xi);
        (void)xi;
        hn::StoreU(hn::DemoteTo(df32, xr), df32, out + i);
    }
    for (; i < n; ++i) out[i] = as<f32>(x[i].real());
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(MixedComplexSpanKernel);
HWY_EXPORT(RealToF32Kernel);

namespace {

inline const void* advance_complex_ptr_once(const void* p, MixedOperandTag t, usize off) noexcept {
    switch (t) {
        case MixedOperandTag::Complex: return static_cast<const c64*>(p) + off;
        case MixedOperandTag::Double:  return static_cast<const f64*>(p) + off;
        case MixedOperandTag::Single:  return static_cast<const f32*>(p) + off;
    }
    return p;
}

inline constexpr usize kCxElemParallelThreshold = detail::kCheapThreshold / 2u;

} // namespace

bool mixed_complex_span(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize stride_a,
    const void* b, MixedOperandTag tb, usize stride_b,
    c64* out, usize n) noexcept {
    if (n == 0u) return false;
    return HWY_DYNAMIC_DISPATCH(MixedComplexSpanKernel)(op, a, ta, stride_a, b, tb, stride_b, out, n);
}

bool broadcast_mixed_complex_2d(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize ar, usize ac,
    const void* b, MixedOperandTag tb, usize br, usize bc,
    c64* out, usize out_r, usize out_c) noexcept {
    const usize total = out_r * out_c;
    if (total == 0u) return false;
    const bool a_scalar = (ar == 1u && ac == 1u);
    const bool b_scalar = (br == 1u && bc == 1u);
    const bool same_shape = (ar == out_r && ac == out_c && br == out_r && bc == out_c);

    if (same_shape || a_scalar || b_scalar) {
        if (total < kCxElemParallelThreshold) {
            return HWY_DYNAMIC_DISPATCH(MixedComplexSpanKernel)(
                op, a, ta, a_scalar ? 0u : 1u, b, tb, b_scalar ? 0u : 1u, out, total);
        }
        Atomic<u8> any_imag{0u};
        detail::parallel_run(total, kCxElemParallelThreshold,
            [&](usize s, usize e) noexcept {
                const void* a_sub = a_scalar ? a : advance_complex_ptr_once(a, ta, s);
                const void* b_sub = b_scalar ? b : advance_complex_ptr_once(b, tb, s);
                const bool chunk_imag = HWY_DYNAMIC_DISPATCH(MixedComplexSpanKernel)(
                    op, a_sub, ta, a_scalar ? 0u : 1u, b_sub, tb, b_scalar ? 0u : 1u, out + s, e - s);
                if (chunk_imag && any_imag.load(MemoryOrder::Relaxed) == u8{0}) {
                    any_imag.store(u8{1}, MemoryOrder::Relaxed);
                }
            },
            detail::kCheapMaxWorkers);
        return any_imag.load(MemoryOrder::Relaxed) != u8{0};
    }

    auto run_col_range = [&](usize c0, usize c1) noexcept -> bool {
        bool local_imag = false;
        for (usize c = c0; c < c1; ++c) {
            const usize a_col_off = (ac == 1u) ? 0u : (c * ar);
            const usize b_col_off = (bc == 1u) ? 0u : (c * br);
            const void* a_col = advance_complex_ptr_once(a, ta, a_col_off);
            const void* b_col = advance_complex_ptr_once(b, tb, b_col_off);
            const usize st_a = (ar == 1u && out_r > 1u) ? 0u : 1u;
            const usize st_b = (br == 1u && out_r > 1u) ? 0u : 1u;
            if (HWY_DYNAMIC_DISPATCH(MixedComplexSpanKernel)(op, a_col, ta, st_a, b_col, tb, st_b, out + c * out_r, out_r)) {
                local_imag = true;
            }
        }
        return local_imag;
    };

    if (total >= kCxElemParallelThreshold && out_c >= 4u) {
        Atomic<u8> any_imag{0u};
        detail::parallel_run(out_c, usize{2},
            [&](usize c0, usize c1) noexcept {
                if (run_col_range(c0, c1) && any_imag.load(MemoryOrder::Relaxed) == u8{0}) {
                    any_imag.store(u8{1}, MemoryOrder::Relaxed);
                }
            },
            detail::kCheapMaxWorkers);
        return any_imag.load(MemoryOrder::Relaxed) != u8{0};
    }
    return run_col_range(0u, out_c);
}

void real_to_f32(const c64* x, f32* out, usize n) noexcept {
    if (n == 0u) return;
    if (n < kCxElemParallelThreshold) {
        HWY_DYNAMIC_DISPATCH(RealToF32Kernel)(x, out, n);
        return;
    }
    detail::parallel_run(n, kCxElemParallelThreshold,
        [=](usize s, usize e) noexcept {
            HWY_DYNAMIC_DISPATCH(RealToF32Kernel)(x + s, out + s, e - s);
        },
        detail::kCheapMaxWorkers);
}

} // namespace keel::vmath
#endif // HWY_ONCE
