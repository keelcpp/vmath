#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_complex_highway.cpp"
#include <hwy/foreach_target.h>
#include "vmath_simd_kernels.h"

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// ── Shared Interleaved Complex Vector Building Blocks ────────────────────────

template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexDivVec(D d, V ar, V ai, V br, V bi, V& out_re, V& out_im) noexcept {
    const V abs_br = hn::Abs(br);
    const V abs_bi = hn::Abs(bi);
    const auto ge = hn::Ge(abs_br, abs_bi);
    // Smith's overflow-safe complex division
    const V r1 = hn::Div(bi, hn::IfThenElse(ge, br, hn::Set(d, as<hn::TFromD<D>>(1))));
    const V d1 = hn::MulAdd(bi, r1, br);
    const V re1 = hn::Div(hn::MulAdd(ai, r1, ar), d1);
    const V im1 = hn::Div(hn::NegMulAdd(ar, r1, ai), d1);

    const V r2 = hn::Div(br, hn::IfThenElse(ge, hn::Set(d, as<hn::TFromD<D>>(1)), bi));
    const V d2 = hn::MulAdd(br, r2, bi);
    const V re2 = hn::Div(hn::MulAdd(ar, r2, ai), d2);
    const V im2 = hn::Div(hn::MulSub(ai, r2, ar), d2);

    out_re = hn::IfThenElse(ge, re1, re2);
    out_im = hn::IfThenElse(ge, im1, im2);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexSqrtVec(D d, V vr, V vi, V& out_re, V& out_im) noexcept {
    using T = hn::TFromD<D>;
    const V zero = hn::Zero(d);
    const V one = hn::Set(d, as<T>(1));
    const V half = hn::Set(d, as<T>(0.5));
    const V ax = hn::Abs(vr);
    const V ay = hn::Abs(vi);
    const auto is_zero = hn::And(hn::Eq(ax, zero), hn::Eq(ay, zero));
    const V m = hn::Max(ax, ay);
    const V mn = hn::Min(ax, ay);
    const V safe_m = hn::IfThenElse(is_zero, one, m);
    const V r = hn::Div(mn, safe_m);
    const V h = hn::Sqrt(hn::MulAdd(r, r, one));
    const V term = hn::IfThenElse(hn::Ge(ax, ay), one, r);
    const V w = hn::Mul(hn::Sqrt(m), hn::Sqrt(hn::Mul(half, hn::Add(term, h))));
    const V safe_2w = hn::IfThenElse(is_zero, one, hn::Add(w, w));
    const auto ge_zero = hn::Ge(vr, zero);
    const V re_nz = hn::IfThenElse(ge_zero, w, hn::Div(ay, safe_2w));
    const V im_nz = hn::IfThenElse(ge_zero, hn::Div(vi, safe_2w), hn::CopySign(w, vi));
    out_re = hn::IfThenZeroElse(is_zero, re_nz);
    out_im = hn::IfThenElse(is_zero, vi, im_nz);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexLogVec(D d, V vr, V vi, V& out_re, V& out_im) noexcept {
    out_re = SafeLogVec(d, hn::Hypot(d, vr, vi), [](auto td, auto tv) { return hn::Log(td, tv); });
    out_im = hn::Atan2(d, vi, vr);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexLog1pVec(D d, V vr, V vi, V& out_re, V& out_im) noexcept {
    using T = hn::TFromD<D>;
    const V one = hn::Set(d, as<T>(1));
    const V half = hn::Set(d, as<T>(0.5));
    const V two = hn::Set(d, as<T>(2));
    const V up1 = hn::Add(one, vr);
    const auto small = hn::And(hn::Lt(hn::Abs(vr), half), hn::Lt(hn::Abs(vi), half));
    const V arg_small = hn::MulAdd(two, vr, hn::MulAdd(vr, vr, hn::Mul(vi, vi)));
    const V re_small = hn::Mul(half, SafeLog1pVec(d, arg_small));
    const V re_gen = SafeLogVec(d, hn::Hypot(d, up1, vi), [](auto td, auto tv) { return hn::Log(td, tv); });
    out_re = hn::IfThenElse(small, re_small, re_gen);
    out_im = hn::Atan2(d, vi, up1);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexExpVec(D d, V vr, V vi, V& out_re, V& out_im) noexcept {
    const V zero = hn::Zero(d);
    const V er = SafeExpVec(d, vr);
    V si;
    V ci;
    EvalSinCosBlock(d, vi, si, ci);
    out_re = hn::Mul(er, ci);
    out_im = hn::IfThenZeroElse(hn::Eq(vi, zero), hn::Mul(er, si));
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexTanhVec(D d, V vr, V vi, V& out_re, V& out_im) noexcept {
    using T = hn::TFromD<D>;
    constexpr T kLarge = IsSame<T, f32> ? as<T>(12) : as<T>(22);
    const V zero = hn::Zero(d);
    const V one = hn::Set(d, as<T>(1));
    const V lim = hn::Set(d, kLarge);
    const auto is_large = hn::Gt(hn::Abs(vr), lim);
    const V vr_c = hn::Min(hn::Max(vr, hn::Neg(lim)), lim);
    const V two_re = hn::Add(vr_c, vr_c);
    const V two_im = hn::Add(vi, vi);
    V sin2y;
    V cos2y;
    EvalSinCosBlock(d, two_im, sin2y, cos2y);
    const V sh2x = SafeSinhVec(d, two_re);
    const V ch2x = SafeCoshVec(d, two_re);
    const V denom = hn::Add(ch2x, cos2y);
    out_re = hn::IfThenElse(is_large, hn::CopySign(one, vr), hn::Div(sh2x, denom));
    out_im = hn::IfThenElse(is_large, hn::CopySign(zero, sin2y), hn::Div(sin2y, denom));
}

// Cancellation-free asinh(s) via log1p(s + s^2 / (sqrt(s^2 + 1) + 1)) with signbit symmetry.
template <class D, class V = hn::VFromD<D>>
HWY_INLINE void ComplexAsinhVec(D d, V vr, V vi, V& out_re, V& out_im) noexcept {
    using T = hn::TFromD<D>;
    const hn::RebindToSigned<D> di;
    const V one = hn::Set(d, as<T>(1));
    const auto neg_re = hn::RebindMask(d, hn::Lt(hn::BitCast(di, vr), hn::Zero(di)));
    const V sr = hn::IfThenElse(neg_re, hn::Neg(vr), vr);
    const V si = hn::IfThenElse(neg_re, hn::Neg(vi), vi);

    const V s2_re = hn::Sub(hn::Mul(sr, sr), hn::Mul(si, si));
    const V s2_im = hn::Mul(hn::Set(d, as<T>(2)), hn::Mul(sr, si));
    V rt_re;
    V rt_im;
    ComplexSqrtVec(d, hn::Add(s2_re, one), s2_im, rt_re, rt_im);

    V q_re;
    V q_im;
    ComplexDivVec(d, s2_re, s2_im, hn::Add(rt_re, one), rt_im, q_re, q_im);

    V w_re;
    V w_im;
    ComplexLog1pVec(d, hn::Add(sr, q_re), hn::Add(si, q_im), w_re, w_im);
    out_re = hn::IfThenElse(neg_re, hn::Neg(w_re), w_re);
    out_im = hn::IfThenElse(neg_re, hn::Neg(w_im), w_im);
}

// ── Batch Interleaved Loop Driver ────────────────────────────────────────────

template <ComplexScalar C, class FastCondFn, class VecPairFn, class ScalarFn>
HWY_INLINE void ComplexUnaryLoop(
    const C* in, C* out, usize n, FastCondFn cond_fn, VecPairFn vec_fn, ScalarFn scalar_fn) noexcept {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        if (HWY_LIKELY(cond_fn(d, vr, vi))) {
            hn::VFromD<decltype(d)> out_re;
            hn::VFromD<decltype(d)> out_im;
            vec_fn(d, vr, vi, out_re, out_im);
            hn::StoreInterleaved2(out_re, out_im, d, dst + 2 * i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = scalar_fn(in[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = scalar_fn(in[i]);
    }
}

// ── 1. Complex Trig & Hyperbolic ─────────────────────────────────────────────

template <ComplexScalar C>
void ComplexSinImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            hn::VFromD<decltype(d)> sr;
            hn::VFromD<decltype(d)> cr;
            EvalSinCosBlock(d, vr, sr, cr);
            ore = hn::Mul(sr, SafeCoshVec(d, vi));
            oim = hn::Mul(cr, SafeSinhVec(d, vi));
        },
        [](C z) { return detail::csin_scalar(z); });
}

template <ComplexScalar C>
void ComplexCosImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            hn::VFromD<decltype(d)> sr;
            hn::VFromD<decltype(d)> cr;
            EvalSinCosBlock(d, vr, sr, cr);
            ore = hn::Mul(cr, SafeCoshVec(d, vi));
            oim = hn::Neg(hn::Mul(sr, SafeSinhVec(d, vi)));
        },
        [](C z) { return detail::ccos_scalar(z); });
}

template <ComplexScalar C>
void ComplexTanImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            hn::VFromD<decltype(d)> th_re;
            hn::VFromD<decltype(d)> th_im;
            ComplexTanhVec(d, hn::Neg(vi), vr, th_re, th_im);
            ore = th_im;
            oim = hn::Neg(th_re);
        },
        [](C z) { return keel::tan(z); });
}

template <ComplexScalar C>
void ComplexSinhImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            hn::VFromD<decltype(d)> si;
            hn::VFromD<decltype(d)> ci;
            EvalSinCosBlock(d, vi, si, ci);
            ore = hn::Mul(SafeSinhVec(d, vr), ci);
            oim = hn::Mul(SafeCoshVec(d, vr), si);
        },
        [](C z) { return detail::csinh_scalar(z); });
}

template <ComplexScalar C>
void ComplexCoshImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            hn::VFromD<decltype(d)> si;
            hn::VFromD<decltype(d)> ci;
            EvalSinCosBlock(d, vi, si, ci);
            ore = hn::Mul(SafeCoshVec(d, vr), ci);
            oim = hn::Mul(SafeSinhVec(d, vr), si);
        },
        [](C z) { return detail::ccosh_scalar(z); });
}

template <ComplexScalar C>
void ComplexTanhImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) { ComplexTanhVec(d, vr, vi, ore, oim); },
        [](C z) { return keel::tanh(z); });
}

// ── 2. Complex Inverse Trig & Inverse Hyperbolic ─────────────────────────────

template <ComplexScalar C>
void ComplexAsinhImpl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    constexpr T kSafeMax = IsSame<T, f32> ? as<T>(1.0e15f) : as<T>(1.0e140);
    ComplexUnaryLoop(
        in, out, n,
        [=](auto d, auto vr, auto vi) {
            const auto lim = hn::Set(d, kSafeMax);
            const auto ok_range = hn::And(hn::Lt(hn::Abs(vr), lim), hn::Lt(hn::Abs(vi), lim));
            if constexpr (IsSame<T, f32>) {
                // Near branch points (0, ±1), defer to f64-promoted keel::asinh(c32) for full precision
                const auto near_bp = hn::And(hn::Lt(hn::Abs(vr), hn::Set(d, 0.05f)),
                                             hn::Lt(hn::Abs(hn::Sub(hn::Abs(vi), hn::Set(d, 1.0f))), hn::Set(d, 0.05f)));
                return hn::AllTrue(d, hn::AndNot(near_bp, ok_range));
            } else {
                return hn::AllTrue(d, ok_range);
            }
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) { ComplexAsinhVec(d, vr, vi, ore, oim); },
        [](C z) { return keel::asinh(z); });
}

template <ComplexScalar C>
void ComplexAsinImpl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    constexpr T kSafeMax = IsSame<T, f32> ? as<T>(1.0e15f) : as<T>(1.0e140);
    ComplexUnaryLoop(
        in, out, n,
        [=](auto d, auto vr, auto vi) {
            const auto lim = hn::Set(d, kSafeMax);
            const auto ok_range = hn::And(hn::Lt(hn::Abs(vr), lim), hn::Lt(hn::Abs(vi), lim));
            if constexpr (IsSame<T, f32>) {
                const auto near_bp = hn::And(hn::Lt(hn::Abs(vi), hn::Set(d, 0.05f)),
                                             hn::Lt(hn::Abs(hn::Sub(hn::Abs(vr), hn::Set(d, 1.0f))), hn::Set(d, 0.05f)));
                return hn::AllTrue(d, hn::AndNot(near_bp, ok_range));
            } else {
                return hn::AllTrue(d, ok_range);
            }
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            hn::VFromD<decltype(d)> w_re;
            hn::VFromD<decltype(d)> w_im;
            ComplexAsinhVec(d, hn::Neg(vi), vr, w_re, w_im);
            ore = w_im;
            oim = hn::Neg(w_re);
        },
        [](C z) { return keel::asin(z); });
}

template <ComplexScalar C>
void ComplexAcosImpl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    constexpr T kSafeMax = IsSame<T, f32> ? as<T>(1.0e15f) : as<T>(1.0e140);
    ComplexUnaryLoop(
        in, out, n,
        [=](auto d, auto vr, auto vi) {
            const auto lim = hn::Set(d, kSafeMax);
            return hn::AllTrue(d, hn::And(hn::Lt(hn::Abs(vr), lim), hn::Lt(hn::Abs(vi), lim)));
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            const auto one = hn::Set(d, as<T>(1));
            hn::VFromD<decltype(d)> u_re;
            hn::VFromD<decltype(d)> u_im;
            hn::VFromD<decltype(d)> v_re;
            hn::VFromD<decltype(d)> v_im;
            ComplexSqrtVec(d, hn::Sub(one, vr), hn::Neg(vi), u_re, u_im);
            ComplexSqrtVec(d, hn::Add(one, vr), vi, v_re, v_im);
            ore = hn::Mul(hn::Set(d, as<T>(2)), hn::Atan2(d, u_re, v_re));
            oim = SafeAsinhVec(d, hn::NegMulAdd(v_im, u_re, hn::Mul(v_re, u_im)));
        },
        [](C z) { return keel::acos(z); });
}

template <ComplexScalar C>
void ComplexAcoshImpl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    constexpr T kSafeMax = IsSame<T, f32> ? as<T>(1.0e30f) : as<T>(1.0e300);
    ComplexUnaryLoop(
        in, out, n,
        [=](auto d, auto vr, auto vi) {
            const auto lim = hn::Set(d, kSafeMax);
            return hn::AllTrue(d, hn::And(hn::Lt(hn::Abs(vr), lim), hn::Lt(hn::Abs(vi), lim)));
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            const auto one = hn::Set(d, as<T>(1));
            const auto half = hn::Set(d, as<T>(0.5));
            const auto two = hn::Set(d, as<T>(2));
            const auto hvi = hn::Mul(vi, half);
            hn::VFromD<decltype(d)> a_re;
            hn::VFromD<decltype(d)> a_im;
            hn::VFromD<decltype(d)> b_re;
            hn::VFromD<decltype(d)> b_im;
            ComplexSqrtVec(d, hn::Mul(hn::Add(vr, one), half), hvi, a_re, a_im);
            ComplexSqrtVec(d, hn::Mul(hn::Sub(vr, one), half), hvi, b_re, b_im);
            hn::VFromD<decltype(d)> l_re;
            hn::VFromD<decltype(d)> l_im;
            ComplexLogVec(d, hn::Add(a_re, b_re), hn::Add(a_im, b_im), l_re, l_im);
            ore = hn::Mul(two, l_re);
            oim = hn::Mul(two, l_im);
        },
        [](C z) { return keel::acosh(z); });
}

template <ComplexScalar C>
void ComplexAtanhImpl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    constexpr T kSafeMax = IsSame<T, f32> ? as<T>(1.0e4f) : as<T>(1.0e140);
    ComplexUnaryLoop(
        in, out, n,
        [=](auto d, auto vr, auto vi) {
            const auto lim = hn::Set(d, kSafeMax);
            const auto not_pole = hn::Or(hn::Ne(hn::Abs(vr), hn::Set(d, as<T>(1))), hn::Ne(vi, hn::Zero(d)));
            const auto in_lim = hn::And(hn::Lt(hn::Abs(vr), lim), hn::Lt(hn::Abs(vi), lim));
            return hn::AllTrue(d, hn::And(not_pole, in_lim));
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            const auto half = hn::Set(d, as<T>(0.5));
            hn::VFromD<decltype(d)> l1_re;
            hn::VFromD<decltype(d)> l1_im;
            hn::VFromD<decltype(d)> l2_re;
            hn::VFromD<decltype(d)> l2_im;
            ComplexLog1pVec(d, vr, vi, l1_re, l1_im);
            ComplexLog1pVec(d, hn::Neg(vr), hn::Neg(vi), l2_re, l2_im);
            ore = hn::Mul(half, hn::Sub(l1_re, l2_re));
            oim = hn::Mul(half, hn::Sub(l1_im, l2_im));
        },
        [](C z) { return keel::atanh(z); });
}

template <ComplexScalar C>
void ComplexAtanImpl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    constexpr T kSafeMax = IsSame<T, f32> ? as<T>(1.0e4f) : as<T>(1.0e140);
    ComplexUnaryLoop(
        in, out, n,
        [=](auto d, auto vr, auto vi) {
            const auto lim = hn::Set(d, kSafeMax);
            const auto not_pole = hn::Or(hn::Ne(hn::Abs(vi), hn::Set(d, as<T>(1))), hn::Ne(vr, hn::Zero(d)));
            const auto in_lim = hn::And(hn::Lt(hn::Abs(vr), lim), hn::Lt(hn::Abs(vi), lim));
            return hn::AllTrue(d, hn::And(not_pole, in_lim));
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            const auto half = hn::Set(d, as<T>(0.5));
            const auto nvi = hn::Neg(vi);
            hn::VFromD<decltype(d)> l1_re;
            hn::VFromD<decltype(d)> l1_im;
            hn::VFromD<decltype(d)> l2_re;
            hn::VFromD<decltype(d)> l2_im;
            ComplexLog1pVec(d, nvi, vr, l1_re, l1_im);
            ComplexLog1pVec(d, vi, hn::Neg(vr), l2_re, l2_im);
            const auto w_re = hn::Mul(half, hn::Sub(l1_re, l2_re));
            const auto w_im = hn::Mul(half, hn::Sub(l1_im, l2_im));
            ore = w_im;
            oim = hn::Neg(w_re);
        },
        [](C z) { return keel::atan(z); });
}

// ── 3. Complex Exp / Log / Sqrt / Pow ────────────────────────────────────────

template <ComplexScalar C>
void ComplexExpImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) { ComplexExpVec(d, vr, vi, ore, oim); },
        [](C z) { return detail::cexp_scalar(z); });
}

template <ComplexScalar C>
void ComplexExp10Impl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            const auto zero = hn::Zero(d);
            const auto er = Exp10Vec(d, vr);
            hn::VFromD<decltype(d)> si;
            hn::VFromD<decltype(d)> ci;
            EvalSinCosBlock(d, hn::Mul(vi, hn::Set(d, ln10<T>)), si, ci);
            ore = hn::Mul(er, ci);
            oim = hn::IfThenZeroElse(hn::Eq(vi, zero), hn::Mul(er, si));
        },
        [](C z) { return detail::cexp10_scalar(z); });
}

template <ComplexScalar C>
void ComplexExpm1Impl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) {
            const auto max_x = hn::Set(d, SimdMathConsts<T>::kExpMax);
            return hn::AllTrue(d, hn::And(hn::Lt(vr, max_x), hn::And(hn::IsFinite(vr), hn::IsFinite(vi))));
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            const auto zero = hn::Zero(d);
            const auto er = SafeExpVec(d, vr);
            const auto em1 = SafeExpm1Vec(d, vr);
            hn::VFromD<decltype(d)> si;
            hn::VFromD<decltype(d)> ci;
            EvalSinCosBlock(d, vi, si, ci);
            keel::unused(ci);
            hn::VFromD<decltype(d)> sh;
            hn::VFromD<decltype(d)> ch;
            EvalSinCosBlock(d, hn::Mul(hn::Set(d, as<T>(0.5)), vi), sh, ch);
            keel::unused(ch);
            // exp(x)*cos(y) - 1 = expm1(x) - 2*exp(x)*sin^2(y/2)
            ore = hn::NegMulAdd(hn::Mul(hn::Set(d, as<T>(2)), er), hn::Mul(sh, sh), em1);
            oim = hn::IfThenElse(hn::Eq(vi, zero), vi, hn::Mul(er, si));
        },
        [](C z) { return detail::cexpm1_scalar(z); });
}

template <ComplexScalar C>
void ComplexLogImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) {
            const auto zero = hn::Zero(d);
            const auto nz = hn::Or(hn::Ne(vr, zero), hn::Ne(vi, zero));
            return hn::AllTrue(d, hn::And(nz, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))));
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) { ComplexLogVec(d, vr, vi, ore, oim); },
        [](C z) { return keel::log(z); });
}

template <ComplexScalar C>
void ComplexLog2Impl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    constexpr T kInvLn2 = as<T>(1) / ln2<T>;
    ComplexUnaryLoop(
        in, out, n,
        [=](auto d, auto vr, auto vi) {
            const auto zero = hn::Zero(d);
            const auto nz = hn::Or(hn::Ne(vr, zero), hn::Ne(vi, zero));
            return hn::AllTrue(d, hn::And(nz, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))));
        },
        [=](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            ore = SafeLogVec(d, hn::Hypot(d, vr, vi), [](auto td, auto tv) { return hn::Log2(td, tv); });
            oim = hn::Mul(hn::Atan2(d, vi, vr), hn::Set(d, kInvLn2));
        },
        [](C z) { return detail::clog2_scalar(z); });
}

template <ComplexScalar C>
void ComplexLog10Impl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    constexpr T kInvLn10 = as<T>(1) / ln10<T>;
    ComplexUnaryLoop(
        in, out, n,
        [=](auto d, auto vr, auto vi) {
            const auto zero = hn::Zero(d);
            const auto nz = hn::Or(hn::Ne(vr, zero), hn::Ne(vi, zero));
            return hn::AllTrue(d, hn::And(nz, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))));
        },
        [=](auto d, auto vr, auto vi, auto& ore, auto& oim) {
            ore = SafeLogVec(d, hn::Hypot(d, vr, vi), [](auto td, auto tv) { return hn::Log10(td, tv); });
            oim = hn::Mul(hn::Atan2(d, vi, vr), hn::Set(d, kInvLn10));
        },
        [](C z) { return keel::log10(z); });
}

template <ComplexScalar C>
void ComplexLog1pImpl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) {
            const auto not_pole = hn::Or(hn::Ne(vr, hn::Set(d, as<T>(-1))), hn::Ne(vi, hn::Zero(d)));
            return hn::AllTrue(d, hn::And(not_pole, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))));
        },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) { ComplexLog1pVec(d, vr, vi, ore, oim); },
        [](C z) { return detail::clog1p_scalar(z); });
}

template <ComplexScalar C>
void ComplexSqrtImpl(const C* in, C* out, usize n) {
    ComplexUnaryLoop(
        in, out, n,
        [](auto d, auto vr, auto vi) { return hn::AllTrue(d, hn::And(hn::IsFinite(vr), hn::IsFinite(vi))); },
        [](auto d, auto vr, auto vi, auto& ore, auto& oim) { ComplexSqrtVec(d, vr, vi, ore, oim); },
        [](C z) { return keel::sqrt(z); });
}

template <ComplexScalar C>
void ComplexPowVVImpl(const C* a, const C* b, C* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* sa = reinterpret_cast<const T*>(a);
    const T* sb = reinterpret_cast<const T*>(b);
    T* dst = reinterpret_cast<T*>(out);
    const auto zero = hn::Zero(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> ar;
        hn::VFromD<decltype(d)> ai;
        hn::VFromD<decltype(d)> br;
        hn::VFromD<decltype(d)> bi;
        hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
        const auto a_nz = hn::Or(hn::Ne(ar, zero), hn::Ne(ai, zero));
        const auto fin = hn::And(hn::And(hn::IsFinite(ar), hn::IsFinite(ai)),
                                 hn::And(hn::IsFinite(br), hn::IsFinite(bi)));
        if (HWY_LIKELY(hn::AllTrue(d, hn::And(a_nz, fin)))) {
            hn::VFromD<decltype(d)> lr;
            hn::VFromD<decltype(d)> li;
            ComplexLogVec(d, ar, ai, lr, li);
            const auto wr = hn::NegMulAdd(bi, li, hn::Mul(br, lr));
            const auto wi = hn::MulAdd(br, li, hn::Mul(bi, lr));
            hn::VFromD<decltype(d)> ore;
            hn::VFromD<decltype(d)> oim;
            ComplexExpVec(d, wr, wi, ore, oim);
            hn::StoreInterleaved2(ore, oim, d, dst + 2 * i);
        } else {
            for (usize j = 0; j < lanes; ++j) {
                out[i + j] = keel::pow(a[i + j], b[i + j]);
            }
        }
    }
    for (; i < n; ++i) {
        out[i] = keel::pow(a[i], b[i]);
    }
}

template <ComplexScalar C>
void ComplexPowVSImpl(const C* a, C b, C* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* sa = reinterpret_cast<const T*>(a);
    T* dst = reinterpret_cast<T*>(out);

    if (b.im == as<T>(0)) {
        if (b.re == as<T>(2)) {
            usize i = 0;
            for (; i + lanes <= n; i += lanes) {
                hn::VFromD<decltype(d)> ar;
                hn::VFromD<decltype(d)> ai;
                hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
                const auto ore = hn::Sub(hn::Mul(ar, ar), hn::Mul(ai, ai));
                const auto oim = hn::Mul(hn::Set(d, as<T>(2)), hn::Mul(ar, ai));
                hn::StoreInterleaved2(ore, oim, d, dst + 2 * i);
            }
            for (; i < n; ++i) out[i] = a[i] * a[i];
            return;
        }
        if (b.re == as<T>(0.5)) {
            ComplexSqrtImpl(a, out, n);
            return;
        }
    }

    if (keel::is_finite(b.re) && keel::is_finite(b.im)) {
        const auto zero = hn::Zero(d);
        const auto br = hn::Set(d, b.re);
        const auto bi = hn::Set(d, b.im);
        usize i = 0;
        for (; i + lanes <= n; i += lanes) {
            hn::VFromD<decltype(d)> ar;
            hn::VFromD<decltype(d)> ai;
            hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
            const auto a_nz = hn::Or(hn::Ne(ar, zero), hn::Ne(ai, zero));
            const auto fin = hn::And(hn::IsFinite(ar), hn::IsFinite(ai));
            if (HWY_LIKELY(hn::AllTrue(d, hn::And(a_nz, fin)))) {
                hn::VFromD<decltype(d)> lr;
                hn::VFromD<decltype(d)> li;
                ComplexLogVec(d, ar, ai, lr, li);
                const auto wr = hn::NegMulAdd(bi, li, hn::Mul(br, lr));
                const auto wi = hn::MulAdd(br, li, hn::Mul(bi, lr));
                hn::VFromD<decltype(d)> ore;
                hn::VFromD<decltype(d)> oim;
                ComplexExpVec(d, wr, wi, ore, oim);
                hn::StoreInterleaved2(ore, oim, d, dst + 2 * i);
            } else {
                for (usize j = 0; j < lanes; ++j) {
                    out[i + j] = keel::pow(a[i + j], b);
                }
            }
        }
        for (; i < n; ++i) out[i] = keel::pow(a[i], b);
        return;
    }

    for (usize i = 0; i < n; ++i) {
        out[i] = keel::pow(a[i], b);
    }
}

template <ComplexScalar C>
void ComplexPowSVImpl(C a, const C* b, C* out, usize n) {
    using T = RealOf<C>;
    if ((a.re != as<T>(0) || a.im != as<T>(0)) && keel::is_finite(a.re) && keel::is_finite(a.im)) {
        const hn::ScalableTag<T> d;
        const usize lanes = hn::Lanes(d);
        const T* sb = reinterpret_cast<const T*>(b);
        T* dst = reinterpret_cast<T*>(out);
        const C la = keel::log(a);
        const auto lr = hn::Set(d, la.re);
        const auto li = hn::Set(d, la.im);
        usize i = 0;
        for (; i + lanes <= n; i += lanes) {
            hn::VFromD<decltype(d)> br;
            hn::VFromD<decltype(d)> bi;
            hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
            if (HWY_LIKELY(hn::AllTrue(d, hn::And(hn::IsFinite(br), hn::IsFinite(bi))))) {
                const auto wr = hn::NegMulAdd(bi, li, hn::Mul(br, lr));
                const auto wi = hn::MulAdd(br, li, hn::Mul(bi, lr));
                hn::VFromD<decltype(d)> ore;
                hn::VFromD<decltype(d)> oim;
                ComplexExpVec(d, wr, wi, ore, oim);
                hn::StoreInterleaved2(ore, oim, d, dst + 2 * i);
            } else {
                for (usize j = 0; j < lanes; ++j) {
                    out[i + j] = keel::pow(a, b[i + j]);
                }
            }
        }
        for (; i < n; ++i) out[i] = keel::pow(a, b[i]);
        return;
    }

    for (usize i = 0; i < n; ++i) {
        out[i] = keel::pow(a, b[i]);
    }
}

// ── 4. Complex Utilities & Polar / Cartesian ─────────────────────────────────

template <ComplexScalar C>
void ComplexRealImpl(const C* in, RealOf<C>* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        keel::unused(vi);
        hn::StoreU(vr, d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = in[i].re;
    }
}

template <ComplexScalar C>
void ComplexImagImpl(const C* in, RealOf<C>* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        keel::unused(vr);
        hn::StoreU(vi, d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = in[i].im;
    }
}

template <ComplexScalar C>
void ComplexConjImpl(const C* in, C* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        hn::StoreInterleaved2(vr, hn::Neg(vi), d, dst + 2 * i);
    }
    for (; i < n; ++i) {
        out[i] = keel::conj(in[i]);
    }
}

template <ComplexScalar C>
void ComplexAbsImpl(const C* in, RealOf<C>* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        hn::StoreU(hn::Hypot(d, vr, vi), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::abs(in[i]);
    }
}

template <ComplexScalar C>
void ComplexArgImpl(const C* in, RealOf<C>* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        hn::StoreU(hn::Atan2(d, vi, vr), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::atan2(in[i].im, in[i].re);
    }
}

template <ComplexScalar C>
bool AllImagZeroImpl(const C* in, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    const auto zero = hn::Zero(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        keel::unused(vr);
        if (!hn::AllTrue(d, hn::Eq(vi, zero))) {
            return false;
        }
    }
    for (; i < n; ++i) {
        if (!(in[i].im == as<T>(0))) {
            return false;
        }
    }
    return true;
}

template <RealScalar T>
void Pol2CartImpl(const T* theta, const T* rho, T* out_x, T* out_y, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vt = hn::LoadU(d, theta + i);
        const auto vr = hn::LoadU(d, rho + i);
        hn::VFromD<decltype(d)> vs;
        hn::VFromD<decltype(d)> vc;
        EvalSinCosBlock(d, vt, vs, vc);
        hn::StoreU(hn::Mul(vr, vc), d, out_x + i);
        hn::StoreU(hn::Mul(vr, vs), d, out_y + i);
    }
    for (; i < n; ++i) {
        T s = as<T>(0);
        T c = as<T>(0);
        keel::sincos(theta[i], s, c);
        out_x[i] = rho[i] * c;
        out_y[i] = rho[i] * s;
    }
}

template <RealScalar T>
void Cart2PolImpl(const T* x, const T* y, T* out_theta, T* out_rho, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vx = hn::LoadU(d, x + i);
        const auto vy = hn::LoadU(d, y + i);
        hn::StoreU(hn::Atan2(d, vy, vx), d, out_theta + i);
        hn::StoreU(hn::Hypot(d, vx, vy), d, out_rho + i);
    }
    for (; i < n; ++i) {
        out_theta[i] = keel::atan2(y[i], x[i]);
        out_rho[i] = keel::hypot(x[i], y[i]);
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

namespace {

template <typename C>
inline void dispatch_complex_unary(
    const C* in, C* out, usize n, usize thr, void (*kernel)(const C*, C*, usize), u32 max_w = 0u) noexcept {
    detail::parallel_run(n, thr, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    }, max_w);
}

} // namespace

template <ComplexScalar C>
void sin(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexSinTable, ComplexSinImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexSinTable));
}

template <ComplexScalar C>
void cos(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexCosTable, ComplexCosImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexCosTable));
}

template <ComplexScalar C>
void tan(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexTanTable, ComplexTanImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexTanTable));
}

template <ComplexScalar C>
void asin(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexAsinTable, ComplexAsinImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexAsinTable));
}

template <ComplexScalar C>
void acos(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexAcosTable, ComplexAcosImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexAcosTable));
}

template <ComplexScalar C>
void atan(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexAtanTable, ComplexAtanImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexAtanTable));
}

template <ComplexScalar C>
void sinh(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexSinhTable, ComplexSinhImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexSinhTable));
}

template <ComplexScalar C>
void cosh(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexCoshTable, ComplexCoshImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexCoshTable));
}

template <ComplexScalar C>
void tanh(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexTanhTable, ComplexTanhImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexTanhTable));
}

template <ComplexScalar C>
void asinh(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexAsinhTable, ComplexAsinhImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexAsinhTable));
}

template <ComplexScalar C>
void acosh(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexAcoshTable, ComplexAcoshImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexAcoshTable));
}

template <ComplexScalar C>
void atanh(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexAtanhTable, ComplexAtanhImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexAtanhTable));
}

template <ComplexScalar C>
void exp(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexExpTable, ComplexExpImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexExpTable));
}

template <ComplexScalar C>
void exp10(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexExp10Table, ComplexExp10Impl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexExp10Table));
}

template <ComplexScalar C>
void expm1(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexExpm1Table, ComplexExpm1Impl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexExpm1Table));
}

template <ComplexScalar C>
void log(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexLogTable, ComplexLogImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexLogTable));
}

template <ComplexScalar C>
void log2(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexLog2Table, ComplexLog2Impl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexLog2Table));
}

template <ComplexScalar C>
void log10(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexLog10Table, ComplexLog10Impl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexLog10Table));
}

template <ComplexScalar C>
void log1p(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexLog1pTable, ComplexLog1pImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexLog1pTable));
}

template <ComplexScalar C>
void sqrt(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexSqrtTable, ComplexSqrtImpl<C>);
    dispatch_complex_unary(in, out, n, detail::kTranscendentalThreshold, HWY_DYNAMIC_POINTER_T(ComplexSqrtTable));
}

template <ComplexScalar C>
void pow(const C* a, const C* b, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexPowVVTable, ComplexPowVVImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ComplexPowVVTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(a + s, b + s, out + s, e - s);
    });
}

template <ComplexScalar C>
void pow_scalar(const C* a, ScalarOf<C> b, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexPowVSTable, ComplexPowVSImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ComplexPowVSTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(a + s, b, out + s, e - s);
    });
}

template <ComplexScalar C>
void scalar_pow(ScalarOf<C> a, const C* b, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexPowSVTable, ComplexPowSVImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ComplexPowSVTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(a, b + s, out + s, e - s);
    });
}

template <ComplexScalar C>
void real(const C* in, RealOf<C>* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexRealTable, ComplexRealImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ComplexRealTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void imag(const C* in, RealOf<C>* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexImagTable, ComplexImagImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ComplexImagTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void conj(const C* in, C* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexConjTable, ComplexConjImpl<C>);
    dispatch_complex_unary(
        in, out, n, detail::kCheapThreshold, HWY_DYNAMIC_POINTER_T(ComplexConjTable), detail::kCheapMaxWorkers);
}

template <ComplexScalar C>
void abs(const C* in, RealOf<C>* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexAbsTable, ComplexAbsImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ComplexAbsTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    });
}

template <ComplexScalar C>
void arg(const C* in, RealOf<C>* out, usize n) noexcept {
    HWY_EXPORT_T(ComplexArgTable, ComplexArgImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(ComplexArgTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    });
}

template <ComplexScalar C>
bool all_imag_zero(const C* in, usize n) noexcept {
    if (n == 0) return true;
    HWY_EXPORT_T(AllImagZeroTable, AllImagZeroImpl<C>);
    return HWY_DYNAMIC_DISPATCH_T(AllImagZeroTable)(in, n);
}

template <RealScalar T>
void pol2cart(const T* theta, const T* rho, T* out_x, T* out_y, usize n) noexcept {
    HWY_EXPORT_T(Pol2CartTable, Pol2CartImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(Pol2CartTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(theta + s, rho + s, out_x + s, out_y + s, e - s);
    });
}

template <RealScalar T>
void cart2pol(const T* x, const T* y, T* out_theta, T* out_rho, usize n) noexcept {
    HWY_EXPORT_T(Cart2PolTable, Cart2PolImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(Cart2PolTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(x + s, y + s, out_theta + s, out_rho + s, e - s);
    });
}

template void sin<c32>(const c32*, c32*, usize) noexcept;
template void sin<c64>(const c64*, c64*, usize) noexcept;
template void cos<c32>(const c32*, c32*, usize) noexcept;
template void cos<c64>(const c64*, c64*, usize) noexcept;
template void tan<c32>(const c32*, c32*, usize) noexcept;
template void tan<c64>(const c64*, c64*, usize) noexcept;
template void asin<c32>(const c32*, c32*, usize) noexcept;
template void asin<c64>(const c64*, c64*, usize) noexcept;
template void acos<c32>(const c32*, c32*, usize) noexcept;
template void acos<c64>(const c64*, c64*, usize) noexcept;
template void atan<c32>(const c32*, c32*, usize) noexcept;
template void atan<c64>(const c64*, c64*, usize) noexcept;

template void sinh<c32>(const c32*, c32*, usize) noexcept;
template void sinh<c64>(const c64*, c64*, usize) noexcept;
template void cosh<c32>(const c32*, c32*, usize) noexcept;
template void cosh<c64>(const c64*, c64*, usize) noexcept;
template void tanh<c32>(const c32*, c32*, usize) noexcept;
template void tanh<c64>(const c64*, c64*, usize) noexcept;
template void asinh<c32>(const c32*, c32*, usize) noexcept;
template void asinh<c64>(const c64*, c64*, usize) noexcept;
template void acosh<c32>(const c32*, c32*, usize) noexcept;
template void acosh<c64>(const c64*, c64*, usize) noexcept;
template void atanh<c32>(const c32*, c32*, usize) noexcept;
template void atanh<c64>(const c64*, c64*, usize) noexcept;

template void exp<c32>(const c32*, c32*, usize) noexcept;
template void exp<c64>(const c64*, c64*, usize) noexcept;
template void exp10<c32>(const c32*, c32*, usize) noexcept;
template void exp10<c64>(const c64*, c64*, usize) noexcept;
template void expm1<c32>(const c32*, c32*, usize) noexcept;
template void expm1<c64>(const c64*, c64*, usize) noexcept;
template void log<c32>(const c32*, c32*, usize) noexcept;
template void log<c64>(const c64*, c64*, usize) noexcept;
template void log2<c32>(const c32*, c32*, usize) noexcept;
template void log2<c64>(const c64*, c64*, usize) noexcept;
template void log10<c32>(const c32*, c32*, usize) noexcept;
template void log10<c64>(const c64*, c64*, usize) noexcept;
template void log1p<c32>(const c32*, c32*, usize) noexcept;
template void log1p<c64>(const c64*, c64*, usize) noexcept;
template void sqrt<c32>(const c32*, c32*, usize) noexcept;
template void sqrt<c64>(const c64*, c64*, usize) noexcept;

template void pow<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void pow<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void pow_scalar<c32>(const c32*, c32, c32*, usize) noexcept;
template void pow_scalar<c64>(const c64*, c64, c64*, usize) noexcept;
template void scalar_pow<c32>(c32, const c32*, c32*, usize) noexcept;
template void scalar_pow<c64>(c64, const c64*, c64*, usize) noexcept;

template void real<c32>(const c32*, f32*, usize) noexcept;
template void real<c64>(const c64*, f64*, usize) noexcept;
template void imag<c32>(const c32*, f32*, usize) noexcept;
template void imag<c64>(const c64*, f64*, usize) noexcept;
template void conj<c32>(const c32*, c32*, usize) noexcept;
template void conj<c64>(const c64*, c64*, usize) noexcept;
template void abs<c32>(const c32*, f32*, usize) noexcept;
template void abs<c64>(const c64*, f64*, usize) noexcept;
template void arg<c32>(const c32*, f32*, usize) noexcept;
template void arg<c64>(const c64*, f64*, usize) noexcept;
template bool all_imag_zero<c32>(const c32*, usize) noexcept;
template bool all_imag_zero<c64>(const c64*, usize) noexcept;
template void pol2cart<f32>(const f32*, const f32*, f32*, f32*, usize) noexcept;
template void pol2cart<f64>(const f64*, const f64*, f64*, f64*, usize) noexcept;
template void cart2pol<f32>(const f32*, const f32*, f32*, f32*, usize) noexcept;
template void cart2pol<f64>(const f64*, const f64*, f64*, f64*, usize) noexcept;

} // namespace keel::vmath

#endif // HWY_ONCE
