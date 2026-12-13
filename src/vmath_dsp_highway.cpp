#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_dsp_highway.cpp"
#include <hwy/foreach_target.h>
#include "vmath_simd_kernels.h"

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// ============================================================================
// 1. Fast Branchless Audio / DSP Approximations (~16.7 - 19.7 bits accuracy)
// ============================================================================

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V FastSinPolyHalfPiVec(D d, V u) noexcept {
    using T = hn::TFromD<D>;
    const V u2 = hn::Mul(u, u);
    V p = hn::Set(d, as<T>(-0.00018522539324609225));
    p = hn::MulAdd(p, u2, hn::Set(d, as<T>(0.008313191414376381)));
    p = hn::MulAdd(p, u2, hn::Set(d, as<T>(-0.16665676500413837)));
    p = hn::MulAdd(p, u2, hn::Set(d, as<T>(0.9999992370615312)));
    return hn::Mul(u, p);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V FastReduceModTauVec(D d, V x) noexcept {
    using T = hn::TFromD<D>;
    if constexpr (IsSame<T, f32>) {
        const V q = hn::Round(hn::Mul(x, hn::Set(d, 0.15915493667125702f)));
        return hn::NegMulAdd(q, hn::Set(d, 0.0019353071693331003f),
                             hn::NegMulAdd(q, hn::Set(d, 6.28125f), x));
    } else {
        const V q = hn::Round(hn::Mul(x, hn::Set(d, 0.15915494309189535)));
        return hn::NegMulAdd(q, hn::Set(d, 1.0253376606378076e-11),
                             hn::NegMulAdd(q, hn::Set(d, 6.283185307169333), x));
    }
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V FastSinVec(D d, V x) noexcept {
    using T = hn::TFromD<D>;
    const V half_pi = hn::Set(d, pi<T> * as<T>(0.5));
    const V qnan = hn::Set(d, Limits<T>::quiet_nan());
    const V xr = FastReduceModTauVec(d, x);
    const V ax = hn::Abs(xr);
    const V u = hn::CopySign(hn::Sub(half_pi, hn::Abs(hn::Sub(ax, half_pi))), xr);
    const V res = FastSinPolyHalfPiVec(d, u);
    return hn::IfThenElse(hn::IsFinite(x), res, qnan);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V FastCosVec(D d, V x) noexcept {
    using T = hn::TFromD<D>;
    const V half_pi = hn::Set(d, pi<T> * as<T>(0.5));
    const V qnan = hn::Set(d, Limits<T>::quiet_nan());
    const V xr = FastReduceModTauVec(d, x);
    const V u = hn::Sub(half_pi, hn::Abs(xr));
    const V res = FastSinPolyHalfPiVec(d, u);
    return hn::IfThenElse(hn::IsFinite(x), res, qnan);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE void FastSinCosVec(D d, V x, V& out_s, V& out_c) noexcept {
    using T = hn::TFromD<D>;
    const V half_pi = hn::Set(d, pi<T> * as<T>(0.5));
    const V qnan = hn::Set(d, Limits<T>::quiet_nan());
    const auto fin = hn::IsFinite(x);
    const V xr = FastReduceModTauVec(d, x);
    const V ax = hn::Abs(xr);
    const V us = hn::CopySign(hn::Sub(half_pi, hn::Abs(hn::Sub(ax, half_pi))), xr);
    const V uc = hn::Sub(half_pi, ax);
    out_s = hn::IfThenElse(fin, FastSinPolyHalfPiVec(d, us), qnan);
    out_c = hn::IfThenElse(fin, FastSinPolyHalfPiVec(d, uc), qnan);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V FastExp2Vec(D d, V x) noexcept {
    using T = hn::TFromD<D>;
    const hn::RebindToSigned<D> di;
    if constexpr (IsSame<T, f32>) {
        const V xc = hn::Min(hn::Max(x, hn::Set(d, -127.0f)), hn::Set(d, 128.0f));
        const V qf = hn::Floor(xc);
        const V f = hn::Sub(xc, qf);
        V p = hn::Set(d, 0.013697663659301125f);
        p = hn::MulAdd(p, f, hn::Set(d, 0.051927431529981624f));
        p = hn::MulAdd(p, f, hn::Set(d, 0.24128369180887058f));
        p = hn::MulAdd(p, f, hn::Set(d, 0.6930912130018467f));
        p = hn::MulAdd(p, f, hn::Set(d, 1.0f));
        const auto qi = hn::ConvertTo(di, qf);
        const V scale = hn::BitCast(d, hn::ShiftLeft<23>(hn::Add(qi, hn::Set(di, i32{127}))));
        return hn::IfThenElse(hn::IsNaN(x), x, hn::Mul(p, scale));
    } else {
        const V xc = hn::Min(hn::Max(x, hn::Set(d, -1023.0)), hn::Set(d, 1024.0));
        const V qf = hn::Floor(xc);
        const V f = hn::Sub(xc, qf);
        V p = hn::Set(d, 0.013697663659301125);
        p = hn::MulAdd(p, f, hn::Set(d, 0.051927431529981624));
        p = hn::MulAdd(p, f, hn::Set(d, 0.24128369180887058));
        p = hn::MulAdd(p, f, hn::Set(d, 0.6930912130018467));
        p = hn::MulAdd(p, f, hn::Set(d, 1.0));
        const auto qi = hn::ConvertTo(di, qf);
        const V scale = hn::BitCast(d, hn::ShiftLeft<52>(hn::Add(qi, hn::Set(di, i64{1023}))));
        return hn::IfThenElse(hn::IsNaN(x), x, hn::Mul(p, scale));
    }
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V FastLog2Vec(D d, V x) noexcept {
    using T = hn::TFromD<D>;
    const hn::RebindToSigned<D> di;
    const V zero = hn::Zero(d);
    const V one = hn::Set(d, as<T>(1));
    const V neg_inf = hn::Set(d, -Limits<T>::infinity());
    const V qnan = hn::Set(d, Limits<T>::quiet_nan());

    V e;
    V t;
    if constexpr (IsSame<T, f32>) {
        const auto bits = hn::BitCast(di, x);
        const auto exp_bits = hn::And(hn::Sub(bits, hn::Set(di, i32{0x3f3504f3})),
                                      hn::Set(di, as<i32>(0xff800000u)));
        e = hn::ConvertTo(d, hn::ShiftRight<23>(exp_bits));
        t = hn::Sub(hn::BitCast(d, hn::Sub(bits, exp_bits)), one);
    } else {
        const auto bits = hn::BitCast(di, x);
        const auto exp_bits = hn::And(hn::Sub(bits, hn::Set(di, i64{0x3fe6a09e667f3bcdLL})),
                                      hn::Set(di, as<i64>(0xfff0000000000000ULL)));
        const auto ei = hn::ShiftRight<52>(exp_bits);
        const auto magic_i = hn::Set(di, i64{0x4338000000000000LL});
        e = hn::Sub(hn::BitCast(d, hn::Add(ei, magic_i)), hn::Set(d, 6755399441055744.0));
        t = hn::Sub(hn::BitCast(d, hn::Sub(bits, exp_bits)), one);
    }

    V p = hn::Set(d, as<T>(-0.20228926373036127));
    p = hn::MulAdd(p, t, hn::Set(d, as<T>(0.3168981871569371)));
    p = hn::MulAdd(p, t, hn::Set(d, as<T>(-0.36692577095740264)));
    p = hn::MulAdd(p, t, hn::Set(d, as<T>(0.47992557347073744)));
    p = hn::MulAdd(p, t, hn::Set(d, as<T>(-0.7211957523938712)));
    p = hn::MulAdd(p, t, hn::Set(d, as<T>(1.442700440013496)));
    V res = hn::MulAdd(t, p, e);

    res = hn::IfThenElse(hn::Eq(x, zero), neg_inf, res);
    res = hn::IfThenElse(hn::Lt(x, zero), qnan, res);
    res = hn::IfThenElse(hn::And(hn::IsInf(x), hn::Gt(x, zero)), x, res);
    return hn::IfThenElse(hn::IsNaN(x), x, res);
}

template <typename T>
void FastSinImpl(const T* in, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 2 * lanes <= n; i += 2 * lanes) {
        const auto v0 = hn::LoadU(d, in + i);
        const auto v1 = hn::LoadU(d, in + i + lanes);
        hn::StoreU(FastSinVec(d, v0), d, out + i);
        hn::StoreU(FastSinVec(d, v1), d, out + i + lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(FastSinVec(d, hn::LoadU(d, in + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = detail::fast_sin_scalar(in[i]);
    }
}

template <typename T>
void FastCosImpl(const T* in, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 2 * lanes <= n; i += 2 * lanes) {
        const auto v0 = hn::LoadU(d, in + i);
        const auto v1 = hn::LoadU(d, in + i + lanes);
        hn::StoreU(FastCosVec(d, v0), d, out + i);
        hn::StoreU(FastCosVec(d, v1), d, out + i + lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(FastCosVec(d, hn::LoadU(d, in + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = detail::fast_cos_scalar(in[i]);
    }
}

template <typename T>
void FastSinCosImpl(const T* in, T* out_sin, T* out_cos, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vs;
        hn::VFromD<decltype(d)> vc;
        FastSinCosVec(d, hn::LoadU(d, in + i), vs, vc);
        hn::StoreU(vs, d, out_sin + i);
        hn::StoreU(vc, d, out_cos + i);
    }
    for (; i < n; ++i) {
        detail::fast_sincos_scalar(in[i], out_sin[i], out_cos[i]);
    }
}

template <typename T>
void FastExp2Impl(const T* in, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 2 * lanes <= n; i += 2 * lanes) {
        const auto v0 = hn::LoadU(d, in + i);
        const auto v1 = hn::LoadU(d, in + i + lanes);
        hn::StoreU(FastExp2Vec(d, v0), d, out + i);
        hn::StoreU(FastExp2Vec(d, v1), d, out + i + lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(FastExp2Vec(d, hn::LoadU(d, in + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = detail::fast_exp2_scalar(in[i]);
    }
}

template <typename T>
void FastLog2Impl(const T* in, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 2 * lanes <= n; i += 2 * lanes) {
        const auto v0 = hn::LoadU(d, in + i);
        const auto v1 = hn::LoadU(d, in + i + lanes);
        hn::StoreU(FastLog2Vec(d, v0), d, out + i);
        hn::StoreU(FastLog2Vec(d, v1), d, out + i + lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(FastLog2Vec(d, hn::LoadU(d, in + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = detail::fast_log2_scalar(in[i]);
    }
}

// ============================================================================
// 2. Single-Pass Fused DSP Array Kernels
// ============================================================================

template <RealScalar T>
void FmaRealImpl(const T* a, const T* b, const T* c, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        for (usize u = 0; u < 4; ++u) {
            const usize off = i + u * lanes;
            hn::StoreU(hn::MulAdd(hn::LoadU(d, a + off), hn::LoadU(d, b + off), hn::LoadU(d, c + off)),
                       d, out + off);
        }
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), hn::LoadU(d, c + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::fma(a[i], b[i], c[i]);
    }
}

template <ComplexScalar C>
void FmaComplexImpl(const C* a, const C* b, const C* c, C* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* sa = reinterpret_cast<const T*>(a);
    const T* sb = reinterpret_cast<const T*>(b);
    const T* sc = reinterpret_cast<const T*>(c);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> ar;
        hn::VFromD<decltype(d)> ai;
        hn::VFromD<decltype(d)> br;
        hn::VFromD<decltype(d)> bi;
        hn::VFromD<decltype(d)> cr;
        hn::VFromD<decltype(d)> ci;
        hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
        hn::LoadInterleaved2(d, sc + 2 * i, cr, ci);
        const auto ore = hn::NegMulAdd(ai, bi, hn::MulAdd(ar, br, cr));
        const auto oim = hn::MulAdd(ai, br, hn::MulAdd(ar, bi, ci));
        hn::StoreInterleaved2(ore, oim, d, dst + 2 * i);
    }
    for (; i < n; ++i) {
        out[i] = {keel::fma(-a[i].im, b[i].im, keel::fma(a[i].re, b[i].re, c[i].re)),
                  keel::fma(a[i].im, b[i].re, keel::fma(a[i].re, b[i].im, c[i].im))};
    }
}

template <RealScalar T>
void LinearCombRealImpl(T alpha, const T* a, T beta, const T* b, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto va = hn::Set(d, alpha);
    const auto vb = hn::Set(d, beta);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        for (usize u = 0; u < 4; ++u) {
            const usize off = i + u * lanes;
            hn::StoreU(hn::MulAdd(va, hn::LoadU(d, a + off), hn::Mul(vb, hn::LoadU(d, b + off))),
                       d, out + off);
        }
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(va, hn::LoadU(d, a + i), hn::Mul(vb, hn::LoadU(d, b + i))), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::fma(alpha, a[i], beta * b[i]);
    }
}

template <ComplexScalar C>
void LinearCombComplexImpl(C alpha, const C* a, C beta, const C* b, C* out, usize n) {
    using T = RealOf<C>;
    const T* sa = reinterpret_cast<const T*>(a);
    const T* sb = reinterpret_cast<const T*>(b);
    T* dst = reinterpret_cast<T*>(out);
    if (alpha.im == as<T>(0) && beta.im == as<T>(0)) {
        LinearCombRealImpl<T>(alpha.re, sa, beta.re, sb, dst, 2 * n);
        return;
    }
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto al_r = hn::Set(d, alpha.re);
    const auto al_i = hn::Set(d, alpha.im);
    const auto be_r = hn::Set(d, beta.re);
    const auto be_i = hn::Set(d, beta.im);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> ar;
        hn::VFromD<decltype(d)> ai;
        hn::VFromD<decltype(d)> br;
        hn::VFromD<decltype(d)> bi;
        hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
        const auto pa_r = hn::NegMulAdd(al_i, ai, hn::Mul(al_r, ar));
        const auto pa_i = hn::MulAdd(al_i, ar, hn::Mul(al_r, ai));
        const auto ore = hn::NegMulAdd(be_i, bi, hn::MulAdd(be_r, br, pa_r));
        const auto oim = hn::MulAdd(be_i, br, hn::MulAdd(be_r, bi, pa_i));
        hn::StoreInterleaved2(ore, oim, d, dst + 2 * i);
    }
    for (; i < n; ++i) {
        out[i] = alpha * a[i] + beta * b[i];
    }
}

template <ComplexScalar C>
void MulConjImpl(const C* a, const C* b, C* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* sa = reinterpret_cast<const T*>(a);
    const T* sb = reinterpret_cast<const T*>(b);
    T* dst = reinterpret_cast<T*>(out);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> ar;
        hn::VFromD<decltype(d)> ai;
        hn::VFromD<decltype(d)> br;
        hn::VFromD<decltype(d)> bi;
        hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
        const auto ore = hn::MulAdd(ai, bi, hn::Mul(ar, br));
        const auto oim = hn::NegMulAdd(ar, bi, hn::Mul(ai, br));
        hn::StoreInterleaved2(ore, oim, d, dst + 2 * i);
    }
    for (; i < n; ++i) {
        out[i] = {keel::fma(a[i].im, b[i].im, a[i].re * b[i].re),
                  keel::fma(-a[i].re, b[i].im, a[i].im * b[i].re)};
    }
}

template <RealScalar T>
void AddMulRealImpl(const T* a, const T* b, T* acc, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        for (usize u = 0; u < 4; ++u) {
            const usize off = i + u * lanes;
            hn::StoreU(hn::MulAdd(hn::LoadU(d, a + off), hn::LoadU(d, b + off), hn::LoadU(d, acc + off)),
                       d, acc + off);
        }
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), hn::LoadU(d, acc + i)), d, acc + i);
    }
    for (; i < n; ++i) {
        acc[i] = keel::fma(a[i], b[i], acc[i]);
    }
}

template <ComplexScalar C>
void AddMulComplexImpl(const C* a, const C* b, C* acc, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* sa = reinterpret_cast<const T*>(a);
    const T* sb = reinterpret_cast<const T*>(b);
    T* sacc = reinterpret_cast<T*>(acc);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> ar;
        hn::VFromD<decltype(d)> ai;
        hn::VFromD<decltype(d)> br;
        hn::VFromD<decltype(d)> bi;
        hn::VFromD<decltype(d)> cr;
        hn::VFromD<decltype(d)> ci;
        hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
        hn::LoadInterleaved2(d, sacc + 2 * i, cr, ci);
        const auto ore = hn::NegMulAdd(ai, bi, hn::MulAdd(ar, br, cr));
        const auto oim = hn::MulAdd(ai, br, hn::MulAdd(ar, bi, ci));
        hn::StoreInterleaved2(ore, oim, d, sacc + 2 * i);
    }
    for (; i < n; ++i) {
        acc[i] = {keel::fma(-a[i].im, b[i].im, keel::fma(a[i].re, b[i].re, acc[i].re)),
                  keel::fma(a[i].im, b[i].re, keel::fma(a[i].re, b[i].im, acc[i].im))};
    }
}

template <ComplexScalar C>
void AddMulConjImpl(const C* a, const C* b, C* acc, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* sa = reinterpret_cast<const T*>(a);
    const T* sb = reinterpret_cast<const T*>(b);
    T* sacc = reinterpret_cast<T*>(acc);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> ar;
        hn::VFromD<decltype(d)> ai;
        hn::VFromD<decltype(d)> br;
        hn::VFromD<decltype(d)> bi;
        hn::VFromD<decltype(d)> cr;
        hn::VFromD<decltype(d)> ci;
        hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
        hn::LoadInterleaved2(d, sacc + 2 * i, cr, ci);
        const auto ore = hn::MulAdd(ai, bi, hn::MulAdd(ar, br, cr));
        const auto oim = hn::NegMulAdd(ar, bi, hn::MulAdd(ai, br, ci));
        hn::StoreInterleaved2(ore, oim, d, sacc + 2 * i);
    }
    for (; i < n; ++i) {
        acc[i] = {keel::fma(a[i].im, b[i].im, keel::fma(a[i].re, b[i].re, acc[i].re)),
                  keel::fma(-a[i].re, b[i].im, keel::fma(a[i].im, b[i].re, acc[i].im))};
    }
}

template <RealScalar T>
void MagSqrRealImpl(const T* in, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        for (usize u = 0; u < 4; ++u) {
            const usize off = i + u * lanes;
            const auto v = hn::LoadU(d, in + off);
            hn::StoreU(hn::Mul(v, v), d, out + off);
        }
    }
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        hn::StoreU(hn::Mul(v, v), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = in[i] * in[i];
    }
}

template <ComplexScalar C>
void MagSqrComplexImpl(const C* in, RealOf<C>* out, usize n) {
    using T = RealOf<C>;
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    usize i = 0;
    for (; i + 2 * lanes <= n; i += 2 * lanes) {
        hn::VFromD<decltype(d)> r0;
        hn::VFromD<decltype(d)> m0;
        hn::VFromD<decltype(d)> r1;
        hn::VFromD<decltype(d)> m1;
        hn::LoadInterleaved2(d, src + 2 * i, r0, m0);
        hn::LoadInterleaved2(d, src + 2 * (i + lanes), r1, m1);
        hn::StoreU(hn::MulAdd(m0, m0, hn::Mul(r0, r0)), d, out + i);
        hn::StoreU(hn::MulAdd(m1, m1, hn::Mul(r1, r1)), d, out + i + lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        hn::StoreU(hn::MulAdd(vi, vi, hn::Mul(vr, vr)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::fma(in[i].im, in[i].im, in[i].re * in[i].re);
    }
}

// ============================================================================
// 3. Pairwise-Accurate SIMD Reductions (4-Vector Unroll + Binary Carry Cascade)
// ============================================================================

template <RealScalar T>
T SumRealImpl(const T* in, usize n) {
    if (n == 0) return as<T>(0);
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize step4 = 4 * lanes;
    const usize block_elems = 8 * step4; // 32 SIMD vectors per pairwise leaf

    detail::PairwiseCascade<T> cascade;
    usize i = 0;
    for (; i + block_elems <= n; i += block_elems) {
        auto v0 = hn::LoadU(d, in + i + 0 * lanes);
        auto v1 = hn::LoadU(d, in + i + 1 * lanes);
        auto v2 = hn::LoadU(d, in + i + 2 * lanes);
        auto v3 = hn::LoadU(d, in + i + 3 * lanes);
        for (usize k = 1; k < 8; ++k) {
            const T* p = in + i + k * step4;
            v0 = hn::Add(v0, hn::LoadU(d, p + 0 * lanes));
            v1 = hn::Add(v1, hn::LoadU(d, p + 1 * lanes));
            v2 = hn::Add(v2, hn::LoadU(d, p + 2 * lanes));
            v3 = hn::Add(v3, hn::LoadU(d, p + 3 * lanes));
        }
        const auto v01 = hn::Add(v0, v1);
        const auto v23 = hn::Add(v2, v3);
        cascade.push(hn::ReduceSum(d, hn::Add(v01, v23)));
    }

    bool has_tail = false;
    T tail_sum = as<T>(0);
    if (i + lanes <= n) {
        auto vt = hn::LoadU(d, in + i);
        i += lanes;
        for (; i + lanes <= n; i += lanes) {
            vt = hn::Add(vt, hn::LoadU(d, in + i));
        }
        tail_sum = hn::ReduceSum(d, vt);
        has_tail = true;
    }
    if (i < n) {
        T st = in[i++];
        for (; i < n; ++i) {
            st += in[i];
        }
        tail_sum = has_tail ? (tail_sum + st) : st;
        has_tail = true;
    }
    return cascade.finish(tail_sum, has_tail);
}

template <RealScalar T>
T SumSqrRealImpl(const T* in, usize n) {
    if (n == 0) return as<T>(0);
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize step4 = 4 * lanes;
    const usize block_elems = 8 * step4;

    detail::PairwiseCascade<T> cascade;
    usize i = 0;
    for (; i + block_elems <= n; i += block_elems) {
        const auto a0 = hn::LoadU(d, in + i + 0 * lanes);
        const auto a1 = hn::LoadU(d, in + i + 1 * lanes);
        const auto a2 = hn::LoadU(d, in + i + 2 * lanes);
        const auto a3 = hn::LoadU(d, in + i + 3 * lanes);
        auto v0 = hn::Mul(a0, a0);
        auto v1 = hn::Mul(a1, a1);
        auto v2 = hn::Mul(a2, a2);
        auto v3 = hn::Mul(a3, a3);
        for (usize k = 1; k < 8; ++k) {
            const T* p = in + i + k * step4;
            const auto x0 = hn::LoadU(d, p + 0 * lanes);
            const auto x1 = hn::LoadU(d, p + 1 * lanes);
            const auto x2 = hn::LoadU(d, p + 2 * lanes);
            const auto x3 = hn::LoadU(d, p + 3 * lanes);
            v0 = hn::MulAdd(x0, x0, v0);
            v1 = hn::MulAdd(x1, x1, v1);
            v2 = hn::MulAdd(x2, x2, v2);
            v3 = hn::MulAdd(x3, x3, v3);
        }
        const auto v01 = hn::Add(v0, v1);
        const auto v23 = hn::Add(v2, v3);
        cascade.push(hn::ReduceSum(d, hn::Add(v01, v23)));
    }

    bool has_tail = false;
    T tail_sum = as<T>(0);
    if (i + lanes <= n) {
        const auto x0 = hn::LoadU(d, in + i);
        auto vt = hn::Mul(x0, x0);
        i += lanes;
        for (; i + lanes <= n; i += lanes) {
            const auto x = hn::LoadU(d, in + i);
            vt = hn::MulAdd(x, x, vt);
        }
        tail_sum = hn::ReduceSum(d, vt);
        has_tail = true;
    }
    if (i < n) {
        T st = in[i] * in[i];
        ++i;
        for (; i < n; ++i) {
            st = keel::fma(in[i], in[i], st);
        }
        tail_sum = has_tail ? (tail_sum + st) : st;
        has_tail = true;
    }
    return cascade.finish(tail_sum, has_tail);
}

template <RealScalar T>
T DotRealImpl(const T* a, const T* b, usize n) {
    if (n == 0) return as<T>(0);
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize step4 = 4 * lanes;
    const usize block_elems = 8 * step4;

    detail::PairwiseCascade<T> cascade;
    usize i = 0;
    for (; i + block_elems <= n; i += block_elems) {
        auto v0 = hn::Mul(hn::LoadU(d, a + i + 0 * lanes), hn::LoadU(d, b + i + 0 * lanes));
        auto v1 = hn::Mul(hn::LoadU(d, a + i + 1 * lanes), hn::LoadU(d, b + i + 1 * lanes));
        auto v2 = hn::Mul(hn::LoadU(d, a + i + 2 * lanes), hn::LoadU(d, b + i + 2 * lanes));
        auto v3 = hn::Mul(hn::LoadU(d, a + i + 3 * lanes), hn::LoadU(d, b + i + 3 * lanes));
        for (usize k = 1; k < 8; ++k) {
            const usize off = i + k * step4;
            v0 = hn::MulAdd(hn::LoadU(d, a + off + 0 * lanes), hn::LoadU(d, b + off + 0 * lanes), v0);
            v1 = hn::MulAdd(hn::LoadU(d, a + off + 1 * lanes), hn::LoadU(d, b + off + 1 * lanes), v1);
            v2 = hn::MulAdd(hn::LoadU(d, a + off + 2 * lanes), hn::LoadU(d, b + off + 2 * lanes), v2);
            v3 = hn::MulAdd(hn::LoadU(d, a + off + 3 * lanes), hn::LoadU(d, b + off + 3 * lanes), v3);
        }
        const auto v01 = hn::Add(v0, v1);
        const auto v23 = hn::Add(v2, v3);
        cascade.push(hn::ReduceSum(d, hn::Add(v01, v23)));
    }

    bool has_tail = false;
    T tail_sum = as<T>(0);
    if (i + lanes <= n) {
        auto vt = hn::Mul(hn::LoadU(d, a + i), hn::LoadU(d, b + i));
        i += lanes;
        for (; i + lanes <= n; i += lanes) {
            vt = hn::MulAdd(hn::LoadU(d, a + i), hn::LoadU(d, b + i), vt);
        }
        tail_sum = hn::ReduceSum(d, vt);
        has_tail = true;
    }
    if (i < n) {
        T st = a[i] * b[i];
        ++i;
        for (; i < n; ++i) {
            st = keel::fma(a[i], b[i], st);
        }
        tail_sum = has_tail ? (tail_sum + st) : st;
        has_tail = true;
    }
    return cascade.finish(tail_sum, has_tail);
}

template <ComplexScalar C, bool ConjB>
HWY_INLINE C DotComplexGenericImpl(const C* a, const C* b, usize n) {
    using T = RealOf<C>;
    if (n == 0) return C{as<T>(0), as<T>(0)};
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize step2 = 2 * lanes;
    const usize block_elems = 8 * step2; // 16 complex vectors per pairwise leaf
    const T* sa = reinterpret_cast<const T*>(a);
    const T* sb = reinterpret_cast<const T*>(b);

    detail::PairwiseCascade<C> cascade;
    usize i = 0;
    for (; i + block_elems <= n; i += block_elems) {
        hn::VFromD<decltype(d)> ar0;
        hn::VFromD<decltype(d)> ai0;
        hn::VFromD<decltype(d)> br0;
        hn::VFromD<decltype(d)> bi0;
        hn::VFromD<decltype(d)> ar1;
        hn::VFromD<decltype(d)> ai1;
        hn::VFromD<decltype(d)> br1;
        hn::VFromD<decltype(d)> bi1;
        hn::LoadInterleaved2(d, sa + 2 * i, ar0, ai0);
        hn::LoadInterleaved2(d, sb + 2 * i, br0, bi0);
        hn::LoadInterleaved2(d, sa + 2 * (i + lanes), ar1, ai1);
        hn::LoadInterleaved2(d, sb + 2 * (i + lanes), br1, bi1);

        auto re0 = ConjB ? hn::MulAdd(ai0, bi0, hn::Mul(ar0, br0))
                         : hn::NegMulAdd(ai0, bi0, hn::Mul(ar0, br0));
        auto im0 = ConjB ? hn::NegMulAdd(ar0, bi0, hn::Mul(ai0, br0))
                         : hn::MulAdd(ai0, br0, hn::Mul(ar0, bi0));
        auto re1 = ConjB ? hn::MulAdd(ai1, bi1, hn::Mul(ar1, br1))
                         : hn::NegMulAdd(ai1, bi1, hn::Mul(ar1, br1));
        auto im1 = ConjB ? hn::NegMulAdd(ar1, bi1, hn::Mul(ai1, br1))
                         : hn::MulAdd(ai1, br1, hn::Mul(ar1, bi1));

        for (usize k = 1; k < 8; ++k) {
            const usize off = i + k * step2;
            hn::LoadInterleaved2(d, sa + 2 * off, ar0, ai0);
            hn::LoadInterleaved2(d, sb + 2 * off, br0, bi0);
            hn::LoadInterleaved2(d, sa + 2 * (off + lanes), ar1, ai1);
            hn::LoadInterleaved2(d, sb + 2 * (off + lanes), br1, bi1);
            if constexpr (ConjB) {
                re0 = hn::MulAdd(ai0, bi0, hn::MulAdd(ar0, br0, re0));
                im0 = hn::NegMulAdd(ar0, bi0, hn::MulAdd(ai0, br0, im0));
                re1 = hn::MulAdd(ai1, bi1, hn::MulAdd(ar1, br1, re1));
                im1 = hn::NegMulAdd(ar1, bi1, hn::MulAdd(ai1, br1, im1));
            } else {
                re0 = hn::NegMulAdd(ai0, bi0, hn::MulAdd(ar0, br0, re0));
                im0 = hn::MulAdd(ai0, br0, hn::MulAdd(ar0, bi0, im0));
                re1 = hn::NegMulAdd(ai1, bi1, hn::MulAdd(ar1, br1, re1));
                im1 = hn::MulAdd(ai1, br1, hn::MulAdd(ar1, bi1, im1));
            }
        }
        cascade.push(C{hn::ReduceSum(d, hn::Add(re0, re1)),
                       hn::ReduceSum(d, hn::Add(im0, im1))});
    }

    bool has_tail = false;
    C tail_sum{as<T>(0), as<T>(0)};
    if (i + lanes <= n) {
        hn::VFromD<decltype(d)> ar;
        hn::VFromD<decltype(d)> ai;
        hn::VFromD<decltype(d)> br;
        hn::VFromD<decltype(d)> bi;
        hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
        auto vre = ConjB ? hn::MulAdd(ai, bi, hn::Mul(ar, br))
                         : hn::NegMulAdd(ai, bi, hn::Mul(ar, br));
        auto vim = ConjB ? hn::NegMulAdd(ar, bi, hn::Mul(ai, br))
                         : hn::MulAdd(ai, br, hn::Mul(ar, bi));
        i += lanes;
        for (; i + lanes <= n; i += lanes) {
            hn::LoadInterleaved2(d, sa + 2 * i, ar, ai);
            hn::LoadInterleaved2(d, sb + 2 * i, br, bi);
            if constexpr (ConjB) {
                vre = hn::MulAdd(ai, bi, hn::MulAdd(ar, br, vre));
                vim = hn::NegMulAdd(ar, bi, hn::MulAdd(ai, br, vim));
            } else {
                vre = hn::NegMulAdd(ai, bi, hn::MulAdd(ar, br, vre));
                vim = hn::MulAdd(ai, br, hn::MulAdd(ar, bi, vim));
            }
        }
        tail_sum = C{hn::ReduceSum(d, vre), hn::ReduceSum(d, vim)};
        has_tail = true;
    }
    if (i < n) {
        C st = ConjB ? (a[i] * keel::conj(b[i])) : (a[i] * b[i]);
        ++i;
        for (; i < n; ++i) {
            st = st + (ConjB ? (a[i] * keel::conj(b[i])) : (a[i] * b[i]));
        }
        tail_sum = has_tail ? (tail_sum + st) : st;
        has_tail = true;
    }
    return cascade.finish(tail_sum, has_tail);
}

template <ComplexScalar C>
C DotComplexImpl(const C* a, const C* b, usize n) {
    return DotComplexGenericImpl<C, false>(a, b, n);
}

template <ComplexScalar C>
C DotConjComplexImpl(const C* a, const C* b, usize n) {
    return DotComplexGenericImpl<C, true>(a, b, n);
}

template <RealScalar T>
T MinValueImpl(const T* in, usize n) {
    if (n == 0) return Limits<T>::infinity();
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    auto acc0 = hn::Set(d, Limits<T>::infinity());
    auto acc1 = acc0;
    auto nan_m = hn::MaskFalse(d);
    usize i = 0;
    for (; i + 2 * lanes <= n; i += 2 * lanes) {
        const auto v0 = hn::LoadU(d, in + i);
        const auto v1 = hn::LoadU(d, in + i + lanes);
        nan_m = hn::Or(nan_m, hn::Or(hn::IsNaN(v0), hn::IsNaN(v1)));
        acc0 = hn::Min(acc0, v0);
        acc1 = hn::Min(acc1, v1);
    }
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        nan_m = hn::Or(nan_m, hn::IsNaN(v));
        acc0 = hn::Min(acc0, v);
    }
    if (HWY_UNLIKELY(!hn::AllFalse(d, nan_m))) {
        return Limits<T>::quiet_nan();
    }
    T best = hn::ReduceMin(d, hn::Min(acc0, acc1));
    for (; i < n; ++i) {
        const T v = in[i];
        if (keel::is_nan(v)) return Limits<T>::quiet_nan();
        if (v < best) best = v;
    }
    return best;
}

template <RealScalar T>
T MaxValueImpl(const T* in, usize n) {
    if (n == 0) return -Limits<T>::infinity();
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    auto acc0 = hn::Set(d, -Limits<T>::infinity());
    auto acc1 = acc0;
    auto nan_m = hn::MaskFalse(d);
    usize i = 0;
    for (; i + 2 * lanes <= n; i += 2 * lanes) {
        const auto v0 = hn::LoadU(d, in + i);
        const auto v1 = hn::LoadU(d, in + i + lanes);
        nan_m = hn::Or(nan_m, hn::Or(hn::IsNaN(v0), hn::IsNaN(v1)));
        acc0 = hn::Max(acc0, v0);
        acc1 = hn::Max(acc1, v1);
    }
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        nan_m = hn::Or(nan_m, hn::IsNaN(v));
        acc0 = hn::Max(acc0, v);
    }
    if (HWY_UNLIKELY(!hn::AllFalse(d, nan_m))) {
        return Limits<T>::quiet_nan();
    }
    T best = hn::ReduceMax(d, hn::Max(acc0, acc1));
    for (; i < n; ++i) {
        const T v = in[i];
        if (keel::is_nan(v)) return Limits<T>::quiet_nan();
        if (v > best) best = v;
    }
    return best;
}

template <RealScalar T>
T AbsMaxRealImpl(const T* in, usize n) {
    if (n == 0) return as<T>(0);
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    auto acc0 = hn::Zero(d);
    auto acc1 = acc0;
    auto nan_m = hn::MaskFalse(d);
    usize i = 0;
    for (; i + 2 * lanes <= n; i += 2 * lanes) {
        const auto a0 = hn::Abs(hn::LoadU(d, in + i));
        const auto a1 = hn::Abs(hn::LoadU(d, in + i + lanes));
        nan_m = hn::Or(nan_m, hn::Or(hn::IsNaN(a0), hn::IsNaN(a1)));
        acc0 = hn::Max(acc0, a0);
        acc1 = hn::Max(acc1, a1);
    }
    for (; i + lanes <= n; i += lanes) {
        const auto a = hn::Abs(hn::LoadU(d, in + i));
        nan_m = hn::Or(nan_m, hn::IsNaN(a));
        acc0 = hn::Max(acc0, a);
    }
    if (HWY_UNLIKELY(!hn::AllFalse(d, nan_m))) {
        return Limits<T>::quiet_nan();
    }
    T best = hn::ReduceMax(d, hn::Max(acc0, acc1));
    for (; i < n; ++i) {
        const T a = keel::abs(in[i]);
        if (keel::is_nan(a)) return Limits<T>::quiet_nan();
        if (a > best) best = a;
    }
    return best;
}

template <ComplexScalar C>
RealOf<C> AbsMaxComplexImpl(const C* in, usize n) {
    using T = RealOf<C>;
    if (n == 0) return as<T>(0);
    constexpr T kMinSafe = IsSame<T, f32> ? 1.0e-18f : 1.0e-150;
    constexpr T kMaxSafe = IsSame<T, f32> ? 1.0e18f : 1.0e150;

    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    const auto zero = hn::Zero(d);
    const auto min_safe = hn::Set(d, kMinSafe);
    const auto max_safe = hn::Set(d, kMaxSafe);
    auto acc_m2 = zero;
    T extreme_best = as<T>(0);

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2 * i, vr, vi);
        const auto mc = hn::Max(hn::Abs(vr), hn::Abs(vi));
        const auto ok_lo = hn::Or(hn::Eq(mc, zero), hn::Ge(mc, min_safe));
        const auto ok_hi = hn::Le(mc, max_safe); // false on > kMaxSafe, +Inf, and NaN
        if (HWY_LIKELY(hn::AllTrue(d, hn::And(ok_lo, ok_hi)))) {
            acc_m2 = hn::Max(acc_m2, hn::MulAdd(vi, vi, hn::Mul(vr, vr)));
        } else {
            for (usize j = 0; j < lanes; ++j) {
                const C z = in[i + j];
                if (keel::is_nan(z.re) || keel::is_nan(z.im)) {
                    return Limits<T>::quiet_nan();
                }
                const T m = keel::hypot(z.re, z.im);
                if (m > extreme_best) extreme_best = m;
            }
        }
    }
    T best = keel::max(keel::sqrt(hn::ReduceMax(d, acc_m2)), extreme_best);
    for (; i < n; ++i) {
        const C z = in[i];
        if (keel::is_nan(z.re) || keel::is_nan(z.im)) {
            return Limits<T>::quiet_nan();
        }
        const T m = keel::hypot(z.re, z.im);
        if (m > best) best = m;
    }
    return best;
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

namespace {

template <typename Res, typename ChunkFn, typename CombineFn>
[[nodiscard]] inline Res parallel_reduce_chunks(
    usize n, Res identity, ChunkFn chunk_fn, CombineFn combine_fn) noexcept {
    if (n == 0) return identity;
#if defined(KEEL_VMATH_WITH_THREADS)
    if (n >= detail::kCheapThreshold && !keel::in_parallel_region()) {
        Res partials[detail::kCheapMaxWorkers]{};
        u32 actual_nt = 1u;
        keel::parallel_team(detail::kCheapMaxWorkers, [&](u32 tid, u32 nt, keel::TeamBarrier& /*barrier*/) {
            if (tid == 0u) actual_nt = nt;
            const usize begin = (n * as<usize>(tid)) / as<usize>(nt);
            const usize end = (n * as<usize>(tid + 1u)) / as<usize>(nt);
            partials[tid] = (end > begin) ? chunk_fn(begin, end - begin) : identity;
        });
        Res acc = partials[0];
        for (u32 t = 1u; t < actual_nt; ++t) {
            acc = combine_fn(acc, partials[t]);
        }
        return acc;
    }
#endif
    keel::unused(combine_fn);
    return chunk_fn(as<usize>(0), n);
}

} // namespace

// ── 1. Fast Approximations ───────────────────────────────────────────────────

template <RealScalar T>
void fast_sin(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(FastSinTable, FastSinImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(FastSinTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void fast_cos(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(FastCosTable, FastCosImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(FastCosTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void fast_sincos(const T* in, T* out_sin, T* out_cos, usize n) noexcept {
    HWY_EXPORT_T(FastSinCosTable, FastSinCosImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(FastSinCosTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(in + s, out_sin + s, out_cos + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void fast_exp2(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(FastExp2Table, FastExp2Impl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(FastExp2Table);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <RealScalar T>
void fast_log2(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(FastLog2Table, FastLog2Impl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(FastLog2Table);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

// ── 2. Fused DSP Kernels ─────────────────────────────────────────────────────

template <VmathScalar T>
void fma(const T* a, const T* b, const T* c, T* out, usize n) noexcept {
    if constexpr (RealScalar<T>) {
        HWY_EXPORT_T(FmaRealTable, FmaRealImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(FmaRealTable);
        detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
            kernel(a + s, b + s, c + s, out + s, e - s);
        }, detail::kCheapMaxWorkers);
    } else {
        HWY_EXPORT_T(FmaComplexTable, FmaComplexImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(FmaComplexTable);
        detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
            kernel(a + s, b + s, c + s, out + s, e - s);
        }, detail::kCheapMaxWorkers);
    }
}

template <VmathScalar T>
void linear_comb(ScalarOf<T> alpha, const T* a, ScalarOf<T> beta, const T* b, T* out, usize n) noexcept {
    if constexpr (RealScalar<T>) {
        HWY_EXPORT_T(LinearCombRealTable, LinearCombRealImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(LinearCombRealTable);
        detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
            kernel(alpha, a + s, beta, b + s, out + s, e - s);
        }, detail::kCheapMaxWorkers);
    } else {
        HWY_EXPORT_T(LinearCombComplexTable, LinearCombComplexImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(LinearCombComplexTable);
        detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
            kernel(alpha, a + s, beta, b + s, out + s, e - s);
        }, detail::kCheapMaxWorkers);
    }
}

template <ComplexScalar C>
void mul_conj(const C* a, const C* b, C* out, usize n) noexcept {
    HWY_EXPORT_T(MulConjTable, MulConjImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(MulConjTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(a + s, b + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void add_mul(const T* a, const T* b, T* acc, usize n) noexcept {
    if constexpr (RealScalar<T>) {
        HWY_EXPORT_T(AddMulRealTable, AddMulRealImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(AddMulRealTable);
        detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
            kernel(a + s, b + s, acc + s, e - s);
        }, detail::kCheapMaxWorkers);
    } else {
        HWY_EXPORT_T(AddMulComplexTable, AddMulComplexImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(AddMulComplexTable);
        detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
            kernel(a + s, b + s, acc + s, e - s);
        }, detail::kCheapMaxWorkers);
    }
}

template <ComplexScalar C>
void add_mul_conj(const C* a, const C* b, C* acc, usize n) noexcept {
    HWY_EXPORT_T(AddMulConjTable, AddMulConjImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(AddMulConjTable);
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
        kernel(a + s, b + s, acc + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void mag_sqr(const T* in, RealOf<T>* out, usize n) noexcept {
    if constexpr (RealScalar<T>) {
        HWY_EXPORT_T(MagSqrRealTable, MagSqrRealImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(MagSqrRealTable);
        detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
            kernel(in + s, out + s, e - s);
        }, detail::kCheapMaxWorkers);
    } else {
        HWY_EXPORT_T(MagSqrComplexTable, MagSqrComplexImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(MagSqrComplexTable);
        detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) {
            kernel(in + s, out + s, e - s);
        }, detail::kCheapMaxWorkers);
    }
}

// ── 3. Pairwise-Accurate Reductions ──────────────────────────────────────────

template <RealScalar T>
T sum(const T* in, usize n) noexcept {
    if (n == 0) return as<T>(0);
    HWY_EXPORT_T(SumRealTable, SumRealImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(SumRealTable);
    return parallel_reduce_chunks(
        n, as<T>(0),
        [=](usize off, usize len) { return kernel(in + off, len); },
        [](T x, T y) { return x + y; });
}

template <RealScalar T>
T mean(const T* in, usize n) noexcept {
    if (n == 0) return as<T>(0);
    return sum<T>(in, n) / as<T>(n);
}

template <VmathScalar T>
RealOf<T> sum_sqr(const T* in, usize n) noexcept {
    using R = RealOf<T>;
    if (n == 0) return as<R>(0);
    HWY_EXPORT_T(SumSqrRealTable, SumSqrRealImpl<R>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(SumSqrRealTable);
    if constexpr (RealScalar<T>) {
        return parallel_reduce_chunks(
            n, as<R>(0),
            [=](usize off, usize len) { return kernel(in + off, len); },
            [](R x, R y) { return x + y; });
    } else {
        const R* flat = reinterpret_cast<const R*>(in);
        return parallel_reduce_chunks(
            n, as<R>(0),
            [=](usize off, usize len) { return kernel(flat + 2 * off, 2 * len); },
            [](R x, R y) { return x + y; });
    }
}

template <VmathScalar T>
RealOf<T> rms(const T* in, usize n) noexcept {
    using R = RealOf<T>;
    if (n == 0) return as<R>(0);
    return keel::sqrt(sum_sqr<T>(in, n) / as<R>(n));
}

template <RealScalar T>
T min_value(const T* in, usize n) noexcept {
    if (n == 0) return Limits<T>::infinity();
    HWY_EXPORT_T(MinValueTable, MinValueImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(MinValueTable);
    return parallel_reduce_chunks(
        n, Limits<T>::infinity(),
        [=](usize off, usize len) { return kernel(in + off, len); },
        [](T x, T y) {
            if (keel::is_nan(x) || keel::is_nan(y)) return Limits<T>::quiet_nan();
            return (y < x) ? y : x;
        });
}

template <RealScalar T>
T max_value(const T* in, usize n) noexcept {
    if (n == 0) return -Limits<T>::infinity();
    HWY_EXPORT_T(MaxValueTable, MaxValueImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(MaxValueTable);
    return parallel_reduce_chunks(
        n, -Limits<T>::infinity(),
        [=](usize off, usize len) { return kernel(in + off, len); },
        [](T x, T y) {
            if (keel::is_nan(x) || keel::is_nan(y)) return Limits<T>::quiet_nan();
            return (y > x) ? y : x;
        });
}

template <VmathScalar T>
RealOf<T> abs_max(const T* in, usize n) noexcept {
    using R = RealOf<T>;
    if (n == 0) return as<R>(0);
    if constexpr (RealScalar<T>) {
        HWY_EXPORT_T(AbsMaxRealTable, AbsMaxRealImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(AbsMaxRealTable);
        return parallel_reduce_chunks(
            n, as<R>(0),
            [=](usize off, usize len) { return kernel(in + off, len); },
            [](R x, R y) {
                if (keel::is_nan(x) || keel::is_nan(y)) return Limits<R>::quiet_nan();
                return (y > x) ? y : x;
            });
    } else {
        HWY_EXPORT_T(AbsMaxComplexTable, AbsMaxComplexImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(AbsMaxComplexTable);
        return parallel_reduce_chunks(
            n, as<R>(0),
            [=](usize off, usize len) { return kernel(in + off, len); },
            [](R x, R y) {
                if (keel::is_nan(x) || keel::is_nan(y)) return Limits<R>::quiet_nan();
                return (y > x) ? y : x;
            });
    }
}

template <VmathScalar T>
T dot(const T* a, const T* b, usize n) noexcept {
    if (n == 0) return T{};
    if constexpr (RealScalar<T>) {
        HWY_EXPORT_T(DotRealTable, DotRealImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(DotRealTable);
        return parallel_reduce_chunks(
            n, as<T>(0),
            [=](usize off, usize len) { return kernel(a + off, b + off, len); },
            [](T x, T y) { return x + y; });
    } else {
        HWY_EXPORT_T(DotComplexTable, DotComplexImpl<T>);
        const auto kernel = HWY_DYNAMIC_POINTER_T(DotComplexTable);
        return parallel_reduce_chunks(
            n, T{},
            [=](usize off, usize len) { return kernel(a + off, b + off, len); },
            [](T x, T y) { return x + y; });
    }
}

template <ComplexScalar C>
C dot_conj(const C* a, const C* b, usize n) noexcept {
    if (n == 0) return C{};
    HWY_EXPORT_T(DotConjComplexTable, DotConjComplexImpl<C>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(DotConjComplexTable);
    return parallel_reduce_chunks(
        n, C{},
        [=](usize off, usize len) { return kernel(a + off, b + off, len); },
        [](C x, C y) { return x + y; });
}

// ── Explicit Template Instantiations ─────────────────────────────────────────

template void fast_sin<f32>(const f32*, f32*, usize) noexcept;
template void fast_sin<f64>(const f64*, f64*, usize) noexcept;
template void fast_cos<f32>(const f32*, f32*, usize) noexcept;
template void fast_cos<f64>(const f64*, f64*, usize) noexcept;
template void fast_sincos<f32>(const f32*, f32*, f32*, usize) noexcept;
template void fast_sincos<f64>(const f64*, f64*, f64*, usize) noexcept;
template void fast_exp2<f32>(const f32*, f32*, usize) noexcept;
template void fast_exp2<f64>(const f64*, f64*, usize) noexcept;
template void fast_log2<f32>(const f32*, f32*, usize) noexcept;
template void fast_log2<f64>(const f64*, f64*, usize) noexcept;

template void fma<f32>(const f32*, const f32*, const f32*, f32*, usize) noexcept;
template void fma<f64>(const f64*, const f64*, const f64*, f64*, usize) noexcept;
template void fma<c32>(const c32*, const c32*, const c32*, c32*, usize) noexcept;
template void fma<c64>(const c64*, const c64*, const c64*, c64*, usize) noexcept;

template void linear_comb<f32>(f32, const f32*, f32, const f32*, f32*, usize) noexcept;
template void linear_comb<f64>(f64, const f64*, f64, const f64*, f64*, usize) noexcept;
template void linear_comb<c32>(c32, const c32*, c32, const c32*, c32*, usize) noexcept;
template void linear_comb<c64>(c64, const c64*, c64, const c64*, c64*, usize) noexcept;

template void mul_conj<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void mul_conj<c64>(const c64*, const c64*, c64*, usize) noexcept;

template void add_mul<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void add_mul<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void add_mul<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void add_mul<c64>(const c64*, const c64*, c64*, usize) noexcept;

template void add_mul_conj<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void add_mul_conj<c64>(const c64*, const c64*, c64*, usize) noexcept;

template void mag_sqr<f32>(const f32*, f32*, usize) noexcept;
template void mag_sqr<f64>(const f64*, f64*, usize) noexcept;
template void mag_sqr<c32>(const c32*, f32*, usize) noexcept;
template void mag_sqr<c64>(const c64*, f64*, usize) noexcept;

template f32 sum<f32>(const f32*, usize) noexcept;
template f64 sum<f64>(const f64*, usize) noexcept;
template f32 mean<f32>(const f32*, usize) noexcept;
template f64 mean<f64>(const f64*, usize) noexcept;
template f32 sum_sqr<f32>(const f32*, usize) noexcept;
template f64 sum_sqr<f64>(const f64*, usize) noexcept;
template f32 sum_sqr<c32>(const c32*, usize) noexcept;
template f64 sum_sqr<c64>(const c64*, usize) noexcept;
template f32 rms<f32>(const f32*, usize) noexcept;
template f64 rms<f64>(const f64*, usize) noexcept;
template f32 rms<c32>(const c32*, usize) noexcept;
template f64 rms<c64>(const c64*, usize) noexcept;
template f32 min_value<f32>(const f32*, usize) noexcept;
template f64 min_value<f64>(const f64*, usize) noexcept;
template f32 max_value<f32>(const f32*, usize) noexcept;
template f64 max_value<f64>(const f64*, usize) noexcept;
template f32 abs_max<f32>(const f32*, usize) noexcept;
template f64 abs_max<f64>(const f64*, usize) noexcept;
template f32 abs_max<c32>(const c32*, usize) noexcept;
template f64 abs_max<c64>(const c64*, usize) noexcept;
template f32 dot<f32>(const f32*, const f32*, usize) noexcept;
template f64 dot<f64>(const f64*, const f64*, usize) noexcept;
template c32 dot<c32>(const c32*, const c32*, usize) noexcept;
template c64 dot<c64>(const c64*, const c64*, usize) noexcept;
template c32 dot_conj<c32>(const c32*, const c32*, usize) noexcept;
template c64 dot_conj<c64>(const c64*, const c64*, usize) noexcept;

} // namespace keel::vmath

#endif // HWY_ONCE
