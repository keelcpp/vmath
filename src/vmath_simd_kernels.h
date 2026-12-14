// Per-target Highway SIMD math building blocks shared across keel_vmath TUs.
#if defined(KEEL_VMATH_SIMD_KERNELS_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef KEEL_VMATH_SIMD_KERNELS_H_
#undef KEEL_VMATH_SIMD_KERNELS_H_
#else
#define KEEL_VMATH_SIMD_KERNELS_H_
#endif

#include "keel/math.h"
#include "vmath_internal.h"

#include <hwy/highway.h>
#include <hwy/contrib/math/math-inl.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T>
struct SimdMathConsts;

template <>
struct SimdMathConsts<f64> {
    static constexpr f64 kTrigLimit       = 1.0e6;
    static constexpr f64 kSinCosFastLimit = 32768.0;
    static constexpr f64 kExpMax          = 709.78271289338397;
    static constexpr f64 kExpMin          = -745.13321910194122;
    static constexpr f64 kHypLarge        = 20.0;
    static constexpr f64 kMod360Limit     = 1.0e13;
    static constexpr f64 kDeg2Rad         = kPi / 180.0;
    static constexpr f64 kRad2Deg         = 180.0 / kPi;
};

template <>
struct SimdMathConsts<f32> {
    static constexpr f32 kTrigLimit       = 32768.0f;
    static constexpr f32 kSinCosFastLimit = 8192.0f;
    static constexpr f32 kExpMax          = 88.72283905f;
    static constexpr f32 kExpMin          = -103.9720764f;
    static constexpr f32 kHypLarge        = 12.0f;
    static constexpr f32 kMod360Limit     = 32768.0f;
    static constexpr f32 kDeg2Rad         = kPiF / 180.0f;
    static constexpr f32 kRad2Deg         = 180.0f / kPiF;
};

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SafeExpVec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V max_x = hn::Set(d, SimdMathConsts<T>::kExpMax);
    const V min_x = hn::Set(d, SimdMathConsts<T>::kExpMin);
    const V vc = hn::Min(hn::Max(v, min_x), max_x);
    V res = hn::Exp(d, vc);
    res = hn::IfThenElse(hn::Gt(v, max_x), hn::Inf(d), res);
    res = hn::IfThenElse(hn::Lt(v, min_x), hn::Zero(d), res);
    res = hn::IfThenElse(hn::IsNaN(v), v, res);
    return res;
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SafeExpm1Vec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V max_x = hn::Set(d, SimdMathConsts<T>::kExpMax);
    const V vc = hn::Min(v, max_x);
    V res = hn::Expm1(d, vc);
    res = hn::IfThenElse(hn::Gt(v, max_x), hn::Inf(d), res);
    res = hn::IfThenElse(hn::IsNaN(v), v, res);
    return res;
}

template <class D, class V, class Fn>
HWY_INLINE V SafeLogVec(D d, V v, Fn fn) noexcept {
    using T = hn::TFromD<D>;
    const V zero = hn::Zero(d);
    const V neg_inf = hn::Set(d, -Limits<T>::infinity());
    const V qnan = hn::Set(d, Limits<T>::quiet_nan());
    V res = fn(d, v);
    res = hn::IfThenElse(hn::Eq(v, zero), neg_inf, res);
    res = hn::IfThenElse(hn::Lt(v, zero), qnan, res);
    res = hn::IfThenElse(hn::And(hn::IsInf(v), hn::Gt(v, zero)), v, res);
    res = hn::IfThenElse(hn::IsNaN(v), v, res);
    return res;
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SafeLog1pVec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V neg_one = hn::Set(d, as<T>(-1));
    const V neg_inf = hn::Set(d, -Limits<T>::infinity());
    const V qnan = hn::Set(d, Limits<T>::quiet_nan());
    V res = hn::Log1p(d, v);
    res = hn::IfThenElse(hn::Eq(v, neg_one), neg_inf, res);
    res = hn::IfThenElse(hn::Lt(v, neg_one), qnan, res);
    res = hn::IfThenElse(hn::And(hn::IsInf(v), hn::Gt(v, neg_one)), v, res);
    res = hn::IfThenElse(hn::IsNaN(v), v, res);
    return res;
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SafeSinhVec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V abs_v = hn::Abs(v);
    const V large_thr = hn::Set(d, SimdMathConsts<T>::kHypLarge);
    const V vc = hn::Min(hn::Max(v, hn::Neg(large_thr)), large_thr);
    V small_res = hn::Sinh(d, vc);
    // For |v| >= kHypLarge, e^-|v| is negligible below 0.5 ULP; sinh(v) = sgn(v) * exp(|v| - ln2).
    V large_res = hn::CopySign(SafeExpVec(d, hn::Sub(abs_v, hn::Set(d, ln2<T>))), v);
    V res = hn::IfThenElse(hn::Ge(abs_v, large_thr), large_res, small_res);
    return hn::IfThenElse(hn::IsNaN(v), v, res);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SafeCoshVec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V abs_v = hn::Abs(v);
    const V large_thr = hn::Set(d, SimdMathConsts<T>::kHypLarge);
    const V half = hn::Set(d, as<T>(0.5));
    const V vc = hn::Min(abs_v, large_thr);
    const V ep = hn::Exp(d, vc);
    const V en = hn::Exp(d, hn::Neg(vc));
    const V small_res = hn::Mul(half, hn::Add(ep, en));
    const V large_res = SafeExpVec(d, hn::Sub(abs_v, hn::Set(d, ln2<T>)));
    const V res = hn::IfThenElse(hn::Ge(abs_v, large_thr), large_res, small_res);
    return hn::IfThenElse(hn::IsNaN(v), v, res);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SafeAsinhVec(D d, V v) noexcept {
    return hn::IfThenElse(hn::IsFinite(v), hn::Asinh(d, v), v);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SafeAcoshVec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V one = hn::Set(d, as<T>(1));
    const V qnan = hn::Set(d, Limits<T>::quiet_nan());
    V res = hn::IfThenElse(hn::IsFinite(v), hn::Acosh(d, v), v);
    return hn::IfThenElse(hn::Lt(v, one), qnan, res);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SafeAtanhVec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V one = hn::Set(d, as<T>(1));
    const V abs_v = hn::Abs(v);
    const V qnan = hn::Set(d, Limits<T>::quiet_nan());
    V res = hn::Atanh(d, v);
    res = hn::IfThenElse(hn::Eq(abs_v, one), hn::CopySign(hn::Inf(d), v), res);
    res = hn::IfThenElse(hn::Gt(abs_v, one), qnan, res);
    return hn::IfThenElse(hn::IsNaN(v), v, res);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V RoundHalfAwayVec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V half = hn::Set(d, as<T>(0.5));
    constexpr T kNoFrac = IsSame<T, f64> ? as<T>(4503599627370496.0) : as<T>(8388608.0f);
    const V t = hn::Trunc(v);
    const V rem = hn::Abs(hn::Sub(v, t));
    const V bumped = hn::Add(t, hn::CopySign(hn::Set(d, as<T>(1)), v));
    const V r = hn::IfThenElse(hn::Ge(rem, half), bumped, t);
    return hn::IfThenElse(hn::Ge(hn::Abs(v), hn::Set(d, kNoFrac)), v, r);
}

template <class D, class V = hn::VFromD<D>>
HWY_INLINE V SignVec(D d, V v) noexcept {
    using T = hn::TFromD<D>;
    const V zero = hn::Zero(d);
    const V one = hn::Set(d, as<T>(1));
    const V neg_one = hn::Set(d, as<T>(-1));
    V r = hn::IfThenElse(hn::Gt(v, zero), one, zero);
    r = hn::IfThenElse(hn::Lt(v, zero), neg_one, r);
    return hn::IfThenElse(hn::IsNaN(v), v, r);
}

// SLEEF xtan kernel for f64 (|v| < 1e6) and Cody-Waite half-angle kernel for f32 (|v| < 32768).
template <class D>
HWY_INLINE hn::VFromD<D> TanFastVec(D d, hn::VFromD<D> v) noexcept {
    using T = hn::TFromD<D>;
    const hn::RebindToSigned<D> di;
    if constexpr (IsSame<T, f64>) {
        const auto m2pi = hn::Set(d, 0.636619772367581343075535053490057448);
        auto dql = hn::Round(hn::Mul(v, m2pi));
        auto s = hn::MulAdd(dql, hn::Set(d, -3.141592653589793116 * 0.5), v);
        s = hn::MulAdd(dql, hn::Set(d, -1.2246467991473532072e-16 * 0.5), s);
        auto qlf = dql;
        const auto big = hn::Ge(hn::Abs(v), hn::Set(d, 15.0));
        if (!hn::AllFalse(d, big)) {
            auto dqh = hn::Mul(
                hn::Trunc(hn::Mul(v, hn::Set(d, 0.636619772367581343075535053490057448 / 16777216.0))),
                hn::Set(d, 16777216.0));
            auto dqe = hn::Round(hn::Sub(hn::Mul(v, m2pi), dqh));
            auto u = hn::MulAdd(dqh, hn::Set(d, -3.1415926218032836914 * 0.5), v);
            u = hn::MulAdd(dqe, hn::Set(d, -3.1415926218032836914 * 0.5), u);
            u = hn::MulAdd(dqh, hn::Set(d, -3.1786509424591713469e-08 * 0.5), u);
            u = hn::MulAdd(dqe, hn::Set(d, -3.1786509424591713469e-08 * 0.5), u);
            u = hn::MulAdd(dqh, hn::Set(d, -1.2246467864107188502e-16 * 0.5), u);
            u = hn::MulAdd(dqe, hn::Set(d, -1.2246467864107188502e-16 * 0.5), u);
            u = hn::MulAdd(hn::Add(dqh, dqe), hn::Set(d, -1.2736634327021899816e-24 * 0.5), u);
            s = hn::IfThenElse(big, u, s);
            qlf = hn::IfThenElse(big, dqe, qlf);
        }
        const auto qi = hn::ConvertTo(di, qlf);
        const auto x = hn::Mul(s, hn::Set(d, 0.5));
        const auto s2 = hn::Mul(x, x);
        auto p = hn::Set(d, 0.3245098826639276316e-3);
        p = hn::MulAdd(p, s2, hn::Set(d, 0.5619219738114323735e-3));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.1460781502402784494e-2));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.3591611540792499519e-2));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.8863268409563113126e-2));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.2186948728185535498e-1));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.5396825399517272970e-1));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.1333333333330500581e+0));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.3333333333333343695e+0));
        const auto u = hn::MulAdd(s2, hn::Mul(p, x), x);
        const auto y = hn::MulAdd(u, u, hn::Set(d, -1.0));
        const auto xx = hn::Mul(u, hn::Set(d, -2.0));
        const auto odd = hn::RebindMask(d, hn::Ne(hn::And(qi, hn::Set(di, i64(1))), hn::Zero(di)));
        auto r = hn::Div(hn::IfThenElse(odd, hn::Neg(y), xx), hn::IfThenElse(odd, xx, y));
        return hn::IfThenElse(hn::Eq(v, hn::Zero(d)), v, r);
    } else {
        // SLEEF xtanf_u1: 3-part Cody-Waite reduction mod pi/2 + minimax polynomial.
        const auto m2pi = hn::Set(d, 0.636619746685028076171875f);
        const auto qf = hn::Round(hn::Mul(v, m2pi));
        const auto qi = hn::ConvertTo(di, qf);
        auto s = hn::MulAdd(qf, hn::Set(d, -1.5707962512969970703125f), v);
        s = hn::MulAdd(qf, hn::Set(d, -7.54978941586159635335e-08f), s);
        s = hn::MulAdd(qf, hn::Set(d, -5.39030252995776476554e-15f), s);
        const auto s2 = hn::Mul(s, s);
        auto p = hn::Set(d, 0.00927245803177356719970703f);
        p = hn::MulAdd(p, s2, hn::Set(d, 0.00331984995864331722259521f));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.0242998078465461730957031f));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.0534495301544666290283203f));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.133383005857467651367188f));
        p = hn::MulAdd(p, s2, hn::Set(d, 0.333331853151321411132812f));
        const auto t = hn::MulAdd(p, hn::Mul(s2, s), s);
        const auto odd = hn::RebindMask(d, hn::Ne(hn::And(qi, hn::Set(di, i32(1))), hn::Zero(di)));
        const auto r = hn::IfThenElse(odd, hn::Div(hn::Set(d, -1.0f), t), t);
        return hn::IfThenElse(hn::Eq(v, hn::Zero(d)), v, r);
    }
}

template <class D, typename ScalarFn, typename Block64Fn>
HWY_INLINE void StoreF32ViaF64Block(D d, hn::VFromD<D> v, f32* out,
                                    ScalarFn&& scalar_fn, Block64Fn&& block64_fn) noexcept {
    constexpr usize kMaxLanes = 64 / sizeof(f32);
    HWY_ALIGN f32 tmp32[kMaxLanes];
    HWY_ALIGN f64 tmp64[kMaxLanes];
    const usize lanes = hn::Lanes(d);
    hn::Store(v, d, tmp32);
    for (usize j = 0; j < lanes; ++j) {
        tmp64[j] = as<f64>(tmp32[j]);
    }
    const hn::ScalableTag<f64> d64;
    const usize lanes64 = hn::Lanes(d64);
    usize k = 0;
    for (; k + lanes64 <= lanes; k += lanes64) {
        block64_fn(d64, hn::Load(d64, tmp64 + k), tmp64 + k);
    }
    for (; k < lanes; ++k) {
        tmp64[k] = scalar_fn(tmp64[k]);
    }
    for (usize j = 0; j < lanes; ++j) {
        out[j] = as<f32>(tmp64[j]);
    }
}

template <class D>
HWY_INLINE void StoreSinBlock(D d, hn::VFromD<D> v, hn::TFromD<D>* out) noexcept {
    using T = hn::TFromD<D>;
    if constexpr (IsSame<T, f32>) {
        StoreF32ViaF64Block(
            d, v, out,
            [](f64 x) noexcept { return keel::sin(x); },
            [](hn::ScalableTag<f64> d64, hn::VFromD<hn::ScalableTag<f64>> v64, f64* dst64) noexcept {
                StoreSinBlock(d64, v64, dst64);
            });
    } else {
        const auto lim = hn::Set(d, SimdMathConsts<T>::kTrigLimit);
        if (HWY_LIKELY(hn::AllTrue(d, hn::Lt(hn::Abs(v), lim)))) {
            hn::StoreU(hn::Sin(d, v), d, out);
        } else {
            const usize lanes = hn::Lanes(d);
            hn::StoreU(v, d, out);
            for (usize j = 0; j < lanes; ++j) {
                out[j] = keel::sin(out[j]);
            }
        }
    }
}

template <class D>
HWY_INLINE void StoreCosBlock(D d, hn::VFromD<D> v, hn::TFromD<D>* out) noexcept {
    using T = hn::TFromD<D>;
    if constexpr (IsSame<T, f32>) {
        StoreF32ViaF64Block(
            d, v, out,
            [](f64 x) noexcept { return keel::cos(x); },
            [](hn::ScalableTag<f64> d64, hn::VFromD<hn::ScalableTag<f64>> v64, f64* dst64) noexcept {
                StoreCosBlock(d64, v64, dst64);
            });
    } else {
        const auto lim = hn::Set(d, SimdMathConsts<T>::kTrigLimit);
        if (HWY_LIKELY(hn::AllTrue(d, hn::Lt(hn::Abs(v), lim)))) {
            hn::StoreU(hn::Cos(d, v), d, out);
        } else {
            const usize lanes = hn::Lanes(d);
            hn::StoreU(v, d, out);
            for (usize j = 0; j < lanes; ++j) {
                out[j] = keel::cos(out[j]);
            }
        }
    }
}

template <class D>
HWY_INLINE void StoreTanBlock(D d, hn::VFromD<D> v, hn::TFromD<D>* out) noexcept {
    using T = hn::TFromD<D>;
    if constexpr (IsSame<T, f32>) {
        StoreF32ViaF64Block(
            d, v, out,
            [](f64 x) noexcept { return keel::tan(x); },
            [](hn::ScalableTag<f64> d64, hn::VFromD<hn::ScalableTag<f64>> v64, f64* dst64) noexcept {
                StoreTanBlock(d64, v64, dst64);
            });
    } else {
        const auto lim = hn::Set(d, SimdMathConsts<T>::kTrigLimit);
        if (HWY_LIKELY(hn::AllTrue(d, hn::Lt(hn::Abs(v), lim)))) {
            hn::StoreU(TanFastVec(d, v), d, out);
        } else {
            const usize lanes = hn::Lanes(d);
            hn::StoreU(v, d, out);
            for (usize j = 0; j < lanes; ++j) {
                out[j] = keel::tan(out[j]);
            }
        }
    }
}

template <class D>
HWY_INLINE void EvalSinCosBlock(D d, hn::VFromD<D> v, hn::VFromD<D>& out_s, hn::VFromD<D>& out_c) noexcept {
    using T = hn::TFromD<D>;
    const auto lim = hn::Set(d, SimdMathConsts<T>::kSinCosFastLimit);
    if (HWY_LIKELY(hn::AllTrue(d, hn::Lt(hn::Abs(v), lim)))) {
        if constexpr (IsSame<T, f64>) {
            out_s = hn::Sin(d, v);
            out_c = hn::Cos(d, v);
        } else {
            hn::SinCos(d, v, out_s, out_c);
        }
    } else {
        constexpr usize kMaxLanes = 64 / sizeof(T);
        HWY_ALIGN T tmp_in[kMaxLanes];
        HWY_ALIGN T tmp_s[kMaxLanes];
        HWY_ALIGN T tmp_c[kMaxLanes];
        const usize lanes = hn::Lanes(d);
        hn::Store(v, d, tmp_in);
        for (usize j = 0; j < lanes; ++j) {
            keel::sincos(tmp_in[j], tmp_s[j], tmp_c[j]);
        }
        out_s = hn::Load(d, tmp_s);
        out_c = hn::Load(d, tmp_c);
    }
}

template <bool Cos, class D>
HWY_INLINE hn::VFromD<D> SinCospiVec(D d, hn::VFromD<D> v) noexcept {
    using T = hn::TFromD<D>;
    const hn::RebindToSigned<D> di;
    if constexpr (IsSame<T, f64>) {
        const auto izero    = hn::Zero(di);
        const auto i_one    = hn::Set(di, i64(1));
        const auto i_two    = hn::Set(di, i64(2));
        const auto i_four   = hn::Set(di, i64(4));
        const auto i_notone = hn::Set(di, ~i64(1));

        const auto big = hn::Ge(hn::Abs(v), hn::Set(d, keel::detail::kSinpiIntThreshold));
        const auto nan = hn::IsNaN(v);
        const auto u = hn::Mul(hn::IfThenZeroElse(hn::Or(big, nan), v), hn::Set(d, 4.0));

        auto qi = hn::ConvertTo(di, u);
        qi = hn::And(hn::Add(qi, hn::IfThenElse(hn::Lt(qi, izero), izero, i_one)), i_notone);

        const auto q_and_2 = hn::And(qi, i_two);
        const auto omask = Cos ? hn::RebindMask(d, hn::Eq(q_and_2, izero))
                               : hn::RebindMask(d, hn::Ne(q_and_2, izero));
        const auto t = hn::Sub(u, hn::ConvertTo(d, qi));
        const auto s = hn::Mul(t, t);

        auto poly = hn::IfThenElse(omask, hn::Set(d, keel::detail::kSinpiPolyO[0]),
                                   hn::Set(d, keel::detail::kSinpiPolyE[0]));
        for (i32 k = 1; k < 8; ++k) {
            poly = hn::MulAdd(poly, s,
                              hn::IfThenElse(omask, hn::Set(d, keel::detail::kSinpiPolyO[k]),
                                             hn::Set(d, keel::detail::kSinpiPolyE[k])));
        }

        auto x = hn::Mul(poly, hn::IfThenElse(omask, s, t));
        x = hn::IfThenElse(omask, hn::Add(x, hn::Set(d, 1.0)), x);

        const auto flip = Cos ? hn::And(hn::Add(qi, i_two), i_four) : hn::And(qi, i_four);
        x = hn::IfThenElse(hn::RebindMask(d, hn::Ne(flip, izero)), hn::Neg(x), x);

        const auto is_zero = hn::Eq(x, hn::Zero(d));
        x = hn::IfThenElse(is_zero, Cos ? hn::Zero(d) : hn::CopySign(hn::Zero(d), v), x);

        const auto qnan = hn::Set(d, kNaN);
        x = hn::IfThenElse(big, Cos ? hn::Set(d, 1.0) : hn::CopySign(hn::Zero(d), v), x);
        x = hn::IfThenElse(hn::IsInf(v), qnan, x);
        return hn::IfThenElse(nan, v, x);
    } else {
        const auto izero    = hn::Zero(di);
        const auto i_one    = hn::Set(di, i32(1));
        const auto i_two    = hn::Set(di, i32(2));
        const auto i_four   = hn::Set(di, i32(4));
        const auto i_notone = hn::Set(di, ~i32(1));

        const auto big = hn::Ge(hn::Abs(v), hn::Set(d, 16777216.0f));
        const auto nan = hn::IsNaN(v);
        const auto u = hn::Mul(hn::IfThenZeroElse(hn::Or(big, nan), v), hn::Set(d, 4.0f));

        auto qi = hn::ConvertTo(di, u);
        qi = hn::And(hn::Add(qi, hn::IfThenElse(hn::Lt(qi, izero), izero, i_one)), i_notone);

        const auto q_and_2 = hn::And(qi, i_two);
        const auto omask = Cos ? hn::RebindMask(d, hn::Eq(q_and_2, izero))
                               : hn::RebindMask(d, hn::Ne(q_and_2, izero));
        const auto t = hn::Sub(u, hn::ConvertTo(d, qi));
        const auto s = hn::Mul(t, t);

        // Degree-8/9 minimax coefficients for sin(pi/4 * t) and cos(pi/4 * t) - 1 on |t| <= 1.
        const f32 o0 =  3.59086045e-06f;
        const f32 o1 = -3.25991887e-04f;
        const f32 o2 =  1.58543442e-02f;
        const f32 o3 = -3.08425138e-01f;

        const f32 e0 = -3.65762042e-05f;
        const f32 e1 =  2.49039457e-03f;
        const f32 e2 = -8.07455122e-02f;
        const f32 e3 =  7.85398163e-01f;

        auto poly = hn::IfThenElse(omask, hn::Set(d, o0), hn::Set(d, e0));
        poly = hn::MulAdd(poly, s, hn::IfThenElse(omask, hn::Set(d, o1), hn::Set(d, e1)));
        poly = hn::MulAdd(poly, s, hn::IfThenElse(omask, hn::Set(d, o2), hn::Set(d, e2)));
        poly = hn::MulAdd(poly, s, hn::IfThenElse(omask, hn::Set(d, o3), hn::Set(d, e3)));

        auto x = hn::Mul(poly, hn::IfThenElse(omask, s, t));
        x = hn::IfThenElse(omask, hn::Add(x, hn::Set(d, 1.0f)), x);

        const auto flip = Cos ? hn::And(hn::Add(qi, i_two), i_four) : hn::And(qi, i_four);
        x = hn::IfThenElse(hn::RebindMask(d, hn::Ne(flip, izero)), hn::Neg(x), x);

        const auto is_zero = hn::Eq(x, hn::Zero(d));
        x = hn::IfThenElse(is_zero, Cos ? hn::Zero(d) : hn::CopySign(hn::Zero(d), v), x);

        const auto qnan = hn::Set(d, kNaNF);
        x = hn::IfThenElse(big, Cos ? hn::Set(d, 1.0f) : hn::CopySign(hn::Zero(d), v), x);
        x = hn::IfThenElse(hn::IsInf(v), qnan, x);
        return hn::IfThenElse(nan, v, x);
    }
}

template <class D>
HWY_INLINE hn::VFromD<D> Exp2Vec(D d, hn::VFromD<D> x) noexcept {
    using T = hn::TFromD<D>;
    const hn::RebindToSigned<D> di;
    if constexpr (IsSame<T, f64>) {
        const auto bias = hn::Set(di, i64(1023));
        auto pow2i = [&](decltype(hn::Zero(di)) q) {
            return hn::BitCast(d, hn::ShiftLeft<52>(hn::Add(q, bias)));
        };
        const auto clamped = hn::Min(hn::Max(x, hn::Set(d, -2000.0)), hn::Set(d, 1024.0));
        const auto qd = hn::Round(clamped);
        const auto qi = hn::ConvertTo(di, qd);
        const auto s = hn::Sub(clamped, qd);
        auto p = hn::Set(d, 0.4434359082926529454e-9);
        p = hn::MulAdd(p, s, hn::Set(d, 0.7073164598085707425e-8));
        p = hn::MulAdd(p, s, hn::Set(d, 0.1017819260921760451e-6));
        p = hn::MulAdd(p, s, hn::Set(d, 0.1321543872511327615e-5));
        p = hn::MulAdd(p, s, hn::Set(d, 0.1525273353517584730e-4));
        p = hn::MulAdd(p, s, hn::Set(d, 0.1540353045101147808e-3));
        p = hn::MulAdd(p, s, hn::Set(d, 0.1333355814670499073e-2));
        p = hn::MulAdd(p, s, hn::Set(d, 0.9618129107597600536e-2));
        p = hn::MulAdd(p, s, hn::Set(d, 0.5550410866482046596e-1));
        p = hn::MulAdd(p, s, hn::Set(d, 0.2402265069591012214e+0));
        p = hn::MulAdd(p, s, hn::Set(d, 0.6931471805599452862e+0));
        p = hn::MulAdd(p, s, hn::Set(d, 1.0));
        const auto q1 = hn::ShiftRight<1>(qi);
        auto r = hn::Mul(hn::Mul(p, pow2i(q1)), pow2i(hn::Sub(qi, q1)));
        r = hn::IfThenElse(hn::Ge(x, hn::Set(d, 1024.0)), hn::Inf(d), r);
        r = hn::IfThenZeroElse(hn::Lt(x, hn::Set(d, -1075.0)), r);
        return hn::IfThenElse(hn::IsNaN(x), x, r);
    } else {
        const auto bias = hn::Set(di, i32(127));
        auto pow2i = [&](decltype(hn::Zero(di)) q) {
            return hn::BitCast(d, hn::ShiftLeft<23>(hn::Add(q, bias)));
        };
        const auto clamped = hn::Min(hn::Max(x, hn::Set(d, -155.0f)), hn::Set(d, 128.0f));
        const auto qd = hn::Round(clamped);
        const auto qi = hn::ConvertTo(di, qd);
        const auto s = hn::Sub(clamped, qd);
        auto p = hn::Set(d, 1.5368778e-4f);
        p = hn::MulAdd(p, s, hn::Set(d, 1.3399959e-3f));
        p = hn::MulAdd(p, s, hn::Set(d, 9.6183466e-3f));
        p = hn::MulAdd(p, s, hn::Set(d, 5.5504128e-2f));
        p = hn::MulAdd(p, s, hn::Set(d, 2.4022651e-1f));
        p = hn::MulAdd(p, s, hn::Set(d, 6.9314718e-1f));
        p = hn::MulAdd(p, s, hn::Set(d, 1.0f));
        const auto q1 = hn::ShiftRight<1>(qi);
        auto r = hn::Mul(hn::Mul(p, pow2i(q1)), pow2i(hn::Sub(qi, q1)));
        r = hn::IfThenElse(hn::Ge(x, hn::Set(d, 128.0f)), hn::Inf(d), r);
        r = hn::IfThenZeroElse(hn::Lt(x, hn::Set(d, -150.0f)), r);
        return hn::IfThenElse(hn::IsNaN(x), x, r);
    }
}

template <class D>
HWY_INLINE hn::VFromD<D> Exp10Vec(D d, hn::VFromD<D> x) noexcept {
    using T = hn::TFromD<D>;
    const hn::RebindToSigned<D> di;
    if constexpr (IsSame<T, f64>) {
        const auto bias = hn::Set(di, i64(1023));
        auto pow2i = [&](decltype(hn::Zero(di)) q) {
            return hn::BitCast(d, hn::ShiftLeft<52>(hn::Add(q, bias)));
        };
        const auto clamped = hn::Min(hn::Max(x, hn::Set(d, -330.0)), hn::Set(d, 309.0));
        const auto qd = hn::Round(hn::Mul(clamped, hn::Set(d, 3.32192809488736218171)));
        const auto qi = hn::ConvertTo(di, qd);
        const auto r = hn::NegMulAdd(
            qd, hn::Set(d, 3.694239077158931e-13),
            hn::NegMulAdd(qd, hn::Set(d, 0.30102999566361177), clamped));
        auto p = hn::Set(d, 0.00024166672554424694);
        p = hn::MulAdd(p, r, hn::Set(d, 0.0011544997789984348));
        p = hn::MulAdd(p, r, hn::Set(d, 0.00501392883377544));
        p = hn::MulAdd(p, r, hn::Set(d, 0.019597694626478524));
        p = hn::MulAdd(p, r, hn::Set(d, 0.06808936507443707));
        p = hn::MulAdd(p, r, hn::Set(d, 0.2069958486968681));
        p = hn::MulAdd(p, r, hn::Set(d, 0.5393829291955814));
        p = hn::MulAdd(p, r, hn::Set(d, 1.171255148912267));
        p = hn::MulAdd(p, r, hn::Set(d, 2.034678592293476));
        p = hn::MulAdd(p, r, hn::Set(d, 2.650949055239199));
        p = hn::MulAdd(p, r, hn::Set(d, 2.302585092994046));
        p = hn::MulAdd(p, r, hn::Set(d, 1.0));
        const auto q1 = hn::ShiftRight<1>(qi);
        auto res = hn::Mul(hn::Mul(p, pow2i(q1)), pow2i(hn::Sub(qi, q1)));
        res = hn::IfThenElse(hn::Gt(x, hn::Set(d, 308.25471555991675)), hn::Inf(d), res);
        res = hn::IfThenZeroElse(hn::Lt(x, hn::Set(d, -324.0)), res);
        return hn::IfThenElse(hn::IsNaN(x), x, res);
    } else {
        const auto bias = hn::Set(di, i32(127));
        auto pow2i = [&](decltype(hn::Zero(di)) q) {
            return hn::BitCast(d, hn::ShiftLeft<23>(hn::Add(q, bias)));
        };
        const auto clamped = hn::Min(hn::Max(x, hn::Set(d, -48.0f)), hn::Set(d, 39.0f));
        const auto qd = hn::Round(hn::Mul(clamped, hn::Set(d, 3.321928024291992f)));
        const auto qi = hn::ConvertTo(di, qd);
        const auto r = hn::NegMulAdd(
            qd, hn::Set(d, 4.605039066518657e-6f),
            hn::NegMulAdd(qd, hn::Set(d, 0.301025390625f), clamped));
        auto p = hn::Set(d, 0.06808936595916748f);
        p = hn::MulAdd(p, r, hn::Set(d, 0.20699584484100342f));
        p = hn::MulAdd(p, r, hn::Set(d, 0.5393829345703125f));
        p = hn::MulAdd(p, r, hn::Set(d, 1.171255111694336f));
        p = hn::MulAdd(p, r, hn::Set(d, 2.0346786975860596f));
        p = hn::MulAdd(p, r, hn::Set(d, 2.650949001312256f));
        p = hn::MulAdd(p, r, hn::Set(d, 2.3025851249694824f));
        p = hn::MulAdd(p, r, hn::Set(d, 1.0f));
        const auto q1 = hn::ShiftRight<1>(qi);
        auto res = hn::Mul(hn::Mul(p, pow2i(q1)), pow2i(hn::Sub(qi, q1)));
        res = hn::IfThenElse(hn::Gt(x, hn::Set(d, 38.5318394f)), hn::Inf(d), res);
        res = hn::IfThenZeroElse(hn::Lt(x, hn::Set(d, -46.0f)), res);
        return hn::IfThenElse(hn::IsNaN(x), x, res);
    }
}

template <class D>
HWY_INLINE void StoreSindBlock(D d, hn::VFromD<D> v, hn::TFromD<D>* out) noexcept {
    using T = hn::TFromD<D>;
    const auto lim = hn::Set(d, SimdMathConsts<T>::kMod360Limit);
    if (HWY_LIKELY(hn::AllTrue(d, hn::Lt(hn::Abs(v), lim)))) {
        const auto c360 = hn::Set(d, as<T>(360));
        const auto q = hn::Trunc(hn::Div(v, c360));
        const auto xr = hn::NegMulAdd(q, c360, v);
        const auto axr = hn::Abs(xr);
        auto r = hn::Sin(d, hn::Mul(xr, hn::Set(d, SimdMathConsts<T>::kDeg2Rad)));
        const auto zero = hn::Zero(d);
        r = hn::IfThenElse(hn::Or(hn::Eq(axr, zero), hn::Eq(axr, hn::Set(d, as<T>(180)))),
                           hn::IfThenElse(hn::Eq(xr, zero), xr, zero), r);
        r = hn::IfThenElse(hn::Or(hn::Eq(xr, hn::Set(d, as<T>(90))), hn::Eq(xr, hn::Set(d, as<T>(-270)))),
                           hn::Set(d, as<T>(1)), r);
        r = hn::IfThenElse(hn::Or(hn::Eq(xr, hn::Set(d, as<T>(-90))), hn::Eq(xr, hn::Set(d, as<T>(270)))),
                           hn::Set(d, as<T>(-1)), r);
        hn::StoreU(r, d, out);
    } else {
        const usize lanes = hn::Lanes(d);
        hn::StoreU(v, d, out);
        for (usize j = 0; j < lanes; ++j) {
            out[j] = keel::sind(out[j]);
        }
    }
}

template <class D>
HWY_INLINE void StoreCosdBlock(D d, hn::VFromD<D> v, hn::TFromD<D>* out) noexcept {
    using T = hn::TFromD<D>;
    const auto lim = hn::Set(d, SimdMathConsts<T>::kMod360Limit);
    if (HWY_LIKELY(hn::AllTrue(d, hn::Lt(hn::Abs(v), lim)))) {
        const auto c360 = hn::Set(d, as<T>(360));
        const auto q = hn::Trunc(hn::Div(v, c360));
        const auto xr = hn::NegMulAdd(q, c360, v);
        const auto axr = hn::Abs(xr);
        auto r = hn::Cos(d, hn::Mul(xr, hn::Set(d, SimdMathConsts<T>::kDeg2Rad)));
        r = hn::IfThenElse(hn::Or(hn::Eq(axr, hn::Set(d, as<T>(90))), hn::Eq(axr, hn::Set(d, as<T>(270)))),
                           hn::Zero(d), r);
        r = hn::IfThenElse(hn::Eq(xr, hn::Zero(d)), hn::Set(d, as<T>(1)), r);
        r = hn::IfThenElse(hn::Eq(axr, hn::Set(d, as<T>(180))), hn::Set(d, as<T>(-1)), r);
        hn::StoreU(r, d, out);
    } else {
        const usize lanes = hn::Lanes(d);
        hn::StoreU(v, d, out);
        for (usize j = 0; j < lanes; ++j) {
            out[j] = keel::cosd(out[j]);
        }
    }
}

template <class D>
HWY_INLINE void StoreTandBlock(D d, hn::VFromD<D> v, hn::TFromD<D>* out) noexcept {
    using T = hn::TFromD<D>;
    const auto lim = hn::Set(d, SimdMathConsts<T>::kMod360Limit);
    if (HWY_LIKELY(hn::AllTrue(d, hn::Lt(hn::Abs(v), lim)))) {
        const auto c360 = hn::Set(d, as<T>(360));
        const auto q = hn::Trunc(hn::Div(v, c360));
        const auto xr = hn::NegMulAdd(q, c360, v);
        const auto axr = hn::Abs(xr);
        auto r = TanFastVec(d, hn::Mul(xr, hn::Set(d, SimdMathConsts<T>::kDeg2Rad)));
        const auto zero = hn::Zero(d);
        r = hn::IfThenElse(hn::Or(hn::Eq(axr, zero), hn::Eq(axr, hn::Set(d, as<T>(180)))),
                           hn::IfThenElse(hn::Eq(xr, zero), xr, zero), r);
        r = hn::IfThenElse(hn::Or(hn::Eq(xr, hn::Set(d, as<T>(90))), hn::Eq(xr, hn::Set(d, as<T>(270)))),
                           hn::Inf(d), r);
        r = hn::IfThenElse(hn::Or(hn::Eq(xr, hn::Set(d, as<T>(-90))), hn::Eq(xr, hn::Set(d, as<T>(-270)))),
                           hn::Neg(hn::Inf(d)), r);
        const auto pos45 = hn::Or(hn::Or(hn::Eq(xr, hn::Set(d, as<T>(45))), hn::Eq(xr, hn::Set(d, as<T>(225)))),
                                  hn::Or(hn::Eq(xr, hn::Set(d, as<T>(-135))), hn::Eq(xr, hn::Set(d, as<T>(-315)))));
        const auto neg45 = hn::Or(hn::Or(hn::Eq(xr, hn::Set(d, as<T>(-45))), hn::Eq(xr, hn::Set(d, as<T>(-225)))),
                                  hn::Or(hn::Eq(xr, hn::Set(d, as<T>(135))), hn::Eq(xr, hn::Set(d, as<T>(315)))));
        r = hn::IfThenElse(pos45, hn::Set(d, as<T>(1)), r);
        r = hn::IfThenElse(neg45, hn::Set(d, as<T>(-1)), r);
        hn::StoreU(r, d, out);
    } else {
        const usize lanes = hn::Lanes(d);
        hn::StoreU(v, d, out);
        for (usize j = 0; j < lanes; ++j) {
            out[j] = keel::tand(out[j]);
        }
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#endif // KEEL_VMATH_SIMD_KERNELS_H_
