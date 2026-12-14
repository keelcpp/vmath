#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_trig_highway.cpp"
#include <hwy/foreach_target.h>
#include "vmath_simd_kernels.h"

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T, class VecFn, class ScalarFn>
HWY_INLINE void UnaryLoop(const T* in, T* out, usize n, VecFn vfn, ScalarFn sfn) noexcept {
    keel::unused(sfn);
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        hn::StoreU(vfn(d, v), d, out + i);
    }
    if (i < n) {
        const usize rem = n - i;
        const auto v = hn::LoadN(d, in + i, rem);
        hn::StoreN(vfn(d, v), d, out + i, rem);
    }
}

template <typename T, class BlockFn, class ScalarFn>
HWY_INLINE void UnaryBlockLoop(const T* in, T* out, usize n, BlockFn bfn, ScalarFn sfn) noexcept {
    keel::unused(sfn);
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        bfn(d, v, out + i);
    }
    if (i < n) {
        constexpr usize kMaxLanes = 64 / sizeof(T);
        HWY_ALIGN T tmp_out[kMaxLanes];
        const usize rem = n - i;
        const auto v = hn::LoadN(d, in + i, rem);
        bfn(d, v, tmp_out);
        hn::StoreN(hn::Load(d, tmp_out), d, out + i, rem);
    }
}

template <typename T, class BadMaskFn, class VecFn, class ScalarDomainFn, class ScalarFn>
HWY_INLINE bool TryUnaryLoop(const T* in, T* out, usize n, const Atomic<bool>& aborted,
                             BadMaskFn bad_mask, VecFn vfn,
                             ScalarDomainFn sdom, ScalarFn sfn) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        if ((i & 1023u) == 0u && aborted.load(MemoryOrder::Relaxed)) {
            return false;
        }
        const auto v = hn::LoadU(d, in + i);
        if (HWY_UNLIKELY(!hn::AllFalse(d, bad_mask(d, v)))) {
            return false;
        }
        hn::StoreU(vfn(d, v), d, out + i);
    }
    for (; i < n; ++i) {
        const T v = in[i];
        if (!sdom(v)) {
            return false;
        }
        out[i] = sfn(v);
    }
    return true;
}

template <typename T>
void SinImpl(const T* in, T* out, usize n) {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreSinBlock(d, v, o); },
                   [](T v) {
                       if constexpr (IsSame<T, f32>) return as<f32>(keel::sin(as<f64>(v)));
                       else return keel::sin(v);
                   });
}

template <typename T>
void CosImpl(const T* in, T* out, usize n) {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreCosBlock(d, v, o); },
                   [](T v) {
                       if constexpr (IsSame<T, f32>) return as<f32>(keel::cos(as<f64>(v)));
                       else return keel::cos(v);
                   });
}

template <typename T>
void SinCosImpl(const T* in, T* out_sin, T* out_cos, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        hn::VFromD<decltype(d)> vs, vc;
        EvalSinCosBlock(d, v, vs, vc);
        hn::StoreU(vs, d, out_sin + i);
        hn::StoreU(vc, d, out_cos + i);
    }
    for (; i < n; ++i) {
        if constexpr (IsSame<T, f32>) {
            f64 ss = 0.0, cc = 0.0;
            keel::sincos(as<f64>(in[i]), ss, cc);
            out_sin[i] = as<f32>(ss);
            out_cos[i] = as<f32>(cc);
        } else {
            keel::sincos(in[i], out_sin[i], out_cos[i]);
        }
    }
}

template <typename T>
void TanImpl(const T* in, T* out, usize n) {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreTanBlock(d, v, o); },
                   [](T v) {
                       if constexpr (IsSame<T, f32>) return as<f32>(keel::tan(as<f64>(v)));
                       else return keel::tan(v);
                   });
}

template <typename T>
void AsinImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Asin(d, v); },
              [](T v) { return keel::asin(v); });
}

template <typename T>
void AcosImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Acos(d, v); },
              [](T v) { return keel::acos(v); });
}

template <typename T>
void AtanImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Atan(d, v); },
              [](T v) { return keel::atan(v); });
}

template <typename T>
void Atan2Impl(const T* y, const T* x, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vy = hn::LoadU(d, y + i);
        const auto vx = hn::LoadU(d, x + i);
        hn::StoreU(hn::Atan2(d, vy, vx), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::atan2(y[i], x[i]);
    }
}

template <typename T>
void HypotImpl(const T* a, const T* b, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto va = hn::LoadU(d, a + i);
        const auto vb = hn::LoadU(d, b + i);
        hn::StoreU(hn::Hypot(d, va, vb), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::hypot(a[i], b[i]);
    }
}

template <typename T>
void SindImpl(const T* in, T* out, usize n) {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreSindBlock(d, v, o); },
                   [](T v) { return keel::sind(v); });
}

template <typename T>
void CosdImpl(const T* in, T* out, usize n) {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreCosdBlock(d, v, o); },
                   [](T v) { return keel::cosd(v); });
}

template <typename T>
void TandImpl(const T* in, T* out, usize n) {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreTandBlock(d, v, o); },
                   [](T v) { return keel::tand(v); });
}

template <typename T>
void AsindImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  auto r = hn::Mul(hn::Asin(d, v), hn::Set(d, SimdMathConsts<T>::kRad2Deg));
                  r = hn::IfThenElse(hn::Eq(v, hn::Set(d, as<T>(1))), hn::Set(d, as<T>(90)), r);
                  r = hn::IfThenElse(hn::Eq(v, hn::Set(d, as<T>(-1))), hn::Set(d, as<T>(-90)), r);
                  return hn::IfThenElse(hn::Eq(v, hn::Zero(d)), v, r);
              },
              [](T v) { return keel::asind(v); });
}

template <typename T>
void AcosdImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  auto r = hn::Mul(hn::Acos(d, v), hn::Set(d, SimdMathConsts<T>::kRad2Deg));
                  r = hn::IfThenElse(hn::Eq(v, hn::Set(d, as<T>(1))), hn::Zero(d), r);
                  r = hn::IfThenElse(hn::Eq(v, hn::Zero(d)), hn::Set(d, as<T>(90)), r);
                  return hn::IfThenElse(hn::Eq(v, hn::Set(d, as<T>(-1))), hn::Set(d, as<T>(180)), r);
              },
              [](T v) { return keel::acosd(v); });
}

template <typename T>
void AtandImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  auto r = hn::Mul(hn::Atan(d, v), hn::Set(d, SimdMathConsts<T>::kRad2Deg));
                  r = hn::IfThenElse(hn::Eq(v, hn::Set(d, as<T>(1))), hn::Set(d, as<T>(45)), r);
                  r = hn::IfThenElse(hn::Eq(v, hn::Set(d, as<T>(-1))), hn::Set(d, as<T>(-45)), r);
                  return hn::IfThenElse(hn::Eq(v, hn::Zero(d)), v, r);
              },
              [](T v) { return keel::atand(v); });
}

template <typename T>
void Atan2dImpl(const T* y, const T* x, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto k = hn::Set(d, SimdMathConsts<T>::kRad2Deg);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto vy = hn::LoadU(d, y + i);
        const auto vx = hn::LoadU(d, x + i);
        hn::StoreU(hn::Mul(hn::Atan2(d, vy, vx), k), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::atan2d(y[i], x[i]);
    }
}

template <typename T>
void SinpiImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SinCospiVec<false>(d, v); },
              [](T v) { return keel::sinpi(v); });
}

template <typename T>
void CospiImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SinCospiVec<true>(d, v); },
              [](T v) { return keel::cospi(v); });
}

template <typename T>
void SecImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(hn::Set(d, as<T>(1)), hn::Cos(d, v)); },
              [](T v) { return as<T>(1) / keel::cos(v); });
}

template <typename T>
void CscImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(hn::Set(d, as<T>(1)), hn::Sin(d, v)); },
              [](T v) { return as<T>(1) / keel::sin(v); });
}

template <typename T>
void CotImpl(const T* in, T* out, usize n) {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) {
                       StoreTanBlock(d, v, o);
                       hn::StoreU(hn::Div(hn::Set(d, as<T>(1)), hn::LoadU(d, o)), d, o);
                   },
                   [](T v) { return as<T>(1) / keel::tan(v); });
}

template <typename T>
void SechImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(hn::Set(d, as<T>(1)), SafeCoshVec(d, v)); },
              [](T v) { return as<T>(1) / keel::cosh(v); });
}

template <typename T>
void CschImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(hn::Set(d, as<T>(1)), SafeSinhVec(d, v)); },
              [](T v) { return as<T>(1) / keel::sinh(v); });
}

template <typename T>
void CothImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(SafeCoshVec(d, v), SafeSinhVec(d, v)); },
              [](T v) { return keel::cosh(v) / keel::sinh(v); });
}

template <typename T>
void SecdImpl(const T* in, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto one = hn::Set(d, as<T>(1));
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        StoreCosdBlock(d, v, out + i);
        hn::StoreU(hn::Div(one, hn::LoadU(d, out + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = as<T>(1) / keel::cosd(in[i]);
    }
}

template <typename T>
void CscdImpl(const T* in, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto one = hn::Set(d, as<T>(1));
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        StoreSindBlock(d, v, out + i);
        hn::StoreU(hn::Div(one, hn::LoadU(d, out + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = as<T>(1) / keel::sind(in[i]);
    }
}

template <typename T>
void CotdImpl(const T* in, T* out, usize n) {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    constexpr usize kMaxLanes = 64 / sizeof(T);
    HWY_ALIGN T tmp_s[kMaxLanes];
    HWY_ALIGN T tmp_c[kMaxLanes];
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        StoreSindBlock(d, v, tmp_s);
        StoreCosdBlock(d, v, tmp_c);
        hn::StoreU(hn::Div(hn::Load(d, tmp_c), hn::Load(d, tmp_s)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::cosd(in[i]) / keel::sind(in[i]);
    }
}

template <typename T>
void AsecImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Acos(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::acos(as<T>(1) / v); });
}

template <typename T>
void AcscImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Asin(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::asin(as<T>(1) / v); });
}

template <typename T>
void AcotImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Atan(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::atan(as<T>(1) / v); });
}

template <typename T>
void AsechImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SafeAcoshVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::acosh(as<T>(1) / v); });
}

template <typename T>
void AcschImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SafeAsinhVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::asinh(as<T>(1) / v); });
}

template <typename T>
void AcothImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SafeAtanhVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::atanh(as<T>(1) / v); });
}

template <typename T>
void AsecdImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  return hn::Mul(hn::Acos(d, hn::Div(hn::Set(d, as<T>(1)), v)),
                                 hn::Set(d, SimdMathConsts<T>::kRad2Deg));
              },
              [](T v) { return keel::acosd(as<T>(1) / v); });
}

template <typename T>
void AcscdImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  return hn::Mul(hn::Asin(d, hn::Div(hn::Set(d, as<T>(1)), v)),
                                 hn::Set(d, SimdMathConsts<T>::kRad2Deg));
              },
              [](T v) { return keel::asind(as<T>(1) / v); });
}

template <typename T>
void AcotdImpl(const T* in, T* out, usize n) {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  return hn::Mul(hn::Atan(d, hn::Div(hn::Set(d, as<T>(1)), v)),
                                 hn::Set(d, SimdMathConsts<T>::kRad2Deg));
              },
              [](T v) { return keel::atand(as<T>(1) / v); });
}

template <typename T>
bool TryAsinImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return hn::Asin(d, v); },
        [](T v) { return detail::in_domain_unit(v); },
        [](T v) { return keel::asin(v); });
}

template <typename T>
bool TryAcosImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return hn::Acos(d, v); },
        [](T v) { return detail::in_domain_unit(v); },
        [](T v) { return keel::acos(v); });
}

template <typename T>
bool TryAsecImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return hn::Acos(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
        [](T v) { return detail::in_domain_asec(v); },
        [](T v) { return keel::acos(as<T>(1) / v); });
}

template <typename T>
bool TryAcscImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) {
            const auto av = hn::Abs(v);
            return hn::And(hn::Gt(av, hn::Zero(d)), hn::Lt(av, hn::Set(d, as<T>(1))));
        },
        [](auto d, auto v) { return hn::Asin(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
        [](T v) { return detail::in_domain_acsc(v); },
        [](T v) { return keel::asin(as<T>(1) / v); });
}

template <typename T>
bool TryAsechImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Or(hn::Lt(v, hn::Zero(d)), hn::Gt(v, hn::Set(d, as<T>(1)))); },
        [](auto d, auto v) { return SafeAcoshVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
        [](T v) { return detail::in_domain_asech(v); },
        [](T v) { return keel::acosh(as<T>(1) / v); });
}

template <typename T>
bool TryAcothImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return SafeAtanhVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
        [](T v) { return detail::in_domain_acoth(v); },
        [](T v) { return keel::atanh(as<T>(1) / v); });
}

template <typename T>
bool TryAsecdImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) {
            return hn::Mul(hn::Acos(d, hn::Div(hn::Set(d, as<T>(1)), v)),
                           hn::Set(d, SimdMathConsts<T>::kRad2Deg));
        },
        [](T v) { return detail::in_domain_asec(v); },
        [](T v) { return keel::acosd(as<T>(1) / v); });
}

template <typename T>
bool TryAcscdImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) {
            const auto av = hn::Abs(v);
            return hn::And(hn::Gt(av, hn::Zero(d)), hn::Lt(av, hn::Set(d, as<T>(1))));
        },
        [](auto d, auto v) {
            return hn::Mul(hn::Asin(d, hn::Div(hn::Set(d, as<T>(1)), v)),
                           hn::Set(d, SimdMathConsts<T>::kRad2Deg));
        },
        [](T v) { return detail::in_domain_acsc(v); },
        [](T v) { return keel::asind(as<T>(1) / v); });
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

namespace {

template <typename T>
inline void dispatch_unary_trans(const T* in, T* out, usize n, void (*kernel)(const T*, T*, usize)) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(in + s, out + s, e - s);
    });
}

template <typename T>
inline void dispatch_binary_trans(
    const T* a, const T* b, T* out, usize n, void (*kernel)(const T*, const T*, T*, usize)) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(a + s, b + s, out + s, e - s);
    });
}

template <typename T>
inline bool dispatch_try_trans(
    const T* in, T* out, usize n, bool (*kernel)(const T*, T*, usize, const Atomic<bool>&)) noexcept {
    if (n == 0) return true;
    Atomic<bool> aborted{false};
    detail::parallel_run(n, detail::kTranscendentalThreshold, [&](usize s, usize e) {
        if (aborted.load(MemoryOrder::Relaxed)) return;
        if (!kernel(in + s, out + s, e - s, aborted)) {
            aborted.store(true, MemoryOrder::Relaxed);
        }
    });
    return !aborted.load(MemoryOrder::Relaxed);
}

} // namespace

template <RealScalar T>
void sin(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SinTable, SinImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(SinTable));
}

template <RealScalar T>
void cos(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CosTable, CosImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CosTable));
}

template <RealScalar T>
void sincos(const T* in, T* out_sin, T* out_cos, usize n) noexcept {
    HWY_EXPORT_T(SinCosTable, SinCosImpl<T>);
    const auto kernel = HWY_DYNAMIC_POINTER_T(SinCosTable);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) {
        kernel(in + s, out_sin + s, out_cos + s, e - s);
    });
}

template <RealScalar T>
void tan(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TanTable, TanImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TanTable));
}

template <RealScalar T>
void asin(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AsinTable, AsinImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AsinTable));
}

template <RealScalar T>
void acos(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcosTable, AcosImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AcosTable));
}

template <RealScalar T>
void atan(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AtanTable, AtanImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AtanTable));
}

template <RealScalar T>
void atan2(const T* y, const T* x, T* out, usize n) noexcept {
    HWY_EXPORT_T(Atan2Table, Atan2Impl<T>);
    dispatch_binary_trans(y, x, out, n, HWY_DYNAMIC_POINTER_T(Atan2Table));
}

template <RealScalar T>
void hypot(const T* a, const T* b, T* out, usize n) noexcept {
    HWY_EXPORT_T(HypotTable, HypotImpl<T>);
    dispatch_binary_trans(a, b, out, n, HWY_DYNAMIC_POINTER_T(HypotTable));
}

template <RealScalar T>
void sind(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SindTable, SindImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(SindTable));
}

template <RealScalar T>
void cosd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CosdTable, CosdImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CosdTable));
}

template <RealScalar T>
void tand(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TandTable, TandImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TandTable));
}

template <RealScalar T>
void asind(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AsindTable, AsindImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AsindTable));
}

template <RealScalar T>
void acosd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcosdTable, AcosdImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AcosdTable));
}

template <RealScalar T>
void atand(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AtandTable, AtandImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AtandTable));
}

template <RealScalar T>
void atan2d(const T* y, const T* x, T* out, usize n) noexcept {
    HWY_EXPORT_T(Atan2dTable, Atan2dImpl<T>);
    dispatch_binary_trans(y, x, out, n, HWY_DYNAMIC_POINTER_T(Atan2dTable));
}

template <RealScalar T>
void sinpi(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SinpiTable, SinpiImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(SinpiTable));
}

template <RealScalar T>
void cospi(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CospiTable, CospiImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CospiTable));
}

template <RealScalar T>
void sec(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SecTable, SecImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(SecTable));
}

template <RealScalar T>
void csc(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CscTable, CscImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CscTable));
}

template <RealScalar T>
void cot(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CotTable, CotImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CotTable));
}

template <RealScalar T>
void sech(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SechTable, SechImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(SechTable));
}

template <RealScalar T>
void csch(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CschTable, CschImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CschTable));
}

template <RealScalar T>
void coth(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CothTable, CothImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CothTable));
}

template <RealScalar T>
void secd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(SecdTable, SecdImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(SecdTable));
}

template <RealScalar T>
void cscd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CscdTable, CscdImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CscdTable));
}

template <RealScalar T>
void cotd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(CotdTable, CotdImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(CotdTable));
}

template <RealScalar T>
void asec(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AsecTable, AsecImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AsecTable));
}

template <RealScalar T>
void acsc(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcscTable, AcscImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AcscTable));
}

template <RealScalar T>
void acot(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcotTable, AcotImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AcotTable));
}

template <RealScalar T>
void asech(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AsechTable, AsechImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AsechTable));
}

template <RealScalar T>
void acsch(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcschTable, AcschImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AcschTable));
}

template <RealScalar T>
void acoth(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcothTable, AcothImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AcothTable));
}

template <RealScalar T>
void asecd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AsecdTable, AsecdImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AsecdTable));
}

template <RealScalar T>
void acscd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcscdTable, AcscdImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AcscdTable));
}

template <RealScalar T>
void acotd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(AcotdTable, AcotdImpl<T>);
    dispatch_unary_trans(in, out, n, HWY_DYNAMIC_POINTER_T(AcotdTable));
}

template <RealScalar T>
bool try_asin(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAsinTable, TryAsinImpl<T>);
    return dispatch_try_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TryAsinTable));
}

template <RealScalar T>
bool try_acos(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAcosTable, TryAcosImpl<T>);
    return dispatch_try_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TryAcosTable));
}

template <RealScalar T>
bool try_asec(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAsecTable, TryAsecImpl<T>);
    return dispatch_try_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TryAsecTable));
}

template <RealScalar T>
bool try_acsc(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAcscTable, TryAcscImpl<T>);
    return dispatch_try_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TryAcscTable));
}

template <RealScalar T>
bool try_asech(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAsechTable, TryAsechImpl<T>);
    return dispatch_try_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TryAsechTable));
}

template <RealScalar T>
bool try_acoth(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAcothTable, TryAcothImpl<T>);
    return dispatch_try_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TryAcothTable));
}

template <RealScalar T>
bool try_asecd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAsecdTable, TryAsecdImpl<T>);
    return dispatch_try_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TryAsecdTable));
}

template <RealScalar T>
bool try_acscd(const T* in, T* out, usize n) noexcept {
    HWY_EXPORT_T(TryAcscdTable, TryAcscdImpl<T>);
    return dispatch_try_trans(in, out, n, HWY_DYNAMIC_POINTER_T(TryAcscdTable));
}

template void sin<f32>(const f32*, f32*, usize) noexcept;
template void sin<f64>(const f64*, f64*, usize) noexcept;
template void cos<f32>(const f32*, f32*, usize) noexcept;
template void cos<f64>(const f64*, f64*, usize) noexcept;
template void sincos<f32>(const f32*, f32*, f32*, usize) noexcept;
template void sincos<f64>(const f64*, f64*, f64*, usize) noexcept;
template void tan<f32>(const f32*, f32*, usize) noexcept;
template void tan<f64>(const f64*, f64*, usize) noexcept;
template void asin<f32>(const f32*, f32*, usize) noexcept;
template void asin<f64>(const f64*, f64*, usize) noexcept;
template void acos<f32>(const f32*, f32*, usize) noexcept;
template void acos<f64>(const f64*, f64*, usize) noexcept;
template void atan<f32>(const f32*, f32*, usize) noexcept;
template void atan<f64>(const f64*, f64*, usize) noexcept;
template void atan2<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void atan2<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void hypot<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void hypot<f64>(const f64*, const f64*, f64*, usize) noexcept;

template void sind<f32>(const f32*, f32*, usize) noexcept;
template void sind<f64>(const f64*, f64*, usize) noexcept;
template void cosd<f32>(const f32*, f32*, usize) noexcept;
template void cosd<f64>(const f64*, f64*, usize) noexcept;
template void tand<f32>(const f32*, f32*, usize) noexcept;
template void tand<f64>(const f64*, f64*, usize) noexcept;
template void asind<f32>(const f32*, f32*, usize) noexcept;
template void asind<f64>(const f64*, f64*, usize) noexcept;
template void acosd<f32>(const f32*, f32*, usize) noexcept;
template void acosd<f64>(const f64*, f64*, usize) noexcept;
template void atand<f32>(const f32*, f32*, usize) noexcept;
template void atand<f64>(const f64*, f64*, usize) noexcept;
template void atan2d<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void atan2d<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void sinpi<f32>(const f32*, f32*, usize) noexcept;
template void sinpi<f64>(const f64*, f64*, usize) noexcept;
template void cospi<f32>(const f32*, f32*, usize) noexcept;
template void cospi<f64>(const f64*, f64*, usize) noexcept;

template void sec<f32>(const f32*, f32*, usize) noexcept;
template void sec<f64>(const f64*, f64*, usize) noexcept;
template void csc<f32>(const f32*, f32*, usize) noexcept;
template void csc<f64>(const f64*, f64*, usize) noexcept;
template void cot<f32>(const f32*, f32*, usize) noexcept;
template void cot<f64>(const f64*, f64*, usize) noexcept;
template void sech<f32>(const f32*, f32*, usize) noexcept;
template void sech<f64>(const f64*, f64*, usize) noexcept;
template void csch<f32>(const f32*, f32*, usize) noexcept;
template void csch<f64>(const f64*, f64*, usize) noexcept;
template void coth<f32>(const f32*, f32*, usize) noexcept;
template void coth<f64>(const f64*, f64*, usize) noexcept;
template void secd<f32>(const f32*, f32*, usize) noexcept;
template void secd<f64>(const f64*, f64*, usize) noexcept;
template void cscd<f32>(const f32*, f32*, usize) noexcept;
template void cscd<f64>(const f64*, f64*, usize) noexcept;
template void cotd<f32>(const f32*, f32*, usize) noexcept;
template void cotd<f64>(const f64*, f64*, usize) noexcept;
template void asec<f32>(const f32*, f32*, usize) noexcept;
template void asec<f64>(const f64*, f64*, usize) noexcept;
template void acsc<f32>(const f32*, f32*, usize) noexcept;
template void acsc<f64>(const f64*, f64*, usize) noexcept;
template void acot<f32>(const f32*, f32*, usize) noexcept;
template void acot<f64>(const f64*, f64*, usize) noexcept;
template void asech<f32>(const f32*, f32*, usize) noexcept;
template void asech<f64>(const f64*, f64*, usize) noexcept;
template void acsch<f32>(const f32*, f32*, usize) noexcept;
template void acsch<f64>(const f64*, f64*, usize) noexcept;
template void acoth<f32>(const f32*, f32*, usize) noexcept;
template void acoth<f64>(const f64*, f64*, usize) noexcept;
template void asecd<f32>(const f32*, f32*, usize) noexcept;
template void asecd<f64>(const f64*, f64*, usize) noexcept;
template void acscd<f32>(const f32*, f32*, usize) noexcept;
template void acscd<f64>(const f64*, f64*, usize) noexcept;
template void acotd<f32>(const f32*, f32*, usize) noexcept;
template void acotd<f64>(const f64*, f64*, usize) noexcept;

template bool try_asin<f32>(const f32*, f32*, usize) noexcept;
template bool try_asin<f64>(const f64*, f64*, usize) noexcept;
template bool try_acos<f32>(const f32*, f32*, usize) noexcept;
template bool try_acos<f64>(const f64*, f64*, usize) noexcept;
template bool try_asec<f32>(const f32*, f32*, usize) noexcept;
template bool try_asec<f64>(const f64*, f64*, usize) noexcept;
template bool try_acsc<f32>(const f32*, f32*, usize) noexcept;
template bool try_acsc<f64>(const f64*, f64*, usize) noexcept;
template bool try_asech<f32>(const f32*, f32*, usize) noexcept;
template bool try_asech<f64>(const f64*, f64*, usize) noexcept;
template bool try_acoth<f32>(const f32*, f32*, usize) noexcept;
template bool try_acoth<f64>(const f64*, f64*, usize) noexcept;
template bool try_asecd<f32>(const f32*, f32*, usize) noexcept;
template bool try_asecd<f64>(const f64*, f64*, usize) noexcept;
template bool try_acscd<f32>(const f32*, f32*, usize) noexcept;
template bool try_acscd<f64>(const f64*, f64*, usize) noexcept;

} // namespace keel::vmath

#endif // HWY_ONCE
