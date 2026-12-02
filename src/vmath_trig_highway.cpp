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
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        hn::StoreU(vfn(d, v), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = sfn(in[i]);
    }
}

template <typename T, class BlockFn, class ScalarFn>
HWY_INLINE void UnaryBlockLoop(const T* in, T* out, usize n, BlockFn bfn, ScalarFn sfn) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        bfn(d, v, out + i);
    }
    for (; i < n; ++i) {
        out[i] = sfn(in[i]);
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
void SinImpl(const T* in, T* out, usize n) noexcept {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreSinBlock(d, v, o); },
                   [](T v) { return keel::sin(v); });
}

template <typename T>
void CosImpl(const T* in, T* out, usize n) noexcept {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreCosBlock(d, v, o); },
                   [](T v) { return keel::cos(v); });
}

template <typename T>
void SinCosImpl(const T* in, T* out_sin, T* out_cos, usize n) noexcept {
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
        keel::sincos(in[i], out_sin[i], out_cos[i]);
    }
}

template <typename T>
void TanImpl(const T* in, T* out, usize n) noexcept {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreTanBlock(d, v, o); },
                   [](T v) { return keel::tan(v); });
}

template <typename T>
void AsinImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Asin(d, v); },
              [](T v) { return keel::asin(v); });
}

template <typename T>
void AcosImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Acos(d, v); },
              [](T v) { return keel::acos(v); });
}

template <typename T>
void AtanImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Atan(d, v); },
              [](T v) { return keel::atan(v); });
}

template <typename T>
void Atan2Impl(const T* y, const T* x, T* out, usize n) noexcept {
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
void HypotImpl(const T* a, const T* b, T* out, usize n) noexcept {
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
void SindImpl(const T* in, T* out, usize n) noexcept {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreSindBlock(d, v, o); },
                   [](T v) { return keel::sind(v); });
}

template <typename T>
void CosdImpl(const T* in, T* out, usize n) noexcept {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreCosdBlock(d, v, o); },
                   [](T v) { return keel::cosd(v); });
}

template <typename T>
void TandImpl(const T* in, T* out, usize n) noexcept {
    UnaryBlockLoop(in, out, n,
                   [](auto d, auto v, T* o) { StoreTandBlock(d, v, o); },
                   [](T v) { return keel::tand(v); });
}

template <typename T>
void AsindImpl(const T* in, T* out, usize n) noexcept {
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
void AcosdImpl(const T* in, T* out, usize n) noexcept {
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
void AtandImpl(const T* in, T* out, usize n) noexcept {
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
void Atan2dImpl(const T* y, const T* x, T* out, usize n) noexcept {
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
void SinpiImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SinCospiVec<false>(d, v); },
              [](T v) { return keel::sinpi(v); });
}

template <typename T>
void CospiImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SinCospiVec<true>(d, v); },
              [](T v) { return keel::cospi(v); });
}

// ── Reciprocal Trig ──────────────────────────────────────────────────────────

template <typename T>
void SecImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(hn::Set(d, as<T>(1)), hn::Cos(d, v)); },
              [](T v) { return as<T>(1) / keel::cos(v); });
}

template <typename T>
void CscImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(hn::Set(d, as<T>(1)), hn::Sin(d, v)); },
              [](T v) { return as<T>(1) / keel::sin(v); });
}

template <typename T>
void CotImpl(const T* in, T* out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, in + i);
        hn::VFromD<decltype(d)> vs, vc;
        EvalSinCosBlock(d, v, vs, vc);
        hn::StoreU(hn::Div(vc, vs), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = keel::cos(in[i]) / keel::sin(in[i]);
    }
}

template <typename T>
void SechImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(hn::Set(d, as<T>(1)), SafeCoshVec(d, v)); },
              [](T v) { return as<T>(1) / keel::cosh(v); });
}

template <typename T>
void CschImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(hn::Set(d, as<T>(1)), SafeSinhVec(d, v)); },
              [](T v) { return as<T>(1) / keel::sinh(v); });
}

template <typename T>
void CothImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Div(SafeCoshVec(d, v), SafeSinhVec(d, v)); },
              [](T v) { return keel::cosh(v) / keel::sinh(v); });
}

template <typename T>
void SecdImpl(const T* in, T* out, usize n) noexcept {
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
void CscdImpl(const T* in, T* out, usize n) noexcept {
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
void CotdImpl(const T* in, T* out, usize n) noexcept {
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
void AsecImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Acos(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::acos(as<T>(1) / v); });
}

template <typename T>
void AcscImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Asin(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::asin(as<T>(1) / v); });
}

template <typename T>
void AcotImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return hn::Atan(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::atan(as<T>(1) / v); });
}

template <typename T>
void AsechImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SafeAcoshVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::acosh(as<T>(1) / v); });
}

template <typename T>
void AcschImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SafeAsinhVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::asinh(as<T>(1) / v); });
}

template <typename T>
void AcothImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) { return SafeAtanhVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
              [](T v) { return keel::atanh(as<T>(1) / v); });
}

template <typename T>
void AsecdImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  return hn::Mul(hn::Acos(d, hn::Div(hn::Set(d, as<T>(1)), v)),
                                 hn::Set(d, SimdMathConsts<T>::kRad2Deg));
              },
              [](T v) { return keel::acosd(as<T>(1) / v); });
}

template <typename T>
void AcscdImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  return hn::Mul(hn::Asin(d, hn::Div(hn::Set(d, as<T>(1)), v)),
                                 hn::Set(d, SimdMathConsts<T>::kRad2Deg));
              },
              [](T v) { return keel::asind(as<T>(1) / v); });
}

template <typename T>
void AcotdImpl(const T* in, T* out, usize n) noexcept {
    UnaryLoop(in, out, n,
              [](auto d, auto v) {
                  return hn::Mul(hn::Atan(d, hn::Div(hn::Set(d, as<T>(1)), v)),
                                 hn::Set(d, SimdMathConsts<T>::kRad2Deg));
              },
              [](T v) { return keel::atand(as<T>(1) / v); });
}

// ── Domain-Checked Trig Kernels ──────────────────────────────────────────────

template <typename T>
bool TryAsinImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return hn::Asin(d, v); },
        [](T v) { return detail::in_domain_unit(v); },
        [](T v) { return keel::asin(v); });
}

template <typename T>
bool TryAcosImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Gt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return hn::Acos(d, v); },
        [](T v) { return detail::in_domain_unit(v); },
        [](T v) { return keel::acos(v); });
}

template <typename T>
bool TryAsecImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return hn::Acos(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
        [](T v) { return detail::in_domain_asec(v); },
        [](T v) { return keel::acos(as<T>(1) / v); });
}

template <typename T>
bool TryAcscImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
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
bool TryAsechImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Or(hn::Lt(v, hn::Zero(d)), hn::Gt(v, hn::Set(d, as<T>(1)))); },
        [](auto d, auto v) { return SafeAcoshVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
        [](T v) { return detail::in_domain_asech(v); },
        [](T v) { return keel::acosh(as<T>(1) / v); });
}

template <typename T>
bool TryAcothImpl(const T* in, T* out, usize n, const Atomic<bool>& aborted) noexcept {
    return TryUnaryLoop(
        in, out, n, aborted,
        [](auto d, auto v) { return hn::Lt(hn::Abs(v), hn::Set(d, as<T>(1))); },
        [](auto d, auto v) { return SafeAtanhVec(d, hn::Div(hn::Set(d, as<T>(1)), v)); },
        [](T v) { return detail::in_domain_acoth(v); },
        [](T v) { return keel::atanh(as<T>(1) / v); });
}

#define VMATH_WRAP_UNARY(Name)                                                        \
    void Name##F32(const f32* in, f32* out, usize n) { Name##Impl<f32>(in, out, n); } \
    void Name##F64(const f64* in, f64* out, usize n) { Name##Impl<f64>(in, out, n); }

#define VMATH_WRAP_BINARY(Name)                                                       \
    void Name##F32(const f32* a, const f32* b, f32* out, usize n) { Name##Impl<f32>(a, b, out, n); } \
    void Name##F64(const f64* a, const f64* b, f64* out, usize n) { Name##Impl<f64>(a, b, out, n); }

#define VMATH_WRAP_TRY(Name)                                                          \
    bool Name##F32(const f32* in, f32* out, usize n, const Atomic<bool>& ab) { return Name##Impl<f32>(in, out, n, ab); } \
    bool Name##F64(const f64* in, f64* out, usize n, const Atomic<bool>& ab) { return Name##Impl<f64>(in, out, n, ab); }

void SinCosF32(const f32* in, f32* os, f32* oc, usize n) { SinCosImpl<f32>(in, os, oc, n); }
void SinCosF64(const f64* in, f64* os, f64* oc, usize n) { SinCosImpl<f64>(in, os, oc, n); }

VMATH_WRAP_UNARY(Sin)
VMATH_WRAP_UNARY(Cos)
VMATH_WRAP_UNARY(Tan)
VMATH_WRAP_UNARY(Asin)
VMATH_WRAP_UNARY(Acos)
VMATH_WRAP_UNARY(Atan)
VMATH_WRAP_BINARY(Atan2)
VMATH_WRAP_BINARY(Hypot)
VMATH_WRAP_UNARY(Sind)
VMATH_WRAP_UNARY(Cosd)
VMATH_WRAP_UNARY(Tand)
VMATH_WRAP_UNARY(Asind)
VMATH_WRAP_UNARY(Acosd)
VMATH_WRAP_UNARY(Atand)
VMATH_WRAP_BINARY(Atan2d)
VMATH_WRAP_UNARY(Sinpi)
VMATH_WRAP_UNARY(Cospi)
VMATH_WRAP_UNARY(Sec)
VMATH_WRAP_UNARY(Csc)
VMATH_WRAP_UNARY(Cot)
VMATH_WRAP_UNARY(Sech)
VMATH_WRAP_UNARY(Csch)
VMATH_WRAP_UNARY(Coth)
VMATH_WRAP_UNARY(Secd)
VMATH_WRAP_UNARY(Cscd)
VMATH_WRAP_UNARY(Cotd)
VMATH_WRAP_UNARY(Asec)
VMATH_WRAP_UNARY(Acsc)
VMATH_WRAP_UNARY(Acot)
VMATH_WRAP_UNARY(Asech)
VMATH_WRAP_UNARY(Acsch)
VMATH_WRAP_UNARY(Acoth)
VMATH_WRAP_UNARY(Asecd)
VMATH_WRAP_UNARY(Acscd)
VMATH_WRAP_UNARY(Acotd)

VMATH_WRAP_TRY(TryAsin)
VMATH_WRAP_TRY(TryAcos)
VMATH_WRAP_TRY(TryAsec)
VMATH_WRAP_TRY(TryAcsc)
VMATH_WRAP_TRY(TryAsech)
VMATH_WRAP_TRY(TryAcoth)

#undef VMATH_WRAP_UNARY
#undef VMATH_WRAP_BINARY
#undef VMATH_WRAP_TRY

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

#define VMATH_EXPORT_AND_DEF_UNARY(PubName, Sym)                                      \
    HWY_EXPORT(Sym##F32);                                                             \
    HWY_EXPORT(Sym##F64);                                                             \
    void PubName(const f32* in, f32* out, usize n) noexcept {                         \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [=](usize s, usize e) {                                  \
                                 HWY_DYNAMIC_DISPATCH(Sym##F32)(in + s, out + s, e - s); \
                             });                                                      \
    }                                                                                 \
    void PubName(const f64* in, f64* out, usize n) noexcept {                         \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [=](usize s, usize e) {                                  \
                                 HWY_DYNAMIC_DISPATCH(Sym##F64)(in + s, out + s, e - s); \
                             });                                                      \
    }

#define VMATH_EXPORT_AND_DEF_BINARY(PubName, Sym)                                     \
    HWY_EXPORT(Sym##F32);                                                             \
    HWY_EXPORT(Sym##F64);                                                             \
    void PubName(const f32* a, const f32* b, f32* out, usize n) noexcept {            \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [=](usize s, usize e) {                                  \
                                 HWY_DYNAMIC_DISPATCH(Sym##F32)(a + s, b + s, out + s, e - s); \
                             });                                                      \
    }                                                                                 \
    void PubName(const f64* a, const f64* b, f64* out, usize n) noexcept {            \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [=](usize s, usize e) {                                  \
                                 HWY_DYNAMIC_DISPATCH(Sym##F64)(a + s, b + s, out + s, e - s); \
                             });                                                      \
    }

#define VMATH_EXPORT_AND_DEF_TRY(PubName, Sym)                                        \
    HWY_EXPORT(Sym##F32);                                                             \
    HWY_EXPORT(Sym##F64);                                                             \
    bool PubName(const f32* in, f32* out, usize n) noexcept {                         \
        if (n == 0) return true;                                                      \
        Atomic<bool> aborted{false};                                                  \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [&](usize s, usize e) {                                  \
                                 if (aborted.load(MemoryOrder::Relaxed)) return;      \
                                 if (!HWY_DYNAMIC_DISPATCH(Sym##F32)(in + s, out + s, e - s, aborted)) { \
                                     aborted.store(true, MemoryOrder::Relaxed);       \
                                 }                                                    \
                             });                                                      \
        return !aborted.load(MemoryOrder::Relaxed);                                   \
    }                                                                                 \
    bool PubName(const f64* in, f64* out, usize n) noexcept {                         \
        if (n == 0) return true;                                                      \
        Atomic<bool> aborted{false};                                                  \
        detail::parallel_run(n, detail::kTranscendentalThreshold,                     \
                             [&](usize s, usize e) {                                  \
                                 if (aborted.load(MemoryOrder::Relaxed)) return;      \
                                 if (!HWY_DYNAMIC_DISPATCH(Sym##F64)(in + s, out + s, e - s, aborted)) { \
                                     aborted.store(true, MemoryOrder::Relaxed);       \
                                 }                                                    \
                             });                                                      \
        return !aborted.load(MemoryOrder::Relaxed);                                   \
    }

HWY_EXPORT(SinCosF32);
HWY_EXPORT(SinCosF64);

void sincos(const f32* in, f32* out_sin, f32* out_cos, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
                         [=](usize s, usize e) {
                             HWY_DYNAMIC_DISPATCH(SinCosF32)(in + s, out_sin + s, out_cos + s, e - s);
                         });
}

void sincos(const f64* in, f64* out_sin, f64* out_cos, usize n) noexcept {
    detail::parallel_run(n, detail::kTranscendentalThreshold,
                         [=](usize s, usize e) {
                             HWY_DYNAMIC_DISPATCH(SinCosF64)(in + s, out_sin + s, out_cos + s, e - s);
                         });
}

VMATH_EXPORT_AND_DEF_UNARY(sin,   Sin)
VMATH_EXPORT_AND_DEF_UNARY(cos,   Cos)
VMATH_EXPORT_AND_DEF_UNARY(tan,   Tan)
VMATH_EXPORT_AND_DEF_UNARY(asin,  Asin)
VMATH_EXPORT_AND_DEF_UNARY(acos,  Acos)
VMATH_EXPORT_AND_DEF_UNARY(atan,  Atan)
VMATH_EXPORT_AND_DEF_BINARY(atan2, Atan2)
VMATH_EXPORT_AND_DEF_BINARY(hypot, Hypot)

VMATH_EXPORT_AND_DEF_UNARY(sind,  Sind)
VMATH_EXPORT_AND_DEF_UNARY(cosd,  Cosd)
VMATH_EXPORT_AND_DEF_UNARY(tand,  Tand)
VMATH_EXPORT_AND_DEF_UNARY(asind, Asind)
VMATH_EXPORT_AND_DEF_UNARY(acosd, Acosd)
VMATH_EXPORT_AND_DEF_UNARY(atand, Atand)
VMATH_EXPORT_AND_DEF_BINARY(atan2d, Atan2d)

VMATH_EXPORT_AND_DEF_UNARY(sinpi, Sinpi)
VMATH_EXPORT_AND_DEF_UNARY(cospi, Cospi)

VMATH_EXPORT_AND_DEF_UNARY(sec,   Sec)
VMATH_EXPORT_AND_DEF_UNARY(csc,   Csc)
VMATH_EXPORT_AND_DEF_UNARY(cot,   Cot)
VMATH_EXPORT_AND_DEF_UNARY(sech,  Sech)
VMATH_EXPORT_AND_DEF_UNARY(csch,  Csch)
VMATH_EXPORT_AND_DEF_UNARY(coth,  Coth)
VMATH_EXPORT_AND_DEF_UNARY(secd,  Secd)
VMATH_EXPORT_AND_DEF_UNARY(cscd,  Cscd)
VMATH_EXPORT_AND_DEF_UNARY(cotd,  Cotd)
VMATH_EXPORT_AND_DEF_UNARY(asec,  Asec)
VMATH_EXPORT_AND_DEF_UNARY(acsc,  Acsc)
VMATH_EXPORT_AND_DEF_UNARY(acot,  Acot)
VMATH_EXPORT_AND_DEF_UNARY(asech, Asech)
VMATH_EXPORT_AND_DEF_UNARY(acsch, Acsch)
VMATH_EXPORT_AND_DEF_UNARY(acoth, Acoth)
VMATH_EXPORT_AND_DEF_UNARY(asecd, Asecd)
VMATH_EXPORT_AND_DEF_UNARY(acscd, Acscd)
VMATH_EXPORT_AND_DEF_UNARY(acotd, Acotd)

VMATH_EXPORT_AND_DEF_TRY(try_asin,  TryAsin)
VMATH_EXPORT_AND_DEF_TRY(try_acos,  TryAcos)
VMATH_EXPORT_AND_DEF_TRY(try_asec,  TryAsec)
VMATH_EXPORT_AND_DEF_TRY(try_acsc,  TryAcsc)
VMATH_EXPORT_AND_DEF_TRY(try_asech, TryAsech)
VMATH_EXPORT_AND_DEF_TRY(try_acoth, TryAcoth)

#undef VMATH_EXPORT_AND_DEF_UNARY
#undef VMATH_EXPORT_AND_DEF_BINARY
#undef VMATH_EXPORT_AND_DEF_TRY

} // namespace keel::vmath

#endif // HWY_ONCE
