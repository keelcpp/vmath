#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_convert_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename DstInt>
HWY_INLINE DstInt SaturateRoundScalar(f64 v) noexcept {
    if (keel::is_nan(v)) return as<DstInt>(0);
    v = keel::round(v);
    constexpr f64 lo = as<f64>(Limits<DstInt>::kMin);
    constexpr f64 hi = as<f64>(Limits<DstInt>::kMax);
    if (v <= lo) return Limits<DstInt>::kMin;
    if (v >= hi) return Limits<DstInt>::kMax;
    return as<DstInt>(v);
}

#if HWY_TARGET != HWY_SCALAR
template <class D, class V>
HWY_INLINE V RoundHalfAwayVec(D d, V v) noexcept {
    const auto half = hn::Set(d, 0.5);
    const auto one = hn::Set(d, 1.0);
    const auto t = hn::Trunc(v);
    const auto f = hn::Sub(v, t);
    return hn::IfThenElse(hn::Ge(hn::Abs(f), half), hn::Add(t, hn::CopySign(one, v)), t);
}

template <class D, class V>
HWY_INLINE V RoundHalfAwayNonnegVec(D d, V v) noexcept {
    const auto half = hn::Set(d, 0.5);
    const auto one = hn::Set(d, 1.0);
    const auto t = hn::Floor(v);
    return hn::IfThenElse(hn::Ge(hn::Sub(v, t), half), hn::Add(t, one), t);
}
#endif

// ── Float <-> Float ──────────────────────────────────────────────────────────

void ConvertF32ToF64Loop(const f32* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<f32, decltype(d64)> d32;
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::PromoteTo(d64, hn::LoadU(d32, in + i)), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]);
}

void ConvertF64ToF32Loop(const f64* HWY_RESTRICT in, f32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<f32, decltype(d64)> d32;
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::DemoteTo(d32, hn::LoadU(d64, in + i)), d32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f32>(in[i]);
}

// ── Integer -> f64 ───────────────────────────────────────────────────────────

void ConvertI8ToF64Loop(const i8* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<i32, decltype(d64)> di32;
    const hn::Rebind<i8, decltype(d64)> di8;
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::PromoteTo(d64, hn::PromoteTo(di32, hn::LoadU(di8, in + i))), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]);
}

void ConvertI16ToF64Loop(const i16* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<i32, decltype(d64)> di32;
    const hn::Rebind<i16, decltype(d64)> di16;
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::PromoteTo(d64, hn::PromoteTo(di32, hn::LoadU(di16, in + i))), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]);
}

void ConvertI32ToF64Loop(const i32* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<i32, decltype(d64)> di32;
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::PromoteTo(d64, hn::LoadU(di32, in + i)), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]);
}

void ConvertU8ToF64Loop(const u8* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<u32, decltype(d64)> du32;
    const hn::Rebind<u8, decltype(d64)> du8;
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::PromoteTo(d64, hn::PromoteTo(du32, hn::LoadU(du8, in + i))), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]);
}

void ConvertU16ToF64Loop(const u16* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<u32, decltype(d64)> du32;
    const hn::Rebind<u16, decltype(d64)> du16;
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::PromoteTo(d64, hn::PromoteTo(du32, hn::LoadU(du16, in + i))), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]);
}

void ConvertU32ToF64Loop(const u32* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<u32, decltype(d64)> du32;
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::PromoteTo(d64, hn::LoadU(du32, in + i)), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]);
}

// ── Integer -> f32 ───────────────────────────────────────────────────────────

void ConvertI8ToF32Loop(const i8* HWY_RESTRICT in, f32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f32> d32;
    const hn::Rebind<i32, decltype(d32)> di32;
    const hn::Rebind<i8, decltype(d32)> di8;
    const usize lanes = hn::Lanes(d32);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::ConvertTo(d32, hn::PromoteTo(di32, hn::LoadU(di8, in + i))), d32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f32>(in[i]);
}

void ConvertI16ToF32Loop(const i16* HWY_RESTRICT in, f32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f32> d32;
    const hn::Rebind<i32, decltype(d32)> di32;
    const hn::Rebind<i16, decltype(d32)> di16;
    const usize lanes = hn::Lanes(d32);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::ConvertTo(d32, hn::PromoteTo(di32, hn::LoadU(di16, in + i))), d32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f32>(in[i]);
}

void ConvertI32ToF32Loop(const i32* HWY_RESTRICT in, f32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f32> d32;
    const hn::Rebind<i32, decltype(d32)> di32;
    const usize lanes = hn::Lanes(d32);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::ConvertTo(d32, hn::LoadU(di32, in + i)), d32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f32>(in[i]);
}

void ConvertU8ToF32Loop(const u8* HWY_RESTRICT in, f32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f32> d32;
    const hn::Rebind<u32, decltype(d32)> du32;
    const hn::Rebind<u8, decltype(d32)> du8;
    const usize lanes = hn::Lanes(d32);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::ConvertTo(d32, hn::PromoteTo(du32, hn::LoadU(du8, in + i))), d32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f32>(in[i]);
}

void ConvertU16ToF32Loop(const u16* HWY_RESTRICT in, f32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f32> d32;
    const hn::Rebind<u32, decltype(d32)> du32;
    const hn::Rebind<u16, decltype(d32)> du16;
    const usize lanes = hn::Lanes(d32);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::ConvertTo(d32, hn::PromoteTo(du32, hn::LoadU(du16, in + i))), d32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f32>(in[i]);
}

void ConvertU32ToF32Loop(const u32* HWY_RESTRICT in, f32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f32> d32;
    const hn::Rebind<u32, decltype(d32)> du32;
    const usize lanes = hn::Lanes(d32);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(hn::ConvertTo(d32, hn::LoadU(du32, in + i)), d32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f32>(in[i]);
}

// ── Logical (u8 != 0) -> Float ───────────────────────────────────────────────

template <RealScalar T>
void LogicalToFloatLoop(const u8* HWY_RESTRICT in, T* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<T> df;
    const hn::Rebind<u32, decltype(df)> du32;
    const hn::Rebind<u8, decltype(df)> du8;
    const auto one_u32 = hn::Set(du32, 1u);
    const usize lanes = hn::Lanes(df);
    for (; i + lanes <= n; i += lanes) {
        const auto b = hn::Min(hn::PromoteTo(du32, hn::LoadU(du8, in + i)), one_u32);
        if constexpr (IsSame<T, f64>) {
            hn::StoreU(hn::PromoteTo(df, b), df, out + i);
        } else {
            hn::StoreU(hn::ConvertTo(df, b), df, out + i);
        }
    }
#endif
    for (; i < n; ++i) out[i] = (in[i] != 0u) ? as<T>(1) : as<T>(0);
}

// ── Saturating Round-Half-Away f64 -> Integer ────────────────────────────────

void SatRoundF64ToI8Loop(const f64* HWY_RESTRICT in, i8* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<i32, decltype(d)> di32;
    const hn::Rebind<i8, decltype(d)> di8;
    const auto zero = hn::Zero(d);
    const auto lo = hn::Set(d, -128.0);
    const auto hi = hn::Set(d, 127.0);
    const usize lanes = hn::Lanes(d);
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, lo), hi);
        v = RoundHalfAwayVec(d, v);
        hn::StoreU(hn::DemoteTo(di8, hn::DemoteTo(di32, v)), di8, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = SaturateRoundScalar<i8>(in[i]);
}

void SatRoundF64ToU8Loop(const f64* HWY_RESTRICT in, u8* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<u32, decltype(d)> du32;
    const hn::Rebind<u8, decltype(d)> du8;
    const auto zero = hn::Zero(d);
    const auto hi = hn::Set(d, 255.0);
    const usize lanes = hn::Lanes(d);
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        v = RoundHalfAwayNonnegVec(d, v);
        hn::StoreU(hn::DemoteTo(du8, hn::DemoteTo(du32, v)), du8, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = SaturateRoundScalar<u8>(in[i]);
}

void SatRoundF64ToI16Loop(const f64* HWY_RESTRICT in, i16* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<i32, decltype(d)> di32;
    const hn::Rebind<i16, decltype(d)> di16;
    const auto zero = hn::Zero(d);
    const auto lo = hn::Set(d, -32768.0);
    const auto hi = hn::Set(d, 32767.0);
    const usize lanes = hn::Lanes(d);
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, lo), hi);
        v = RoundHalfAwayVec(d, v);
        hn::StoreU(hn::DemoteTo(di16, hn::DemoteTo(di32, v)), di16, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = SaturateRoundScalar<i16>(in[i]);
}

void SatRoundF64ToU16Loop(const f64* HWY_RESTRICT in, u16* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<u32, decltype(d)> du32;
    const hn::Rebind<u16, decltype(d)> du16;
    const auto zero = hn::Zero(d);
    const auto hi = hn::Set(d, 65535.0);
    const usize lanes = hn::Lanes(d);
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        v = RoundHalfAwayNonnegVec(d, v);
        hn::StoreU(hn::DemoteTo(du16, hn::DemoteTo(du32, v)), du16, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = SaturateRoundScalar<u16>(in[i]);
}

void SatRoundF64ToI32Loop(const f64* HWY_RESTRICT in, i32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<i32, decltype(d)> di32;
    const auto zero = hn::Zero(d);
    const auto lo = hn::Set(d, as<f64>(Limits<i32>::kMin));
    const auto hi = hn::Set(d, as<f64>(Limits<i32>::kMax));
    const usize lanes = hn::Lanes(d);
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, lo), hi);
        v = RoundHalfAwayVec(d, v);
        hn::StoreU(hn::DemoteTo(di32, v), di32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = SaturateRoundScalar<i32>(in[i]);
}

void SatRoundF64ToU32Loop(const f64* HWY_RESTRICT in, u32* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d;
    const hn::Rebind<u32, decltype(d)> du32;
    const auto zero = hn::Zero(d);
    const auto hi = hn::Set(d, as<f64>(Limits<u32>::kMax));
    const usize lanes = hn::Lanes(d);
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, in + i);
        v = hn::IfThenElse(hn::IsNaN(v), zero, v);
        v = hn::Min(hn::Max(v, zero), hi);
        v = RoundHalfAwayNonnegVec(d, v);
        hn::StoreU(hn::DemoteTo(du32, v), du32, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = SaturateRoundScalar<u32>(in[i]);
}

// ── Complex Pack / Unpack ────────────────────────────────────────────────────

template <RealScalar T>
void PackComplexLoop(const T* HWY_RESTRICT re, const T* HWY_RESTRICT im, Complex<T>* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    T* dst = reinterpret_cast<T*>(out);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreInterleaved2(hn::LoadU(d, re + i), hn::LoadU(d, im + i), d, dst + 2u * i);
    }
#endif
    for (; i < n; ++i) out[i] = Complex<T>(re[i], im[i]);
}

template <RealScalar T>
void PackComplexRealLoop(const T* HWY_RESTRICT re, Complex<T>* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<T> d;
    const auto zero = hn::Zero(d);
    const usize lanes = hn::Lanes(d);
    T* dst = reinterpret_cast<T*>(out);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreInterleaved2(hn::LoadU(d, re + i), zero, d, dst + 2u * i);
    }
#endif
    for (; i < n; ++i) out[i] = Complex<T>(re[i], as<T>(0));
}

template <RealScalar T>
void UnpackComplexLoop(const Complex<T>* HWY_RESTRICT in, T* HWY_RESTRICT out_re, T* HWY_RESTRICT out_im, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T* src = reinterpret_cast<const T*>(in);
    for (; i + lanes <= n; i += lanes) {
        hn::VFromD<decltype(d)> vr;
        hn::VFromD<decltype(d)> vi;
        hn::LoadInterleaved2(d, src + 2u * i, vr, vi);
        hn::StoreU(vr, d, out_re + i);
        hn::StoreU(vi, d, out_im + i);
    }
#endif
    for (; i < n; ++i) {
        out_re[i] = in[i].re;
        out_im[i] = in[i].im;
    }
}

// ── Unit-range [0, 1] image conversions (exact division by 255.0 / 65535.0) ──

void U8ToUnitF64Loop(const u8* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<u32, decltype(d64)> du32;
    const hn::Rebind<u8, decltype(d64)> du8;
    const auto denom = hn::Set(d64, 255.0);
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::PromoteTo(d64, hn::PromoteTo(du32, hn::LoadU(du8, in + i)));
        hn::StoreU(hn::Div(v, denom), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]) / 255.0;
}

void U16ToUnitF64Loop(const u16* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<u32, decltype(d64)> du32;
    const hn::Rebind<u16, decltype(d64)> du16;
    const auto denom = hn::Set(d64, 65535.0);
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::PromoteTo(d64, hn::PromoteTo(du32, hn::LoadU(du16, in + i)));
        hn::StoreU(hn::Div(v, denom), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = as<f64>(in[i]) / 65535.0;
}

void I16ToUnitF64Loop(const i16* HWY_RESTRICT in, f64* HWY_RESTRICT out, usize n) {
    usize i = 0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<f64> d64;
    const hn::Rebind<i32, decltype(d64)> di32;
    const hn::Rebind<i16, decltype(d64)> di16;
    const auto bias = hn::Set(d64, 32768.0);
    const auto denom = hn::Set(d64, 65535.0);
    const usize lanes = hn::Lanes(d64);
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::Add(hn::PromoteTo(d64, hn::PromoteTo(di32, hn::LoadU(di16, in + i))), bias);
        hn::StoreU(hn::Div(v, denom), d64, out + i);
    }
#endif
    for (; i < n; ++i) out[i] = (as<f64>(in[i]) + 32768.0) / 65535.0;
}

void LogicalF32Loop(const u8* in, f32* out, usize n) { LogicalToFloatLoop<f32>(in, out, n); }
void LogicalF64Loop(const u8* in, f64* out, usize n) { LogicalToFloatLoop<f64>(in, out, n); }
void PackC32Loop(const f32* re, const f32* im, c32* out, usize n) { PackComplexLoop<f32>(re, im, out, n); }
void PackC64Loop(const f64* re, const f64* im, c64* out, usize n) { PackComplexLoop<f64>(re, im, out, n); }
void PackRealC32Loop(const f32* re, c32* out, usize n) { PackComplexRealLoop<f32>(re, out, n); }
void PackRealC64Loop(const f64* re, c64* out, usize n) { PackComplexRealLoop<f64>(re, out, n); }
void UnpackC32Loop(const c32* in, f32* re, f32* im, usize n) { UnpackComplexLoop<f32>(in, re, im, n); }
void UnpackC64Loop(const c64* in, f64* re, f64* im, usize n) { UnpackComplexLoop<f64>(in, re, im, n); }

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace keel::vmath {

HWY_EXPORT(ConvertF32ToF64Loop);
HWY_EXPORT(ConvertF64ToF32Loop);
HWY_EXPORT(ConvertI8ToF64Loop);
HWY_EXPORT(ConvertI16ToF64Loop);
HWY_EXPORT(ConvertI32ToF64Loop);
HWY_EXPORT(ConvertU8ToF64Loop);
HWY_EXPORT(ConvertU16ToF64Loop);
HWY_EXPORT(ConvertU32ToF64Loop);
HWY_EXPORT(ConvertI8ToF32Loop);
HWY_EXPORT(ConvertI16ToF32Loop);
HWY_EXPORT(ConvertI32ToF32Loop);
HWY_EXPORT(ConvertU8ToF32Loop);
HWY_EXPORT(ConvertU16ToF32Loop);
HWY_EXPORT(ConvertU32ToF32Loop);
HWY_EXPORT(LogicalF32Loop);
HWY_EXPORT(LogicalF64Loop);
HWY_EXPORT(SatRoundF64ToI8Loop);
HWY_EXPORT(SatRoundF64ToU8Loop);
HWY_EXPORT(SatRoundF64ToI16Loop);
HWY_EXPORT(SatRoundF64ToU16Loop);
HWY_EXPORT(SatRoundF64ToI32Loop);
HWY_EXPORT(SatRoundF64ToU32Loop);
HWY_EXPORT(PackC32Loop);
HWY_EXPORT(PackC64Loop);
HWY_EXPORT(PackRealC32Loop);
HWY_EXPORT(PackRealC64Loop);
HWY_EXPORT(UnpackC32Loop);
HWY_EXPORT(UnpackC64Loop);
HWY_EXPORT(U8ToUnitF64Loop);
HWY_EXPORT(U16ToUnitF64Loop);
HWY_EXPORT(I16ToUnitF64Loop);

namespace {
inline constexpr usize kConvertThreshold = 32u * 1024u;

template <typename DstInt>
inline DstInt saturate_round_scalar_portable(f64 v) noexcept {
    if (keel::is_nan(v)) return as<DstInt>(0);
    v = keel::round(v);
    constexpr f64 lo = as<f64>(Limits<DstInt>::kMin);
    constexpr f64 hi = as<f64>(Limits<DstInt>::kMax);
    if (v <= lo) return Limits<DstInt>::kMin;
    if (v >= hi) return Limits<DstInt>::kMax;
    return as<DstInt>(v);
}
} // namespace

template <>
void convert<f32, f64>(const f32* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertF32ToF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <>
void convert<f64, f32>(const f64* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertF64ToF32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <>
void convert<i8, f64>(const i8* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertI8ToF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<i16, f64>(const i16* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertI16ToF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<i32, f64>(const i32* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertI32ToF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<i64, f64>(const i64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f64>(in[i]);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<u8, f64>(const u8* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertU8ToF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<u16, f64>(const u16* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertU16ToF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<u32, f64>(const u32* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertU32ToF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<u64, f64>(const u64* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f64>(in[i]);
    }, detail::kCheapMaxWorkers);
}

template <>
void convert<i8, f32>(const i8* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertI8ToF32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<i16, f32>(const i16* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertI16ToF32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<i32, f32>(const i32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertI32ToF32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<i64, f32>(const i64* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f32>(in[i]);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<u8, f32>(const u8* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertU8ToF32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<u16, f32>(const u16* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertU16ToF32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<u32, f32>(const u32* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(ConvertU32ToF32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert<u64, f32>(const u64* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = as<f32>(in[i]);
    }, detail::kCheapMaxWorkers);
}

template <>
void logical_to_float<f32>(const u8* in, f32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(LogicalF32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void logical_to_float<f64>(const u8* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(LogicalF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

template <>
void convert_saturate_round<i8>(const f64* in, i8* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(SatRoundF64ToI8Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert_saturate_round<u8>(const f64* in, u8* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(SatRoundF64ToU8Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert_saturate_round<i16>(const f64* in, i16* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(SatRoundF64ToI16Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert_saturate_round<u16>(const f64* in, u16* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(SatRoundF64ToU16Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert_saturate_round<i32>(const f64* in, i32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(SatRoundF64ToI32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert_saturate_round<u32>(const f64* in, u32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(SatRoundF64ToU32Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert_saturate_round<i64>(const f64* in, i64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = saturate_round_scalar_portable<i64>(in[i]);
    }, detail::kCheapMaxWorkers);
}
template <>
void convert_saturate_round<u64>(const f64* in, u64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        for (usize i = s; i < e; ++i) out[i] = saturate_round_scalar_portable<u64>(in[i]);
    }, detail::kCheapMaxWorkers);
}

template <>
void pack_complex<f32>(const f32* re, const f32* im, c32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PackC32Loop)(re + s, im + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void pack_complex<f64>(const f64* re, const f64* im, c64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PackC64Loop)(re + s, im + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void pack_complex_real<f32>(const f32* re, c32* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PackRealC32Loop)(re + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void pack_complex_real<f64>(const f64* re, c64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(PackRealC64Loop)(re + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void unpack_complex<f32>(const c32* in, f32* out_re, f32* out_im, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(UnpackC32Loop)(in + s, out_re + s, out_im + s, e - s);
    }, detail::kCheapMaxWorkers);
}
template <>
void unpack_complex<f64>(const c64* in, f64* out_re, f64* out_im, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(UnpackC64Loop)(in + s, out_re + s, out_im + s, e - s);
    }, detail::kCheapMaxWorkers);
}

void u8_to_unit_f64(const u8* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(U8ToUnitF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
void u16_to_unit_f64(const u16* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(U16ToUnitF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}
void i16_to_unit_f64(const i16* in, f64* out, usize n) noexcept {
    detail::parallel_run(n, kConvertThreshold, [=](usize s, usize e) {
        HWY_DYNAMIC_DISPATCH(I16ToUnitF64Loop)(in + s, out + s, e - s);
    }, detail::kCheapMaxWorkers);
}

} // namespace keel::vmath

#endif // HWY_ONCE
