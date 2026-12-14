#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_scan_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <class D, typename T, class Op>
HWY_INLINE auto InVectorScanGen(D d, hn::VFromD<D> v, T identity, Op op) noexcept {
    constexpr usize N = hn::MaxLanes(d);
    const auto id_vec = hn::Set(d, identity);
    if constexpr (N >= 2) {
        auto s = hn::SlideUpLanes(d, v, 1);
        s = hn::IfThenElse(hn::FirstN(d, 1), id_vec, s);
        v = op(v, s);
    }
    if constexpr (N >= 4) {
        auto s = hn::SlideUpLanes(d, v, 2);
        s = hn::IfThenElse(hn::FirstN(d, 2), id_vec, s);
        v = op(v, s);
    }
    if constexpr (N >= 8) {
        auto s = hn::SlideUpLanes(d, v, 4);
        s = hn::IfThenElse(hn::FirstN(d, 4), id_vec, s);
        v = op(v, s);
    }
    if constexpr (N >= 16) {
        auto s = hn::SlideUpLanes(d, v, 8);
        s = hn::IfThenElse(hn::FirstN(d, 8), id_vec, s);
        v = op(v, s);
    }
    return v;
}

template <typename T>
HWY_INLINE void CummaxNanBody(const T* HWY_RESTRICT src, T* HWY_RESTRICT dst, usize n, T initial_carry) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T neg_inf = -Limits<T>::infinity();
    const auto neg_inf_v = hn::Set(d, neg_inf);

    T carry = initial_carry;
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, src + i);
        v = hn::IfThenElse(hn::IsNaN(v), neg_inf_v, v);
        const auto scanned = InVectorScanGen(d, v, neg_inf, [](auto a, auto b) noexcept { return hn::Max(a, b); });
        const auto carried = hn::Max(scanned, hn::Set(d, carry));
        hn::StoreU(carried, d, dst + i);
        carry = hn::ExtractLane(carried, lanes - 1);
    }
    for (; i < n; ++i) {
        const T xi = src[i];
        if (!keel::is_nan(xi) && xi > carry) carry = xi;
        dst[i] = carry;
    }
}

template <typename T>
HWY_INLINE void CumminNanBody(const T* HWY_RESTRICT src, T* HWY_RESTRICT dst, usize n, T initial_carry) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T pos_inf = Limits<T>::infinity();
    const auto pos_inf_v = hn::Set(d, pos_inf);

    T carry = initial_carry;
    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, src + i);
        v = hn::IfThenElse(hn::IsNaN(v), pos_inf_v, v);
        const auto scanned = InVectorScanGen(d, v, pos_inf, [](auto a, auto b) noexcept { return hn::Min(a, b); });
        const auto carried = hn::Min(scanned, hn::Set(d, carry));
        hn::StoreU(carried, d, dst + i);
        carry = hn::ExtractLane(carried, lanes - 1);
    }
    for (; i < n; ++i) {
        const T xi = src[i];
        if (!keel::is_nan(xi) && xi < carry) carry = xi;
        dst[i] = carry;
    }
}

template <typename T>
HWY_INLINE T NanSumBody(const T* HWY_RESTRICT p, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto zero = hn::Zero(d);
    auto a0 = zero;
    auto a1 = zero;
    auto a2 = zero;
    auto a3 = zero;

    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        const auto v0 = hn::LoadU(d, p + i + 0 * lanes);
        const auto v1 = hn::LoadU(d, p + i + 1 * lanes);
        const auto v2 = hn::LoadU(d, p + i + 2 * lanes);
        const auto v3 = hn::LoadU(d, p + i + 3 * lanes);
        a0 = hn::Add(a0, hn::IfThenElse(hn::IsNaN(v0), zero, v0));
        a1 = hn::Add(a1, hn::IfThenElse(hn::IsNaN(v1), zero, v1));
        a2 = hn::Add(a2, hn::IfThenElse(hn::IsNaN(v2), zero, v2));
        a3 = hn::Add(a3, hn::IfThenElse(hn::IsNaN(v3), zero, v3));
    }
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, p + i);
        a0 = hn::Add(a0, hn::IfThenElse(hn::IsNaN(v), zero, v));
    }
    T s = hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
    for (; i < n; ++i) {
        if (!keel::is_nan(p[i])) s += p[i];
    }
    return s;
}

template <typename T>
HWY_INLINE void NanSumCountBody(const T* HWY_RESTRICT p, usize n, T* HWY_RESTRICT out_sum, usize* HWY_RESTRICT out_cnt) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto zero = hn::Zero(d);
    const auto one = hn::Set(d, as<T>(1));
    auto sum0 = zero;
    auto sum1 = zero;
    auto sum2 = zero;
    auto sum3 = zero;
    auto cnt0 = zero;
    auto cnt1 = zero;
    auto cnt2 = zero;
    auto cnt3 = zero;

    usize i = 0;
    if constexpr (IsSame<T, f64>) {
        for (; i + 4 * lanes <= n; i += 4 * lanes) {
            const auto v0 = hn::LoadU(d, p + i + 0 * lanes);
            const auto v1 = hn::LoadU(d, p + i + 1 * lanes);
            const auto v2 = hn::LoadU(d, p + i + 2 * lanes);
            const auto v3 = hn::LoadU(d, p + i + 3 * lanes);
            const auto m0 = hn::IsNaN(v0);
            const auto m1 = hn::IsNaN(v1);
            const auto m2 = hn::IsNaN(v2);
            const auto m3 = hn::IsNaN(v3);
            sum0 = hn::Add(sum0, hn::IfThenElse(m0, zero, v0));
            sum1 = hn::Add(sum1, hn::IfThenElse(m1, zero, v1));
            sum2 = hn::Add(sum2, hn::IfThenElse(m2, zero, v2));
            sum3 = hn::Add(sum3, hn::IfThenElse(m3, zero, v3));
            cnt0 = hn::Add(cnt0, hn::IfThenElse(m0, zero, one));
            cnt1 = hn::Add(cnt1, hn::IfThenElse(m1, zero, one));
            cnt2 = hn::Add(cnt2, hn::IfThenElse(m2, zero, one));
            cnt3 = hn::Add(cnt3, hn::IfThenElse(m3, zero, one));
        }
        for (; i + lanes <= n; i += lanes) {
            const auto v = hn::LoadU(d, p + i);
            const auto m = hn::IsNaN(v);
            sum0 = hn::Add(sum0, hn::IfThenElse(m, zero, v));
            cnt0 = hn::Add(cnt0, hn::IfThenElse(m, zero, one));
        }
        T s = hn::ReduceSum(d, hn::Add(hn::Add(sum0, sum1), hn::Add(sum2, sum3)));
        usize c = as<usize>(hn::ReduceSum(d, hn::Add(hn::Add(cnt0, cnt1), hn::Add(cnt2, cnt3))));
        for (; i < n; ++i) {
            if (!keel::is_nan(p[i])) {
                s += p[i];
                ++c;
            }
        }
        *out_sum = s;
        *out_cnt = c;
    } else {
        usize c = 0;
        for (; i + lanes <= n; i += lanes) {
            const auto v = hn::LoadU(d, p + i);
            const auto valid = hn::Not(hn::IsNaN(v));
            sum0 = hn::Add(sum0, hn::IfThenElseZero(valid, v));
            c += hn::CountTrue(d, valid);
        }
        T s = hn::ReduceSum(d, sum0);
        for (; i < n; ++i) {
            if (!keel::is_nan(p[i])) {
                s += p[i];
                ++c;
            }
        }
        *out_sum = s;
        *out_cnt = c;
    }
}

template <typename T, bool IsMax>
HWY_INLINE void NanExtremaBody(const T* HWY_RESTRICT p, usize n, T* HWY_RESTRICT out_val, u8* HWY_RESTRICT out_all_nan) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const T neutral_s = IsMax ? (-Limits<T>::infinity()) : Limits<T>::infinity();
    const auto neutral = hn::Set(d, neutral_s);
    auto m0 = neutral;
    auto m1 = neutral;
    auto m2 = neutral;
    auto m3 = neutral;
    bool any_valid = false;

    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        const auto v0 = hn::LoadU(d, p + i + 0 * lanes);
        const auto v1 = hn::LoadU(d, p + i + 1 * lanes);
        const auto v2 = hn::LoadU(d, p + i + 2 * lanes);
        const auto v3 = hn::LoadU(d, p + i + 3 * lanes);
        const auto k0 = hn::IsNaN(v0);
        const auto k1 = hn::IsNaN(v1);
        const auto k2 = hn::IsNaN(v2);
        const auto k3 = hn::IsNaN(v3);
        if (!any_valid) {
            const auto all_nan = hn::And(hn::And(k0, k1), hn::And(k2, k3));
            if (!hn::AllTrue(d, all_nan)) any_valid = true;
        }
        if constexpr (IsMax) {
            m0 = hn::Max(m0, hn::IfThenElse(k0, neutral, v0));
            m1 = hn::Max(m1, hn::IfThenElse(k1, neutral, v1));
            m2 = hn::Max(m2, hn::IfThenElse(k2, neutral, v2));
            m3 = hn::Max(m3, hn::IfThenElse(k3, neutral, v3));
        } else {
            m0 = hn::Min(m0, hn::IfThenElse(k0, neutral, v0));
            m1 = hn::Min(m1, hn::IfThenElse(k1, neutral, v1));
            m2 = hn::Min(m2, hn::IfThenElse(k2, neutral, v2));
            m3 = hn::Min(m3, hn::IfThenElse(k3, neutral, v3));
        }
    }
    for (; i + lanes <= n; i += lanes) {
        const auto v = hn::LoadU(d, p + i);
        const auto k = hn::IsNaN(v);
        if (!any_valid && !hn::AllTrue(d, k)) any_valid = true;
        if constexpr (IsMax) {
            m0 = hn::Max(m0, hn::IfThenElse(k, neutral, v));
        } else {
            m0 = hn::Min(m0, hn::IfThenElse(k, neutral, v));
        }
    }
    T best = IsMax ? hn::ReduceMax(d, hn::Max(hn::Max(m0, m1), hn::Max(m2, m3)))
                   : hn::ReduceMin(d, hn::Min(hn::Min(m0, m1), hn::Min(m2, m3)));
    for (; i < n; ++i) {
        if (!keel::is_nan(p[i])) {
            any_valid = true;
            if constexpr (IsMax) {
                if (p[i] > best) best = p[i];
            } else {
                if (p[i] < best) best = p[i];
            }
        }
    }
    *out_val = best;
    *out_all_nan = any_valid ? u8{0} : u8{1};
}

template <typename T, bool SkipNan>
HWY_INLINE T SumSqDevBody(const T* HWY_RESTRICT p, usize n, T mean) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto vmean = hn::Set(d, mean);
    const auto zero = hn::Zero(d);
    auto a0 = zero;
    auto a1 = zero;
    auto a2 = zero;
    auto a3 = zero;

    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        auto v0 = hn::LoadU(d, p + i + 0 * lanes);
        auto v1 = hn::LoadU(d, p + i + 1 * lanes);
        auto v2 = hn::LoadU(d, p + i + 2 * lanes);
        auto v3 = hn::LoadU(d, p + i + 3 * lanes);
        if constexpr (SkipNan) {
            v0 = hn::IfThenElse(hn::IsNaN(v0), vmean, v0);
            v1 = hn::IfThenElse(hn::IsNaN(v1), vmean, v1);
            v2 = hn::IfThenElse(hn::IsNaN(v2), vmean, v2);
            v3 = hn::IfThenElse(hn::IsNaN(v3), vmean, v3);
        }
        const auto d0 = hn::Sub(v0, vmean);
        const auto d1 = hn::Sub(v1, vmean);
        const auto d2 = hn::Sub(v2, vmean);
        const auto d3 = hn::Sub(v3, vmean);
        a0 = hn::MulAdd(d0, d0, a0);
        a1 = hn::MulAdd(d1, d1, a1);
        a2 = hn::MulAdd(d2, d2, a2);
        a3 = hn::MulAdd(d3, d3, a3);
    }
    for (; i + lanes <= n; i += lanes) {
        auto v = hn::LoadU(d, p + i);
        if constexpr (SkipNan) {
            v = hn::IfThenElse(hn::IsNaN(v), vmean, v);
        }
        const auto dv = hn::Sub(v, vmean);
        a0 = hn::MulAdd(dv, dv, a0);
    }
    T ss = hn::ReduceSum(d, hn::Add(hn::Add(a0, a1), hn::Add(a2, a3)));
    for (; i < n; ++i) {
        if constexpr (SkipNan) {
            if (keel::is_nan(p[i])) continue;
        }
        const T dv = p[i] - mean;
        ss += dv * dv;
    }
    return ss;
}

template <typename T>
HWY_INLINE bool AnyNonZeroBody(const T* HWY_RESTRICT p, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto zero = hn::Zero(d);

    auto test_vec = [&](auto v) HWY_ATTR {
        if constexpr (IsFloatingPoint<T>) {
            return hn::AndNot(hn::IsNaN(v), hn::Ne(v, zero));
        } else {
            return hn::Ne(v, zero);
        }
    };

    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        const auto m0 = test_vec(hn::LoadU(d, p + i + 0 * lanes));
        const auto m1 = test_vec(hn::LoadU(d, p + i + 1 * lanes));
        const auto m2 = test_vec(hn::LoadU(d, p + i + 2 * lanes));
        const auto m3 = test_vec(hn::LoadU(d, p + i + 3 * lanes));
        const auto m = hn::Or(hn::Or(m0, m1), hn::Or(m2, m3));
        if (!hn::AllFalse(d, m)) return true;
    }
    for (; i + lanes <= n; i += lanes) {
        if (!hn::AllFalse(d, test_vec(hn::LoadU(d, p + i)))) return true;
    }
    for (; i < n; ++i) {
        if constexpr (IsFloatingPoint<T>) {
            if (!keel::is_nan(p[i]) && p[i] != as<T>(0)) return true;
        } else {
            if (p[i] != as<T>(0)) return true;
        }
    }
    return false;
}

template <typename T>
HWY_INLINE bool AllNonZeroBody(const T* HWY_RESTRICT p, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto zero = hn::Zero(d);

    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        const auto m0 = hn::Eq(hn::LoadU(d, p + i + 0 * lanes), zero);
        const auto m1 = hn::Eq(hn::LoadU(d, p + i + 1 * lanes), zero);
        const auto m2 = hn::Eq(hn::LoadU(d, p + i + 2 * lanes), zero);
        const auto m3 = hn::Eq(hn::LoadU(d, p + i + 3 * lanes), zero);
        const auto m = hn::Or(hn::Or(m0, m1), hn::Or(m2, m3));
        if (!hn::AllFalse(d, m)) return false;
    }
    for (; i + lanes <= n; i += lanes) {
        if (!hn::AllFalse(d, hn::Eq(hn::LoadU(d, p + i), zero))) return false;
    }
    for (; i < n; ++i) {
        if (p[i] == as<T>(0)) return false;
    }
    return true;
}

template <typename T>
HWY_INLINE bool AllFiniteBody(const T* HWY_RESTRICT p, usize n) noexcept {
    using U = Conditional<IsSame<T, f32>, u32, u64>;
    const hn::ScalableTag<U> du;
    const usize lanes = hn::Lanes(du);
    constexpr U kAbsMask = []() constexpr -> U {
        if constexpr (IsSame<T, f32>) return 0x7FFFFFFFu;
        else return 0x7FFFFFFFFFFFFFFFULL;
    }();
    constexpr U kInfBits = []() constexpr -> U {
        if constexpr (IsSame<T, f32>) return 0x7F800000u;
        else return 0x7FF0000000000000ULL;
    }();
    const auto vabs = hn::Set(du, kAbsMask);
    const auto vinf = hn::Set(du, kInfBits);
    const U* HWY_RESTRICT pu = reinterpret_cast<const U*>(p);

    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        const auto m0 = hn::Ge(hn::And(hn::LoadU(du, pu + i + 0 * lanes), vabs), vinf);
        const auto m1 = hn::Ge(hn::And(hn::LoadU(du, pu + i + 1 * lanes), vabs), vinf);
        const auto m2 = hn::Ge(hn::And(hn::LoadU(du, pu + i + 2 * lanes), vabs), vinf);
        const auto m3 = hn::Ge(hn::And(hn::LoadU(du, pu + i + 3 * lanes), vabs), vinf);
        if (!hn::AllFalse(du, hn::Or(hn::Or(m0, m1), hn::Or(m2, m3)))) return false;
    }
    for (; i + lanes <= n; i += lanes) {
        if (!hn::AllFalse(du, hn::Ge(hn::And(hn::LoadU(du, pu + i), vabs), vinf))) return false;
    }
    for (; i < n; ++i) {
        if (!keel::is_finite(p[i])) return false;
    }
    return true;
}

template <typename T>
HWY_INLINE bool AnyNanBody(const T* HWY_RESTRICT p, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        const auto m0 = hn::IsNaN(hn::LoadU(d, p + i + 0 * lanes));
        const auto m1 = hn::IsNaN(hn::LoadU(d, p + i + 1 * lanes));
        const auto m2 = hn::IsNaN(hn::LoadU(d, p + i + 2 * lanes));
        const auto m3 = hn::IsNaN(hn::LoadU(d, p + i + 3 * lanes));
        if (!hn::AllFalse(d, hn::Or(hn::Or(m0, m1), hn::Or(m2, m3)))) return true;
    }
    for (; i + lanes <= n; i += lanes) {
        if (!hn::AllFalse(d, hn::IsNaN(hn::LoadU(d, p + i)))) return true;
    }
    for (; i < n; ++i) {
        if (keel::is_nan(p[i])) return true;
    }
    return false;
}

template <typename T>
HWY_INLINE bool AllNonnegativeBody(const T* HWY_RESTRICT p, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const auto zero = hn::Zero(d);

    usize i = 0;
    for (; i + 4 * lanes <= n; i += 4 * lanes) {
        const auto m0 = hn::Ge(hn::LoadU(d, p + i + 0 * lanes), zero);
        const auto m1 = hn::Ge(hn::LoadU(d, p + i + 1 * lanes), zero);
        const auto m2 = hn::Ge(hn::LoadU(d, p + i + 2 * lanes), zero);
        const auto m3 = hn::Ge(hn::LoadU(d, p + i + 3 * lanes), zero);
        if (!hn::AllTrue(d, hn::And(hn::And(m0, m1), hn::And(m2, m3)))) return false;
    }
    for (; i + lanes <= n; i += lanes) {
        if (!hn::AllTrue(d, hn::Ge(hn::LoadU(d, p + i), zero))) return false;
    }
    for (; i < n; ++i) {
        if (!(p[i] >= as<T>(0))) return false;
    }
    return true;
}

void CummaxF32(const f32* src, f32* dst, usize n, f32 carry) { CummaxNanBody<f32>(src, dst, n, carry); }
void CummaxF64(const f64* src, f64* dst, usize n, f64 carry) { CummaxNanBody<f64>(src, dst, n, carry); }
void CumminF32(const f32* src, f32* dst, usize n, f32 carry) { CumminNanBody<f32>(src, dst, n, carry); }
void CumminF64(const f64* src, f64* dst, usize n, f64 carry) { CumminNanBody<f64>(src, dst, n, carry); }

f32 NanSumF32(const f32* p, usize n) { return NanSumBody<f32>(p, n); }
f64 NanSumF64(const f64* p, usize n) { return NanSumBody<f64>(p, n); }
void NanSumCountF32(const f32* p, usize n, f32* s, usize* c) { NanSumCountBody<f32>(p, n, s, c); }
void NanSumCountF64(const f64* p, usize n, f64* s, usize* c) { NanSumCountBody<f64>(p, n, s, c); }
void NanMaxF32(const f32* p, usize n, f32* v, u8* a) { NanExtremaBody<f32, true>(p, n, v, a); }
void NanMaxF64(const f64* p, usize n, f64* v, u8* a) { NanExtremaBody<f64, true>(p, n, v, a); }
void NanMinF32(const f32* p, usize n, f32* v, u8* a) { NanExtremaBody<f32, false>(p, n, v, a); }
void NanMinF64(const f64* p, usize n, f64* v, u8* a) { NanExtremaBody<f64, false>(p, n, v, a); }

f32 SumSqDevF32(const f32* p, usize n, f32 m) { return SumSqDevBody<f32, false>(p, n, m); }
f64 SumSqDevF64(const f64* p, usize n, f64 m) { return SumSqDevBody<f64, false>(p, n, m); }
f32 NanSumSqDevF32(const f32* p, usize n, f32 m) { return SumSqDevBody<f32, true>(p, n, m); }
f64 NanSumSqDevF64(const f64* p, usize n, f64 m) { return SumSqDevBody<f64, true>(p, n, m); }

bool AnyF32(const f32* p, usize n) { return AnyNonZeroBody<f32>(p, n); }
bool AnyF64(const f64* p, usize n) { return AnyNonZeroBody<f64>(p, n); }
bool AnyU8(const u8* p, usize n) { return AnyNonZeroBody<u8>(p, n); }
bool AllF32(const f32* p, usize n) { return AllNonZeroBody<f32>(p, n); }
bool AllF64(const f64* p, usize n) { return AllNonZeroBody<f64>(p, n); }
bool AllU8(const u8* p, usize n) { return AllNonZeroBody<u8>(p, n); }
bool AllFiniteF32(const f32* p, usize n) { return AllFiniteBody<f32>(p, n); }
bool AllFiniteF64(const f64* p, usize n) { return AllFiniteBody<f64>(p, n); }
bool AnyNanF32(const f32* p, usize n) { return AnyNanBody<f32>(p, n); }
bool AnyNanF64(const f64* p, usize n) { return AnyNanBody<f64>(p, n); }
bool AllNonnegativeF32(const f32* p, usize n) { return AllNonnegativeBody<f32>(p, n); }
bool AllNonnegativeF64(const f64* p, usize n) { return AllNonnegativeBody<f64>(p, n); }

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(CummaxF32);
HWY_EXPORT(CummaxF64);
HWY_EXPORT(CumminF32);
HWY_EXPORT(CumminF64);
HWY_EXPORT(NanSumF32);
HWY_EXPORT(NanSumF64);
HWY_EXPORT(NanSumCountF32);
HWY_EXPORT(NanSumCountF64);
HWY_EXPORT(NanMaxF32);
HWY_EXPORT(NanMaxF64);
HWY_EXPORT(NanMinF32);
HWY_EXPORT(NanMinF64);
HWY_EXPORT(SumSqDevF32);
HWY_EXPORT(SumSqDevF64);
HWY_EXPORT(NanSumSqDevF32);
HWY_EXPORT(NanSumSqDevF64);
HWY_EXPORT(AnyF32);
HWY_EXPORT(AnyF64);
HWY_EXPORT(AnyU8);
HWY_EXPORT(AllF32);
HWY_EXPORT(AllF64);
HWY_EXPORT(AllU8);
HWY_EXPORT(AllFiniteF32);
HWY_EXPORT(AllFiniteF64);
HWY_EXPORT(AnyNanF32);
HWY_EXPORT(AnyNanF64);
HWY_EXPORT(AllNonnegativeF32);
HWY_EXPORT(AllNonnegativeF64);

template <RealScalar T>
void cumsum(const T* in, T* out, usize n) noexcept {
    // Strict left-to-right IEEE-754 sequential scan preserves monotonicity on non-negative inputs.
    T s = as<T>(0);
    usize i = 0;
    for (; i + 4 <= n; i += 4) {
        s += in[i + 0]; out[i + 0] = s;
        s += in[i + 1]; out[i + 1] = s;
        s += in[i + 2]; out[i + 2] = s;
        s += in[i + 3]; out[i + 3] = s;
    }
    for (; i < n; ++i) {
        s += in[i];
        out[i] = s;
    }
}

template <RealScalar T>
void cumprod(const T* in, T* out, usize n) noexcept {
    T s = as<T>(1);
    usize i = 0;
    for (; i + 4 <= n; i += 4) {
        s *= in[i + 0]; out[i + 0] = s;
        s *= in[i + 1]; out[i + 1] = s;
        s *= in[i + 2]; out[i + 2] = s;
        s *= in[i + 3]; out[i + 3] = s;
    }
    for (; i < n; ++i) {
        s *= in[i];
        out[i] = s;
    }
}

namespace {
template <typename T>
usize copy_leading_nan(const T* src, T* dst, usize n) noexcept {
    usize i = 0;
    for (; i < n && keel::is_nan(src[i]); ++i) {
        dst[i] = Limits<T>::quiet_nan();
    }
    return i;
}
} // namespace

template <RealScalar T>
void cummax_nan(const T* in, T* out, usize n) noexcept {
    if (n == 0) return;
    const usize start = copy_leading_nan(in, out, n);
    if (start == n) return;
    out[start] = in[start];
    if (start + 1 == n) return;
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(CummaxF32)(in + start + 1, out + start + 1, n - start - 1, in[start]);
    } else {
        HWY_DYNAMIC_DISPATCH(CummaxF64)(in + start + 1, out + start + 1, n - start - 1, in[start]);
    }
}

template <RealScalar T>
void cummin_nan(const T* in, T* out, usize n) noexcept {
    if (n == 0) return;
    const usize start = copy_leading_nan(in, out, n);
    if (start == n) return;
    out[start] = in[start];
    if (start + 1 == n) return;
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(CumminF32)(in + start + 1, out + start + 1, n - start - 1, in[start]);
    } else {
        HWY_DYNAMIC_DISPATCH(CumminF64)(in + start + 1, out + start + 1, n - start - 1, in[start]);
    }
}

template <RealScalar T>
T nan_sum(const T* in, usize n) noexcept {
    if (n == 0) return as<T>(0);
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(NanSumF32)(in, n);
    } else {
        return HWY_DYNAMIC_DISPATCH(NanSumF64)(in, n);
    }
}

template <RealScalar T>
NanSumCount<T> nan_sum_count(const T* in, usize n) noexcept {
    if (n == 0) return {as<T>(0), usize{0}};
    T sum = as<T>(0);
    usize cnt = 0;
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(NanSumCountF32)(in, n, &sum, &cnt);
    } else {
        HWY_DYNAMIC_DISPATCH(NanSumCountF64)(in, n, &sum, &cnt);
    }
    return {sum, cnt};
}

template <RealScalar T>
T nan_max(const T* in, usize n) noexcept {
    if (n == 0) return Limits<T>::quiet_nan();
    T best = as<T>(0);
    u8 all_nan = 0;
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(NanMaxF32)(in, n, &best, &all_nan);
    } else {
        HWY_DYNAMIC_DISPATCH(NanMaxF64)(in, n, &best, &all_nan);
    }
    return (all_nan != 0) ? Limits<T>::quiet_nan() : best;
}

template <RealScalar T>
T nan_min(const T* in, usize n) noexcept {
    if (n == 0) return Limits<T>::quiet_nan();
    T best = as<T>(0);
    u8 all_nan = 0;
    if constexpr (IsSame<T, f32>) {
        HWY_DYNAMIC_DISPATCH(NanMinF32)(in, n, &best, &all_nan);
    } else {
        HWY_DYNAMIC_DISPATCH(NanMinF64)(in, n, &best, &all_nan);
    }
    return (all_nan != 0) ? Limits<T>::quiet_nan() : best;
}

template <RealScalar T>
T sum_sq_dev(const T* in, usize n, T mean) noexcept {
    if (n == 0) return as<T>(0);
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(SumSqDevF32)(in, n, mean);
    } else {
        return HWY_DYNAMIC_DISPATCH(SumSqDevF64)(in, n, mean);
    }
}

template <RealScalar T>
T nan_sum_sq_dev(const T* in, usize n, T mean) noexcept {
    if (n == 0) return as<T>(0);
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(NanSumSqDevF32)(in, n, mean);
    } else {
        return HWY_DYNAMIC_DISPATCH(NanSumSqDevF64)(in, n, mean);
    }
}

template <VmathScalar T>
void is_nan_mask(const T* in, u8* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        if constexpr (ComplexScalar<T>) {
            for (usize i = s; i < e; ++i)
                out[i] = (keel::is_nan(in[i].re) || keel::is_nan(in[i].im)) ? u8{1} : u8{0};
        } else {
            for (usize i = s; i < e; ++i) out[i] = keel::is_nan(in[i]) ? u8{1} : u8{0};
        }
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void is_inf_mask(const T* in, u8* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        if constexpr (ComplexScalar<T>) {
            for (usize i = s; i < e; ++i)
                out[i] = (keel::is_inf(in[i].re) || keel::is_inf(in[i].im)) ? u8{1} : u8{0};
        } else {
            for (usize i = s; i < e; ++i) out[i] = keel::is_inf(in[i]) ? u8{1} : u8{0};
        }
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
void is_finite_mask(const T* in, u8* out, usize n) noexcept {
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        if constexpr (ComplexScalar<T>) {
            for (usize i = s; i < e; ++i)
                out[i] = (keel::is_finite(in[i].re) && keel::is_finite(in[i].im)) ? u8{1} : u8{0};
        } else {
            for (usize i = s; i < e; ++i) out[i] = keel::is_finite(in[i]) ? u8{1} : u8{0};
        }
    }, detail::kCheapMaxWorkers);
}

template <VmathScalar T>
bool all_finite(const T* in, usize n) noexcept {
    if (n == 0) return true;
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(AllFiniteF32)(in, n);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(AllFiniteF64)(in, n);
    } else if constexpr (IsSame<T, c32>) {
        return HWY_DYNAMIC_DISPATCH(AllFiniteF32)(reinterpret_cast<const f32*>(in), n * 2u);
    } else {
        return HWY_DYNAMIC_DISPATCH(AllFiniteF64)(reinterpret_cast<const f64*>(in), n * 2u);
    }
}

template <VmathScalar T>
bool any_nan(const T* in, usize n) noexcept {
    if (n == 0) return false;
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(AnyNanF32)(in, n);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(AnyNanF64)(in, n);
    } else if constexpr (IsSame<T, c32>) {
        return HWY_DYNAMIC_DISPATCH(AnyNanF32)(reinterpret_cast<const f32*>(in), n * 2u);
    } else {
        return HWY_DYNAMIC_DISPATCH(AnyNanF64)(reinterpret_cast<const f64*>(in), n * 2u);
    }
}

template <RealScalar T>
bool all_nonnegative(const T* in, usize n) noexcept {
    if (n == 0) return true;
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(AllNonnegativeF32)(in, n);
    } else {
        return HWY_DYNAMIC_DISPATCH(AllNonnegativeF64)(in, n);
    }
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64> || IsSame<T, u8>)
bool any_nonzero(const T* in, usize n) noexcept {
    if (n == 0) return false;
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(AnyF32)(in, n);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(AnyF64)(in, n);
    } else {
        return HWY_DYNAMIC_DISPATCH(AnyU8)(in, n);
    }
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64> || IsSame<T, u8>)
bool all_nonzero(const T* in, usize n) noexcept {
    if (n == 0) return true;
    if constexpr (IsSame<T, f32>) {
        return HWY_DYNAMIC_DISPATCH(AllF32)(in, n);
    } else if constexpr (IsSame<T, f64>) {
        return HWY_DYNAMIC_DISPATCH(AllF64)(in, n);
    } else {
        return HWY_DYNAMIC_DISPATCH(AllU8)(in, n);
    }
}

template void cumsum<f32>(const f32*, f32*, usize) noexcept;
template void cumsum<f64>(const f64*, f64*, usize) noexcept;
template void cumprod<f32>(const f32*, f32*, usize) noexcept;
template void cumprod<f64>(const f64*, f64*, usize) noexcept;
template void cummax_nan<f32>(const f32*, f32*, usize) noexcept;
template void cummax_nan<f64>(const f64*, f64*, usize) noexcept;
template void cummin_nan<f32>(const f32*, f32*, usize) noexcept;
template void cummin_nan<f64>(const f64*, f64*, usize) noexcept;

template f32 nan_sum<f32>(const f32*, usize) noexcept;
template f64 nan_sum<f64>(const f64*, usize) noexcept;
template NanSumCount<f32> nan_sum_count<f32>(const f32*, usize) noexcept;
template NanSumCount<f64> nan_sum_count<f64>(const f64*, usize) noexcept;
template f32 nan_min<f32>(const f32*, usize) noexcept;
template f64 nan_min<f64>(const f64*, usize) noexcept;
template f32 nan_max<f32>(const f32*, usize) noexcept;
template f64 nan_max<f64>(const f64*, usize) noexcept;
template f32 sum_sq_dev<f32>(const f32*, usize, f32) noexcept;
template f64 sum_sq_dev<f64>(const f64*, usize, f64) noexcept;
template f32 nan_sum_sq_dev<f32>(const f32*, usize, f32) noexcept;
template f64 nan_sum_sq_dev<f64>(const f64*, usize, f64) noexcept;

template void is_nan_mask<f32>(const f32*, u8*, usize) noexcept;
template void is_nan_mask<f64>(const f64*, u8*, usize) noexcept;
template void is_nan_mask<c32>(const c32*, u8*, usize) noexcept;
template void is_nan_mask<c64>(const c64*, u8*, usize) noexcept;
template void is_inf_mask<f32>(const f32*, u8*, usize) noexcept;
template void is_inf_mask<f64>(const f64*, u8*, usize) noexcept;
template void is_inf_mask<c32>(const c32*, u8*, usize) noexcept;
template void is_inf_mask<c64>(const c64*, u8*, usize) noexcept;
template void is_finite_mask<f32>(const f32*, u8*, usize) noexcept;
template void is_finite_mask<f64>(const f64*, u8*, usize) noexcept;
template void is_finite_mask<c32>(const c32*, u8*, usize) noexcept;
template void is_finite_mask<c64>(const c64*, u8*, usize) noexcept;
template bool all_finite<f32>(const f32*, usize) noexcept;
template bool all_finite<f64>(const f64*, usize) noexcept;
template bool all_finite<c32>(const c32*, usize) noexcept;
template bool all_finite<c64>(const c64*, usize) noexcept;
template bool any_nan<f32>(const f32*, usize) noexcept;
template bool any_nan<f64>(const f64*, usize) noexcept;
template bool any_nan<c32>(const c32*, usize) noexcept;
template bool any_nan<c64>(const c64*, usize) noexcept;
template bool all_nonnegative<f32>(const f32*, usize) noexcept;
template bool all_nonnegative<f64>(const f64*, usize) noexcept;

template bool any_nonzero<f32>(const f32*, usize) noexcept;
template bool any_nonzero<f64>(const f64*, usize) noexcept;
template bool any_nonzero<u8>(const u8*, usize) noexcept;
template bool all_nonzero<f32>(const f32*, usize) noexcept;
template bool all_nonzero<f64>(const f64*, usize) noexcept;
template bool all_nonzero<u8>(const u8*, usize) noexcept;

} // namespace keel::vmath
#endif
