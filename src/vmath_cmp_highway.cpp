#include "keel/algo.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_cmp_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// IEEE-correct `!=` for floating-point SIMD: `Eq` is ordered (false when
// either lane is NaN), so `Not(Eq(a, b))` yields true for NaN-vs-anything.
#define KEEL_FP_EQ(a, b) hn::Eq((a), (b))
#define KEEL_FP_NE(a, b) hn::Not(hn::Eq((a), (b)))
#define KEEL_FP_LT(a, b) hn::Lt((a), (b))
#define KEEL_FP_GT(a, b) hn::Gt((a), (b))
#define KEEL_FP_LE(a, b) hn::Le((a), (b))
#define KEEL_FP_GE(a, b) hn::Ge((a), (b))

// Exact integer comparisons built from Eq / Lt / Gt / Not.
#define KEEL_INT_EQ(a, b) hn::Eq((a), (b))
#define KEEL_INT_NE(a, b) hn::Not(hn::Eq((a), (b)))
#define KEEL_INT_LT(a, b) hn::Lt((a), (b))
#define KEEL_INT_GT(a, b) hn::Gt((a), (b))
#define KEEL_INT_LE(a, b) hn::Not(hn::Gt((a), (b)))
#define KEEL_INT_GE(a, b) hn::Not(hn::Lt((a), (b)))

#if HWY_TARGET != HWY_SCALAR
template <class D64>
HWY_INLINE void store_mask_4x_f64(D64 d, hn::Mask<D64> m0, hn::Mask<D64> m1,
                                  hn::Mask<D64> m2, hn::Mask<D64> m3,
                                  u8* HWY_RESTRICT out) noexcept {
    const hn::Repartition<i32, D64> di32;
    const hn::Repartition<i16, decltype(di32)> di16;
    const hn::Rebind<u8, decltype(di16)> du8;
    const auto b0 = hn::BitCast(di32, hn::VecFromMask(d, m0));
    const auto b1 = hn::BitCast(di32, hn::VecFromMask(d, m1));
    const auto b2 = hn::BitCast(di32, hn::VecFromMask(d, m2));
    const auto b3 = hn::BitCast(di32, hn::VecFromMask(d, m3));
    const auto v32_0 = hn::ConcatEven(di32, b1, b0);
    const auto v32_1 = hn::ConcatEven(di32, b3, b2);
    const auto v16 = hn::And(hn::OrderedDemote2To(di16, v32_0, v32_1), hn::Set(di16, i16{1}));
    hn::StoreU(hn::DemoteTo(du8, v16), du8, out);
}

template <class D32>
HWY_INLINE void store_mask_4x_32(D32 /*d*/, hn::Mask<D32> m0, hn::Mask<D32> m1,
                                 hn::Mask<D32> m2, hn::Mask<D32> m3,
                                 u8* HWY_RESTRICT out) noexcept {
    const hn::Rebind<i32, D32> di32;
    const hn::Repartition<i16, decltype(di32)> di16;
    const hn::Repartition<u8, decltype(di16)> du8;
    const auto one32 = hn::Set(di32, i32{1});
    const auto v0 = hn::IfThenElseZero(hn::RebindMask(di32, m0), one32);
    const auto v1 = hn::IfThenElseZero(hn::RebindMask(di32, m1), one32);
    const auto v2 = hn::IfThenElseZero(hn::RebindMask(di32, m2), one32);
    const auto v3 = hn::IfThenElseZero(hn::RebindMask(di32, m3), one32);
    const auto p01 = hn::OrderedDemote2To(di16, v0, v1);
    const auto p23 = hn::OrderedDemote2To(di16, v2, v3);
    hn::StoreU(hn::OrderedDemote2To(du8, p01, p23), du8, out);
}
#endif

// ── f64 kernels ──────────────────────────────────────────────────────────────

#if HWY_TARGET != HWY_SCALAR
#define KEEL_F64_VEC_BODY_VV(CMP_EXPR)                                        \
    for (; i + 4 * N <= n; i += 4 * N) {                                      \
        const auto m0 = CMP_EXPR(hn::LoadU(d, a + i),         hn::LoadU(d, b + i));         \
        const auto m1 = CMP_EXPR(hn::LoadU(d, a + i + N),     hn::LoadU(d, b + i + N));     \
        const auto m2 = CMP_EXPR(hn::LoadU(d, a + i + 2 * N), hn::LoadU(d, b + i + 2 * N)); \
        const auto m3 = CMP_EXPR(hn::LoadU(d, a + i + 3 * N), hn::LoadU(d, b + i + 3 * N)); \
        store_mask_4x_f64(d, m0, m1, m2, m3, out + i);                        \
    }
#define KEEL_F64_VEC_BODY_VS(CMP_EXPR)                                        \
    for (; i + 4 * N <= n; i += 4 * N) {                                      \
        const auto m0 = CMP_EXPR(hn::LoadU(d, a + i),         sv);            \
        const auto m1 = CMP_EXPR(hn::LoadU(d, a + i + N),     sv);            \
        const auto m2 = CMP_EXPR(hn::LoadU(d, a + i + 2 * N), sv);            \
        const auto m3 = CMP_EXPR(hn::LoadU(d, a + i + 3 * N), sv);            \
        store_mask_4x_f64(d, m0, m1, m2, m3, out + i);                        \
    }
#else
#define KEEL_F64_VEC_BODY_VV(CMP_EXPR) (void)d; (void)N;
#define KEEL_F64_VEC_BODY_VS(CMP_EXPR) (void)d; (void)N; (void)sv;
#endif

#define KEEL_CMP_F64_LOOP(NAME, CMP_EXPR, SCALAR_OP)                          \
    void NAME##F64VV(const f64* HWY_RESTRICT a,                               \
                     const f64* HWY_RESTRICT b,                               \
                     u8* HWY_RESTRICT out, usize n) {                         \
        const hn::ScalableTag<f64> d;                                         \
        const usize N = hn::Lanes(d);                                         \
        usize i = 0;                                                          \
        KEEL_F64_VEC_BODY_VV(CMP_EXPR)                                        \
        for (; i < n; ++i)                                                    \
            out[i] = (a[i] SCALAR_OP b[i]) ? u8{1} : u8{0};                   \
    }                                                                         \
    void NAME##F64VS(const f64* HWY_RESTRICT a, f64 s,                        \
                     u8* HWY_RESTRICT out, usize n) {                         \
        const hn::ScalableTag<f64> d;                                         \
        const usize N = hn::Lanes(d);                                         \
        const auto sv = hn::Set(d, s);                                        \
        usize i = 0;                                                          \
        KEEL_F64_VEC_BODY_VS(CMP_EXPR)                                        \
        for (; i < n; ++i)                                                    \
            out[i] = (a[i] SCALAR_OP s) ? u8{1} : u8{0};                      \
    }

KEEL_CMP_F64_LOOP(Eq, KEEL_FP_EQ, ==)
KEEL_CMP_F64_LOOP(Ne, KEEL_FP_NE, !=)
KEEL_CMP_F64_LOOP(Lt, KEEL_FP_LT, < )
KEEL_CMP_F64_LOOP(Gt, KEEL_FP_GT, > )
KEEL_CMP_F64_LOOP(Le, KEEL_FP_LE, <=)
KEEL_CMP_F64_LOOP(Ge, KEEL_FP_GE, >=)

// ── 32-bit lane kernels (f32 and i32) ────────────────────────────────────────

#if HWY_TARGET != HWY_SCALAR
#define KEEL_32_VEC_BODY_VV(CMP_EXPR)                                         \
    for (; i + 4 * N <= n; i += 4 * N) {                                      \
        const auto m0 = CMP_EXPR(hn::LoadU(d, a + i),         hn::LoadU(d, b + i));         \
        const auto m1 = CMP_EXPR(hn::LoadU(d, a + i + N),     hn::LoadU(d, b + i + N));     \
        const auto m2 = CMP_EXPR(hn::LoadU(d, a + i + 2 * N), hn::LoadU(d, b + i + 2 * N)); \
        const auto m3 = CMP_EXPR(hn::LoadU(d, a + i + 3 * N), hn::LoadU(d, b + i + 3 * N)); \
        store_mask_4x_32(d, m0, m1, m2, m3, out + i);                         \
    }
#define KEEL_32_VEC_BODY_VS(CMP_EXPR)                                         \
    for (; i + 4 * N <= n; i += 4 * N) {                                      \
        const auto m0 = CMP_EXPR(hn::LoadU(d, a + i),         sv);            \
        const auto m1 = CMP_EXPR(hn::LoadU(d, a + i + N),     sv);            \
        const auto m2 = CMP_EXPR(hn::LoadU(d, a + i + 2 * N), sv);            \
        const auto m3 = CMP_EXPR(hn::LoadU(d, a + i + 3 * N), sv);            \
        store_mask_4x_32(d, m0, m1, m2, m3, out + i);                         \
    }
#else
#define KEEL_32_VEC_BODY_VV(CMP_EXPR)
#define KEEL_32_VEC_BODY_VS(CMP_EXPR)
#endif

#define KEEL_CMP_32_LOOP(NAME, SUFFIX, CTYPE, CMP_EXPR, SCALAR_OP)            \
    void NAME##SUFFIX##VV(const CTYPE* HWY_RESTRICT a,                        \
                          const CTYPE* HWY_RESTRICT b,                        \
                          u8* HWY_RESTRICT out, usize n) {                    \
        const hn::ScalableTag<CTYPE> d;                                       \
        const hn::Rebind<i32, decltype(d)> di32;                              \
        const hn::Rebind<u8, decltype(d)> du8;                                \
        const auto one32 = hn::Set(di32, i32{1});                             \
        const usize N = hn::Lanes(d);                                         \
        usize i = 0;                                                          \
        KEEL_32_VEC_BODY_VV(CMP_EXPR)                                         \
        for (; i + N <= n; i += N) {                                          \
            const auto m = CMP_EXPR(hn::LoadU(d, a + i), hn::LoadU(d, b + i)); \
            const auto v = hn::IfThenElseZero(hn::RebindMask(di32, m), one32); \
            hn::StoreU(hn::DemoteTo(du8, v), du8, out + i);                   \
        }                                                                     \
        for (; i < n; ++i)                                                    \
            out[i] = (a[i] SCALAR_OP b[i]) ? u8{1} : u8{0};                   \
    }                                                                         \
    void NAME##SUFFIX##VS(const CTYPE* HWY_RESTRICT a, CTYPE s,               \
                          u8* HWY_RESTRICT out, usize n) {                    \
        const hn::ScalableTag<CTYPE> d;                                       \
        const hn::Rebind<i32, decltype(d)> di32;                              \
        const hn::Rebind<u8, decltype(d)> du8;                                \
        const auto one32 = hn::Set(di32, i32{1});                             \
        const usize N = hn::Lanes(d);                                         \
        const auto sv = hn::Set(d, s);                                        \
        usize i = 0;                                                          \
        KEEL_32_VEC_BODY_VS(CMP_EXPR)                                         \
        for (; i + N <= n; i += N) {                                          \
            const auto m = CMP_EXPR(hn::LoadU(d, a + i), sv);                 \
            const auto v = hn::IfThenElseZero(hn::RebindMask(di32, m), one32); \
            hn::StoreU(hn::DemoteTo(du8, v), du8, out + i);                   \
        }                                                                     \
        for (; i < n; ++i)                                                    \
            out[i] = (a[i] SCALAR_OP s) ? u8{1} : u8{0};                      \
    }

KEEL_CMP_32_LOOP(Eq, F32, f32, KEEL_FP_EQ, ==)
KEEL_CMP_32_LOOP(Ne, F32, f32, KEEL_FP_NE, !=)
KEEL_CMP_32_LOOP(Lt, F32, f32, KEEL_FP_LT, < )
KEEL_CMP_32_LOOP(Gt, F32, f32, KEEL_FP_GT, > )
KEEL_CMP_32_LOOP(Le, F32, f32, KEEL_FP_LE, <=)
KEEL_CMP_32_LOOP(Ge, F32, f32, KEEL_FP_GE, >=)

KEEL_CMP_32_LOOP(Eq, I32, i32, KEEL_INT_EQ, ==)
KEEL_CMP_32_LOOP(Ne, I32, i32, KEEL_INT_NE, !=)
KEEL_CMP_32_LOOP(Lt, I32, i32, KEEL_INT_LT, < )
KEEL_CMP_32_LOOP(Gt, I32, i32, KEEL_INT_GT, > )
KEEL_CMP_32_LOOP(Le, I32, i32, KEEL_INT_LE, <=)
KEEL_CMP_32_LOOP(Ge, I32, i32, KEEL_INT_GE, >=)

// ── u8 kernels ───────────────────────────────────────────────────────────────

#define KEEL_CMP_U8_LOOP(NAME, CMP_EXPR, SCALAR_OP)                           \
    void NAME##U8VV(const u8* HWY_RESTRICT a,                                 \
                    const u8* HWY_RESTRICT b,                                 \
                    u8* HWY_RESTRICT out, usize n) {                          \
        const hn::ScalableTag<u8> d;                                          \
        const auto one = hn::Set(d, u8{1});                                   \
        const usize N = hn::Lanes(d);                                         \
        usize i = 0;                                                          \
        for (; i + N <= n; i += N) {                                          \
            const auto m = CMP_EXPR(hn::LoadU(d, a + i), hn::LoadU(d, b + i)); \
            hn::StoreU(hn::IfThenElseZero(m, one), d, out + i);               \
        }                                                                     \
        for (; i < n; ++i)                                                    \
            out[i] = (a[i] SCALAR_OP b[i]) ? u8{1} : u8{0};                   \
    }                                                                         \
    void NAME##U8VS(const u8* HWY_RESTRICT a, u8 s,                           \
                    u8* HWY_RESTRICT out, usize n) {                          \
        const hn::ScalableTag<u8> d;                                          \
        const auto one = hn::Set(d, u8{1});                                   \
        const auto sv = hn::Set(d, s);                                        \
        const usize N = hn::Lanes(d);                                         \
        usize i = 0;                                                          \
        for (; i + N <= n; i += N) {                                          \
            const auto m = CMP_EXPR(hn::LoadU(d, a + i), sv);                 \
            hn::StoreU(hn::IfThenElseZero(m, one), d, out + i);               \
        }                                                                     \
        for (; i < n; ++i)                                                    \
            out[i] = (a[i] SCALAR_OP s) ? u8{1} : u8{0};                      \
    }

KEEL_CMP_U8_LOOP(Eq, KEEL_INT_EQ, ==)
KEEL_CMP_U8_LOOP(Ne, KEEL_INT_NE, !=)
KEEL_CMP_U8_LOOP(Lt, KEEL_INT_LT, < )
KEEL_CMP_U8_LOOP(Gt, KEEL_INT_GT, > )
KEEL_CMP_U8_LOOP(Le, KEEL_INT_LE, <=)
KEEL_CMP_U8_LOOP(Ge, KEEL_INT_GE, >=)

#undef KEEL_CMP_U8_LOOP
#undef KEEL_CMP_32_LOOP
#undef KEEL_32_VEC_BODY_VV
#undef KEEL_32_VEC_BODY_VS
#undef KEEL_CMP_F64_LOOP
#undef KEEL_F64_VEC_BODY_VV
#undef KEEL_F64_VEC_BODY_VS
#undef KEEL_INT_GE
#undef KEEL_INT_LE
#undef KEEL_INT_GT
#undef KEEL_INT_LT
#undef KEEL_INT_NE
#undef KEEL_INT_EQ
#undef KEEL_FP_GE
#undef KEEL_FP_LE
#undef KEEL_FP_GT
#undef KEEL_FP_LT
#undef KEEL_FP_NE
#undef KEEL_FP_EQ

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

#define KEEL_EXPORT_CMP_TYPE(SUFFIX) \
    HWY_EXPORT(Eq##SUFFIX##VV);      \
    HWY_EXPORT(Eq##SUFFIX##VS);      \
    HWY_EXPORT(Ne##SUFFIX##VV);      \
    HWY_EXPORT(Ne##SUFFIX##VS);      \
    HWY_EXPORT(Lt##SUFFIX##VV);      \
    HWY_EXPORT(Lt##SUFFIX##VS);      \
    HWY_EXPORT(Gt##SUFFIX##VV);      \
    HWY_EXPORT(Gt##SUFFIX##VS);      \
    HWY_EXPORT(Le##SUFFIX##VV);      \
    HWY_EXPORT(Le##SUFFIX##VS);      \
    HWY_EXPORT(Ge##SUFFIX##VV);      \
    HWY_EXPORT(Ge##SUFFIX##VS);

KEEL_EXPORT_CMP_TYPE(F64)
KEEL_EXPORT_CMP_TYPE(F32)
KEEL_EXPORT_CMP_TYPE(I32)
KEEL_EXPORT_CMP_TYPE(U8)

#undef KEEL_EXPORT_CMP_TYPE

namespace {

#define KEEL_DEFINE_CMP_DISPATCH(SUFFIX, CTYPE)                                       \
    void run_##SUFFIX##_vv(CmpOp op, const CTYPE* a, const CTYPE* b,                  \
                           u8* out, usize n) noexcept {                               \
        switch (op) {                                                                 \
            case CmpOp::Eq: HWY_DYNAMIC_DISPATCH(Eq##SUFFIX##VV)(a, b, out, n); break; \
            case CmpOp::Ne: HWY_DYNAMIC_DISPATCH(Ne##SUFFIX##VV)(a, b, out, n); break; \
            case CmpOp::Lt: HWY_DYNAMIC_DISPATCH(Lt##SUFFIX##VV)(a, b, out, n); break; \
            case CmpOp::Gt: HWY_DYNAMIC_DISPATCH(Gt##SUFFIX##VV)(a, b, out, n); break; \
            case CmpOp::Le: HWY_DYNAMIC_DISPATCH(Le##SUFFIX##VV)(a, b, out, n); break; \
            case CmpOp::Ge: HWY_DYNAMIC_DISPATCH(Ge##SUFFIX##VV)(a, b, out, n); break; \
        }                                                                             \
    }                                                                                 \
    void run_##SUFFIX##_vs(CmpOp op, const CTYPE* a, CTYPE s,                         \
                           u8* out, usize n) noexcept {                               \
        switch (op) {                                                                 \
            case CmpOp::Eq: HWY_DYNAMIC_DISPATCH(Eq##SUFFIX##VS)(a, s, out, n); break; \
            case CmpOp::Ne: HWY_DYNAMIC_DISPATCH(Ne##SUFFIX##VS)(a, s, out, n); break; \
            case CmpOp::Lt: HWY_DYNAMIC_DISPATCH(Lt##SUFFIX##VS)(a, s, out, n); break; \
            case CmpOp::Gt: HWY_DYNAMIC_DISPATCH(Gt##SUFFIX##VS)(a, s, out, n); break; \
            case CmpOp::Le: HWY_DYNAMIC_DISPATCH(Le##SUFFIX##VS)(a, s, out, n); break; \
            case CmpOp::Ge: HWY_DYNAMIC_DISPATCH(Ge##SUFFIX##VS)(a, s, out, n); break; \
        }                                                                             \
    }

KEEL_DEFINE_CMP_DISPATCH(F64, f64)
KEEL_DEFINE_CMP_DISPATCH(F32, f32)
KEEL_DEFINE_CMP_DISPATCH(U8,  u8)
KEEL_DEFINE_CMP_DISPATCH(I32, i32)

#undef KEEL_DEFINE_CMP_DISPATCH

template <typename IntT>
void run_int_vs_f64_impl(CmpOp op, const IntT* a, f64 s, u8* out, usize n) noexcept {
    if (n == 0u) return;
    if (keel::is_nan(s)) {
        keel::fill_n(out, n, (op == CmpOp::Ne) ? u8{1} : u8{0});
        return;
    }
    constexpr f64 kMinD = as<f64>(Limits<IntT>::kMin);
    constexpr f64 kMaxD = as<f64>(Limits<IntT>::kMax);

    switch (op) {
        case CmpOp::Eq:
        case CmpOp::Ne:
            if (s < kMinD || s > kMaxD || keel::floor(s) != s) {
                keel::fill_n(out, n, (op == CmpOp::Ne) ? u8{1} : u8{0});
                return;
            }
            cmp_vs<IntT>(op, a, as<IntT>(s), out, n);
            return;
        case CmpOp::Lt:
        case CmpOp::Ge: {
            const bool is_lt = (op == CmpOp::Lt);
            if (s <= kMinD) {
                keel::fill_n(out, n, is_lt ? u8{0} : u8{1});
                return;
            }
            if (s > kMaxD) {
                keel::fill_n(out, n, is_lt ? u8{1} : u8{0});
                return;
            }
            const IntT thresh = as<IntT>(keel::ceil(s) - 1.0);
            cmp_vs<IntT>(is_lt ? CmpOp::Le : CmpOp::Gt, a, thresh, out, n);
            return;
        }
        case CmpOp::Le:
        case CmpOp::Gt: {
            const bool is_le = (op == CmpOp::Le);
            if (s < kMinD) {
                keel::fill_n(out, n, is_le ? u8{0} : u8{1});
                return;
            }
            if (s >= kMaxD) {
                keel::fill_n(out, n, is_le ? u8{1} : u8{0});
                return;
            }
            const IntT thresh = as<IntT>(keel::floor(s));
            cmp_vs<IntT>(is_le ? CmpOp::Le : CmpOp::Gt, a, thresh, out, n);
            return;
        }
    }
}

} // namespace

template <typename T>
    requires(IsSame<T, f64> || IsSame<T, f32> || IsSame<T, i32> || IsSame<T, u8>)
void cmp_vv(CmpOp op, const T* a, const T* b, u8* out, usize n) noexcept {
    if (n == 0u) return;
    if constexpr (IsSame<T, f64>) {
        run_F64_vv(op, a, b, out, n);
    } else if constexpr (IsSame<T, f32>) {
        run_F32_vv(op, a, b, out, n);
    } else if constexpr (IsSame<T, i32>) {
        run_I32_vv(op, a, b, out, n);
    } else {
        run_U8_vv(op, a, b, out, n);
    }
}

template <typename T>
    requires(IsSame<T, f64> || IsSame<T, f32> || IsSame<T, i32> || IsSame<T, u8>)
void cmp_vs(CmpOp op, const T* a, T s, u8* out, usize n) noexcept {
    if (n == 0u) return;
    if constexpr (IsSame<T, f64>) {
        run_F64_vs(op, a, s, out, n);
    } else if constexpr (IsSame<T, f32>) {
        run_F32_vs(op, a, s, out, n);
    } else if constexpr (IsSame<T, i32>) {
        run_I32_vs(op, a, s, out, n);
    } else {
        run_U8_vs(op, a, s, out, n);
    }
}

template <typename T>
    requires(IsSame<T, u8> || IsSame<T, i32>)
void cmp_int_vs_f64(CmpOp op, const T* a, f64 s, u8* out, usize n) noexcept {
    run_int_vs_f64_impl<T>(op, a, s, out, n);
}

template void cmp_vv<f64>(CmpOp, const f64*, const f64*, u8*, usize) noexcept;
template void cmp_vv<f32>(CmpOp, const f32*, const f32*, u8*, usize) noexcept;
template void cmp_vv<i32>(CmpOp, const i32*, const i32*, u8*, usize) noexcept;
template void cmp_vv<u8>(CmpOp, const u8*, const u8*, u8*, usize) noexcept;

template void cmp_vs<f64>(CmpOp, const f64*, f64, u8*, usize) noexcept;
template void cmp_vs<f32>(CmpOp, const f32*, f32, u8*, usize) noexcept;
template void cmp_vs<i32>(CmpOp, const i32*, i32, u8*, usize) noexcept;
template void cmp_vs<u8>(CmpOp, const u8*, u8, u8*, usize) noexcept;

template void cmp_int_vs_f64<u8>(CmpOp, const u8*, f64, u8*, usize) noexcept;
template void cmp_int_vs_f64<i32>(CmpOp, const i32*, f64, u8*, usize) noexcept;

} // namespace keel::vmath
#endif // HWY_ONCE
