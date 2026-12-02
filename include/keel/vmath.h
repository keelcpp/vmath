#pragma once

#include "keel/complex.h"
#include "keel/core.h"
#include "keel/ref.h"

namespace keel::vmath {

template <typename T>
concept RealScalar = IsSame<T, f32> || IsSame<T, f64>;

template <typename T>
concept ComplexScalar = IsSame<T, c32> || IsSame<T, c64>;

// ============================================================================
// 1. Primary, Degree, Pi-Scaled & Reciprocal Real Trigonometry (f32 / f64)
// ============================================================================

#define KEEL_VMATH_DECL_UNARY_REAL(fn)                                                \
    void fn(const f32* in, f32* out, usize n) noexcept;                               \
    void fn(const f64* in, f64* out, usize n) noexcept;                               \
    inline void fn(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept {                 \
        KEEL_ASSERT(in.size() == out.size());                                         \
        fn(in.data(), out.data(), in.size());                                         \
    }                                                                                 \
    inline void fn(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept {                 \
        KEEL_ASSERT(in.size() == out.size());                                         \
        fn(in.data(), out.data(), in.size());                                         \
    }

#define KEEL_VMATH_DECL_BINARY_REAL(fn)                                               \
    void fn(const f32* a, const f32* b, f32* out, usize n) noexcept;                  \
    void fn(const f64* a, const f64* b, f64* out, usize n) noexcept;                  \
    inline void fn(ArrayRef<f32> a, ArrayRef<f32> b, MutArrayRef<f32> out) noexcept { \
        KEEL_ASSERT(a.size() == b.size() && a.size() == out.size());                  \
        fn(a.data(), b.data(), out.data(), a.size());                                 \
    }                                                                                 \
    inline void fn(ArrayRef<f64> a, ArrayRef<f64> b, MutArrayRef<f64> out) noexcept { \
        KEEL_ASSERT(a.size() == b.size() && a.size() == out.size());                  \
        fn(a.data(), b.data(), out.data(), a.size());                                 \
    }

KEEL_VMATH_DECL_UNARY_REAL(sin)
KEEL_VMATH_DECL_UNARY_REAL(cos)
KEEL_VMATH_DECL_UNARY_REAL(tan)
KEEL_VMATH_DECL_UNARY_REAL(asin)
KEEL_VMATH_DECL_UNARY_REAL(acos)
KEEL_VMATH_DECL_UNARY_REAL(atan)
KEEL_VMATH_DECL_BINARY_REAL(atan2)
KEEL_VMATH_DECL_BINARY_REAL(hypot)

void sincos(const f32* in, f32* out_sin, f32* out_cos, usize n) noexcept;
void sincos(const f64* in, f64* out_sin, f64* out_cos, usize n) noexcept;
inline void sincos(ArrayRef<f32> in, MutArrayRef<f32> out_sin, MutArrayRef<f32> out_cos) noexcept {
    KEEL_ASSERT(in.size() == out_sin.size() && in.size() == out_cos.size());
    sincos(in.data(), out_sin.data(), out_cos.data(), in.size());
}
inline void sincos(ArrayRef<f64> in, MutArrayRef<f64> out_sin, MutArrayRef<f64> out_cos) noexcept {
    KEEL_ASSERT(in.size() == out_sin.size() && in.size() == out_cos.size());
    sincos(in.data(), out_sin.data(), out_cos.data(), in.size());
}

KEEL_VMATH_DECL_UNARY_REAL(sind)
KEEL_VMATH_DECL_UNARY_REAL(cosd)
KEEL_VMATH_DECL_UNARY_REAL(tand)
KEEL_VMATH_DECL_UNARY_REAL(asind)
KEEL_VMATH_DECL_UNARY_REAL(acosd)
KEEL_VMATH_DECL_UNARY_REAL(atand)
KEEL_VMATH_DECL_BINARY_REAL(atan2d)

KEEL_VMATH_DECL_UNARY_REAL(sinpi)
KEEL_VMATH_DECL_UNARY_REAL(cospi)

KEEL_VMATH_DECL_UNARY_REAL(sec)
KEEL_VMATH_DECL_UNARY_REAL(csc)
KEEL_VMATH_DECL_UNARY_REAL(cot)
KEEL_VMATH_DECL_UNARY_REAL(sech)
KEEL_VMATH_DECL_UNARY_REAL(csch)
KEEL_VMATH_DECL_UNARY_REAL(coth)
KEEL_VMATH_DECL_UNARY_REAL(secd)
KEEL_VMATH_DECL_UNARY_REAL(cscd)
KEEL_VMATH_DECL_UNARY_REAL(cotd)
KEEL_VMATH_DECL_UNARY_REAL(asec)
KEEL_VMATH_DECL_UNARY_REAL(acsc)
KEEL_VMATH_DECL_UNARY_REAL(acot)
KEEL_VMATH_DECL_UNARY_REAL(asech)
KEEL_VMATH_DECL_UNARY_REAL(acsch)
KEEL_VMATH_DECL_UNARY_REAL(acoth)
KEEL_VMATH_DECL_UNARY_REAL(asecd)
KEEL_VMATH_DECL_UNARY_REAL(acscd)
KEEL_VMATH_DECL_UNARY_REAL(acotd)

// ============================================================================
// 2. Hyperbolic, Exponential, Logarithmic, Power, Rounding & Modulo (f32 / f64)
// ============================================================================

KEEL_VMATH_DECL_UNARY_REAL(sinh)
KEEL_VMATH_DECL_UNARY_REAL(cosh)
KEEL_VMATH_DECL_UNARY_REAL(tanh)
KEEL_VMATH_DECL_UNARY_REAL(asinh)
KEEL_VMATH_DECL_UNARY_REAL(acosh)
KEEL_VMATH_DECL_UNARY_REAL(atanh)

KEEL_VMATH_DECL_UNARY_REAL(exp)
KEEL_VMATH_DECL_UNARY_REAL(exp2)
KEEL_VMATH_DECL_UNARY_REAL(expm1)
KEEL_VMATH_DECL_UNARY_REAL(log)
KEEL_VMATH_DECL_UNARY_REAL(log2)
KEEL_VMATH_DECL_UNARY_REAL(log10)
KEEL_VMATH_DECL_UNARY_REAL(log1p)

KEEL_VMATH_DECL_UNARY_REAL(sqrt)
KEEL_VMATH_DECL_UNARY_REAL(cbrt)
KEEL_VMATH_DECL_BINARY_REAL(pow)

void pow_scalar(const f32* a, f32 b, f32* out, usize n) noexcept;
void pow_scalar(const f64* a, f64 b, f64* out, usize n) noexcept;
void scalar_pow(f32 a, const f32* b, f32* out, usize n) noexcept;
void scalar_pow(f64 a, const f64* b, f64* out, usize n) noexcept;

KEEL_VMATH_DECL_UNARY_REAL(abs)
KEEL_VMATH_DECL_UNARY_REAL(sign)
KEEL_VMATH_DECL_UNARY_REAL(ceil)
KEEL_VMATH_DECL_UNARY_REAL(floor)
KEEL_VMATH_DECL_UNARY_REAL(trunc)
KEEL_VMATH_DECL_UNARY_REAL(round)

KEEL_VMATH_DECL_BINARY_REAL(mod)
KEEL_VMATH_DECL_BINARY_REAL(rem)

void mod_scalar(const f32* a, f32 m, f32* out, usize n) noexcept;
void mod_scalar(const f64* a, f64 m, f64* out, usize n) noexcept;
void scalar_mod(f32 a, const f32* b, f32* out, usize n) noexcept;
void scalar_mod(f64 a, const f64* b, f64* out, usize n) noexcept;

void rem_scalar(const f32* a, f32 m, f32* out, usize n) noexcept;
void rem_scalar(const f64* a, f64 m, f64* out, usize n) noexcept;
void scalar_rem(f32 a, const f32* b, f32* out, usize n) noexcept;
void scalar_rem(f64 a, const f64* b, f64* out, usize n) noexcept;

KEEL_VMATH_DECL_UNARY_REAL(deg_to_rad)
KEEL_VMATH_DECL_UNARY_REAL(rad_to_deg)
KEEL_VMATH_DECL_UNARY_REAL(wrap_to_pi)
KEEL_VMATH_DECL_UNARY_REAL(wrap_to_2pi)
KEEL_VMATH_DECL_UNARY_REAL(wrap_to_180)
KEEL_VMATH_DECL_UNARY_REAL(wrap_to_360)

#undef KEEL_VMATH_DECL_UNARY_REAL
#undef KEEL_VMATH_DECL_BINARY_REAL

// ============================================================================
// 3. Optimistic Single-Pass Domain-Checked Real Kernels (f32 / f64)
//    Returns true if all elements stayed in the real-valued domain (NaN stays
//    real NaN); returns false with early bailout if any element requires
//    complex promotion.
// ============================================================================

#define KEEL_VMATH_DECL_TRY_UNARY_REAL(fn)                                            \
    [[nodiscard]] bool fn(const f32* in, f32* out, usize n) noexcept;                 \
    [[nodiscard]] bool fn(const f64* in, f64* out, usize n) noexcept;                 \
    [[nodiscard]] inline bool fn(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept {   \
        KEEL_ASSERT(in.size() == out.size());                                         \
        return fn(in.data(), out.data(), in.size());                                  \
    }                                                                                 \
    [[nodiscard]] inline bool fn(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept {   \
        KEEL_ASSERT(in.size() == out.size());                                         \
        return fn(in.data(), out.data(), in.size());                                  \
    }

KEEL_VMATH_DECL_TRY_UNARY_REAL(try_asin)
KEEL_VMATH_DECL_TRY_UNARY_REAL(try_acos)
KEEL_VMATH_DECL_TRY_UNARY_REAL(try_atanh)
KEEL_VMATH_DECL_TRY_UNARY_REAL(try_acosh)
KEEL_VMATH_DECL_TRY_UNARY_REAL(try_sqrt)
KEEL_VMATH_DECL_TRY_UNARY_REAL(try_log)
KEEL_VMATH_DECL_TRY_UNARY_REAL(try_log2)
KEEL_VMATH_DECL_TRY_UNARY_REAL(try_log10)
KEEL_VMATH_DECL_TRY_UNARY_REAL(try_log1p)

[[nodiscard]] bool try_asec(const f32* in, f32* out, usize n) noexcept;
[[nodiscard]] bool try_asec(const f64* in, f64* out, usize n) noexcept;
[[nodiscard]] bool try_acsc(const f32* in, f32* out, usize n) noexcept;
[[nodiscard]] bool try_acsc(const f64* in, f64* out, usize n) noexcept;
[[nodiscard]] bool try_asech(const f32* in, f32* out, usize n) noexcept;
[[nodiscard]] bool try_asech(const f64* in, f64* out, usize n) noexcept;
[[nodiscard]] bool try_acoth(const f32* in, f32* out, usize n) noexcept;
[[nodiscard]] bool try_acoth(const f64* in, f64* out, usize n) noexcept;

#undef KEEL_VMATH_DECL_TRY_UNARY_REAL

// ============================================================================
// 4. Complex Vector Math & Coordinate Transforms (c32 / c64 / f32 / f64)
// ============================================================================

#define KEEL_VMATH_DECL_UNARY_COMPLEX(fn)                                             \
    void fn(const c32* in, c32* out, usize n) noexcept;                               \
    void fn(const c64* in, c64* out, usize n) noexcept;                               \
    inline void fn(ArrayRef<c32> in, MutArrayRef<c32> out) noexcept {                 \
        KEEL_ASSERT(in.size() == out.size());                                         \
        fn(in.data(), out.data(), in.size());                                         \
    }                                                                                 \
    inline void fn(ArrayRef<c64> in, MutArrayRef<c64> out) noexcept {                 \
        KEEL_ASSERT(in.size() == out.size());                                         \
        fn(in.data(), out.data(), in.size());                                         \
    }

KEEL_VMATH_DECL_UNARY_COMPLEX(sin)
KEEL_VMATH_DECL_UNARY_COMPLEX(cos)
KEEL_VMATH_DECL_UNARY_COMPLEX(exp)
KEEL_VMATH_DECL_UNARY_COMPLEX(sinh)
KEEL_VMATH_DECL_UNARY_COMPLEX(cosh)
KEEL_VMATH_DECL_UNARY_COMPLEX(conj)

#undef KEEL_VMATH_DECL_UNARY_COMPLEX

void abs(const c32* in, f32* out, usize n) noexcept;
void abs(const c64* in, f64* out, usize n) noexcept;
inline void abs(ArrayRef<c32> in, MutArrayRef<f32> out) noexcept {
    KEEL_ASSERT(in.size() == out.size());
    abs(in.data(), out.data(), in.size());
}
inline void abs(ArrayRef<c64> in, MutArrayRef<f64> out) noexcept {
    KEEL_ASSERT(in.size() == out.size());
    abs(in.data(), out.data(), in.size());
}

void arg(const c32* in, f32* out, usize n) noexcept;
void arg(const c64* in, f64* out, usize n) noexcept;
inline void arg(ArrayRef<c32> in, MutArrayRef<f32> out) noexcept {
    KEEL_ASSERT(in.size() == out.size());
    arg(in.data(), out.data(), in.size());
}
inline void arg(ArrayRef<c64> in, MutArrayRef<f64> out) noexcept {
    KEEL_ASSERT(in.size() == out.size());
    arg(in.data(), out.data(), in.size());
}

[[nodiscard]] bool all_imag_zero(const c32* in, usize n) noexcept;
[[nodiscard]] bool all_imag_zero(const c64* in, usize n) noexcept;
[[nodiscard]] inline bool all_imag_zero(ArrayRef<c32> in) noexcept {
    return all_imag_zero(in.data(), in.size());
}
[[nodiscard]] inline bool all_imag_zero(ArrayRef<c64> in) noexcept {
    return all_imag_zero(in.data(), in.size());
}

void pol2cart(const f32* theta, const f32* rho, f32* out_x, f32* out_y, usize n) noexcept;
void pol2cart(const f64* theta, const f64* rho, f64* out_x, f64* out_y, usize n) noexcept;
void cart2pol(const f32* x, const f32* y, f32* out_theta, f32* out_rho, usize n) noexcept;
void cart2pol(const f64* x, const f64* y, f64* out_theta, f64* out_rho, usize n) noexcept;

// ============================================================================
// 5. Fused Unary Affine & Shift-Divide Kernels (f32 / f64)
//    unary_affine:    out[i] = op(x[i] * scale + offset)   (two IEEE roundings)
//    unary_shift_div: out[i] = op((x[i] - sub) / div)      (two IEEE roundings)
// ============================================================================

enum class UnaryOp : u8 {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Asinh,
    Acosh,
    Atanh,
    Exp,
    Expm1,
    Log,
    Log2,
    Log10,
    Log1p,
    Sqrt,
    Abs,
    Floor,
    Ceil,
    Trunc,
    Round,
};

void unary_affine(UnaryOp op, const f32* x, f32 scale, f32 offset, f32* out, usize n) noexcept;
void unary_affine(UnaryOp op, const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept;

void unary_shift_div(UnaryOp op, const f32* x, f32 sub, f32 div, f32* out, usize n) noexcept;
void unary_shift_div(UnaryOp op, const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept;

[[nodiscard]] bool try_unary_affine(UnaryOp op, const f32* x, f32 scale, f32 offset, f32* out, usize n) noexcept;
[[nodiscard]] bool try_unary_affine(UnaryOp op, const f64* x, f64 scale, f64 offset, f64* out, usize n) noexcept;

[[nodiscard]] bool try_unary_shift_div(UnaryOp op, const f32* x, f32 sub, f32 div, f32* out, usize n) noexcept;
[[nodiscard]] bool try_unary_shift_div(UnaryOp op, const f64* x, f64 sub, f64 div, f64* out, usize n) noexcept;

} // namespace keel::vmath
