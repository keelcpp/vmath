#pragma once

#include "keel/bits.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/thread_pool.h"

namespace keel::vmath {

// ============================================================================
// Scalar Traits, Concepts & Contiguous Range Deduction
// ============================================================================

template <typename T>
struct ScalarTraits {};

template <>
struct ScalarTraits<f32> {
    using ValueType = f32;
    using RealType = f32;
    using ComplexType = c32;
    static constexpr bool kIsComplex = false;
};

template <>
struct ScalarTraits<f64> {
    using ValueType = f64;
    using RealType = f64;
    using ComplexType = c64;
    static constexpr bool kIsComplex = false;
};

template <>
struct ScalarTraits<c32> {
    using ValueType = c32;
    using RealType = f32;
    using ComplexType = c32;
    static constexpr bool kIsComplex = true;
};

template <>
struct ScalarTraits<c64> {
    using ValueType = c64;
    using RealType = f64;
    using ComplexType = c64;
    static constexpr bool kIsComplex = true;
};

template <typename T>
concept RealScalar = IsSame<T, f32> || IsSame<T, f64>;

template <typename T>
concept ComplexScalar = IsSame<T, c32> || IsSame<T, c64>;

template <typename T>
concept VmathScalar = RealScalar<T> || ComplexScalar<T>;

template <typename T>
using ScalarOf = typename ScalarTraits<T>::ValueType;

template <typename T>
using RealOf = typename ScalarTraits<T>::RealType;

template <typename T>
using ComplexOf = typename ScalarTraits<T>::ComplexType;

namespace detail {

template <typename R>
struct ElemOfImpl {
    using Type = void;
};

template <typename T, usize N>
struct ElemOfImpl<T[N]> {
    using Type = RemoveCv<T>;
};

template <typename R>
    requires(!keel::detail::kIsStridedMdRef<R>) &&
            requires(const R& r) {
                r.data();
                r.size();
            } && IsPointer<decltype(keel::detail::declval<const R&>().data())>
struct ElemOfImpl<R> {
    using Type = RemoveCv<RemovePointer<decltype(keel::detail::declval<const R&>().data())>>;
};

template <typename R>
using ElemOf = typename ElemOfImpl<RemoveCvRef<R>>::Type;

template <typename ExplicitT, typename Range>
using DeduceElem = Conditional<IsSame<ExplicitT, void>, ElemOf<Range>, ExplicitT>;

template <typename T>
inline constexpr bool kIsLvalueRef = false;

template <typename T>
inline constexpr bool kIsLvalueRef<T&> = true;

template <typename R, typename T>
concept ContiguousIn = VmathScalar<T> && requires(const R& r) {
    requires IsSame<ElemOf<R>, T>;
    ArrayRef<T>(r);
};

template <typename R, typename T>
concept ContiguousOut =
    VmathScalar<T> && (kIsLvalueRef<R> || IsSame<RemoveCvRef<R>, MutArrayRef<T>>) &&
    requires(R&& r) {
        requires IsSame<ElemOf<R>, T>;
        MutArrayRef<T>(keel::forward<R>(r));
    };

template <typename InElem, typename OutElem = InElem>
struct UnarySpan {
    const InElem* in;
    OutElem* out;
    usize n;
};

template <typename T>
struct BinarySpan {
    const T* a;
    const T* b;
    T* out;
    usize n;
};

template <typename T>
struct BinaryInSpan {
    const T* a;
    const T* b;
    usize n;
};

template <typename T>
struct TernarySpan {
    const T* a;
    const T* b;
    const T* c;
    T* out;
    usize n;
};

template <typename T>
struct UnaryDualOutSpan {
    const T* in;
    T* out0;
    T* out1;
    usize n;
};

template <typename T>
struct BinaryDualOutSpan {
    const T* a;
    const T* b;
    T* out0;
    T* out1;
    usize n;
};

template <typename InElem, typename OutElem = InElem, typename In, typename Out>
[[nodiscard]] constexpr UnarySpan<InElem, OutElem> bind_unary(const In& in, Out&& out) noexcept {
    const ArrayRef<InElem> s_in(in);
    const MutArrayRef<OutElem> s_out(keel::forward<Out>(out));
    KEEL_ASSERT(s_in.size() == s_out.size());
    return {s_in.data(), s_out.data(), s_in.size()};
}

template <typename T, typename A, typename B, typename Out>
[[nodiscard]] constexpr BinarySpan<T> bind_binary(const A& a, const B& b, Out&& out) noexcept {
    const ArrayRef<T> sa(a);
    const ArrayRef<T> sb(b);
    const MutArrayRef<T> so(keel::forward<Out>(out));
    KEEL_ASSERT(sa.size() == sb.size() && sa.size() == so.size());
    return {sa.data(), sb.data(), so.data(), sa.size()};
}

template <typename T, typename A, typename B>
[[nodiscard]] constexpr BinaryInSpan<T> bind_binary_in(const A& a, const B& b) noexcept {
    const ArrayRef<T> sa(a);
    const ArrayRef<T> sb(b);
    KEEL_ASSERT(sa.size() == sb.size());
    return {sa.data(), sb.data(), sa.size()};
}

template <typename T, typename A, typename B, typename CIn, typename Out>
[[nodiscard]] constexpr TernarySpan<T> bind_ternary(
    const A& a, const B& b, const CIn& c, Out&& out) noexcept {
    const ArrayRef<T> sa(a);
    const ArrayRef<T> sb(b);
    const ArrayRef<T> sc(c);
    const MutArrayRef<T> so(keel::forward<Out>(out));
    KEEL_ASSERT(sa.size() == sb.size() && sa.size() == sc.size() && sa.size() == so.size());
    return {sa.data(), sb.data(), sc.data(), so.data(), sa.size()};
}

template <typename T, typename In, typename Out0, typename Out1>
[[nodiscard]] constexpr UnaryDualOutSpan<T> bind_dual_out(const In& in, Out0&& out0, Out1&& out1) noexcept {
    const ArrayRef<T> si(in);
    const MutArrayRef<T> so0(keel::forward<Out0>(out0));
    const MutArrayRef<T> so1(keel::forward<Out1>(out1));
    KEEL_ASSERT(si.size() == so0.size() && si.size() == so1.size());
    return {si.data(), so0.data(), so1.data(), si.size()};
}

template <typename T, typename A, typename B, typename Out0, typename Out1>
[[nodiscard]] constexpr BinaryDualOutSpan<T> bind_binary_dual_out(
    const A& a, const B& b, Out0&& out0, Out1&& out1) noexcept {
    const ArrayRef<T> sa(a);
    const ArrayRef<T> sb(b);
    const MutArrayRef<T> so0(keel::forward<Out0>(out0));
    const MutArrayRef<T> so1(keel::forward<Out1>(out1));
    KEEL_ASSERT(sa.size() == sb.size() && sa.size() == so0.size() && sa.size() == so1.size());
    return {sa.data(), sb.data(), so0.data(), so1.data(), sa.size()};
}

} // namespace detail

// ============================================================================
// 1. Primary, Degree, Pi-Scaled & Reciprocal Trigonometry
// ============================================================================

template <RealScalar T>
void sin(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void sin(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void sin(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    sin<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cos(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void cos(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cos(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cos<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void tan(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void tan(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void tan(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    tan<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void asin(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void asin(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void asin(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    asin<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acos(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acos(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acos(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acos<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void atan(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void atan(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void atan(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    atan<S>(s.in, s.out, s.n);
}

template <ComplexScalar C>
void atan_branch(const C* in, C* out, usize n) noexcept;
template <typename C = void, typename In, typename Out, typename S = detail::DeduceElem<C, In>>
    requires ComplexScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void atan_branch(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    atan_branch<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void atan2(const T* y, const T* x, T* out, usize n) noexcept;
template <typename T = void, typename Y, typename X, typename Out, typename S = detail::DeduceElem<T, Y>>
    requires RealScalar<S> && detail::ContiguousIn<Y, S> && detail::ContiguousIn<X, S> && detail::ContiguousOut<Out, S>
inline void atan2(const Y& y, const X& x, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(y, x, keel::forward<Out>(out));
    atan2<S>(s.a, s.b, s.out, s.n);
}

template <RealScalar T>
void hypot(const T* a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires RealScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void hypot(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    hypot<S>(s.a, s.b, s.out, s.n);
}

template <RealScalar T>
void sincos(const T* in, T* out_sin, T* out_cos, usize n) noexcept;
template <typename T = void, typename In, typename OutSin, typename OutCos, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> &&
             detail::ContiguousOut<OutSin, S> && detail::ContiguousOut<OutCos, S>
inline void sincos(const In& in, OutSin&& out_sin, OutCos&& out_cos) noexcept {
    const auto s = detail::bind_dual_out<S>(in, keel::forward<OutSin>(out_sin), keel::forward<OutCos>(out_cos));
    sincos<S>(s.in, s.out0, s.out1, s.n);
}

template <RealScalar T>
void sind(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void sind(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void sind(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    sind<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cosd(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void cosd(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cosd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cosd<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void tand(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void tand(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void tand(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    tand<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void asind(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void asind(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void asind(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    asind<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acosd(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acosd(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acosd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acosd<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void atand(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void atand(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void atand(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    atand<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void atan2d(const T* y, const T* x, T* out, usize n) noexcept;
template <typename T = void, typename Y, typename X, typename Out, typename S = detail::DeduceElem<T, Y>>
    requires RealScalar<S> && detail::ContiguousIn<Y, S> && detail::ContiguousIn<X, S> && detail::ContiguousOut<Out, S>
inline void atan2d(const Y& y, const X& x, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(y, x, keel::forward<Out>(out));
    atan2d<S>(s.a, s.b, s.out, s.n);
}

template <RealScalar T>
void sinpi(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void sinpi(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void sinpi(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    sinpi<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cospi(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void cospi(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cospi(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cospi<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void sec(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void sec(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void sec(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    sec<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void csc(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void csc(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void csc(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    csc<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cot(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void cot(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cot(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cot<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void sech(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void sech(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void sech(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    sech<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void csch(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void csch(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void csch(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    csch<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void coth(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void coth(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void coth(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    coth<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void secd(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void secd(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void secd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    secd<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cscd(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void cscd(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cscd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cscd<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cotd(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void cotd(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cotd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cotd<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void asec(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void asec(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void asec(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    asec<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acsc(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acsc(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acsc(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acsc<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acot(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acot(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acot(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acot<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void asech(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void asech(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void asech(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    asech<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acsch(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acsch(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acsch(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acsch<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acoth(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acoth(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acoth(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acoth<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void asecd(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void asecd(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void asecd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    asecd<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acscd(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acscd(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acscd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acscd<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acotd(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acotd(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acotd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acotd<S>(s.in, s.out, s.n);
}

// ============================================================================
// 2. Hyperbolic, Exponential, Logarithmic, Power, Rounding & Modulo
// ============================================================================

template <RealScalar T>
void sinh(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void sinh(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void sinh(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    sinh<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cosh(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void cosh(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cosh(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cosh<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void tanh(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void tanh(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void tanh(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    tanh<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void asinh(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void asinh(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void asinh(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    asinh<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void acosh(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void acosh(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void acosh(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    acosh<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void atanh(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void atanh(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void atanh(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    atanh<S>(s.in, s.out, s.n);
}

template <ComplexScalar C>
void atanh_branch(const C* in, C* out, usize n) noexcept;
template <typename C = void, typename In, typename Out, typename S = detail::DeduceElem<C, In>>
    requires ComplexScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void atanh_branch(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    atanh_branch<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void exp(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void exp(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void exp(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    exp<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void exp2(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void exp2(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    exp2<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void exp10(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void exp10(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void exp10(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    exp10<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void expm1(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void expm1(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void expm1(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    expm1<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void log(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void log(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void log(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    log<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void log2(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void log2(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void log2(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    log2<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void log10(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void log10(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void log10(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    log10<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void log1p(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void log1p(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void log1p(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    log1p<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void sqrt(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void sqrt(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void sqrt(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    sqrt<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cbrt(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void cbrt(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cbrt(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cbrt<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void pow(const T* a, const T* b, T* out, usize n) noexcept;
template <ComplexScalar C>
void pow(const C* a, const C* b, C* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void pow(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    pow<S>(s.a, s.b, s.out, s.n);
}

template <RealScalar T>
void pow_scalar(const T* a, ScalarOf<T> b, T* out, usize n) noexcept;
template <ComplexScalar C>
void pow_scalar(const C* a, ScalarOf<C> b, C* out, usize n) noexcept;
template <typename T = void, typename A, typename Out, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousOut<Out, S>
inline void pow_scalar(const A& a, ScalarOf<S> b, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(a, keel::forward<Out>(out));
    pow_scalar<S>(s.in, b, s.out, s.n);
}

template <RealScalar T>
void scalar_pow(ScalarOf<T> a, const T* b, T* out, usize n) noexcept;
template <ComplexScalar C>
void scalar_pow(ScalarOf<C> a, const C* b, C* out, usize n) noexcept;
template <typename T = void, typename B, typename Out, typename S = detail::DeduceElem<T, B>>
    requires VmathScalar<S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void scalar_pow(ScalarOf<S> a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(b, keel::forward<Out>(out));
    scalar_pow<S>(a, s.in, s.out, s.n);
}

template <RealScalar T>
void abs(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void abs(const C* in, RealOf<C>* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, RealOf<S>>
inline void abs(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S, RealOf<S>>(in, keel::forward<Out>(out));
    abs<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void sign(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void sign(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void sign(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    sign<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void ceil(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void ceil(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void ceil(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    ceil<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void floor(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void floor(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void floor(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    floor<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void trunc(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void trunc(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void trunc(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    trunc<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void round(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void round(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void round(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    round<S>(s.in, s.out, s.n);
}

void round_tie(const f64* src, f64* dst, usize n, RoundTieMode mode) noexcept;
void round_tie(const f32* src, f32* dst, usize n, RoundTieMode mode) noexcept;
void round_tie(const c64* src, c64* dst, usize n, RoundTieMode mode) noexcept;
void round_tie(const c32* src, c32* dst, usize n, RoundTieMode mode) noexcept;

void round_digits_tie(const f64* src, f64* dst, usize n, i32 digits, bool significant, RoundTieMode mode) noexcept;
void round_digits_tie(const f32* src, f32* dst, usize n, i32 digits, bool significant, RoundTieMode mode) noexcept;
void round_digits_tie(const c64* src, c64* dst, usize n, i32 digits, bool significant, RoundTieMode mode) noexcept;
void round_digits_tie(const c32* src, c32* dst, usize n, i32 digits, bool significant, RoundTieMode mode) noexcept;

template <RealScalar T>
void mod(const T* a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires RealScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void mod(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    mod<S>(s.a, s.b, s.out, s.n);
}

template <RealScalar T>
void rem(const T* a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires RealScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void rem(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    rem<S>(s.a, s.b, s.out, s.n);
}

template <RealScalar T>
void mod_scalar(const T* a, ScalarOf<T> m, T* out, usize n) noexcept;
template <typename T = void, typename A, typename Out, typename S = detail::DeduceElem<T, A>>
    requires RealScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousOut<Out, S>
inline void mod_scalar(const A& a, ScalarOf<S> m, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(a, keel::forward<Out>(out));
    mod_scalar<S>(s.in, m, s.out, s.n);
}

template <RealScalar T>
void scalar_mod(ScalarOf<T> a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename B, typename Out, typename S = detail::DeduceElem<T, B>>
    requires RealScalar<S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void scalar_mod(ScalarOf<S> a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(b, keel::forward<Out>(out));
    scalar_mod<S>(a, s.in, s.out, s.n);
}

template <RealScalar T>
void rem_scalar(const T* a, ScalarOf<T> m, T* out, usize n) noexcept;
template <typename T = void, typename A, typename Out, typename S = detail::DeduceElem<T, A>>
    requires RealScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousOut<Out, S>
inline void rem_scalar(const A& a, ScalarOf<S> m, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(a, keel::forward<Out>(out));
    rem_scalar<S>(s.in, m, s.out, s.n);
}

template <RealScalar T>
void scalar_rem(ScalarOf<T> a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename B, typename Out, typename S = detail::DeduceElem<T, B>>
    requires RealScalar<S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void scalar_rem(ScalarOf<S> a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(b, keel::forward<Out>(out));
    scalar_rem<S>(a, s.in, s.out, s.n);
}

template <RealScalar T>
void deg_to_rad(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void deg_to_rad(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void deg_to_rad(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    deg_to_rad<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void rad_to_deg(const T* in, T* out, usize n) noexcept;
template <ComplexScalar C>
void rad_to_deg(const C* in, C* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void rad_to_deg(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    rad_to_deg<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void wrap_to_pi(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void wrap_to_pi(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    wrap_to_pi<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void wrap_to_2pi(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void wrap_to_2pi(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    wrap_to_2pi<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void wrap_to_180(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void wrap_to_180(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    wrap_to_180<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void wrap_to_360(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void wrap_to_360(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    wrap_to_360<S>(s.in, s.out, s.n);
}

// ============================================================================
// 3. Optimistic Single-Pass Domain-Checked Real Kernels
//    Returns true if all elements stayed in the real-valued domain (NaN stays
//    real NaN); returns false with early bailout if any element requires
//    complex promotion.
// ============================================================================

template <RealScalar T>
[[nodiscard]] bool try_asin(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_asin(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_asin<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_acos(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_acos(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_acos<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_atanh(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_atanh(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_atanh<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_acosh(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_acosh(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_acosh<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_sqrt(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_sqrt(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_sqrt<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_log(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_log(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_log<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_log2(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_log2(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_log2<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_log10(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_log10(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_log10<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_log1p(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_log1p(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_log1p<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_asec(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_asec(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_asec<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_acsc(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_acsc(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_acsc<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_asech(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_asech(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_asech<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_acoth(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_acoth(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_acoth<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_asecd(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_asecd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_asecd<S>(s.in, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_acscd(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_acscd(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    return try_acscd<S>(s.in, s.out, s.n);
}

[[nodiscard]] bool try_nthroot_f64(
    const f64* x, usize stride_x, const f64* n, usize stride_n, f64* dst, usize len) noexcept;
[[nodiscard]] bool try_nthroot_nd_f64(
    const f64* x, ArrayRef<usize> dims_x,
    const f64* n, ArrayRef<usize> dims_n,
    f64* dst, ArrayRef<usize> out_dims) noexcept;

// Real-to-complex branch promotion batch kernels
template <RealScalar T>
void asin_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void acos_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void acosh_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void atanh_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void asec_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void acsc_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void asech_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void acoth_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void asecd_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void acscd_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void sqrt_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void log_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void log2_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void log10_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;
template <RealScalar T>
void log1p_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept;

#define KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(fn)                                                           \
    template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>       \
        requires RealScalar<S> && detail::ContiguousIn<In, S> &&                                          \
                 detail::ContiguousOut<Out, ComplexOf<S>>                                                 \
    inline void fn##_real_to_complex(const In& in, Out&& out) noexcept {                                  \
        const auto s = detail::bind_unary<S, ComplexOf<S>>(in, keel::forward<Out>(out));                  \
        fn##_real_to_complex<S>(s.in, s.out, s.n);                                                        \
    }                                                                                                     \
    inline void fn##_real_to_complex_f64(const f64* in, c64* out, usize n) noexcept {                     \
        fn##_real_to_complex<f64>(in, out, n);                                                            \
    }                                                                                                     \
    inline void fn##_real_to_complex_f32(const f32* in, c32* out, usize n) noexcept {                     \
        fn##_real_to_complex<f32>(in, out, n);                                                            \
    }

KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(asin)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(acos)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(acosh)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(atanh)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(asec)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(acsc)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(asech)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(acoth)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(asecd)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(acscd)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(sqrt)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(log)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(log2)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(log10)
KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS(log1p)

#undef KEEL_VMATH_REAL_TO_COMPLEX_WRAPPERS

// ============================================================================
// 4. Complex Utilities & Polar / Cartesian Coordinate Transforms
// ============================================================================

template <ComplexScalar C>
void real(const C* in, RealOf<C>* out, usize n) noexcept;
template <typename C = void, typename In, typename Out, typename S = detail::DeduceElem<C, In>>
    requires ComplexScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, RealOf<S>>
inline void real(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S, RealOf<S>>(in, keel::forward<Out>(out));
    real<S>(s.in, s.out, s.n);
}

template <ComplexScalar C>
void imag(const C* in, RealOf<C>* out, usize n) noexcept;
template <typename C = void, typename In, typename Out, typename S = detail::DeduceElem<C, In>>
    requires ComplexScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, RealOf<S>>
inline void imag(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S, RealOf<S>>(in, keel::forward<Out>(out));
    imag<S>(s.in, s.out, s.n);
}

template <ComplexScalar C>
void conj(const C* in, C* out, usize n) noexcept;
template <typename C = void, typename In, typename Out, typename S = detail::DeduceElem<C, In>>
    requires ComplexScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void conj(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    conj<S>(s.in, s.out, s.n);
}

template <ComplexScalar C>
void arg(const C* in, RealOf<C>* out, usize n) noexcept;
template <typename C = void, typename In, typename Out, typename S = detail::DeduceElem<C, In>>
    requires ComplexScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, RealOf<S>>
inline void arg(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S, RealOf<S>>(in, keel::forward<Out>(out));
    arg<S>(s.in, s.out, s.n);
}

template <ComplexScalar C>
[[nodiscard]] bool all_imag_zero(const C* in, usize n) noexcept;
template <typename C = void, typename In, typename S = detail::DeduceElem<C, In>>
    requires ComplexScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline bool all_imag_zero(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return all_imag_zero<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
void pol2cart(const T* theta, const T* rho, T* out_x, T* out_y, usize n) noexcept;
template <typename T = void, typename Theta, typename Rho, typename OutX, typename OutY,
          typename S = detail::DeduceElem<T, Theta>>
    requires RealScalar<S> && detail::ContiguousIn<Theta, S> && detail::ContiguousIn<Rho, S> &&
             detail::ContiguousOut<OutX, S> && detail::ContiguousOut<OutY, S>
inline void pol2cart(const Theta& theta, const Rho& rho, OutX&& out_x, OutY&& out_y) noexcept {
    const auto s = detail::bind_binary_dual_out<S>(
        theta, rho, keel::forward<OutX>(out_x), keel::forward<OutY>(out_y));
    pol2cart<S>(s.a, s.b, s.out0, s.out1, s.n);
}

template <RealScalar T>
void cart2pol(const T* x, const T* y, T* out_theta, T* out_rho, usize n) noexcept;
template <typename T = void, typename X, typename Y, typename OutTheta, typename OutRho,
          typename S = detail::DeduceElem<T, X>>
    requires RealScalar<S> && detail::ContiguousIn<X, S> && detail::ContiguousIn<Y, S> &&
             detail::ContiguousOut<OutTheta, S> && detail::ContiguousOut<OutRho, S>
inline void cart2pol(const X& x, const Y& y, OutTheta&& out_theta, OutRho&& out_rho) noexcept {
    const auto s = detail::bind_binary_dual_out<S>(
        x, y, keel::forward<OutTheta>(out_theta), keel::forward<OutRho>(out_rho));
    cart2pol<S>(s.a, s.b, s.out0, s.out1, s.n);
}

// ============================================================================
// 5. Fused Unary Affine & Shift-Divide Kernels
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
    Exp10,
};

template <RealScalar T>
void unary_affine(UnaryOp op, const T* x, ScalarOf<T> scale, ScalarOf<T> offset, T* out, usize n) noexcept;
template <typename T = void, typename X, typename Out, typename S = detail::DeduceElem<T, X>>
    requires RealScalar<S> && detail::ContiguousIn<X, S> && detail::ContiguousOut<Out, S>
inline void unary_affine(UnaryOp op, const X& x, ScalarOf<S> scale, ScalarOf<S> offset, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(x, keel::forward<Out>(out));
    unary_affine<S>(op, s.in, scale, offset, s.out, s.n);
}

template <RealScalar T>
void unary_shift_div(UnaryOp op, const T* x, ScalarOf<T> sub, ScalarOf<T> div, T* out, usize n) noexcept;
template <typename T = void, typename X, typename Out, typename S = detail::DeduceElem<T, X>>
    requires RealScalar<S> && detail::ContiguousIn<X, S> && detail::ContiguousOut<Out, S>
inline void unary_shift_div(UnaryOp op, const X& x, ScalarOf<S> sub, ScalarOf<S> div, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(x, keel::forward<Out>(out));
    unary_shift_div<S>(op, s.in, sub, div, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_unary_affine(
    UnaryOp op, const T* x, ScalarOf<T> scale, ScalarOf<T> offset, T* out, usize n) noexcept;
template <typename T = void, typename X, typename Out, typename S = detail::DeduceElem<T, X>>
    requires RealScalar<S> && detail::ContiguousIn<X, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_unary_affine(
    UnaryOp op, const X& x, ScalarOf<S> scale, ScalarOf<S> offset, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(x, keel::forward<Out>(out));
    return try_unary_affine<S>(op, s.in, scale, offset, s.out, s.n);
}

template <RealScalar T>
[[nodiscard]] bool try_unary_shift_div(
    UnaryOp op, const T* x, ScalarOf<T> sub, ScalarOf<T> div, T* out, usize n) noexcept;
template <typename T = void, typename X, typename Out, typename S = detail::DeduceElem<T, X>>
    requires RealScalar<S> && detail::ContiguousIn<X, S> && detail::ContiguousOut<Out, S>
[[nodiscard]] inline bool try_unary_shift_div(
    UnaryOp op, const X& x, ScalarOf<S> sub, ScalarOf<S> div, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(x, keel::forward<Out>(out));
    return try_unary_shift_div<S>(op, s.in, sub, div, s.out, s.n);
}

// ============================================================================
// 6. Fast Branchless Audio / DSP SIMD Approximations (~16-20 bits accuracy)
// ============================================================================

template <RealScalar T>
void fast_sin(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void fast_sin(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    fast_sin<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void fast_cos(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void fast_cos(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    fast_cos<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void fast_sincos(const T* in, T* out_sin, T* out_cos, usize n) noexcept;
template <typename T = void, typename In, typename OutSin, typename OutCos, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> &&
             detail::ContiguousOut<OutSin, S> && detail::ContiguousOut<OutCos, S>
inline void fast_sincos(const In& in, OutSin&& out_sin, OutCos&& out_cos) noexcept {
    const auto s = detail::bind_dual_out<S>(in, keel::forward<OutSin>(out_sin), keel::forward<OutCos>(out_cos));
    fast_sincos<S>(s.in, s.out0, s.out1, s.n);
}

template <RealScalar T>
void fast_exp2(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void fast_exp2(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    fast_exp2<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void fast_log2(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void fast_log2(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    fast_log2<S>(s.in, s.out, s.n);
}

// ============================================================================
// 7. Single-Pass Fused DSP Array Kernels
// ============================================================================

template <VmathScalar T>
void fma(const T* a, const T* b, const T* c, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename CIn, typename Out,
          typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> &&
             detail::ContiguousIn<CIn, S> && detail::ContiguousOut<Out, S>
inline void fma(const A& a, const B& b, const CIn& c, Out&& out) noexcept {
    const auto s = detail::bind_ternary<S>(a, b, c, keel::forward<Out>(out));
    fma<S>(s.a, s.b, s.c, s.out, s.n);
}

template <VmathScalar T>
void linear_comb(ScalarOf<T> alpha, const T* a, ScalarOf<T> beta, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void linear_comb(ScalarOf<S> alpha, const A& a, ScalarOf<S> beta, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    linear_comb<S>(alpha, s.a, beta, s.b, s.out, s.n);
}

template <ComplexScalar C>
void mul_conj(const C* a, const C* b, C* out, usize n) noexcept;
template <typename C = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<C, A>>
    requires ComplexScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> &&
             detail::ContiguousOut<Out, S>
inline void mul_conj(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    mul_conj<S>(s.a, s.b, s.out, s.n);
}

template <VmathScalar T>
void add_mul(const T* a, const T* b, T* acc, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Acc, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Acc, S>
inline void add_mul(const A& a, const B& b, Acc&& acc) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Acc>(acc));
    add_mul<S>(s.a, s.b, s.out, s.n);
}

template <ComplexScalar C>
void add_mul_conj(const C* a, const C* b, C* acc, usize n) noexcept;
template <typename C = void, typename A, typename B, typename Acc, typename S = detail::DeduceElem<C, A>>
    requires ComplexScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> &&
             detail::ContiguousOut<Acc, S>
inline void add_mul_conj(const A& a, const B& b, Acc&& acc) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Acc>(acc));
    add_mul_conj<S>(s.a, s.b, s.out, s.n);
}

template <VmathScalar T>
void mag_sqr(const T* in, RealOf<T>* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, RealOf<S>>
inline void mag_sqr(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S, RealOf<S>>(in, keel::forward<Out>(out));
    mag_sqr<S>(s.in, s.out, s.n);
}

// ============================================================================
// 8. Pairwise-Accurate SIMD Reductions
//    - sum / sum_sqr / mean / rms / abs_max / dot / dot_conj return 0 when n == 0.
//    - min_value / max_value return +Inf / -Inf when n == 0 and propagate NaN.
// ============================================================================

template <RealScalar T>
[[nodiscard]] T sum(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S sum(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return sum<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
[[nodiscard]] T mean(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S mean(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return mean<S>(s_in.data(), s_in.size());
}

template <VmathScalar T>
[[nodiscard]] RealOf<T> sum_sqr(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline RealOf<S> sum_sqr(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return sum_sqr<S>(s_in.data(), s_in.size());
}

template <VmathScalar T>
[[nodiscard]] RealOf<T> rms(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline RealOf<S> rms(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return rms<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
[[nodiscard]] T min_value(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S min_value(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return min_value<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
[[nodiscard]] T max_value(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S max_value(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return max_value<S>(s_in.data(), s_in.size());
}

template <VmathScalar T>
[[nodiscard]] RealOf<T> abs_max(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline RealOf<S> abs_max(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return abs_max<S>(s_in.data(), s_in.size());
}

template <VmathScalar T>
[[nodiscard]] T dot(const T* a, const T* b, usize n) noexcept;
template <typename T = void, typename A, typename B, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S>
[[nodiscard]] inline S dot(const A& a, const B& b) noexcept {
    const auto s = detail::bind_binary_in<S>(a, b);
    return dot<S>(s.a, s.b, s.n);
}

template <ComplexScalar C>
[[nodiscard]] C dot_conj(const C* a, const C* b, usize n) noexcept;
template <typename C = void, typename A, typename B, typename S = detail::DeduceElem<C, A>>
    requires ComplexScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S>
[[nodiscard]] inline S dot_conj(const A& a, const B& b) noexcept {
    const auto s = detail::bind_binary_in<S>(a, b);
    return dot_conj<S>(s.a, s.b, s.n);
}

// ============================================================================
// 9. Elementwise Arithmetic & 2D Column-Major Broadcast Kernels
// ============================================================================

enum class BinaryOp : u8 {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
};

template <VmathScalar T>
void add(const T* a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void add(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    add<S>(s.a, s.b, s.out, s.n);
}

template <VmathScalar T>
void sub(const T* a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void sub(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    sub<S>(s.a, s.b, s.out, s.n);
}

template <VmathScalar T>
void mul(const T* a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void mul(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    mul<S>(s.a, s.b, s.out, s.n);
}

template <VmathScalar T>
void div(const T* a, const T* b, T* out, usize n) noexcept;
template <typename T = void, typename A, typename B, typename Out, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S> && detail::ContiguousOut<Out, S>
inline void div(const A& a, const B& b, Out&& out) noexcept {
    const auto s = detail::bind_binary<S>(a, b, keel::forward<Out>(out));
    div<S>(s.a, s.b, s.out, s.n);
}

template <RealScalar T>
void broadcast_2d_colmajor(
    BinaryOp op,
    const T* a, usize ar, usize ac,
    const T* b, usize br, usize bc,
    T* out, usize out_r, usize out_c) noexcept;

// ============================================================================
// 10. Prefix Scans, NaN-Skipping Reductions & Predicate/Boolean Scans
// ============================================================================

template <RealScalar T>
void cumsum(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cumsum(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cumsum<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cumprod(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cumprod(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cumprod<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cummax_nan(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cummax_nan(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cummax_nan<S>(s.in, s.out, s.n);
}

template <RealScalar T>
void cummin_nan(const T* in, T* out, usize n) noexcept;
template <typename T = void, typename In, typename Out, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S> && detail::ContiguousOut<Out, S>
inline void cummin_nan(const In& in, Out&& out) noexcept {
    const auto s = detail::bind_unary<S>(in, keel::forward<Out>(out));
    cummin_nan<S>(s.in, s.out, s.n);
}

template <RealScalar T>
struct NanSumCount {
    T sum;
    usize count;
};

template <RealScalar T>
[[nodiscard]] T nan_sum(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S nan_sum(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return nan_sum<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
[[nodiscard]] NanSumCount<T> nan_sum_count(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline NanSumCount<S> nan_sum_count(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return nan_sum_count<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
[[nodiscard]] T nan_min(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S nan_min(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return nan_min<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
[[nodiscard]] T nan_max(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S nan_max(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return nan_max<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
[[nodiscard]] T sum_sq_dev(const T* in, usize n, T mean) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S sum_sq_dev(const In& in, S mean) noexcept {
    const ArrayRef<S> s_in(in);
    return sum_sq_dev<S>(s_in.data(), s_in.size(), mean);
}

template <RealScalar T>
[[nodiscard]] T nan_sum_sq_dev(const T* in, usize n, T mean) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline S nan_sum_sq_dev(const In& in, S mean) noexcept {
    const ArrayRef<S> s_in(in);
    return nan_sum_sq_dev<S>(s_in.data(), s_in.size(), mean);
}

template <VmathScalar T>
void is_nan_mask(const T* in, u8* out, usize n) noexcept;
template <VmathScalar T>
void is_inf_mask(const T* in, u8* out, usize n) noexcept;
template <VmathScalar T>
void is_finite_mask(const T* in, u8* out, usize n) noexcept;

template <VmathScalar T>
[[nodiscard]] bool all_finite(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline bool all_finite(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return all_finite<S>(s_in.data(), s_in.size());
}

template <VmathScalar T>
[[nodiscard]] bool any_nan(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires VmathScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline bool any_nan(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return any_nan<S>(s_in.data(), s_in.size());
}

template <RealScalar T>
[[nodiscard]] bool all_nonnegative(const T* in, usize n) noexcept;
template <typename T = void, typename In, typename S = detail::DeduceElem<T, In>>
    requires RealScalar<S> && detail::ContiguousIn<In, S>
[[nodiscard]] inline bool all_nonnegative(const In& in) noexcept {
    const ArrayRef<S> s_in(in);
    return all_nonnegative<S>(s_in.data(), s_in.size());
}

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64> || IsSame<T, u8>)
[[nodiscard]] bool any_nonzero(const T* in, usize n) noexcept;

template <typename T>
    requires(IsSame<T, f32> || IsSame<T, f64> || IsSame<T, u8>)
[[nodiscard]] bool all_nonzero(const T* in, usize n) noexcept;

// ============================================================================
// Explicit Template Instantiation Declarations
// ============================================================================

extern template void sin<f32>(const f32*, f32*, usize) noexcept;
extern template void sin<f64>(const f64*, f64*, usize) noexcept;
extern template void sin<c32>(const c32*, c32*, usize) noexcept;
extern template void sin<c64>(const c64*, c64*, usize) noexcept;

extern template void cos<f32>(const f32*, f32*, usize) noexcept;
extern template void cos<f64>(const f64*, f64*, usize) noexcept;
extern template void cos<c32>(const c32*, c32*, usize) noexcept;
extern template void cos<c64>(const c64*, c64*, usize) noexcept;

extern template void tan<f32>(const f32*, f32*, usize) noexcept;
extern template void tan<f64>(const f64*, f64*, usize) noexcept;
extern template void tan<c32>(const c32*, c32*, usize) noexcept;
extern template void tan<c64>(const c64*, c64*, usize) noexcept;
extern template void asin<f32>(const f32*, f32*, usize) noexcept;
extern template void asin<f64>(const f64*, f64*, usize) noexcept;
extern template void asin<c32>(const c32*, c32*, usize) noexcept;
extern template void asin<c64>(const c64*, c64*, usize) noexcept;
extern template void acos<f32>(const f32*, f32*, usize) noexcept;
extern template void acos<f64>(const f64*, f64*, usize) noexcept;
extern template void acos<c32>(const c32*, c32*, usize) noexcept;
extern template void acos<c64>(const c64*, c64*, usize) noexcept;
extern template void atan<f32>(const f32*, f32*, usize) noexcept;
extern template void atan<f64>(const f64*, f64*, usize) noexcept;
extern template void atan<c32>(const c32*, c32*, usize) noexcept;
extern template void atan<c64>(const c64*, c64*, usize) noexcept;
extern template void atan_branch<c32>(const c32*, c32*, usize) noexcept;
extern template void atan_branch<c64>(const c64*, c64*, usize) noexcept;
extern template void atan2<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void atan2<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void hypot<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void hypot<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void sincos<f32>(const f32*, f32*, f32*, usize) noexcept;
extern template void sincos<f64>(const f64*, f64*, f64*, usize) noexcept;

extern template void sind<f32>(const f32*, f32*, usize) noexcept;
extern template void sind<f64>(const f64*, f64*, usize) noexcept;
extern template void sind<c32>(const c32*, c32*, usize) noexcept;
extern template void sind<c64>(const c64*, c64*, usize) noexcept;
extern template void cosd<f32>(const f32*, f32*, usize) noexcept;
extern template void cosd<f64>(const f64*, f64*, usize) noexcept;
extern template void cosd<c32>(const c32*, c32*, usize) noexcept;
extern template void cosd<c64>(const c64*, c64*, usize) noexcept;
extern template void tand<f32>(const f32*, f32*, usize) noexcept;
extern template void tand<f64>(const f64*, f64*, usize) noexcept;
extern template void tand<c32>(const c32*, c32*, usize) noexcept;
extern template void tand<c64>(const c64*, c64*, usize) noexcept;
extern template void asind<f32>(const f32*, f32*, usize) noexcept;
extern template void asind<f64>(const f64*, f64*, usize) noexcept;
extern template void asind<c32>(const c32*, c32*, usize) noexcept;
extern template void asind<c64>(const c64*, c64*, usize) noexcept;
extern template void acosd<f32>(const f32*, f32*, usize) noexcept;
extern template void acosd<f64>(const f64*, f64*, usize) noexcept;
extern template void acosd<c32>(const c32*, c32*, usize) noexcept;
extern template void acosd<c64>(const c64*, c64*, usize) noexcept;
extern template void atand<f32>(const f32*, f32*, usize) noexcept;
extern template void atand<f64>(const f64*, f64*, usize) noexcept;
extern template void atand<c32>(const c32*, c32*, usize) noexcept;
extern template void atand<c64>(const c64*, c64*, usize) noexcept;
extern template void atan2d<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void atan2d<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void sinpi<f32>(const f32*, f32*, usize) noexcept;
extern template void sinpi<f64>(const f64*, f64*, usize) noexcept;
extern template void sinpi<c32>(const c32*, c32*, usize) noexcept;
extern template void sinpi<c64>(const c64*, c64*, usize) noexcept;
extern template void cospi<f32>(const f32*, f32*, usize) noexcept;
extern template void cospi<f64>(const f64*, f64*, usize) noexcept;
extern template void cospi<c32>(const c32*, c32*, usize) noexcept;
extern template void cospi<c64>(const c64*, c64*, usize) noexcept;

extern template void sec<f32>(const f32*, f32*, usize) noexcept;
extern template void sec<f64>(const f64*, f64*, usize) noexcept;
extern template void sec<c32>(const c32*, c32*, usize) noexcept;
extern template void sec<c64>(const c64*, c64*, usize) noexcept;
extern template void csc<f32>(const f32*, f32*, usize) noexcept;
extern template void csc<f64>(const f64*, f64*, usize) noexcept;
extern template void csc<c32>(const c32*, c32*, usize) noexcept;
extern template void csc<c64>(const c64*, c64*, usize) noexcept;
extern template void cot<f32>(const f32*, f32*, usize) noexcept;
extern template void cot<f64>(const f64*, f64*, usize) noexcept;
extern template void cot<c32>(const c32*, c32*, usize) noexcept;
extern template void cot<c64>(const c64*, c64*, usize) noexcept;
extern template void sech<f32>(const f32*, f32*, usize) noexcept;
extern template void sech<f64>(const f64*, f64*, usize) noexcept;
extern template void sech<c32>(const c32*, c32*, usize) noexcept;
extern template void sech<c64>(const c64*, c64*, usize) noexcept;
extern template void csch<f32>(const f32*, f32*, usize) noexcept;
extern template void csch<f64>(const f64*, f64*, usize) noexcept;
extern template void csch<c32>(const c32*, c32*, usize) noexcept;
extern template void csch<c64>(const c64*, c64*, usize) noexcept;
extern template void coth<f32>(const f32*, f32*, usize) noexcept;
extern template void coth<f64>(const f64*, f64*, usize) noexcept;
extern template void coth<c32>(const c32*, c32*, usize) noexcept;
extern template void coth<c64>(const c64*, c64*, usize) noexcept;
extern template void secd<f32>(const f32*, f32*, usize) noexcept;
extern template void secd<f64>(const f64*, f64*, usize) noexcept;
extern template void secd<c32>(const c32*, c32*, usize) noexcept;
extern template void secd<c64>(const c64*, c64*, usize) noexcept;
extern template void cscd<f32>(const f32*, f32*, usize) noexcept;
extern template void cscd<f64>(const f64*, f64*, usize) noexcept;
extern template void cscd<c32>(const c32*, c32*, usize) noexcept;
extern template void cscd<c64>(const c64*, c64*, usize) noexcept;
extern template void cotd<f32>(const f32*, f32*, usize) noexcept;
extern template void cotd<f64>(const f64*, f64*, usize) noexcept;
extern template void cotd<c32>(const c32*, c32*, usize) noexcept;
extern template void cotd<c64>(const c64*, c64*, usize) noexcept;
extern template void asec<f32>(const f32*, f32*, usize) noexcept;
extern template void asec<f64>(const f64*, f64*, usize) noexcept;
extern template void asec<c32>(const c32*, c32*, usize) noexcept;
extern template void asec<c64>(const c64*, c64*, usize) noexcept;
extern template void acsc<f32>(const f32*, f32*, usize) noexcept;
extern template void acsc<f64>(const f64*, f64*, usize) noexcept;
extern template void acsc<c32>(const c32*, c32*, usize) noexcept;
extern template void acsc<c64>(const c64*, c64*, usize) noexcept;
extern template void acot<f32>(const f32*, f32*, usize) noexcept;
extern template void acot<f64>(const f64*, f64*, usize) noexcept;
extern template void acot<c32>(const c32*, c32*, usize) noexcept;
extern template void acot<c64>(const c64*, c64*, usize) noexcept;
extern template void asech<f32>(const f32*, f32*, usize) noexcept;
extern template void asech<f64>(const f64*, f64*, usize) noexcept;
extern template void asech<c32>(const c32*, c32*, usize) noexcept;
extern template void asech<c64>(const c64*, c64*, usize) noexcept;
extern template void acsch<f32>(const f32*, f32*, usize) noexcept;
extern template void acsch<f64>(const f64*, f64*, usize) noexcept;
extern template void acsch<c32>(const c32*, c32*, usize) noexcept;
extern template void acsch<c64>(const c64*, c64*, usize) noexcept;
extern template void acoth<f32>(const f32*, f32*, usize) noexcept;
extern template void acoth<f64>(const f64*, f64*, usize) noexcept;
extern template void acoth<c32>(const c32*, c32*, usize) noexcept;
extern template void acoth<c64>(const c64*, c64*, usize) noexcept;
extern template void asecd<f32>(const f32*, f32*, usize) noexcept;
extern template void asecd<f64>(const f64*, f64*, usize) noexcept;
extern template void asecd<c32>(const c32*, c32*, usize) noexcept;
extern template void asecd<c64>(const c64*, c64*, usize) noexcept;
extern template void acscd<f32>(const f32*, f32*, usize) noexcept;
extern template void acscd<f64>(const f64*, f64*, usize) noexcept;
extern template void acscd<c32>(const c32*, c32*, usize) noexcept;
extern template void acscd<c64>(const c64*, c64*, usize) noexcept;
extern template void acotd<f32>(const f32*, f32*, usize) noexcept;
extern template void acotd<f64>(const f64*, f64*, usize) noexcept;
extern template void acotd<c32>(const c32*, c32*, usize) noexcept;
extern template void acotd<c64>(const c64*, c64*, usize) noexcept;

extern template void sinh<f32>(const f32*, f32*, usize) noexcept;
extern template void sinh<f64>(const f64*, f64*, usize) noexcept;
extern template void sinh<c32>(const c32*, c32*, usize) noexcept;
extern template void sinh<c64>(const c64*, c64*, usize) noexcept;

extern template void cosh<f32>(const f32*, f32*, usize) noexcept;
extern template void cosh<f64>(const f64*, f64*, usize) noexcept;
extern template void cosh<c32>(const c32*, c32*, usize) noexcept;
extern template void cosh<c64>(const c64*, c64*, usize) noexcept;

extern template void tanh<f32>(const f32*, f32*, usize) noexcept;
extern template void tanh<f64>(const f64*, f64*, usize) noexcept;
extern template void tanh<c32>(const c32*, c32*, usize) noexcept;
extern template void tanh<c64>(const c64*, c64*, usize) noexcept;
extern template void asinh<f32>(const f32*, f32*, usize) noexcept;
extern template void asinh<f64>(const f64*, f64*, usize) noexcept;
extern template void asinh<c32>(const c32*, c32*, usize) noexcept;
extern template void asinh<c64>(const c64*, c64*, usize) noexcept;
extern template void acosh<f32>(const f32*, f32*, usize) noexcept;
extern template void acosh<f64>(const f64*, f64*, usize) noexcept;
extern template void acosh<c32>(const c32*, c32*, usize) noexcept;
extern template void acosh<c64>(const c64*, c64*, usize) noexcept;
extern template void atanh<f32>(const f32*, f32*, usize) noexcept;
extern template void atanh<f64>(const f64*, f64*, usize) noexcept;
extern template void atanh<c32>(const c32*, c32*, usize) noexcept;
extern template void atanh<c64>(const c64*, c64*, usize) noexcept;
extern template void atanh_branch<c32>(const c32*, c32*, usize) noexcept;
extern template void atanh_branch<c64>(const c64*, c64*, usize) noexcept;

extern template void exp<f32>(const f32*, f32*, usize) noexcept;
extern template void exp<f64>(const f64*, f64*, usize) noexcept;
extern template void exp<c32>(const c32*, c32*, usize) noexcept;
extern template void exp<c64>(const c64*, c64*, usize) noexcept;

extern template void exp2<f32>(const f32*, f32*, usize) noexcept;
extern template void exp2<f64>(const f64*, f64*, usize) noexcept;
extern template void exp10<f32>(const f32*, f32*, usize) noexcept;
extern template void exp10<f64>(const f64*, f64*, usize) noexcept;
extern template void exp10<c32>(const c32*, c32*, usize) noexcept;
extern template void exp10<c64>(const c64*, c64*, usize) noexcept;
extern template void expm1<f32>(const f32*, f32*, usize) noexcept;
extern template void expm1<f64>(const f64*, f64*, usize) noexcept;
extern template void expm1<c32>(const c32*, c32*, usize) noexcept;
extern template void expm1<c64>(const c64*, c64*, usize) noexcept;
extern template void log<f32>(const f32*, f32*, usize) noexcept;
extern template void log<f64>(const f64*, f64*, usize) noexcept;
extern template void log<c32>(const c32*, c32*, usize) noexcept;
extern template void log<c64>(const c64*, c64*, usize) noexcept;
extern template void log2<f32>(const f32*, f32*, usize) noexcept;
extern template void log2<f64>(const f64*, f64*, usize) noexcept;
extern template void log2<c32>(const c32*, c32*, usize) noexcept;
extern template void log2<c64>(const c64*, c64*, usize) noexcept;
extern template void log10<f32>(const f32*, f32*, usize) noexcept;
extern template void log10<f64>(const f64*, f64*, usize) noexcept;
extern template void log10<c32>(const c32*, c32*, usize) noexcept;
extern template void log10<c64>(const c64*, c64*, usize) noexcept;
extern template void log1p<f32>(const f32*, f32*, usize) noexcept;
extern template void log1p<f64>(const f64*, f64*, usize) noexcept;
extern template void log1p<c32>(const c32*, c32*, usize) noexcept;
extern template void log1p<c64>(const c64*, c64*, usize) noexcept;

extern template void sqrt<f32>(const f32*, f32*, usize) noexcept;
extern template void sqrt<f64>(const f64*, f64*, usize) noexcept;
extern template void sqrt<c32>(const c32*, c32*, usize) noexcept;
extern template void sqrt<c64>(const c64*, c64*, usize) noexcept;
extern template void cbrt<f32>(const f32*, f32*, usize) noexcept;
extern template void cbrt<f64>(const f64*, f64*, usize) noexcept;
extern template void cbrt<c32>(const c32*, c32*, usize) noexcept;
extern template void cbrt<c64>(const c64*, c64*, usize) noexcept;
extern template void pow<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void pow<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void pow<c32>(const c32*, const c32*, c32*, usize) noexcept;
extern template void pow<c64>(const c64*, const c64*, c64*, usize) noexcept;
extern template void pow_scalar<f32>(const f32*, f32, f32*, usize) noexcept;
extern template void pow_scalar<f64>(const f64*, f64, f64*, usize) noexcept;
extern template void pow_scalar<c32>(const c32*, c32, c32*, usize) noexcept;
extern template void pow_scalar<c64>(const c64*, c64, c64*, usize) noexcept;
extern template void scalar_pow<f32>(f32, const f32*, f32*, usize) noexcept;
extern template void scalar_pow<f64>(f64, const f64*, f64*, usize) noexcept;
extern template void scalar_pow<c32>(c32, const c32*, c32*, usize) noexcept;
extern template void scalar_pow<c64>(c64, const c64*, c64*, usize) noexcept;

extern template void abs<f32>(const f32*, f32*, usize) noexcept;
extern template void abs<f64>(const f64*, f64*, usize) noexcept;
extern template void abs<c32>(const c32*, f32*, usize) noexcept;
extern template void abs<c64>(const c64*, f64*, usize) noexcept;

extern template void sign<f32>(const f32*, f32*, usize) noexcept;
extern template void sign<f64>(const f64*, f64*, usize) noexcept;
extern template void sign<c32>(const c32*, c32*, usize) noexcept;
extern template void sign<c64>(const c64*, c64*, usize) noexcept;
extern template void ceil<f32>(const f32*, f32*, usize) noexcept;
extern template void ceil<f64>(const f64*, f64*, usize) noexcept;
extern template void ceil<c32>(const c32*, c32*, usize) noexcept;
extern template void ceil<c64>(const c64*, c64*, usize) noexcept;
extern template void floor<f32>(const f32*, f32*, usize) noexcept;
extern template void floor<f64>(const f64*, f64*, usize) noexcept;
extern template void floor<c32>(const c32*, c32*, usize) noexcept;
extern template void floor<c64>(const c64*, c64*, usize) noexcept;
extern template void trunc<f32>(const f32*, f32*, usize) noexcept;
extern template void trunc<f64>(const f64*, f64*, usize) noexcept;
extern template void trunc<c32>(const c32*, c32*, usize) noexcept;
extern template void trunc<c64>(const c64*, c64*, usize) noexcept;
extern template void round<f32>(const f32*, f32*, usize) noexcept;
extern template void round<f64>(const f64*, f64*, usize) noexcept;
extern template void round<c32>(const c32*, c32*, usize) noexcept;
extern template void round<c64>(const c64*, c64*, usize) noexcept;

extern template void mod<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void mod<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void rem<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void rem<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void mod_scalar<f32>(const f32*, f32, f32*, usize) noexcept;
extern template void mod_scalar<f64>(const f64*, f64, f64*, usize) noexcept;
extern template void scalar_mod<f32>(f32, const f32*, f32*, usize) noexcept;
extern template void scalar_mod<f64>(f64, const f64*, f64*, usize) noexcept;
extern template void rem_scalar<f32>(const f32*, f32, f32*, usize) noexcept;
extern template void rem_scalar<f64>(const f64*, f64, f64*, usize) noexcept;
extern template void scalar_rem<f32>(f32, const f32*, f32*, usize) noexcept;
extern template void scalar_rem<f64>(f64, const f64*, f64*, usize) noexcept;

extern template void deg_to_rad<f32>(const f32*, f32*, usize) noexcept;
extern template void deg_to_rad<f64>(const f64*, f64*, usize) noexcept;
extern template void deg_to_rad<c32>(const c32*, c32*, usize) noexcept;
extern template void deg_to_rad<c64>(const c64*, c64*, usize) noexcept;
extern template void rad_to_deg<f32>(const f32*, f32*, usize) noexcept;
extern template void rad_to_deg<f64>(const f64*, f64*, usize) noexcept;
extern template void rad_to_deg<c32>(const c32*, c32*, usize) noexcept;
extern template void rad_to_deg<c64>(const c64*, c64*, usize) noexcept;
extern template void wrap_to_pi<f32>(const f32*, f32*, usize) noexcept;
extern template void wrap_to_pi<f64>(const f64*, f64*, usize) noexcept;
extern template void wrap_to_2pi<f32>(const f32*, f32*, usize) noexcept;
extern template void wrap_to_2pi<f64>(const f64*, f64*, usize) noexcept;
extern template void wrap_to_180<f32>(const f32*, f32*, usize) noexcept;
extern template void wrap_to_180<f64>(const f64*, f64*, usize) noexcept;
extern template void wrap_to_360<f32>(const f32*, f32*, usize) noexcept;
extern template void wrap_to_360<f64>(const f64*, f64*, usize) noexcept;

extern template bool try_asin<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_asin<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_acos<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_acos<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_atanh<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_atanh<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_acosh<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_acosh<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_sqrt<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_sqrt<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_log<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_log<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_log2<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_log2<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_log10<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_log10<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_log1p<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_log1p<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_asec<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_asec<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_acsc<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_acsc<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_asech<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_asech<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_acoth<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_acoth<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_asecd<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_asecd<f64>(const f64*, f64*, usize) noexcept;
extern template bool try_acscd<f32>(const f32*, f32*, usize) noexcept;
extern template bool try_acscd<f64>(const f64*, f64*, usize) noexcept;

extern template void asin_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void asin_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void acos_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void acos_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void acosh_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void acosh_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void atanh_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void atanh_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void asec_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void asec_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void acsc_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void acsc_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void asech_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void asech_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void acoth_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void acoth_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void asecd_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void asecd_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void acscd_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void acscd_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void sqrt_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void sqrt_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void log_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void log_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void log2_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void log2_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void log10_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void log10_real_to_complex<f64>(const f64*, c64*, usize) noexcept;
extern template void log1p_real_to_complex<f32>(const f32*, c32*, usize) noexcept;
extern template void log1p_real_to_complex<f64>(const f64*, c64*, usize) noexcept;

extern template void real<c32>(const c32*, f32*, usize) noexcept;
extern template void real<c64>(const c64*, f64*, usize) noexcept;
extern template void imag<c32>(const c32*, f32*, usize) noexcept;
extern template void imag<c64>(const c64*, f64*, usize) noexcept;
extern template void conj<c32>(const c32*, c32*, usize) noexcept;
extern template void conj<c64>(const c64*, c64*, usize) noexcept;
extern template void arg<c32>(const c32*, f32*, usize) noexcept;
extern template void arg<c64>(const c64*, f64*, usize) noexcept;
extern template bool all_imag_zero<c32>(const c32*, usize) noexcept;
extern template bool all_imag_zero<c64>(const c64*, usize) noexcept;
extern template void pol2cart<f32>(const f32*, const f32*, f32*, f32*, usize) noexcept;
extern template void pol2cart<f64>(const f64*, const f64*, f64*, f64*, usize) noexcept;
extern template void cart2pol<f32>(const f32*, const f32*, f32*, f32*, usize) noexcept;
extern template void cart2pol<f64>(const f64*, const f64*, f64*, f64*, usize) noexcept;

extern template void unary_affine<f32>(UnaryOp, const f32*, f32, f32, f32*, usize) noexcept;
extern template void unary_affine<f64>(UnaryOp, const f64*, f64, f64, f64*, usize) noexcept;
extern template void unary_shift_div<f32>(UnaryOp, const f32*, f32, f32, f32*, usize) noexcept;
extern template void unary_shift_div<f64>(UnaryOp, const f64*, f64, f64, f64*, usize) noexcept;
extern template bool try_unary_affine<f32>(UnaryOp, const f32*, f32, f32, f32*, usize) noexcept;
extern template bool try_unary_affine<f64>(UnaryOp, const f64*, f64, f64, f64*, usize) noexcept;
extern template bool try_unary_shift_div<f32>(UnaryOp, const f32*, f32, f32, f32*, usize) noexcept;
extern template bool try_unary_shift_div<f64>(UnaryOp, const f64*, f64, f64, f64*, usize) noexcept;

extern template void fast_sin<f32>(const f32*, f32*, usize) noexcept;
extern template void fast_sin<f64>(const f64*, f64*, usize) noexcept;
extern template void fast_cos<f32>(const f32*, f32*, usize) noexcept;
extern template void fast_cos<f64>(const f64*, f64*, usize) noexcept;
extern template void fast_sincos<f32>(const f32*, f32*, f32*, usize) noexcept;
extern template void fast_sincos<f64>(const f64*, f64*, f64*, usize) noexcept;
extern template void fast_exp2<f32>(const f32*, f32*, usize) noexcept;
extern template void fast_exp2<f64>(const f64*, f64*, usize) noexcept;
extern template void fast_log2<f32>(const f32*, f32*, usize) noexcept;
extern template void fast_log2<f64>(const f64*, f64*, usize) noexcept;

extern template void fma<f32>(const f32*, const f32*, const f32*, f32*, usize) noexcept;
extern template void fma<f64>(const f64*, const f64*, const f64*, f64*, usize) noexcept;
extern template void fma<c32>(const c32*, const c32*, const c32*, c32*, usize) noexcept;
extern template void fma<c64>(const c64*, const c64*, const c64*, c64*, usize) noexcept;

extern template void linear_comb<f32>(f32, const f32*, f32, const f32*, f32*, usize) noexcept;
extern template void linear_comb<f64>(f64, const f64*, f64, const f64*, f64*, usize) noexcept;
extern template void linear_comb<c32>(c32, const c32*, c32, const c32*, c32*, usize) noexcept;
extern template void linear_comb<c64>(c64, const c64*, c64, const c64*, c64*, usize) noexcept;

extern template void mul_conj<c32>(const c32*, const c32*, c32*, usize) noexcept;
extern template void mul_conj<c64>(const c64*, const c64*, c64*, usize) noexcept;

extern template void add_mul<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void add_mul<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void add_mul<c32>(const c32*, const c32*, c32*, usize) noexcept;
extern template void add_mul<c64>(const c64*, const c64*, c64*, usize) noexcept;

extern template void add_mul_conj<c32>(const c32*, const c32*, c32*, usize) noexcept;
extern template void add_mul_conj<c64>(const c64*, const c64*, c64*, usize) noexcept;

extern template void mag_sqr<f32>(const f32*, f32*, usize) noexcept;
extern template void mag_sqr<f64>(const f64*, f64*, usize) noexcept;
extern template void mag_sqr<c32>(const c32*, f32*, usize) noexcept;
extern template void mag_sqr<c64>(const c64*, f64*, usize) noexcept;

extern template f32 sum<f32>(const f32*, usize) noexcept;
extern template f64 sum<f64>(const f64*, usize) noexcept;
extern template f32 mean<f32>(const f32*, usize) noexcept;
extern template f64 mean<f64>(const f64*, usize) noexcept;
extern template f32 sum_sqr<f32>(const f32*, usize) noexcept;
extern template f64 sum_sqr<f64>(const f64*, usize) noexcept;
extern template f32 sum_sqr<c32>(const c32*, usize) noexcept;
extern template f64 sum_sqr<c64>(const c64*, usize) noexcept;
extern template f32 rms<f32>(const f32*, usize) noexcept;
extern template f64 rms<f64>(const f64*, usize) noexcept;
extern template f32 rms<c32>(const c32*, usize) noexcept;
extern template f64 rms<c64>(const c64*, usize) noexcept;
extern template f32 min_value<f32>(const f32*, usize) noexcept;
extern template f64 min_value<f64>(const f64*, usize) noexcept;
extern template f32 max_value<f32>(const f32*, usize) noexcept;
extern template f64 max_value<f64>(const f64*, usize) noexcept;
extern template f32 abs_max<f32>(const f32*, usize) noexcept;
extern template f64 abs_max<f64>(const f64*, usize) noexcept;
extern template f32 abs_max<c32>(const c32*, usize) noexcept;
extern template f64 abs_max<c64>(const c64*, usize) noexcept;
extern template f32 dot<f32>(const f32*, const f32*, usize) noexcept;
extern template f64 dot<f64>(const f64*, const f64*, usize) noexcept;
extern template c32 dot<c32>(const c32*, const c32*, usize) noexcept;
extern template c64 dot<c64>(const c64*, const c64*, usize) noexcept;
extern template c32 dot_conj<c32>(const c32*, const c32*, usize) noexcept;
extern template c64 dot_conj<c64>(const c64*, const c64*, usize) noexcept;

extern template void add<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void add<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void add<c32>(const c32*, const c32*, c32*, usize) noexcept;
extern template void add<c64>(const c64*, const c64*, c64*, usize) noexcept;
extern template void sub<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void sub<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void sub<c32>(const c32*, const c32*, c32*, usize) noexcept;
extern template void sub<c64>(const c64*, const c64*, c64*, usize) noexcept;
extern template void mul<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void mul<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void mul<c32>(const c32*, const c32*, c32*, usize) noexcept;
extern template void mul<c64>(const c64*, const c64*, c64*, usize) noexcept;
extern template void div<f32>(const f32*, const f32*, f32*, usize) noexcept;
extern template void div<f64>(const f64*, const f64*, f64*, usize) noexcept;
extern template void div<c32>(const c32*, const c32*, c32*, usize) noexcept;
extern template void div<c64>(const c64*, const c64*, c64*, usize) noexcept;
extern template void broadcast_2d_colmajor<f32>(BinaryOp, const f32*, usize, usize, const f32*, usize, usize, f32*, usize, usize) noexcept;
extern template void broadcast_2d_colmajor<f64>(BinaryOp, const f64*, usize, usize, const f64*, usize, usize, f64*, usize, usize) noexcept;

extern template void cumsum<f32>(const f32*, f32*, usize) noexcept;
extern template void cumsum<f64>(const f64*, f64*, usize) noexcept;
extern template void cumprod<f32>(const f32*, f32*, usize) noexcept;
extern template void cumprod<f64>(const f64*, f64*, usize) noexcept;
extern template void cummax_nan<f32>(const f32*, f32*, usize) noexcept;
extern template void cummax_nan<f64>(const f64*, f64*, usize) noexcept;
extern template void cummin_nan<f32>(const f32*, f32*, usize) noexcept;
extern template void cummin_nan<f64>(const f64*, f64*, usize) noexcept;

extern template f32 nan_sum<f32>(const f32*, usize) noexcept;
extern template f64 nan_sum<f64>(const f64*, usize) noexcept;
extern template NanSumCount<f32> nan_sum_count<f32>(const f32*, usize) noexcept;
extern template NanSumCount<f64> nan_sum_count<f64>(const f64*, usize) noexcept;
extern template f32 nan_min<f32>(const f32*, usize) noexcept;
extern template f64 nan_min<f64>(const f64*, usize) noexcept;
extern template f32 nan_max<f32>(const f32*, usize) noexcept;
extern template f64 nan_max<f64>(const f64*, usize) noexcept;
extern template f32 sum_sq_dev<f32>(const f32*, usize, f32) noexcept;
extern template f64 sum_sq_dev<f64>(const f64*, usize, f64) noexcept;
extern template f32 nan_sum_sq_dev<f32>(const f32*, usize, f32) noexcept;
extern template f64 nan_sum_sq_dev<f64>(const f64*, usize, f64) noexcept;

extern template void is_nan_mask<f32>(const f32*, u8*, usize) noexcept;
extern template void is_nan_mask<f64>(const f64*, u8*, usize) noexcept;
extern template void is_nan_mask<c32>(const c32*, u8*, usize) noexcept;
extern template void is_nan_mask<c64>(const c64*, u8*, usize) noexcept;
extern template void is_inf_mask<f32>(const f32*, u8*, usize) noexcept;
extern template void is_inf_mask<f64>(const f64*, u8*, usize) noexcept;
extern template void is_inf_mask<c32>(const c32*, u8*, usize) noexcept;
extern template void is_inf_mask<c64>(const c64*, u8*, usize) noexcept;
extern template void is_finite_mask<f32>(const f32*, u8*, usize) noexcept;
extern template void is_finite_mask<f64>(const f64*, u8*, usize) noexcept;
extern template void is_finite_mask<c32>(const c32*, u8*, usize) noexcept;
extern template void is_finite_mask<c64>(const c64*, u8*, usize) noexcept;

extern template bool all_finite<f32>(const f32*, usize) noexcept;
extern template bool all_finite<f64>(const f64*, usize) noexcept;
extern template bool all_finite<c32>(const c32*, usize) noexcept;
extern template bool all_finite<c64>(const c64*, usize) noexcept;
extern template bool any_nan<f32>(const f32*, usize) noexcept;
extern template bool any_nan<f64>(const f64*, usize) noexcept;
extern template bool any_nan<c32>(const c32*, usize) noexcept;
extern template bool any_nan<c64>(const c64*, usize) noexcept;
extern template bool all_nonnegative<f32>(const f32*, usize) noexcept;
extern template bool all_nonnegative<f64>(const f64*, usize) noexcept;

extern template bool any_nonzero<f32>(const f32*, usize) noexcept;
extern template bool any_nonzero<f64>(const f64*, usize) noexcept;
extern template bool any_nonzero<u8>(const u8*, usize) noexcept;
extern template bool all_nonzero<f32>(const f32*, usize) noexcept;
extern template bool all_nonzero<f64>(const f64*, usize) noexcept;
extern template bool all_nonzero<u8>(const u8*, usize) noexcept;

// Order statistics & parallel radix-selection median (f64)
[[nodiscard]] f64 slice_quantile(f64* s, usize n, f64 p) noexcept;
[[nodiscard]] inline f64 slice_quantile(MutArrayRef<f64> s, f64 p) noexcept {
    return slice_quantile(s.data(), s.size(), p);
}
[[nodiscard]] f64 median_readonly(const f64* src, usize n) noexcept;
[[nodiscard]] inline f64 median_readonly(ArrayRef<f64> src) noexcept {
    return median_readonly(src.data(), src.size());
}
[[nodiscard]] f64 variance_two_pass(const f64* p, usize n, i32 norm_flag) noexcept;
[[nodiscard]] f64 nan_variance_two_pass(const f64* p, usize n, i32 norm_flag) noexcept;
[[nodiscard]] f32 variance_mean_two_pass_f32(const f32* p, usize n, i32 norm_flag, f32* out_mean = nullptr) noexcept;
[[nodiscard]] f64 variance_mean_two_pass_f64(const f64* p, usize n, i32 norm_flag, f64* out_mean = nullptr) noexcept;
[[nodiscard]] f32 nan_variance_mean_two_pass_f32(const f32* p, usize n, i32 norm_flag, f32* out_mean = nullptr) noexcept;
[[nodiscard]] f64 nan_variance_mean_two_pass_f64(const f64* p, usize n, i32 norm_flag, f64* out_mean = nullptr) noexcept;

// 1-D histogram edge uniformity check & binning (last bin right-closed)
[[nodiscard]] bool edges_are_uniform(const f64* edges, usize n_edges, f64& out_step) noexcept;
void histcounts_1d(
    const f64* x,
    usize n,
    const f64* edges,
    usize n_edges,
    f64* counts_out,
    usize* bin_idx_out = nullptr
) noexcept;

// Numeric array conversions, saturating round casts, complex pack/unpack & unit-range scaling
template <typename Src, typename Dst>
void convert(const Src* in, Dst* out, usize n) noexcept;

template <typename Src, typename Dst>
inline void convert(ArrayRef<Src> in, MutArrayRef<Dst> out) noexcept {
    const usize n = (in.size() < out.size()) ? in.size() : out.size();
    if constexpr (IsSame<Src, Dst>) {
        for (usize i = 0u; i < n; ++i) out[i] = in[i];
    } else {
        convert<Src, Dst>(in.data(), out.data(), n);
    }
}

template <RealScalar T>
void logical_to_float(const u8* in, T* out, usize n) noexcept;

template <typename DstInt>
void convert_saturate_round(const f64* in, DstInt* out, usize n) noexcept;

void indices_0_to_1_f64_i32(const i32* in, f64* out, usize n) noexcept;
void indices_0_to_1_f64_u32(const u32* in, f64* out, usize n) noexcept;
void indices_0_to_1_f64_u64(const u64* in, f64* out, usize n) noexcept;

template <typename Idx>
    requires(IsIntegral<Idx> && !IsSame<RemoveCv<Idx>, bool> && (sizeof(Idx) == 4 || sizeof(Idx) == 8))
inline void indices_0_to_1_f64(const Idx* in, f64* out, usize n) noexcept {
    if constexpr (IsUnsigned<Idx>) {
        if constexpr (sizeof(Idx) == 8) {
            indices_0_to_1_f64_u64(reinterpret_cast<const u64*>(in), out, n);
        } else {
            indices_0_to_1_f64_u32(reinterpret_cast<const u32*>(in), out, n);
        }
    } else {
        if constexpr (sizeof(Idx) == 4) {
            indices_0_to_1_f64_i32(reinterpret_cast<const i32*>(in), out, n);
        } else {
            for (usize i = 0u; i < n; ++i) out[i] = as<f64>(in[i]) + 1.0;
        }
    }
}

template <RealScalar T>
void pack_complex(const T* re, const T* im, Complex<T>* out, usize n) noexcept;

template <RealScalar T>
void pack_complex_real(const T* re, Complex<T>* out, usize n) noexcept;

template <RealScalar T>
void unpack_complex(const Complex<T>* in, T* out_re, T* out_im, usize n) noexcept;

template <RealScalar T>
void pack_complex_strided(
    const T* re, usize re_stride,
    const T* im, usize im_stride,
    Complex<T>* out, usize n) noexcept;

extern template void pack_complex_strided<f32>(const f32*, usize, const f32*, usize, c32*, usize) noexcept;
extern template void pack_complex_strided<f64>(const f64*, usize, const f64*, usize, c64*, usize) noexcept;

void widen_f32_to_c64(const f32* re, c64* out, usize n) noexcept;
void widen_c32_to_c64(const c32* in, c64* out, usize n) noexcept;
void narrow_c64_to_c32(const c64* in, c32* out, usize n) noexcept;

void u8_to_unit_f64(const u8* in, f64* out, usize n) noexcept;
void u16_to_unit_f64(const u16* in, f64* out, usize n) noexcept;
void i16_to_unit_f64(const i16* in, f64* out, usize n) noexcept;

// Next power-of-two exponents matching scalar `keel::next_pow2_exp`
template <RealScalar T>
void next_pow2_exp(const T* in, T* out, usize n) noexcept;
extern template void next_pow2_exp<f32>(const f32*, f32*, usize) noexcept;
extern template void next_pow2_exp<f64>(const f64*, f64*, usize) noexcept;

template <ComplexScalar C>
void next_pow2_exp(const C* in, RealOf<C>* out, usize n) noexcept;
extern template void next_pow2_exp<c32>(const c32*, f32*, usize) noexcept;
extern template void next_pow2_exp<c64>(const c64*, f64*, usize) noexcept;

void next_pow2_exp_c64_to_f32(const c64* in, f32* out, usize n) noexcept;

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
void next_pow2_exp(const IntT* in, IntT* out, usize n) noexcept;
extern template void next_pow2_exp<i8>(const i8*, i8*, usize) noexcept;
extern template void next_pow2_exp<i16>(const i16*, i16*, usize) noexcept;
extern template void next_pow2_exp<i32>(const i32*, i32*, usize) noexcept;
extern template void next_pow2_exp<i64>(const i64*, i64*, usize) noexcept;
extern template void next_pow2_exp<u8>(const u8*, u8*, usize) noexcept;
extern template void next_pow2_exp<u16>(const u16*, u16*, usize) noexcept;
extern template void next_pow2_exp<u32>(const u32*, u32*, usize) noexcept;
extern template void next_pow2_exp<u64>(const u64*, u64*, usize) noexcept;

template <typename T>
    requires(VmathScalar<T> || (IsIntegral<T> && !IsSame<RemoveCv<T>, bool>))
inline void next_pow2_exp(
    ArrayRef<T> in,
    MutArrayRef<Conditional<ComplexScalar<T>, RealOf<T>, T>> out) noexcept {
    const usize n = (in.size() < out.size()) ? in.size() : out.size();
    next_pow2_exp<T>(in.data(), out.data(), n);
}

// Nonzero float -> u8 (0 or 1) binarization
template <RealScalar T>
void nonzero_to_u8(const T* in, u8* out, usize n) noexcept;

// Complex max |imag|, scaled conjugate, and real/complex sum of squared differences
template <ComplexScalar C>
[[nodiscard]] RealOf<C> max_abs_imag(const C* in, usize n) noexcept;

template <ComplexScalar C>
void conj_scale(const C* in, RealOf<C> scale, C* out, usize n) noexcept;

template <VmathScalar T>
[[nodiscard]] RealOf<T> sum_sq_diff(const T* a, const T* b, usize n) noexcept;

template <typename T = void, typename A, typename B, typename S = detail::DeduceElem<T, A>>
    requires VmathScalar<S> && detail::ContiguousIn<A, S> && detail::ContiguousIn<B, S>
[[nodiscard]] inline RealOf<S> sum_sq_diff(const A& a, const B& b) noexcept {
    const auto s = detail::bind_binary_in<S>(a, b);
    return sum_sq_diff<S>(s.a, s.b, s.n);
}

// Indexed gather, scatter, and u8-mask compaction
template <typename T, typename Idx>
inline void gather(ArrayRef<T> src, ArrayRef<Idx> indices, MutArrayRef<T> out) noexcept {
    const usize n = (indices.size() < out.size()) ? indices.size() : out.size();
    const T* sp = src.data();
    const Idx* ip = indices.data();
    T* dp = out.data();
    for (usize i = 0u; i < n; ++i) {
        dp[i] = sp[as<usize>(ip[i])];
    }
}

template <typename T, typename Idx>
inline void scatter(ArrayRef<T> src, ArrayRef<Idx> indices, MutArrayRef<T> out) noexcept {
    const usize n = (src.size() < indices.size()) ? src.size() : indices.size();
    const T* sp = src.data();
    const Idx* ip = indices.data();
    T* dp = out.data();
    for (usize i = 0u; i < n; ++i) {
        dp[as<usize>(ip[i])] = sp[i];
    }
}

template <typename T>
inline usize compact_mask(ArrayRef<T> src, ArrayRef<u8> keep, MutArrayRef<T> out) noexcept {
    const usize n = (src.size() < keep.size()) ? src.size() : keep.size();
    const T* sp = src.data();
    const u8* kp = keep.data();
    T* dp = out.data();
    usize w = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (kp[i] != 0u) {
            dp[w++] = sp[i];
        }
    }
    return w;
}

// ============================================================================
// 11. Array Transforms, Row-Tuple Primitives & Coalesced N-D Broadcast
// ============================================================================

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
inline void sat_abs(const IntT* in, IntT* out, usize n) noexcept {
    if (n == 0u) return;
    if constexpr (IsUnsigned<IntT>) {
        if (in != out) mem_copy(out, in, n * sizeof(IntT));
    } else {
        for (usize i = 0u; i < n; ++i) out[i] = keel::sat_abs(in[i]);
    }
}

[[nodiscard]] usize compact_non_nan(f64* data, usize n) noexcept;
[[nodiscard]] usize compact_non_nan(const f64* in, f64* out, usize n) noexcept;

template <VmathScalar T>
inline void scale(const T* in, RealOf<T> factor, T* out, usize n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) return;
    keel::parallel_for(n, usize{262144},
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) out[i] = in[i] * factor;
        },
        u32{6});
}

template <RealScalar T>
inline void scalar_sub(T lhs, const T* in, T* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        out[i] = lhs - in[i];
    }
}

inline void convert_f64_to_char_trunc(const f64* in, char* out, usize n) noexcept {
    for (usize i = 0u; i < n; ++i) {
        out[i] = as<char>(as<i32>(in[i]));
    }
}

// Column-major 2-D matrix row-tuple comparators (NaN sorted strictly last unless negated) & gather
[[nodiscard]] i32 cmp_rows_colmajor(const f64* data, usize rows, usize cols,
                                    usize row_a, usize row_b) noexcept;

[[nodiscard]] i32 cmp_rows_by_keys_colmajor(const f64* data, usize rows, usize cols,
                                            usize row_a, usize row_b,
                                            const i32* signed_cols_1based, usize n_keys) noexcept;

[[nodiscard]] bool row_has_nan_colmajor(const f64* data, usize rows, usize cols, usize row) noexcept;

template <typename T>
inline void gather_rows_colmajor(const T* src, usize src_rows, usize cols,
                                 const usize* row_indices, usize n_out_rows, T* dst) noexcept {
    if (n_out_rows == 0u || cols == 0u) return;
    for (usize c = 0u; c < cols; ++c) {
        const T* src_col = src + c * src_rows;
        T* dst_col = dst + c * n_out_rows;
        for (usize r = 0u; r < n_out_rows; ++r) {
            dst_col[r] = src_col[row_indices[r]];
        }
    }
}

inline constexpr usize kMaxBroadcastRank = 32u;

struct CoalescedBroadcast {
    usize dim[kMaxBroadcastRank]{};
    usize stride_a[kMaxBroadcastRank]{};
    usize stride_b[kMaxBroadcastRank]{};
    i32 ndim = 0;
};

[[nodiscard]] CoalescedBroadcast coalesce_broadcast_nd(ArrayRef<usize> dims_a,
                                                       ArrayRef<usize> dims_b,
                                                       ArrayRef<usize> out_dims) noexcept;

template <typename Ta, typename Tb, typename Tout, typename Op>
inline void broadcast_inner_1d(const Ta* pa, usize sa0,
                               const Tb* pb, usize sb0,
                               Tout* dst, usize n, Op op) {
    if (sa0 == 1u && sb0 == 1u) {
        for (usize i = 0u; i < n; ++i) dst[i] = op(pa[i], pb[i]);
    } else if (sa0 == 1u && sb0 == 0u) {
        const Tb vb = pb[0];
        for (usize i = 0u; i < n; ++i) dst[i] = op(pa[i], vb);
    } else if (sa0 == 0u && sb0 == 1u) {
        const Ta va = pa[0];
        for (usize i = 0u; i < n; ++i) dst[i] = op(va, pb[i]);
    } else {
        const Tout v = op(pa[0], pb[0]);
        for (usize i = 0u; i < n; ++i) dst[i] = v;
    }
}

template <typename Ta, typename Tb, typename Tout, typename Op>
void broadcast_nd(const Ta* pa, ArrayRef<usize> dims_a,
                  const Tb* pb, ArrayRef<usize> dims_b,
                  Tout* dst, ArrayRef<usize> out_dims, Op op,
                  usize par_threshold = 262144u, u32 max_workers = 6u) {
    usize total = 1u;
    for (usize i = 0u; i < out_dims.size(); ++i) total *= out_dims[i];
    if (out_dims.empty() || total == 0u) return;

    const CoalescedBroadcast cb = coalesce_broadcast_nd(dims_a, dims_b, out_dims);
    if (cb.ndim == 0) {
        dst[0] = op(pa[0], pb[0]);
        return;
    }

    const usize n0 = cb.dim[0];
    const usize sa0 = cb.stride_a[0];
    const usize sb0 = cb.stride_b[0];

    if (cb.ndim == 1) {
        keel::parallel_for(n0, par_threshold,
            [=](usize s, usize e) {
                broadcast_inner_1d(pa + s * sa0, sa0, pb + s * sb0, sb0, dst + s, e - s, op);
            },
            max_workers);
        return;
    }

    if (cb.ndim == 2) {
        const usize n1 = cb.dim[1];
        const usize sa1 = cb.stride_a[1];
        const usize sb1 = cb.stride_b[1];
        const bool do_par = (total >= par_threshold) && (n1 >= 2u);
        const usize thresh = do_par ? usize{2} : Limits<usize>::kMax;
        const u32 workers = do_par ? max_workers : u32{1};
        keel::parallel_for(n1, thresh,
            [=](usize c0, usize c1) {
                for (usize c = c0; c < c1; ++c) {
                    broadcast_inner_1d(pa + c * sa1, sa0, pb + c * sb1, sb0, dst + c * n0, n0, op);
                }
            },
            workers);
        return;
    }

    usize outer_count = 1u;
    for (i32 k = 1; k < cb.ndim; ++k) outer_count *= cb.dim[k];

    const bool do_par = (total >= par_threshold) && (outer_count >= 2u);
    const usize thresh = do_par ? usize{2} : Limits<usize>::kMax;
    const u32 workers = do_par ? max_workers : u32{1};
    keel::parallel_for(outer_count, thresh,
        [=](usize u0, usize u1) {
            usize coords[kMaxBroadcastRank]{};
            usize rem = u0;
            usize a_off = 0u;
            usize b_off = 0u;
            for (i32 k = 1; k < cb.ndim; ++k) {
                const usize idx = rem % cb.dim[k];
                rem /= cb.dim[k];
                coords[k] = idx;
                a_off += idx * cb.stride_a[k];
                b_off += idx * cb.stride_b[k];
            }
            for (usize u = u0; u < u1; ++u) {
                broadcast_inner_1d(pa + a_off, sa0, pb + b_off, sb0, dst + u * n0, n0, op);
                for (i32 k = 1; k < cb.ndim; ++k) {
                    ++coords[k];
                    a_off += cb.stride_a[k];
                    b_off += cb.stride_b[k];
                    if (coords[k] < cb.dim[k]) break;
                    a_off -= coords[k] * cb.stride_a[k];
                    b_off -= coords[k] * cb.stride_b[k];
                    coords[k] = 0u;
                }
            }
        },
        workers);
}

template <typename Tin, typename Tout, typename Op>
inline void unary_map(const Tin* src, Tout* dst, usize n, Op op,
                      usize par_threshold = 262144u, u32 max_workers = 6u) {
    keel::parallel_for(n, par_threshold,
        [=](usize s, usize e) {
            for (usize i = s; i < e; ++i) dst[i] = op(src[i]);
        },
        max_workers);
}

template <typename Ta, typename Tb, typename Tout, typename SpanOp>
inline void broadcast_spans_nd(const Ta* pa, ArrayRef<usize> dims_a,
                               const Tb* pb, ArrayRef<usize> dims_b,
                               Tout* dst, ArrayRef<usize> out_dims, SpanOp span_op,
                               usize par_threshold = 262144u, u32 max_workers = 6u) {
    usize total = 1u;
    for (usize i = 0u; i < out_dims.size(); ++i) total *= out_dims[i];
    if (out_dims.empty() || total == 0u) return;

    const CoalescedBroadcast cb = coalesce_broadcast_nd(dims_a, dims_b, out_dims);
    if (cb.ndim == 0) {
        span_op(pa, usize{0}, pb, usize{0}, dst, usize{1});
        return;
    }

    const usize n0 = cb.dim[0];
    const usize sa0 = cb.stride_a[0];
    const usize sb0 = cb.stride_b[0];

    if (cb.ndim == 1) {
        keel::parallel_for(n0, par_threshold,
            [=](usize s, usize e) {
                span_op(pa + s * sa0, sa0, pb + s * sb0, sb0, dst + s, e - s);
            },
            max_workers);
        return;
    }

    if (cb.ndim == 2) {
        const usize n1 = cb.dim[1];
        const usize sa1 = cb.stride_a[1];
        const usize sb1 = cb.stride_b[1];
        const bool do_par = (total >= par_threshold) && (n1 >= 2u);
        const usize thresh = do_par ? usize{2} : Limits<usize>::kMax;
        const u32 workers = do_par ? max_workers : u32{1};
        keel::parallel_for(n1, thresh,
            [=](usize c0, usize c1) {
                for (usize c = c0; c < c1; ++c) {
                    span_op(pa + c * sa1, sa0, pb + c * sb1, sb0, dst + c * n0, n0);
                }
            },
            workers);
        return;
    }

    usize outer_count = 1u;
    for (i32 k = 1; k < cb.ndim; ++k) outer_count *= cb.dim[k];

    const bool do_par = (total >= par_threshold) && (outer_count >= 2u);
    const usize thresh = do_par ? usize{2} : Limits<usize>::kMax;
    const u32 workers = do_par ? max_workers : u32{1};
    keel::parallel_for(outer_count, thresh,
        [=](usize u0, usize u1) {
            usize coords[kMaxBroadcastRank]{};
            usize rem = u0;
            usize a_off = 0u;
            usize b_off = 0u;
            for (i32 k = 1; k < cb.ndim; ++k) {
                const usize idx = rem % cb.dim[k];
                rem /= cb.dim[k];
                coords[k] = idx;
                a_off += idx * cb.stride_a[k];
                b_off += idx * cb.stride_b[k];
            }
            for (usize u = u0; u < u1; ++u) {
                span_op(pa + a_off, sa0, pb + b_off, sb0, dst + u * n0, n0);
                for (i32 k = 1; k < cb.ndim; ++k) {
                    ++coords[k];
                    a_off += cb.stride_a[k];
                    b_off += cb.stride_b[k];
                    if (coords[k] < cb.dim[k]) break;
                    a_off -= coords[k] * cb.stride_a[k];
                    b_off -= coords[k] * cb.stride_b[k];
                    coords[k] = 0u;
                }
            }
        },
        workers);
}

template <RealScalar R>
inline void minmax_binary(const R* a, usize stride_a, const R* b, usize stride_b,
                          R* out, usize n, bool is_max, bool omit_nan = true) noexcept {
    if (n == 0u || a == nullptr || b == nullptr || out == nullptr) return;
    auto eval_pair = [is_max, omit_nan](R x, R y) noexcept -> R {
        const bool xn = keel::is_nan(x);
        const bool yn = keel::is_nan(y);
        if (xn && yn) return x;
        if (omit_nan) {
            if (xn) return y;
            if (yn) return x;
        } else {
            if (xn || yn) return keel::Limits<R>::quiet_nan();
        }
        return is_max ? ((x > y) ? x : y) : ((x < y) ? x : y);
    };
    keel::parallel_for(n, usize{262144},
        [=](usize s, usize e) noexcept {
            if (stride_a != 0u && stride_b != 0u) {
                for (usize i = s; i < e; ++i) out[i] = eval_pair(a[i], b[i]);
            } else if (stride_a != 0u) {
                const R bv = b[0];
                for (usize i = s; i < e; ++i) out[i] = eval_pair(a[i], bv);
            } else if (stride_b != 0u) {
                const R av = a[0];
                for (usize i = s; i < e; ++i) out[i] = eval_pair(av, b[i]);
            } else {
                const R cv = eval_pair(a[0], b[0]);
                for (usize i = s; i < e; ++i) out[i] = cv;
            }
        },
        u32{6});
}

template <RealScalar R>
inline void binary_op_strided_outer(
    BinaryOp op,
    const R* a_base,
    const R* b_base,
    R* dst_base,
    usize span_len,
    usize a_span_len,
    usize b_span_len,
    usize outer_count,
    ArrayRef<usize> outer_dims,
    ArrayRef<usize> a_outer_strides,
    ArrayRef<usize> b_outer_strides,
    ArrayRef<usize> dst_outer_strides) noexcept {
    if (span_len == 0u || outer_count == 0u || a_base == nullptr || b_base == nullptr || dst_base == nullptr) {
        return;
    }
    const usize n_dims = outer_dims.size();
    auto worker = [&](usize u0, usize u1) noexcept {
        usize coords[kMaxBroadcastRank]{};
        usize rem = u0;
        usize a_off = 0u;
        usize b_off = 0u;
        usize d_off = 0u;
        for (usize d = 0u; d < n_dims; ++d) {
            const usize dim_v = outer_dims[d];
            const usize c = rem % dim_v;
            rem /= dim_v;
            coords[d] = c;
            a_off += c * a_outer_strides[d];
            b_off += c * b_outer_strides[d];
            d_off += c * dst_outer_strides[d];
        }
        for (usize u = u0; u < u1; ++u) {
            broadcast_2d_colmajor<R>(op, a_base + a_off, a_span_len, usize{1},
                                     b_base + b_off, b_span_len, usize{1},
                                     dst_base + d_off, span_len, usize{1});
            if (u + 1u < u1) {
                for (usize d = 0u; d < n_dims; ++d) {
                    ++coords[d];
                    a_off += a_outer_strides[d];
                    b_off += b_outer_strides[d];
                    d_off += dst_outer_strides[d];
                    if (coords[d] < outer_dims[d]) break;
                    a_off -= coords[d] * a_outer_strides[d];
                    b_off -= coords[d] * b_outer_strides[d];
                    d_off -= coords[d] * dst_outer_strides[d];
                    coords[d] = 0u;
                }
            }
        }
    };
    if (span_len < usize{65536} && span_len * outer_count >= usize{65536} && outer_count >= usize{4}) {
        const usize grain = keel::max<usize>(usize{1}, usize{32768} / span_len);
        keel::parallel_for(outer_count, grain, worker);
    } else {
        worker(usize{0}, outer_count);
    }
}

// ============================================================================
// 12. Relational Comparisons & Mixed Real-Complex Binary Kernels
// ============================================================================

enum class CmpOp : u8 { Eq = 0, Ne = 1, Lt = 2, Gt = 3, Le = 4, Ge = 5 };

[[nodiscard]] constexpr CmpOp flip_cmp(CmpOp op) noexcept {
    switch (op) {
        case CmpOp::Eq: return CmpOp::Eq;
        case CmpOp::Ne: return CmpOp::Ne;
        case CmpOp::Lt: return CmpOp::Gt;
        case CmpOp::Gt: return CmpOp::Lt;
        case CmpOp::Le: return CmpOp::Ge;
        case CmpOp::Ge: return CmpOp::Le;
    }
    return op;
}

template <typename T>
    requires(IsSame<T, f64> || IsSame<T, f32> || IsSame<T, i32> || IsSame<T, u8>)
void cmp_vv(CmpOp op, const T* a, const T* b, u8* out, usize n) noexcept;

template <typename T>
    requires(IsSame<T, f64> || IsSame<T, f32> || IsSame<T, i32> || IsSame<T, u8>)
void cmp_vs(CmpOp op, const T* a, T s, u8* out, usize n) noexcept;

template <typename T>
    requires(IsSame<T, u8> || IsSame<T, i32>)
void cmp_int_vs_f64(CmpOp op, const T* a, f64 s, u8* out, usize n) noexcept;

extern template void cmp_vv<f64>(CmpOp, const f64*, const f64*, u8*, usize) noexcept;
extern template void cmp_vv<f32>(CmpOp, const f32*, const f32*, u8*, usize) noexcept;
extern template void cmp_vv<i32>(CmpOp, const i32*, const i32*, u8*, usize) noexcept;
extern template void cmp_vv<u8>(CmpOp, const u8*, const u8*, u8*, usize) noexcept;

extern template void cmp_vs<f64>(CmpOp, const f64*, f64, u8*, usize) noexcept;
extern template void cmp_vs<f32>(CmpOp, const f32*, f32, u8*, usize) noexcept;
extern template void cmp_vs<i32>(CmpOp, const i32*, i32, u8*, usize) noexcept;
extern template void cmp_vs<u8>(CmpOp, const u8*, u8, u8*, usize) noexcept;

extern template void cmp_int_vs_f64<u8>(CmpOp, const u8*, f64, u8*, usize) noexcept;
extern template void cmp_int_vs_f64<i32>(CmpOp, const i32*, f64, u8*, usize) noexcept;

template <ComplexScalar C>
void cmp_complex_vv(CmpOp op, const C* a, usize stride_a, const C* b, usize stride_b, u8* out, usize n) noexcept;

extern template void cmp_complex_vv<c32>(CmpOp, const c32*, usize, const c32*, usize, u8*, usize) noexcept;
extern template void cmp_complex_vv<c64>(CmpOp, const c64*, usize, const c64*, usize, u8*, usize) noexcept;

enum class LogicalBinOp : u8 { And = 0, Or = 1, Xor = 2 };

void logical_not_u8(const u8* src, u8* dst, usize n) noexcept;
[[nodiscard]] bool logical_not_f64(const f64* src, u8* dst, usize n) noexcept;
[[nodiscard]] bool logical_not_c64(const c64* src, u8* dst, usize n) noexcept;
[[nodiscard]] bool logical_not_c32(const c32* src, u8* dst, usize n) noexcept;
[[nodiscard]] bool logical_truth_c64(const c64* src, u8* dst, usize n) noexcept;
[[nodiscard]] bool logical_truth_c32(const c32* src, u8* dst, usize n) noexcept;
void logical_binary_u8(LogicalBinOp op, const u8* a, usize stride_a,
                       const u8* b, usize stride_b, u8* dst, usize n) noexcept;

[[nodiscard]] bool any_pow_complex_f64(const f64* a, usize stride_a,
                                       const f64* b, usize stride_b, usize n) noexcept;

void frexp_f64(const f64* src, f64* mant, f64* exp_f64, usize n) noexcept;
void frexp_f32(const f32* src, f32* mant, f64* exp_f64, usize n) noexcept;
void frexp_c64(const c64* src, c64* mant, f64* exp_f64, usize n) noexcept;
void frexp_c32(const c32* src, c32* mant, f64* exp_f64, usize n) noexcept;

void subplus_f64(const f64* src, f64* dst, usize n) noexcept;
void atan2_zero_num_f64(const f64* src, f64* dst, usize n) noexcept;
void atan2_zero_num_f32(const f32* src, f32* dst, usize n) noexcept;
void pack_complex_f64_to_c32(const f64* re, usize stride_re,
                             const f64* im, usize stride_im, c32* dst, usize n) noexcept;
void unwrap_1d_f64(f64* data, usize n, f64 tol) noexcept;
void unwrap_bno_f64(f64* data, usize B, usize N, usize O, f64 tol) noexcept;

[[nodiscard]] f64 prod_f64(const f64* in, usize n) noexcept;
[[nodiscard]] c64 sum_c64(const c64* in, usize n) noexcept;
[[nodiscard]] c64 prod_c64(const c64* in, usize n) noexcept;

enum class MixedOperandTag : u8 { Complex = 0, Double = 1, Single = 2, Complex32 = 3 };

bool mixed_complex_span(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize stride_a,
    const void* b, MixedOperandTag tb, usize stride_b,
    c64* out, usize n) noexcept;

bool broadcast_mixed_complex_2d(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize ar, usize ac,
    const void* b, MixedOperandTag tb, usize br, usize bc,
    c64* out, usize out_r, usize out_c) noexcept;

bool broadcast_mixed_complex_nd(
    BinaryOp op,
    const void* a, MixedOperandTag ta, ArrayRef<usize> dims_a,
    const void* b, MixedOperandTag tb, ArrayRef<usize> dims_b,
    c64* out, ArrayRef<usize> out_dims) noexcept;

bool mixed_complex32_span(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize stride_a,
    const void* b, MixedOperandTag tb, usize stride_b,
    c32* out, usize n) noexcept;

bool broadcast_mixed_complex32_2d(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize ar, usize ac,
    const void* b, MixedOperandTag tb, usize br, usize bc,
    c32* out, usize out_r, usize out_c) noexcept;

bool broadcast_mixed_complex32_nd(
    BinaryOp op,
    const void* a, MixedOperandTag ta, ArrayRef<usize> dims_a,
    const void* b, MixedOperandTag tb, ArrayRef<usize> dims_b,
    c32* out, ArrayRef<usize> out_dims) noexcept;

} // namespace keel::vmath

#include "keel/vmath/tensor_ops.h"
