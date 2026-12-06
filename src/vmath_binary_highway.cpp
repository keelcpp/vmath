#include "keel/vmath.h"
#include "vmath_internal.h"

#include <hwy/cache_control.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_binary_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

template <typename T>
HWY_INLINE usize AlignmentLead(const T* out, usize align_bytes) noexcept {
    const usize addr = reinterpret_cast<usize>(out);
    const usize rem = addr % align_bytes;
    if (rem == 0) return 0;
    return (align_bytes - rem) / sizeof(T);
}

struct OpAdd {
    template <class V>
    static HWY_INLINE V vec(V a, V b) noexcept { return hn::Add(a, b); }
    template <typename T>
    static HWY_INLINE T scalar(T a, T b) noexcept { return a + b; }
};

struct OpSub {
    template <class V>
    static HWY_INLINE V vec(V a, V b) noexcept { return hn::Sub(a, b); }
    template <typename T>
    static HWY_INLINE T scalar(T a, T b) noexcept { return a - b; }
};

struct OpMul {
    template <class V>
    static HWY_INLINE V vec(V a, V b) noexcept { return hn::Mul(a, b); }
    template <typename T>
    static HWY_INLINE T scalar(T a, T b) noexcept { return a * b; }
};

struct OpDiv {
    template <class V>
    static HWY_INLINE V vec(V a, V b) noexcept { return hn::Div(a, b); }
    template <typename T>
    static HWY_INLINE T scalar(T a, T b) noexcept { return a / b; }
};

template <typename T, class Op>
HWY_INLINE void RealBinStreamLoop(const T* HWY_RESTRICT a, const T* HWY_RESTRICT b, T* HWY_RESTRICT out, usize n) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize align_bytes = lanes * sizeof(T);

    usize i = 0;
    if (n >= usize{32768}) {
        const usize head = keel::min(AlignmentLead(out, align_bytes), n);
        for (; i < head; ++i) {
            out[i] = Op::scalar(a[i], b[i]);
        }
        const usize step4 = 4 * lanes;
        for (; i + step4 <= n; i += step4) {
            hn::Stream(Op::vec(hn::LoadU(d, a + i + 0 * lanes), hn::LoadU(d, b + i + 0 * lanes)), d, out + i + 0 * lanes);
            hn::Stream(Op::vec(hn::LoadU(d, a + i + 1 * lanes), hn::LoadU(d, b + i + 1 * lanes)), d, out + i + 1 * lanes);
            hn::Stream(Op::vec(hn::LoadU(d, a + i + 2 * lanes), hn::LoadU(d, b + i + 2 * lanes)), d, out + i + 2 * lanes);
            hn::Stream(Op::vec(hn::LoadU(d, a + i + 3 * lanes), hn::LoadU(d, b + i + 3 * lanes)), d, out + i + 3 * lanes);
        }
        for (; i + lanes <= n; i += lanes) {
            hn::Stream(Op::vec(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, out + i);
        }
        for (; i < n; ++i) {
            out[i] = Op::scalar(a[i], b[i]);
        }
        return;
    }

    const usize step4 = 4 * lanes;
    for (; i + step4 <= n; i += step4) {
        hn::StoreU(Op::vec(hn::LoadU(d, a + i + 0 * lanes), hn::LoadU(d, b + i + 0 * lanes)), d, out + i + 0 * lanes);
        hn::StoreU(Op::vec(hn::LoadU(d, a + i + 1 * lanes), hn::LoadU(d, b + i + 1 * lanes)), d, out + i + 1 * lanes);
        hn::StoreU(Op::vec(hn::LoadU(d, a + i + 2 * lanes), hn::LoadU(d, b + i + 2 * lanes)), d, out + i + 2 * lanes);
        hn::StoreU(Op::vec(hn::LoadU(d, a + i + 3 * lanes), hn::LoadU(d, b + i + 3 * lanes)), d, out + i + 3 * lanes);
    }
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(Op::vec(hn::LoadU(d, a + i), hn::LoadU(d, b + i)), d, out + i);
    }
    for (; i < n; ++i) {
        out[i] = Op::scalar(a[i], b[i]);
    }
}

template <ComplexScalar C, bool IsMul>
HWY_INLINE void ComplexMulDivLoop(const C* HWY_RESTRICT a, const C* HWY_RESTRICT b, C* HWY_RESTRICT out, usize n) noexcept {
    using R = RealOf<C>;
    const hn::ScalableTag<R> d;
    const usize lanes = hn::Lanes(d);
    const R* ar_ptr = reinterpret_cast<const R*>(a);
    const R* br_ptr = reinterpret_cast<const R*>(b);
    R* or_ptr = reinterpret_cast<R*>(out);

    usize i = 0;
    for (; i + lanes <= n; i += lanes) {
        hn::Vec<decltype(d)> ar;
        hn::Vec<decltype(d)> ai;
        hn::Vec<decltype(d)> br;
        hn::Vec<decltype(d)> bi;
        hn::LoadInterleaved2(d, ar_ptr + 2 * i, ar, ai);
        hn::LoadInterleaved2(d, br_ptr + 2 * i, br, bi);
        hn::Vec<decltype(d)> rr;
        hn::Vec<decltype(d)> ri;
        if constexpr (IsMul) {
            rr = hn::NegMulAdd(ai, bi, hn::Mul(ar, br));
            ri = hn::MulAdd(ar, bi, hn::Mul(ai, br));
        } else {
            const auto abs_br = hn::Abs(br);
            const auto abs_bi = hn::Abs(bi);
            const auto ge = hn::Ge(abs_br, abs_bi);
            const auto one = hn::Set(d, as<R>(1));
            const auto r1 = hn::Div(bi, hn::IfThenElse(ge, br, one));
            const auto d1 = hn::MulAdd(bi, r1, br);
            const auto re1 = hn::Div(hn::MulAdd(ai, r1, ar), d1);
            const auto im1 = hn::Div(hn::NegMulAdd(ar, r1, ai), d1);
            const auto r2 = hn::Div(br, hn::IfThenElse(ge, one, bi));
            const auto d2 = hn::MulAdd(br, r2, bi);
            const auto re2 = hn::Div(hn::MulAdd(ar, r2, ai), d2);
            const auto im2 = hn::Div(hn::MulSub(ai, r2, ar), d2);
            rr = hn::IfThenElse(ge, re1, re2);
            ri = hn::IfThenElse(ge, im1, im2);
        }
        hn::StoreInterleaved2(rr, ri, d, or_ptr + 2 * i);
    }
    for (; i < n; ++i) {
        out[i] = IsMul ? (a[i] * b[i]) : (a[i] / b[i]);
    }
}

template <typename T, class Op>
HWY_INLINE void Broadcast2DImpl(
    const T* HWY_RESTRICT a, usize ar, usize ac,
    const T* HWY_RESTRICT b, usize br, usize bc,
    T* HWY_RESTRICT out, usize out_r, usize out_c) noexcept {
    const hn::ScalableTag<T> d;
    const usize lanes = hn::Lanes(d);
    const usize step4 = 4 * lanes;

    if (ar == out_r && br == out_r) {
        if (out_r == 2 && (lanes % 2 == 0) && lanes <= 32 && ac == out_c && bc == 1) {
            alignas(64) T b_rep[32];
            for (usize k = 0; k < lanes; ++k) b_rep[k] = b[k & 1];
            const auto vb = hn::LoadU(d, b_rep);
            const usize total = 2 * out_c;
            usize i = 0;
            for (; i + step4 <= total; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 0 * lanes), vb), d, out + i + 0 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 1 * lanes), vb), d, out + i + 1 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 2 * lanes), vb), d, out + i + 2 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 3 * lanes), vb), d, out + i + 3 * lanes);
            }
            for (; i + lanes <= total; i += lanes) {
                hn::StoreU(Op::vec(hn::LoadU(d, a + i), vb), d, out + i);
            }
            for (; i < total; ++i) out[i] = Op::scalar(a[i], b[i & 1]);
            return;
        }
        if (out_r == 2 && (lanes % 2 == 0) && lanes <= 32 && ac == 1 && bc == out_c) {
            alignas(64) T a_rep[32];
            for (usize k = 0; k < lanes; ++k) a_rep[k] = a[k & 1];
            const auto va = hn::LoadU(d, a_rep);
            const usize total = 2 * out_c;
            usize i = 0;
            for (; i + step4 <= total; i += step4) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 0 * lanes)), d, out + i + 0 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 1 * lanes)), d, out + i + 1 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 2 * lanes)), d, out + i + 2 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 3 * lanes)), d, out + i + 3 * lanes);
            }
            for (; i + lanes <= total; i += lanes) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i)), d, out + i);
            }
            for (; i < total; ++i) out[i] = Op::scalar(a[i & 1], b[i]);
            return;
        }
        for (usize c = 0; c < out_c; ++c) {
            const T* a_col = a + ((ac == 1) ? 0 : c * out_r);
            const T* b_col = b + ((bc == 1) ? 0 : c * out_r);
            T* d_col = out + c * out_r;
            usize i = 0;
            for (; i + step4 <= out_r; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i + 0 * lanes), hn::LoadU(d, b_col + i + 0 * lanes)), d, d_col + i + 0 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i + 1 * lanes), hn::LoadU(d, b_col + i + 1 * lanes)), d, d_col + i + 1 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i + 2 * lanes), hn::LoadU(d, b_col + i + 2 * lanes)), d, d_col + i + 2 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i + 3 * lanes), hn::LoadU(d, b_col + i + 3 * lanes)), d, d_col + i + 3 * lanes);
            }
            for (; i + lanes <= out_r; i += lanes) {
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i), hn::LoadU(d, b_col + i)), d, d_col + i);
            }
            for (; i < out_r; ++i) d_col[i] = Op::scalar(a_col[i], b_col[i]);
        }
        return;
    }

    if (ar == out_r && br == 1) {
        if (ac == out_c && bc == 1) {
            const T sb = b[0];
            const auto vb = hn::Set(d, sb);
            const usize total = out_r * out_c;
            usize i = 0;
            for (; i + step4 <= total; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 0 * lanes), vb), d, out + i + 0 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 1 * lanes), vb), d, out + i + 1 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 2 * lanes), vb), d, out + i + 2 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a + i + 3 * lanes), vb), d, out + i + 3 * lanes);
            }
            for (; i + lanes <= total; i += lanes) {
                hn::StoreU(Op::vec(hn::LoadU(d, a + i), vb), d, out + i);
            }
            for (; i < total; ++i) out[i] = Op::scalar(a[i], sb);
            return;
        }
        for (usize c = 0; c < out_c; ++c) {
            const T* a_col = a + ((ac == 1) ? 0 : c * out_r);
            const T sb = b[(bc == 1) ? 0 : c];
            const auto vb = hn::Set(d, sb);
            T* d_col = out + c * out_r;
            usize i = 0;
            for (; i + step4 <= out_r; i += step4) {
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i + 0 * lanes), vb), d, d_col + i + 0 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i + 1 * lanes), vb), d, d_col + i + 1 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i + 2 * lanes), vb), d, d_col + i + 2 * lanes);
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i + 3 * lanes), vb), d, d_col + i + 3 * lanes);
            }
            for (; i + lanes <= out_r; i += lanes) {
                hn::StoreU(Op::vec(hn::LoadU(d, a_col + i), vb), d, d_col + i);
            }
            for (; i < out_r; ++i) d_col[i] = Op::scalar(a_col[i], sb);
        }
        return;
    }

    if (ar == 1 && br == out_r) {
        if (ac == 1 && bc == out_c) {
            const T sa = a[0];
            const auto va = hn::Set(d, sa);
            const usize total = out_r * out_c;
            usize i = 0;
            for (; i + step4 <= total; i += step4) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 0 * lanes)), d, out + i + 0 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 1 * lanes)), d, out + i + 1 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 2 * lanes)), d, out + i + 2 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i + 3 * lanes)), d, out + i + 3 * lanes);
            }
            for (; i + lanes <= total; i += lanes) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b + i)), d, out + i);
            }
            for (; i < total; ++i) out[i] = Op::scalar(sa, b[i]);
            return;
        }
        for (usize c = 0; c < out_c; ++c) {
            const T sa = a[(ac == 1) ? 0 : c];
            const auto va = hn::Set(d, sa);
            const T* b_col = b + ((bc == 1) ? 0 : c * out_r);
            T* d_col = out + c * out_r;
            usize i = 0;
            for (; i + step4 <= out_r; i += step4) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b_col + i + 0 * lanes)), d, d_col + i + 0 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b_col + i + 1 * lanes)), d, d_col + i + 1 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b_col + i + 2 * lanes)), d, d_col + i + 2 * lanes);
                hn::StoreU(Op::vec(va, hn::LoadU(d, b_col + i + 3 * lanes)), d, d_col + i + 3 * lanes);
            }
            for (; i + lanes <= out_r; i += lanes) {
                hn::StoreU(Op::vec(va, hn::LoadU(d, b_col + i)), d, d_col + i);
            }
            for (; i < out_r; ++i) d_col[i] = Op::scalar(sa, b_col[i]);
        }
        return;
    }

    for (usize c = 0; c < out_c; ++c) {
        const T sa = a[(ac == 1) ? 0 : c];
        const T sb = b[(bc == 1) ? 0 : c];
        out[c] = Op::scalar(sa, sb);
    }
}

void AddF32(const f32* a, const f32* b, f32* out, usize n) { RealBinStreamLoop<f32, OpAdd>(a, b, out, n); }
void AddF64(const f64* a, const f64* b, f64* out, usize n) { RealBinStreamLoop<f64, OpAdd>(a, b, out, n); }
void SubF32(const f32* a, const f32* b, f32* out, usize n) { RealBinStreamLoop<f32, OpSub>(a, b, out, n); }
void SubF64(const f64* a, const f64* b, f64* out, usize n) { RealBinStreamLoop<f64, OpSub>(a, b, out, n); }
void MulF32(const f32* a, const f32* b, f32* out, usize n) { RealBinStreamLoop<f32, OpMul>(a, b, out, n); }
void MulF64(const f64* a, const f64* b, f64* out, usize n) { RealBinStreamLoop<f64, OpMul>(a, b, out, n); }
void DivF32(const f32* a, const f32* b, f32* out, usize n) { RealBinStreamLoop<f32, OpDiv>(a, b, out, n); }
void DivF64(const f64* a, const f64* b, f64* out, usize n) { RealBinStreamLoop<f64, OpDiv>(a, b, out, n); }

void MulC32(const c32* a, const c32* b, c32* out, usize n) { ComplexMulDivLoop<c32, true>(a, b, out, n); }
void MulC64(const c64* a, const c64* b, c64* out, usize n) { ComplexMulDivLoop<c64, true>(a, b, out, n); }
void DivC32(const c32* a, const c32* b, c32* out, usize n) { ComplexMulDivLoop<c32, false>(a, b, out, n); }
void DivC64(const c64* a, const c64* b, c64* out, usize n) { ComplexMulDivLoop<c64, false>(a, b, out, n); }

void BroadcastF32(BinaryOp op, const f32* a, usize ar, usize ac, const f32* b, usize br, usize bc,
                  f32* out, usize out_r, usize out_c) {
    if (out_r == 0 || out_c == 0) return;
    switch (op) {
        case BinaryOp::Add: Broadcast2DImpl<f32, OpAdd>(a, ar, ac, b, br, bc, out, out_r, out_c); break;
        case BinaryOp::Sub: Broadcast2DImpl<f32, OpSub>(a, ar, ac, b, br, bc, out, out_r, out_c); break;
        case BinaryOp::Mul: Broadcast2DImpl<f32, OpMul>(a, ar, ac, b, br, bc, out, out_r, out_c); break;
        case BinaryOp::Div: Broadcast2DImpl<f32, OpDiv>(a, ar, ac, b, br, bc, out, out_r, out_c); break;
    }
}

void BroadcastF64(BinaryOp op, const f64* a, usize ar, usize ac, const f64* b, usize br, usize bc,
                  f64* out, usize out_r, usize out_c) {
    if (out_r == 0 || out_c == 0) return;
    switch (op) {
        case BinaryOp::Add: Broadcast2DImpl<f64, OpAdd>(a, ar, ac, b, br, bc, out, out_r, out_c); break;
        case BinaryOp::Sub: Broadcast2DImpl<f64, OpSub>(a, ar, ac, b, br, bc, out, out_r, out_c); break;
        case BinaryOp::Mul: Broadcast2DImpl<f64, OpMul>(a, ar, ac, b, br, bc, out, out_r, out_c); break;
        case BinaryOp::Div: Broadcast2DImpl<f64, OpDiv>(a, ar, ac, b, br, bc, out, out_r, out_c); break;
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(AddF32);
HWY_EXPORT(AddF64);
HWY_EXPORT(SubF32);
HWY_EXPORT(SubF64);
HWY_EXPORT(MulF32);
HWY_EXPORT(MulF64);
HWY_EXPORT(DivF32);
HWY_EXPORT(DivF64);
HWY_EXPORT(MulC32);
HWY_EXPORT(MulC64);
HWY_EXPORT(DivC32);
HWY_EXPORT(DivC64);
HWY_EXPORT(BroadcastF32);
HWY_EXPORT(BroadcastF64);

namespace {
template <typename Fn>
void run_elem_binary(usize n, bool flush_nt, Fn&& fn) noexcept {
    if (n == 0) return;
    if (n < 64) {
        fn(0, n);
        return;
    }
    detail::parallel_run(n, detail::kCheapThreshold, [&](usize s, usize e) noexcept {
        fn(s, e);
        if (flush_nt && (e - s) >= usize{32768}) {
            hwy::FlushStream();
        }
    }, detail::kCheapMaxWorkers);
}
} // namespace

template <VmathScalar T>
void add(const T* a, const T* b, T* out, usize n) noexcept {
    if constexpr (IsSame<T, f32>) {
        if (n < 64) { for (usize i = 0; i < n; ++i) out[i] = a[i] + b[i]; return; }
        run_elem_binary(n, true, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(AddF32)(a + s, b + s, out + s, e - s); });
    } else if constexpr (IsSame<T, f64>) {
        if (n < 64) { for (usize i = 0; i < n; ++i) out[i] = a[i] + b[i]; return; }
        run_elem_binary(n, true, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(AddF64)(a + s, b + s, out + s, e - s); });
    } else if constexpr (IsSame<T, c32>) {
        add<f32>(reinterpret_cast<const f32*>(a), reinterpret_cast<const f32*>(b), reinterpret_cast<f32*>(out), 2 * n);
    } else {
        add<f64>(reinterpret_cast<const f64*>(a), reinterpret_cast<const f64*>(b), reinterpret_cast<f64*>(out), 2 * n);
    }
}

template <VmathScalar T>
void sub(const T* a, const T* b, T* out, usize n) noexcept {
    if constexpr (IsSame<T, f32>) {
        if (n < 64) { for (usize i = 0; i < n; ++i) out[i] = a[i] - b[i]; return; }
        run_elem_binary(n, true, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(SubF32)(a + s, b + s, out + s, e - s); });
    } else if constexpr (IsSame<T, f64>) {
        if (n < 64) { for (usize i = 0; i < n; ++i) out[i] = a[i] - b[i]; return; }
        run_elem_binary(n, true, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(SubF64)(a + s, b + s, out + s, e - s); });
    } else if constexpr (IsSame<T, c32>) {
        sub<f32>(reinterpret_cast<const f32*>(a), reinterpret_cast<const f32*>(b), reinterpret_cast<f32*>(out), 2 * n);
    } else {
        sub<f64>(reinterpret_cast<const f64*>(a), reinterpret_cast<const f64*>(b), reinterpret_cast<f64*>(out), 2 * n);
    }
}

template <VmathScalar T>
void mul(const T* a, const T* b, T* out, usize n) noexcept {
    if constexpr (IsSame<T, f32>) {
        if (n < 64) { for (usize i = 0; i < n; ++i) out[i] = a[i] * b[i]; return; }
        run_elem_binary(n, true, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(MulF32)(a + s, b + s, out + s, e - s); });
    } else if constexpr (IsSame<T, f64>) {
        if (n < 64) { for (usize i = 0; i < n; ++i) out[i] = a[i] * b[i]; return; }
        run_elem_binary(n, true, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(MulF64)(a + s, b + s, out + s, e - s); });
    } else if constexpr (IsSame<T, c32>) {
        run_elem_binary(n, false, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(MulC32)(a + s, b + s, out + s, e - s); });
    } else {
        run_elem_binary(n, false, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(MulC64)(a + s, b + s, out + s, e - s); });
    }
}

template <VmathScalar T>
void div(const T* a, const T* b, T* out, usize n) noexcept {
    if constexpr (IsSame<T, f32>) {
        if (n < 64) { for (usize i = 0; i < n; ++i) out[i] = a[i] / b[i]; return; }
        run_elem_binary(n, true, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(DivF32)(a + s, b + s, out + s, e - s); });
    } else if constexpr (IsSame<T, f64>) {
        if (n < 64) { for (usize i = 0; i < n; ++i) out[i] = a[i] / b[i]; return; }
        run_elem_binary(n, true, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(DivF64)(a + s, b + s, out + s, e - s); });
    } else if constexpr (IsSame<T, c32>) {
        run_elem_binary(n, false, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(DivC32)(a + s, b + s, out + s, e - s); });
    } else {
        run_elem_binary(n, false, [&](usize s, usize e) noexcept { HWY_DYNAMIC_DISPATCH(DivC64)(a + s, b + s, out + s, e - s); });
    }
}

template <RealScalar T>
void broadcast_2d_colmajor(
    BinaryOp op,
    const T* a, usize ar, usize ac,
    const T* b, usize br, usize bc,
    T* out, usize out_r, usize out_c) noexcept {
    if (out_r == 0 || out_c == 0) return;
    const usize total = out_r * out_c;
    auto dispatch_one = [&](const T* pa, usize sar, usize sac, const T* pb, usize sbr, usize sbc,
                            T* pout, usize sr, usize sc) noexcept {
        if constexpr (IsSame<T, f32>) {
            HWY_DYNAMIC_DISPATCH(BroadcastF32)(op, pa, sar, sac, pb, sbr, sbc, pout, sr, sc);
        } else {
            HWY_DYNAMIC_DISPATCH(BroadcastF64)(op, pa, sar, sac, pb, sbr, sbc, pout, sr, sc);
        }
    };

    if (total >= detail::kCheapThreshold && out_c >= 16) {
        const usize min_cols = keel::max<usize>(usize{1}, detail::kCheapThreshold / keel::max<usize>(usize{1}, out_r));
        detail::parallel_run(out_c, min_cols, [&](usize c0, usize c1) noexcept {
            const usize sub_c = c1 - c0;
            const T* sub_a = a + ((ac == 1) ? 0 : c0 * ar);
            const T* sub_b = b + ((bc == 1) ? 0 : c0 * br);
            dispatch_one(sub_a, ar, (ac == 1) ? usize{1} : sub_c,
                         sub_b, br, (bc == 1) ? usize{1} : sub_c,
                         out + c0 * out_r, out_r, sub_c);
        }, detail::kCheapMaxWorkers);
        return;
    }

    if (total >= detail::kCheapThreshold && out_c == 1 && ar == out_r && br == out_r) {
        detail::parallel_run(out_r, detail::kCheapThreshold, [&](usize r0, usize r1) noexcept {
            const usize sub_r = r1 - r0;
            dispatch_one(a + r0, sub_r, 1, b + r0, sub_r, 1, out + r0, sub_r, 1);
        }, detail::kCheapMaxWorkers);
        return;
    }

    dispatch_one(a, ar, ac, b, br, bc, out, out_r, out_c);
}

template void add<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void add<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void add<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void add<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void sub<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void sub<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void sub<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void sub<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void mul<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void mul<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void mul<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void mul<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void div<f32>(const f32*, const f32*, f32*, usize) noexcept;
template void div<f64>(const f64*, const f64*, f64*, usize) noexcept;
template void div<c32>(const c32*, const c32*, c32*, usize) noexcept;
template void div<c64>(const c64*, const c64*, c64*, usize) noexcept;
template void broadcast_2d_colmajor<f32>(BinaryOp, const f32*, usize, usize, const f32*, usize, usize, f32*, usize, usize) noexcept;
template void broadcast_2d_colmajor<f64>(BinaryOp, const f64*, usize, usize, const f64*, usize, usize, f64*, usize, usize) noexcept;

} // namespace keel::vmath
#endif
