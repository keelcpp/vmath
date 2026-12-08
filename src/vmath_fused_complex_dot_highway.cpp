#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath_fused.h"
#include "vmath_internal.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "vmath_fused_complex_dot_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::vmath {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void FusedAbsSqCxKernel(const c64* HWY_RESTRICT z, f64* HWY_RESTRICT out, usize n) {
    static_assert(sizeof(c64) == 2 * sizeof(f64));
    const hn::ScalableTag<f64> d;
    const usize N = hn::Lanes(d);
    const auto v_inf = hn::Inf(d);
    const f64* zf = reinterpret_cast<const f64*>(z);

    usize i = 0u;
    const usize step2 = 2u * N;
    for (; i + step2 <= n; i += step2) {
        hn::Vec<decltype(d)> r0;
        hn::Vec<decltype(d)> i0;
        hn::Vec<decltype(d)> r1;
        hn::Vec<decltype(d)> i1;
        hn::LoadInterleaved2(d, zf + 2u * i, r0, i0);
        hn::LoadInterleaved2(d, zf + 2u * (i + N), r1, i1);
        auto s0 = hn::MulAdd(i0, i0, hn::Mul(r0, r0));
        auto s1 = hn::MulAdd(i1, i1, hn::Mul(r1, r1));
        s0 = hn::IfThenElse(hn::Or(hn::IsInf(r0), hn::IsInf(i0)), v_inf, s0);
        s1 = hn::IfThenElse(hn::Or(hn::IsInf(r1), hn::IsInf(i1)), v_inf, s1);
        hn::StoreU(s0, d, out + i);
        hn::StoreU(s1, d, out + i + N);
    }
    for (; i + N <= n; i += N) {
        hn::Vec<decltype(d)> r0;
        hn::Vec<decltype(d)> i0;
        hn::LoadInterleaved2(d, zf + 2u * i, r0, i0);
        auto s0 = hn::MulAdd(i0, i0, hn::Mul(r0, r0));
        s0 = hn::IfThenElse(hn::Or(hn::IsInf(r0), hn::IsInf(i0)), v_inf, s0);
        hn::StoreU(s0, d, out + i);
    }
    for (; i < n; ++i) {
        const f64 re = z[i].real();
        const f64 im = z[i].imag();
        if (keel::is_inf(re) || keel::is_inf(im)) {
            out[i] = Limits<f64>::infinity();
        } else {
            out[i] = re * re + im * im;
        }
    }
}

void FusedAbsSqRealKernel(const f64* HWY_RESTRICT x, f64* HWY_RESTRICT out, usize n) {
    const hn::ScalableTag<f64> d;
    const usize N = hn::Lanes(d);
    const usize step4 = 4u * N;
    usize i = 0u;
    for (; i + step4 <= n; i += step4) {
        const auto v0 = hn::LoadU(d, x + i + 0u * N);
        const auto v1 = hn::LoadU(d, x + i + 1u * N);
        const auto v2 = hn::LoadU(d, x + i + 2u * N);
        const auto v3 = hn::LoadU(d, x + i + 3u * N);
        hn::StoreU(hn::Mul(v0, v0), d, out + i + 0u * N);
        hn::StoreU(hn::Mul(v1, v1), d, out + i + 1u * N);
        hn::StoreU(hn::Mul(v2, v2), d, out + i + 2u * N);
        hn::StoreU(hn::Mul(v3, v3), d, out + i + 3u * N);
    }
    for (; i + N <= n; i += N) {
        const auto v = hn::LoadU(d, x + i);
        hn::StoreU(hn::Mul(v, v), d, out + i);
    }
    for (; i < n; ++i) out[i] = x[i] * x[i];
}

void FusedRealDotConjDim1Kernel(const c64* a, const c64* b,
                                f64* HWY_RESTRICT out, usize r, usize c) {
    static_assert(sizeof(c64) == 2 * sizeof(f64));
    const f64* af = reinterpret_cast<const f64*>(a);
    const f64* bf = reinterpret_cast<const f64*>(b);
    const usize len = 2u * r;

#if HWY_TARGET != HWY_SCALAR
    const hn::FixedTag<f64, 2> d2;
    if (r == 3u) {
        usize j = 0u;
        for (; j + 4u <= c; j += 4u) {
            const f64* a0 = af + (j + 0u) * 6u;
            const f64* b0 = bf + (j + 0u) * 6u;
            auto s0 = hn::Mul(hn::LoadU(d2, a0 + 0u), hn::LoadU(d2, b0 + 0u));
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 2u), hn::LoadU(d2, b0 + 2u), s0);
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 4u), hn::LoadU(d2, b0 + 4u), s0);

            const f64* a1 = af + (j + 1u) * 6u;
            const f64* b1 = bf + (j + 1u) * 6u;
            auto s1 = hn::Mul(hn::LoadU(d2, a1 + 0u), hn::LoadU(d2, b1 + 0u));
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 2u), hn::LoadU(d2, b1 + 2u), s1);
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 4u), hn::LoadU(d2, b1 + 4u), s1);

            const f64* a2 = af + (j + 2u) * 6u;
            const f64* b2 = bf + (j + 2u) * 6u;
            auto s2 = hn::Mul(hn::LoadU(d2, a2 + 0u), hn::LoadU(d2, b2 + 0u));
            s2 = hn::MulAdd(hn::LoadU(d2, a2 + 2u), hn::LoadU(d2, b2 + 2u), s2);
            s2 = hn::MulAdd(hn::LoadU(d2, a2 + 4u), hn::LoadU(d2, b2 + 4u), s2);

            const f64* a3 = af + (j + 3u) * 6u;
            const f64* b3 = bf + (j + 3u) * 6u;
            auto s3 = hn::Mul(hn::LoadU(d2, a3 + 0u), hn::LoadU(d2, b3 + 0u));
            s3 = hn::MulAdd(hn::LoadU(d2, a3 + 2u), hn::LoadU(d2, b3 + 2u), s3);
            s3 = hn::MulAdd(hn::LoadU(d2, a3 + 4u), hn::LoadU(d2, b3 + 4u), s3);

            const auto o01 = hn::Add(hn::InterleaveLower(d2, s0, s1), hn::InterleaveUpper(d2, s0, s1));
            const auto o23 = hn::Add(hn::InterleaveLower(d2, s2, s3), hn::InterleaveUpper(d2, s2, s3));
            hn::StoreU(o01, d2, out + j + 0u);
            hn::StoreU(o23, d2, out + j + 2u);
        }
        for (; j < c; ++j) {
            const f64* aj = af + j * 6u;
            const f64* bj = bf + j * 6u;
            out[j] = (aj[0] * bj[0] + aj[1] * bj[1]) +
                     (aj[2] * bj[2] + aj[3] * bj[3]) +
                     (aj[4] * bj[4] + aj[5] * bj[5]);
        }
        return;
    }
    if (r == 2u) {
        usize j = 0u;
        for (; j + 2u <= c; j += 2u) {
            const f64* a0 = af + (j + 0u) * 4u;
            const f64* b0 = bf + (j + 0u) * 4u;
            auto s0 = hn::MulAdd(hn::LoadU(d2, a0 + 2u), hn::LoadU(d2, b0 + 2u),
                                 hn::Mul(hn::LoadU(d2, a0 + 0u), hn::LoadU(d2, b0 + 0u)));
            const f64* a1 = af + (j + 1u) * 4u;
            const f64* b1 = bf + (j + 1u) * 4u;
            auto s1 = hn::MulAdd(hn::LoadU(d2, a1 + 2u), hn::LoadU(d2, b1 + 2u),
                                 hn::Mul(hn::LoadU(d2, a1 + 0u), hn::LoadU(d2, b1 + 0u)));
            const auto o01 = hn::Add(hn::InterleaveLower(d2, s0, s1), hn::InterleaveUpper(d2, s0, s1));
            hn::StoreU(o01, d2, out + j);
        }
        for (; j < c; ++j) {
            const f64* aj = af + j * 4u;
            const f64* bj = bf + j * 4u;
            out[j] = (aj[0] * bj[0] + aj[1] * bj[1]) + (aj[2] * bj[2] + aj[3] * bj[3]);
        }
        return;
    }
    if (r == 4u) {
        usize j = 0u;
        for (; j + 2u <= c; j += 2u) {
            const f64* a0 = af + (j + 0u) * 8u;
            const f64* b0 = bf + (j + 0u) * 8u;
            auto s0 = hn::Mul(hn::LoadU(d2, a0 + 0u), hn::LoadU(d2, b0 + 0u));
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 2u), hn::LoadU(d2, b0 + 2u), s0);
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 4u), hn::LoadU(d2, b0 + 4u), s0);
            s0 = hn::MulAdd(hn::LoadU(d2, a0 + 6u), hn::LoadU(d2, b0 + 6u), s0);
            const f64* a1 = af + (j + 1u) * 8u;
            const f64* b1 = bf + (j + 1u) * 8u;
            auto s1 = hn::Mul(hn::LoadU(d2, a1 + 0u), hn::LoadU(d2, b1 + 0u));
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 2u), hn::LoadU(d2, b1 + 2u), s1);
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 4u), hn::LoadU(d2, b1 + 4u), s1);
            s1 = hn::MulAdd(hn::LoadU(d2, a1 + 6u), hn::LoadU(d2, b1 + 6u), s1);
            const auto o01 = hn::Add(hn::InterleaveLower(d2, s0, s1), hn::InterleaveUpper(d2, s0, s1));
            hn::StoreU(o01, d2, out + j);
        }
        for (; j < c; ++j) {
            const f64* aj = af + j * 8u;
            const f64* bj = bf + j * 8u;
            f64 s = 0.0;
            for (usize k = 0u; k < 8u; ++k) s += aj[k] * bj[k];
            out[j] = s;
        }
        return;
    }
    if (r == 1u) {
        usize j = 0u;
        for (; j + 2u <= c; j += 2u) {
            const auto s0 = hn::Mul(hn::LoadU(d2, af + (j + 0u) * 2u), hn::LoadU(d2, bf + (j + 0u) * 2u));
            const auto s1 = hn::Mul(hn::LoadU(d2, af + (j + 1u) * 2u), hn::LoadU(d2, bf + (j + 1u) * 2u));
            const auto o01 = hn::Add(hn::InterleaveLower(d2, s0, s1), hn::InterleaveUpper(d2, s0, s1));
            hn::StoreU(o01, d2, out + j);
        }
        for (; j < c; ++j) {
            out[j] = af[j * 2u] * bf[j * 2u] + af[j * 2u + 1u] * bf[j * 2u + 1u];
        }
        return;
    }
#endif

    const hn::ScalableTag<f64> d;
    const usize N = hn::Lanes(d);
    const usize step4 = 4u * N;
    for (usize j = 0u; j < c; ++j) {
        const f64* aj = af + j * len;
        const f64* bj = bf + j * len;
        auto acc0 = hn::Zero(d);
        auto acc1 = hn::Zero(d);
        auto acc2 = hn::Zero(d);
        auto acc3 = hn::Zero(d);
        usize i = 0u;
        for (; i + step4 <= len; i += step4) {
            acc0 = hn::MulAdd(hn::LoadU(d, aj + i + 0u * N), hn::LoadU(d, bj + i + 0u * N), acc0);
            acc1 = hn::MulAdd(hn::LoadU(d, aj + i + 1u * N), hn::LoadU(d, bj + i + 1u * N), acc1);
            acc2 = hn::MulAdd(hn::LoadU(d, aj + i + 2u * N), hn::LoadU(d, bj + i + 2u * N), acc2);
            acc3 = hn::MulAdd(hn::LoadU(d, aj + i + 3u * N), hn::LoadU(d, bj + i + 3u * N), acc3);
        }
        auto acc = hn::Add(hn::Add(acc0, acc1), hn::Add(acc2, acc3));
        for (; i + N <= len; i += N) {
            acc = hn::MulAdd(hn::LoadU(d, aj + i), hn::LoadU(d, bj + i), acc);
        }
        f64 s = hn::ReduceSum(d, acc);
        for (; i < len; ++i) s += aj[i] * bj[i];
        out[j] = s;
    }
}

void FusedRealDotConjDim2Kernel(const c64* a, const c64* b,
                                f64* HWY_RESTRICT out, usize r, usize c) {
    static_assert(sizeof(c64) == 2 * sizeof(f64));
    const hn::ScalableTag<f64> d;
    const usize N = hn::Lanes(d);
    const f64* af = reinterpret_cast<const f64*>(a);
    const f64* bf = reinterpret_cast<const f64*>(b);

    for (usize row = 0u; row < r; ++row) out[row] = 0.0;
    for (usize col = 0u; col < c; ++col) {
        const f64* ac = af + 2u * col * r;
        const f64* bc = bf + 2u * col * r;
        usize row = 0u;
        for (; row + N <= r; row += N) {
            hn::Vec<decltype(d)> ar;
            hn::Vec<decltype(d)> ai;
            hn::Vec<decltype(d)> br;
            hn::Vec<decltype(d)> bi;
            hn::LoadInterleaved2(d, ac + 2u * row, ar, ai);
            hn::LoadInterleaved2(d, bc + 2u * row, br, bi);
            auto v = hn::LoadU(d, out + row);
            v = hn::MulAdd(ai, bi, hn::MulAdd(ar, br, v));
            hn::StoreU(v, d, out + row);
        }
        for (; row < r; ++row) {
            const usize idx = row + col * r;
            out[row] += a[idx].real() * b[idx].real() + a[idx].imag() * b[idx].imag();
        }
    }
}

void FusedRealDotDim1Kernel(const f64* a, const f64* b,
                            f64* HWY_RESTRICT out, usize r, usize c) {
    const hn::ScalableTag<f64> d;
    const usize N = hn::Lanes(d);
    if (r == 2u) {
        for (usize j = 0u; j < c; ++j) {
            const f64* aj = a + j * 2u;
            const f64* bj = b + j * 2u;
            out[j] = aj[0] * bj[0] + aj[1] * bj[1];
        }
        return;
    }
    if (r == 3u) {
        for (usize j = 0u; j < c; ++j) {
            const f64* aj = a + j * 3u;
            const f64* bj = b + j * 3u;
            out[j] = (aj[0] * bj[0] + aj[1] * bj[1]) + aj[2] * bj[2];
        }
        return;
    }
    for (usize j = 0u; j < c; ++j) {
        const f64* aj = a + j * r;
        const f64* bj = b + j * r;
        auto acc = hn::Zero(d);
        usize i = 0u;
        for (; i + N <= r; i += N) {
            acc = hn::MulAdd(hn::LoadU(d, aj + i), hn::LoadU(d, bj + i), acc);
        }
        f64 s = hn::ReduceSum(d, acc);
        for (; i < r; ++i) s += aj[i] * bj[i];
        out[j] = s;
    }
}

} // namespace HWY_NAMESPACE
} // namespace keel::vmath
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::vmath {

HWY_EXPORT(FusedAbsSqCxKernel);
HWY_EXPORT(FusedAbsSqRealKernel);
HWY_EXPORT(FusedRealDotConjDim1Kernel);
HWY_EXPORT(FusedRealDotConjDim2Kernel);
HWY_EXPORT(FusedRealDotDim1Kernel);

void fused_abs_sq_cx(const c64* z, f64* out, usize n) noexcept {
    if (n == 0u) return;
    HWY_DYNAMIC_DISPATCH(FusedAbsSqCxKernel)(z, out, n);
}

void fused_abs_sq_real(const f64* x, f64* out, usize n) noexcept {
    if (n == 0u) return;
    HWY_DYNAMIC_DISPATCH(FusedAbsSqRealKernel)(x, out, n);
}

void fused_real_dot_conj_dim1(const c64* a, const c64* b, f64* out, usize r, usize c) noexcept {
    if (c == 0u) return;
    HWY_DYNAMIC_DISPATCH(FusedRealDotConjDim1Kernel)(a, b, out, r, c);
}

void fused_real_dot_conj_dim2(const c64* a, const c64* b, f64* out, usize r, usize c) noexcept {
    if (r == 0u) return;
    HWY_DYNAMIC_DISPATCH(FusedRealDotConjDim2Kernel)(a, b, out, r, c);
}

void fused_real_dot_dim1(const f64* a, const f64* b, f64* out, usize r, usize c) noexcept {
    if (c == 0u) return;
    HWY_DYNAMIC_DISPATCH(FusedRealDotDim1Kernel)(a, b, out, r, c);
}

} // namespace keel::vmath
#endif // HWY_ONCE
