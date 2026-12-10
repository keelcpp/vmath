#include "keel/atomic.h"
#include "keel/bits.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/vmath.h"
#include "vmath_internal.h"

namespace keel::vmath {
namespace {

template <typename Fn>
inline void run_cx_unary_c64(const c64* in, c64* out, usize n, Fn fn) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) return;
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            out[i] = fn(in[i]);
        }
    });
}

template <typename Fn>
inline void run_cx_unary_c32_via_c64(const c32* in, c32* out, usize n, Fn fn) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) return;
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            const c64 w = fn(c64(as<f64>(in[i].re), as<f64>(in[i].im)));
            out[i] = c32(as<f32>(w.re), as<f32>(w.im));
        }
    });
}

template <RealScalar T, typename Fn>
inline void run_real_to_cx(const T* in, ComplexOf<T>* out, usize n, Fn fn) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) return;
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            const c64 w = fn(as<f64>(in[i]));
            if constexpr (IsSame<T, f64>) {
                out[i] = w;
            } else {
                out[i] = c32(as<f32>(w.re), as<f32>(w.im));
            }
        }
    });
}

[[nodiscard]] inline bool try_nthroot_span_f64(
    const f64* x, usize stride_x, const f64* n, usize stride_n,
    f64* dst, usize len, const Atomic<bool>& aborted) noexcept {
    if (stride_x == 1u && stride_n == 1u) {
        for (usize i = 0u; i < len; ++i) {
            if ((i & 255u) == 0u && aborted.load(MemoryOrder::Relaxed)) return false;
            if (!keel::nthroot_odd_checked(x[i], n[i], dst[i])) return false;
        }
        return true;
    }
    if (stride_x == 1u && stride_n == 0u) {
        const f64 nv = n[0];
        for (usize i = 0u; i < len; ++i) {
            if ((i & 255u) == 0u && aborted.load(MemoryOrder::Relaxed)) return false;
            if (!keel::nthroot_odd_checked(x[i], nv, dst[i])) return false;
        }
        return true;
    }
    if (stride_x == 0u && stride_n == 1u) {
        const f64 xv = x[0];
        for (usize i = 0u; i < len; ++i) {
            if ((i & 255u) == 0u && aborted.load(MemoryOrder::Relaxed)) return false;
            if (!keel::nthroot_odd_checked(xv, n[i], dst[i])) return false;
        }
        return true;
    }
    for (usize i = 0u; i < len; ++i) {
        if ((i & 255u) == 0u && aborted.load(MemoryOrder::Relaxed)) return false;
        if (!keel::nthroot_odd_checked(x[i * stride_x], n[i * stride_n], dst[i])) return false;
    }
    return true;
}

template <typename IntT>
[[nodiscard]] inline BitwiseCheckStatus check_and_cast_int_scalar(f64 xv, IntT& out) noexcept {
    if (!keel::is_finite(xv) || keel::trunc(xv) != xv) {
        return BitwiseCheckStatus::NonIntDouble;
    }
    bool in_range = false;
    if constexpr (IsSame<IntT, u64>) {
        in_range = (xv >= 0.0 && xv < 18446744073709551616.0);
    } else if constexpr (IsSame<IntT, i64>) {
        in_range = (xv >= -9223372036854775808.0 && xv < 9223372036854775808.0);
    } else {
        in_range = (xv >= as<f64>(Limits<IntT>::kMin) && xv <= as<f64>(Limits<IntT>::kMax));
    }
    if (!in_range) {
        return BitwiseCheckStatus::OutOfRange;
    }
    out = as<IntT>(xv);
    return BitwiseCheckStatus::Ok;
}

[[nodiscard]] inline usize dims_product(ArrayRef<usize> dims) noexcept {
    if (dims.empty()) return usize{0};
    usize total = usize{1};
    for (usize i = 0u; i < dims.size(); ++i) {
        total *= dims[i];
    }
    return total;
}

struct CoalescedBroadcast3 {
    usize dim[kMaxBroadcastRank]{};
    usize stride_a[kMaxBroadcastRank]{};
    usize stride_b[kMaxBroadcastRank]{};
    usize stride_c[kMaxBroadcastRank]{};
    i32 ndim = 0;
};

[[nodiscard]] inline CoalescedBroadcast3 coalesce_broadcast3_nd(
    ArrayRef<usize> dims_a,
    ArrayRef<usize> dims_b,
    ArrayRef<usize> dims_c,
    ArrayRef<usize> out_dims) noexcept {
    CoalescedBroadcast3 cb{};
    const usize na = dims_a.size();
    const usize nb = dims_b.size();
    const usize nc = dims_c.size();
    const usize n_out = out_dims.size();

    usize raw_a = usize{1};
    usize raw_b = usize{1};
    usize raw_c = usize{1};
    i32 m = 0;
    for (usize i = 0u; i < n_out; ++i) {
        const usize len = out_dims[i];
        const usize a_len = (i < na) ? dims_a[i] : usize{1};
        const usize b_len = (i < nb) ? dims_b[i] : usize{1};
        const usize c_len = (i < nc) ? dims_c[i] : usize{1};
        const usize eff_a = (a_len == 1u) ? usize{0} : raw_a;
        const usize eff_b = (b_len == 1u) ? usize{0} : raw_b;
        const usize eff_c = (c_len == 1u) ? usize{0} : raw_c;
        raw_a *= a_len;
        raw_b *= b_len;
        raw_c *= c_len;
        if (len == 1u) continue;
        if (m > 0 && eff_a == cb.stride_a[m - 1] * cb.dim[m - 1] &&
            eff_b == cb.stride_b[m - 1] * cb.dim[m - 1] &&
            eff_c == cb.stride_c[m - 1] * cb.dim[m - 1]) {
            cb.dim[m - 1] *= len;
        } else {
            if (as<usize>(m) >= kMaxBroadcastRank) break;
            cb.dim[m] = len;
            cb.stride_a[m] = eff_a;
            cb.stride_b[m] = eff_b;
            cb.stride_c[m] = eff_c;
            ++m;
        }
    }
    cb.ndim = m;
    return cb;
}

template <typename IntT>
inline void bitset_inner_1d(const IntT* pa, usize sa0,
                            const f64* pb, usize sb0,
                            const f64* pc, usize sc0,
                            IntT* dst, usize n) noexcept {
    if (sa0 == 1u && sb0 == 0u && sc0 == 0u) {
        const i32 bit = as<i32>(keel::trunc(pb[0]));
        const u64 mask = u64{1} << as<u32>(bit - 1);
        if (pc[0] != 0.0) {
            for (usize i = 0u; i < n; ++i) {
                dst[i] = as<IntT>(as<u64>(pa[i]) | mask);
            }
        } else {
            const u64 nmask = ~mask;
            for (usize i = 0u; i < n; ++i) {
                dst[i] = as<IntT>(as<u64>(pa[i]) & nmask);
            }
        }
        return;
    }
    for (usize i = 0u; i < n; ++i) {
        const i32 bit = as<i32>(keel::trunc(pb[i * sb0]));
        const u64 mask = u64{1} << as<u32>(bit - 1);
        const u64 ux = as<u64>(pa[i * sa0]);
        dst[i] = as<IntT>((pc[i * sc0] != 0.0) ? (ux | mask) : (ux & ~mask));
    }
}

} // namespace

// ============================================================================
// Rounding Tie Modes & Complex Rounding
// ============================================================================

void round_tie(const f64* src, f64* dst, usize n, RoundTieMode mode) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    if (mode == RoundTieMode::FromZero) {
        round<f64>(src, dst, n);
        return;
    }
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            dst[i] = keel::round_tie(src[i], mode);
        }
    }, detail::kCheapMaxWorkers);
}

void round_tie(const f32* src, f32* dst, usize n, RoundTieMode mode) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    if (mode == RoundTieMode::FromZero) {
        round<f32>(src, dst, n);
        return;
    }
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            dst[i] = keel::round_tie(src[i], mode);
        }
    }, detail::kCheapMaxWorkers);
}

void round_tie(const c64* src, c64* dst, usize n, RoundTieMode mode) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    round_tie(reinterpret_cast<const f64*>(src), reinterpret_cast<f64*>(dst), n * usize{2}, mode);
}

void round_tie(const c32* src, c32* dst, usize n, RoundTieMode mode) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    round_tie(reinterpret_cast<const f32*>(src), reinterpret_cast<f32*>(dst), n * usize{2}, mode);
}

void round_digits_tie(const f64* src, f64* dst, usize n, i32 digits, bool significant, RoundTieMode mode) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    if (!significant && digits == 0) {
        round_tie(src, dst, n, mode);
        return;
    }
    if (!significant) {
        if (digits > 0) {
            const f64 f = keel::pow(10.0, as<f64>(digits));
            detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
                for (usize i = s; i < e; ++i) {
                    const f64 v = src[i];
                    dst[i] = (!keel::is_finite(v) || v == 0.0) ? v : (keel::round_tie(v * f, mode) / f);
                }
            }, detail::kCheapMaxWorkers);
        } else {
            const f64 f = keel::pow(10.0, as<f64>(-digits));
            detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
                for (usize i = s; i < e; ++i) {
                    const f64 v = src[i];
                    dst[i] = (!keel::is_finite(v) || v == 0.0) ? v : (keel::round_tie(v / f, mode) * f);
                }
            }, detail::kCheapMaxWorkers);
        }
        return;
    }
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            dst[i] = keel::round_digits_tie(src[i], digits, true, mode);
        }
    });
}

void round_digits_tie(const f32* src, f32* dst, usize n, i32 digits, bool significant, RoundTieMode mode) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    if (!significant && digits == 0) {
        round_tie(src, dst, n, mode);
        return;
    }
    if (!significant) {
        if (digits > 0) {
            const f64 f = keel::pow(10.0, as<f64>(digits));
            detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
                for (usize i = s; i < e; ++i) {
                    const f64 v = as<f64>(src[i]);
                    dst[i] = as<f32>((!keel::is_finite(v) || v == 0.0) ? v : (keel::round_tie(v * f, mode) / f));
                }
            }, detail::kCheapMaxWorkers);
        } else {
            const f64 f = keel::pow(10.0, as<f64>(-digits));
            detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
                for (usize i = s; i < e; ++i) {
                    const f64 v = as<f64>(src[i]);
                    dst[i] = as<f32>((!keel::is_finite(v) || v == 0.0) ? v : (keel::round_tie(v / f, mode) * f));
                }
            }, detail::kCheapMaxWorkers);
        }
        return;
    }
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            dst[i] = keel::round_digits_tie(src[i], digits, true, mode);
        }
    });
}

void round_digits_tie(const c64* src, c64* dst, usize n, i32 digits, bool significant, RoundTieMode mode) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    round_digits_tie(reinterpret_cast<const f64*>(src), reinterpret_cast<f64*>(dst), n * usize{2},
                     digits, significant, mode);
}

void round_digits_tie(const c32* src, c32* dst, usize n, i32 digits, bool significant, RoundTieMode mode) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    round_digits_tie(reinterpret_cast<const f32*>(src), reinterpret_cast<f32*>(dst), n * usize{2},
                     digits, significant, mode);
}

template <ComplexScalar C>
void ceil(const C* in, C* out, usize n) noexcept {
    using R = RealOf<C>;
    ceil<R>(reinterpret_cast<const R*>(in), reinterpret_cast<R*>(out), n * usize{2});
}

template <ComplexScalar C>
void floor(const C* in, C* out, usize n) noexcept {
    using R = RealOf<C>;
    floor<R>(reinterpret_cast<const R*>(in), reinterpret_cast<R*>(out), n * usize{2});
}

template <ComplexScalar C>
void trunc(const C* in, C* out, usize n) noexcept {
    using R = RealOf<C>;
    trunc<R>(reinterpret_cast<const R*>(in), reinterpret_cast<R*>(out), n * usize{2});
}

template <ComplexScalar C>
void round(const C* in, C* out, usize n) noexcept {
    using R = RealOf<C>;
    round<R>(reinterpret_cast<const R*>(in), reinterpret_cast<R*>(out), n * usize{2});
}

template <ComplexScalar C>
void deg_to_rad(const C* in, C* out, usize n) noexcept {
    using R = RealOf<C>;
    deg_to_rad<R>(reinterpret_cast<const R*>(in), reinterpret_cast<R*>(out), n * usize{2});
}

template <ComplexScalar C>
void rad_to_deg(const C* in, C* out, usize n) noexcept {
    using R = RealOf<C>;
    rad_to_deg<R>(reinterpret_cast<const R*>(in), reinterpret_cast<R*>(out), n * usize{2});
}

template void ceil<c32>(const c32*, c32*, usize) noexcept;
template void ceil<c64>(const c64*, c64*, usize) noexcept;
template void floor<c32>(const c32*, c32*, usize) noexcept;
template void floor<c64>(const c64*, c64*, usize) noexcept;
template void trunc<c32>(const c32*, c32*, usize) noexcept;
template void trunc<c64>(const c64*, c64*, usize) noexcept;
template void round<c32>(const c32*, c32*, usize) noexcept;
template void round<c64>(const c64*, c64*, usize) noexcept;
template void deg_to_rad<c32>(const c32*, c32*, usize) noexcept;
template void deg_to_rad<c64>(const c64*, c64*, usize) noexcept;
template void rad_to_deg<c32>(const c32*, c32*, usize) noexcept;
template void rad_to_deg<c64>(const c64*, c64*, usize) noexcept;

// ============================================================================
// nthroot
// ============================================================================

bool try_nthroot_f64(const f64* x, usize stride_x, const f64* n, usize stride_n, f64* dst, usize len) noexcept {
    if (len == 0u) return true;
    if (x == nullptr || n == nullptr || dst == nullptr) return false;
    Atomic<bool> aborted{false};
    detail::parallel_run(len, detail::kTranscendentalThreshold, [&](usize s, usize e) noexcept {
        if (aborted.load(MemoryOrder::Relaxed)) return;
        if (!try_nthroot_span_f64(x + s * stride_x, stride_x, n + s * stride_n, stride_n,
                                  dst + s, e - s, aborted)) {
            aborted.store(true, MemoryOrder::Relaxed);
        }
    });
    return !aborted.load(MemoryOrder::Relaxed);
}

bool try_nthroot_nd_f64(const f64* x, ArrayRef<usize> dims_x,
                        const f64* n, ArrayRef<usize> dims_n,
                        f64* dst, ArrayRef<usize> out_dims) noexcept {
    const usize total = dims_product(out_dims);
    if (total == 0u) return true;
    if (x == nullptr || n == nullptr || dst == nullptr) return false;

    const CoalescedBroadcast cb = coalesce_broadcast_nd(dims_x, dims_n, out_dims);
    if (cb.ndim == 0) {
        return keel::nthroot_odd_checked(x[0], n[0], dst[0]);
    }

    const usize n0 = cb.dim[0];
    const usize sx0 = cb.stride_a[0];
    const usize sn0 = cb.stride_b[0];
    if (cb.ndim == 1) {
        return try_nthroot_f64(x, sx0, n, sn0, dst, n0);
    }

    usize outer_count = usize{1};
    for (i32 k = 1; k < cb.ndim; ++k) outer_count *= cb.dim[k];

    Atomic<bool> aborted{false};
    const bool do_par = (total >= detail::kTranscendentalThreshold) && (outer_count >= usize{2});
    const usize thresh = do_par ? usize{2} : Limits<usize>::kMax;
    const u32 workers = do_par ? detail::kCheapMaxWorkers : u32{1};
    detail::parallel_run(outer_count, thresh,
        [&](usize u0, usize u1) noexcept {
            usize coords[kMaxBroadcastRank]{};
            usize rem = u0;
            usize x_off = 0u;
            usize n_off = 0u;
            for (i32 k = 1; k < cb.ndim; ++k) {
                const usize idx = rem % cb.dim[k];
                rem /= cb.dim[k];
                coords[k] = idx;
                x_off += idx * cb.stride_a[k];
                n_off += idx * cb.stride_b[k];
            }
            for (usize u = u0; u < u1; ++u) {
                if (aborted.load(MemoryOrder::Relaxed)) return;
                if (!try_nthroot_span_f64(x + x_off, sx0, n + n_off, sn0, dst + u * n0, n0, aborted)) {
                    aborted.store(true, MemoryOrder::Relaxed);
                    return;
                }
                for (i32 k = 1; k < cb.ndim; ++k) {
                    ++coords[k];
                    x_off += cb.stride_a[k];
                    n_off += cb.stride_b[k];
                    if (coords[k] < cb.dim[k]) break;
                    x_off -= coords[k] * cb.stride_a[k];
                    n_off -= coords[k] * cb.stride_b[k];
                    coords[k] = 0u;
                }
            }
        },
        workers);
    return !aborted.load(MemoryOrder::Relaxed);
}

// ============================================================================
// Complex Branch Cuts, Degree Trig, Pi-Scaled Trig, Reciprocal Trig & Cbrt
// ============================================================================

#define KEEL_VMATH_CX_FROM_KEEL(fn)                                                                       \
    template <>                                                                                           \
    void fn<c64>(const c64* in, c64* out, usize n) noexcept {                                             \
        run_cx_unary_c64(in, out, n, [](c64 z) noexcept { return keel::fn(z); });                         \
    }                                                                                                     \
    template <>                                                                                           \
    void fn<c32>(const c32* in, c32* out, usize n) noexcept {                                             \
        run_cx_unary_c32_via_c64(in, out, n, [](c64 z) noexcept { return keel::fn(z); });                 \
    }

KEEL_VMATH_CX_FROM_KEEL(atan_branch)
KEEL_VMATH_CX_FROM_KEEL(atanh_branch)
KEEL_VMATH_CX_FROM_KEEL(sind)
KEEL_VMATH_CX_FROM_KEEL(cosd)
KEEL_VMATH_CX_FROM_KEEL(tand)
KEEL_VMATH_CX_FROM_KEEL(asind)
KEEL_VMATH_CX_FROM_KEEL(acosd)
KEEL_VMATH_CX_FROM_KEEL(atand)
KEEL_VMATH_CX_FROM_KEEL(secd)
KEEL_VMATH_CX_FROM_KEEL(cscd)
KEEL_VMATH_CX_FROM_KEEL(cotd)
KEEL_VMATH_CX_FROM_KEEL(acotd)

#undef KEEL_VMATH_CX_FROM_KEEL

template <>
void sinpi<c64>(const c64* in, c64* out, usize n) noexcept {
    run_cx_unary_c64(in, out, n, [](c64 z) noexcept { return keel::sinpi(z); });
}

template <>
void sinpi<c32>(const c32* in, c32* out, usize n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) return;
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) out[i] = keel::sinpi(in[i]);
    });
}

template <>
void cospi<c64>(const c64* in, c64* out, usize n) noexcept {
    run_cx_unary_c64(in, out, n, [](c64 z) noexcept { return keel::cospi(z); });
}

template <>
void cospi<c32>(const c32* in, c32* out, usize n) noexcept {
    if (n == 0u || in == nullptr || out == nullptr) return;
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) out[i] = keel::cospi(in[i]);
    });
}

#define KEEL_VMATH_CX_EXPR(fn, expr)                                                                      \
    template <>                                                                                           \
    void fn<c64>(const c64* in, c64* out, usize n) noexcept {                                             \
        run_cx_unary_c64(in, out, n, [](c64 z) noexcept { return expr; });                                \
    }                                                                                                     \
    template <>                                                                                           \
    void fn<c32>(const c32* in, c32* out, usize n) noexcept {                                             \
        run_cx_unary_c32_via_c64(in, out, n, [](c64 z) noexcept { return expr; });                        \
    }

KEEL_VMATH_CX_EXPR(sec, c64(1.0, 0.0) / keel::cos(z))
KEEL_VMATH_CX_EXPR(csc, c64(1.0, 0.0) / keel::sin(z))
KEEL_VMATH_CX_EXPR(cot, keel::cos(z) / keel::sin(z))
KEEL_VMATH_CX_EXPR(sech, c64(1.0, 0.0) / keel::cosh(z))
KEEL_VMATH_CX_EXPR(csch, c64(1.0, 0.0) / keel::sinh(z))
KEEL_VMATH_CX_EXPR(coth, keel::cosh(z) / keel::sinh(z))
KEEL_VMATH_CX_EXPR(asec, keel::acos(c64(1.0, 0.0) / z))
KEEL_VMATH_CX_EXPR(acsc, keel::asin(c64(1.0, 0.0) / z))
KEEL_VMATH_CX_EXPR(acot, keel::atan(c64(1.0, 0.0) / z))
KEEL_VMATH_CX_EXPR(asech, keel::acosh(c64(1.0, 0.0) / z))
KEEL_VMATH_CX_EXPR(acsch, keel::asinh(c64(1.0, 0.0) / z))
KEEL_VMATH_CX_EXPR(acoth, keel::atanh(c64(1.0, 0.0) / z))
KEEL_VMATH_CX_EXPR(asecd, keel::acos(c64(1.0, 0.0) / z) * keel::rad_to_deg(1.0))
KEEL_VMATH_CX_EXPR(acscd, keel::asin(c64(1.0, 0.0) / z) * keel::rad_to_deg(1.0))
KEEL_VMATH_CX_EXPR(cbrt, keel::pow(z, 1.0 / 3.0))

#undef KEEL_VMATH_CX_EXPR

// ============================================================================
// Real-to-Complex Branch Promotion Batch Kernels
// ============================================================================

#define KEEL_VMATH_REAL_TO_COMPLEX_IMPL(fn)                                                               \
    template <RealScalar T>                                                                               \
    void fn##_real_to_complex(const T* in, ComplexOf<T>* out, usize n) noexcept {                         \
        run_real_to_cx(in, out, n, [](f64 v) noexcept { return keel::fn##_real_to_complex(v); });         \
    }                                                                                                     \
    template void fn##_real_to_complex<f32>(const f32*, c32*, usize) noexcept;                            \
    template void fn##_real_to_complex<f64>(const f64*, c64*, usize) noexcept;

KEEL_VMATH_REAL_TO_COMPLEX_IMPL(asin)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(acos)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(acosh)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(atanh)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(asec)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(acsc)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(asech)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(acoth)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(asecd)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(acscd)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(sqrt)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(log)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(log2)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(log10)
KEEL_VMATH_REAL_TO_COMPLEX_IMPL(log1p)

#undef KEEL_VMATH_REAL_TO_COMPLEX_IMPL

// ============================================================================
// Bitwise N-D Broadcast & Checked Integer Kernels
// ============================================================================

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
BitwiseCheckStatus try_double_to_int_checked(const f64* src, IntT* dst, usize n) noexcept {
    if (n == 0u) return BitwiseCheckStatus::Ok;
    if (src == nullptr) return BitwiseCheckStatus::NonIntDouble;
    for (usize i = 0u; i < n; ++i) {
        IntT v{};
        const BitwiseCheckStatus st = check_and_cast_int_scalar(src[i], v);
        if (st != BitwiseCheckStatus::Ok) return st;
        if (dst != nullptr) dst[i] = v;
    }
    return BitwiseCheckStatus::Ok;
}

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
void bit_binary_nd(BitwiseBinaryOp op,
                   const IntT* a, ArrayRef<usize> dims_a,
                   const IntT* b, ArrayRef<usize> dims_b,
                   IntT* out, ArrayRef<usize> out_dims) noexcept {
    if (a == nullptr || b == nullptr || out == nullptr) return;
    switch (op) {
        case BitwiseBinaryOp::And:
            broadcast_nd(a, dims_a, b, dims_b, out, out_dims,
                         [](IntT x, IntT y) noexcept -> IntT { return as<IntT>(x & y); },
                         detail::kCheapThreshold, detail::kCheapMaxWorkers);
            break;
        case BitwiseBinaryOp::Or:
            broadcast_nd(a, dims_a, b, dims_b, out, out_dims,
                         [](IntT x, IntT y) noexcept -> IntT { return as<IntT>(x | y); },
                         detail::kCheapThreshold, detail::kCheapMaxWorkers);
            break;
        case BitwiseBinaryOp::Xor:
            broadcast_nd(a, dims_a, b, dims_b, out, out_dims,
                         [](IntT x, IntT y) noexcept -> IntT { return as<IntT>(x ^ y); },
                         detail::kCheapThreshold, detail::kCheapMaxWorkers);
            break;
    }
}

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
void bit_not_n(const IntT* src, IntT* dst, usize n) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            dst[i] = as<IntT>(~src[i]);
        }
    }, detail::kCheapMaxWorkers);
}

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
void bit_cmp_width_n(const IntT* src, IntT* dst, usize n, i32 width) noexcept {
    if (n == 0u || src == nullptr || dst == nullptr) return;
    const u64 mask = keel::low_bits_mask<u64>(as<u32>(width));
    detail::parallel_run(n, detail::kCheapThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            dst[i] = as<IntT>((~as<u64>(src[i])) & mask);
        }
    }, detail::kCheapMaxWorkers);
}

BitwiseCheckStatus try_bit_cmp_width_f64(const f64* src, f64* dst, usize n, i32 width) noexcept {
    if (n == 0u) return BitwiseCheckStatus::Ok;
    if (src == nullptr || dst == nullptr) return BitwiseCheckStatus::NonIntDouble;
    const u64 mask = keel::low_bits_mask<u64>(as<u32>(width));
    for (usize i = 0u; i < n; ++i) {
        u64 v = 0u;
        const BitwiseCheckStatus st = check_and_cast_int_scalar(src[i], v);
        if (st != BitwiseCheckStatus::Ok) return st;
        dst[i] = as<f64>((~v) & mask);
    }
    return BitwiseCheckStatus::Ok;
}

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
bool bitshift_broadcast_nd(const IntT* a, ArrayRef<usize> dims_a,
                           const f64* k, ArrayRef<usize> dims_k,
                           IntT* out, ArrayRef<usize> out_dims) noexcept {
    const usize total = dims_product(out_dims);
    if (total == 0u) return true;
    if (a == nullptr || k == nullptr || out == nullptr) return false;
    const usize nk = dims_product(dims_k);
    for (usize i = 0u; i < nk; ++i) {
        const f64 kv = k[i];
        if (!keel::is_finite(kv) || keel::trunc(kv) != kv) return false;
    }
    broadcast_nd(a, dims_a, k, dims_k, out, out_dims,
                 [](IntT x, f64 kv) noexcept -> IntT {
                     const i32 sh = (kv >= 65.0) ? i32{65} : ((kv <= -65.0) ? i32{-65} : as<i32>(kv));
                     return keel::bit_shift<IntT>(x, sh);
                 },
                 detail::kCheapThreshold, detail::kCheapMaxWorkers);
    return true;
}

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
bool bitget_broadcast_nd(const IntT* a, ArrayRef<usize> dims_a,
                         const f64* bit, ArrayRef<usize> dims_bit,
                         IntT* out, ArrayRef<usize> out_dims) noexcept {
    const usize total = dims_product(out_dims);
    if (total == 0u) return true;
    if (a == nullptr || bit == nullptr || out == nullptr) return false;
    const usize nb = dims_product(dims_bit);
    const f64 max_bits = as<f64>(Limits<IntT>::kBits);
    for (usize i = 0u; i < nb; ++i) {
        const f64 bv = bit[i];
        if (!keel::is_finite(bv) || keel::trunc(bv) != bv || bv < 1.0 || bv > max_bits) {
            return false;
        }
    }
    broadcast_nd(a, dims_a, bit, dims_bit, out, out_dims,
                 [](IntT x, f64 bv) noexcept -> IntT {
                     const u32 shift = as<u32>(as<i32>(bv) - 1);
                     return as<IntT>((as<u64>(x) >> shift) & u64{1});
                 },
                 detail::kCheapThreshold, detail::kCheapMaxWorkers);
    return true;
}

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
BitsetStatus bitset_broadcast_nd(const IntT* a, ArrayRef<usize> dims_a,
                                 const f64* bit, ArrayRef<usize> dims_bit,
                                 const f64* val, ArrayRef<usize> dims_val,
                                 IntT* out, ArrayRef<usize> out_dims) noexcept {
    const usize total = dims_product(out_dims);
    if (total == 0u) return BitsetStatus::Ok;
    if (a == nullptr || bit == nullptr || val == nullptr || out == nullptr) {
        return BitsetStatus::BadBitVal;
    }

    const usize nb = dims_product(dims_bit);
    const f64 max_bits = as<f64>(Limits<IntT>::kBits);
    for (usize i = 0u; i < nb; ++i) {
        const f64 bv = bit[i];
        if (!keel::is_finite(bv) || keel::trunc(bv) != bv || bv < 1.0 || bv > max_bits) {
            return BitsetStatus::BitOutOfRange;
        }
    }

    const usize nv = dims_product(dims_val);
    for (usize i = 0u; i < nv; ++i) {
        const f64 vv = val[i];
        if (keel::is_nan(vv) || !keel::is_finite(vv) || (vv != 0.0 && vv != 1.0)) {
            return BitsetStatus::BadBitVal;
        }
    }

    const CoalescedBroadcast3 cb = coalesce_broadcast3_nd(dims_a, dims_bit, dims_val, out_dims);
    if (cb.ndim == 0) {
        bitset_inner_1d(a, usize{0}, bit, usize{0}, val, usize{0}, out, usize{1});
        return BitsetStatus::Ok;
    }

    const usize n0 = cb.dim[0];
    const usize sa0 = cb.stride_a[0];
    const usize sb0 = cb.stride_b[0];
    const usize sc0 = cb.stride_c[0];

    if (cb.ndim == 1) {
        detail::parallel_run(n0, detail::kCheapThreshold,
            [=](usize s, usize e) noexcept {
                bitset_inner_1d(a + s * sa0, sa0, bit + s * sb0, sb0, val + s * sc0, sc0, out + s, e - s);
            },
            detail::kCheapMaxWorkers);
        return BitsetStatus::Ok;
    }

    if (cb.ndim == 2) {
        const usize n1 = cb.dim[1];
        const usize sa1 = cb.stride_a[1];
        const usize sb1 = cb.stride_b[1];
        const usize sc1 = cb.stride_c[1];
        const bool do_par = (total >= detail::kCheapThreshold) && (n1 >= usize{2});
        const usize thresh = do_par ? usize{2} : Limits<usize>::kMax;
        const u32 workers = do_par ? detail::kCheapMaxWorkers : u32{1};
        detail::parallel_run(n1, thresh,
            [=](usize c0, usize c1) noexcept {
                for (usize c = c0; c < c1; ++c) {
                    bitset_inner_1d(a + c * sa1, sa0, bit + c * sb1, sb0, val + c * sc1, sc0,
                                    out + c * n0, n0);
                }
            },
            workers);
        return BitsetStatus::Ok;
    }

    usize outer_count = usize{1};
    for (i32 k = 1; k < cb.ndim; ++k) outer_count *= cb.dim[k];

    const bool do_par = (total >= detail::kCheapThreshold) && (outer_count >= usize{2});
    const usize thresh = do_par ? usize{2} : Limits<usize>::kMax;
    const u32 workers = do_par ? detail::kCheapMaxWorkers : u32{1};
    detail::parallel_run(outer_count, thresh,
        [=](usize u0, usize u1) noexcept {
            usize coords[kMaxBroadcastRank]{};
            usize rem = u0;
            usize a_off = 0u;
            usize b_off = 0u;
            usize c_off = 0u;
            for (i32 k = 1; k < cb.ndim; ++k) {
                const usize idx = rem % cb.dim[k];
                rem /= cb.dim[k];
                coords[k] = idx;
                a_off += idx * cb.stride_a[k];
                b_off += idx * cb.stride_b[k];
                c_off += idx * cb.stride_c[k];
            }
            for (usize u = u0; u < u1; ++u) {
                bitset_inner_1d(a + a_off, sa0, bit + b_off, sb0, val + c_off, sc0, out + u * n0, n0);
                for (i32 k = 1; k < cb.ndim; ++k) {
                    ++coords[k];
                    a_off += cb.stride_a[k];
                    b_off += cb.stride_b[k];
                    c_off += cb.stride_c[k];
                    if (coords[k] < cb.dim[k]) break;
                    a_off -= coords[k] * cb.stride_a[k];
                    b_off -= coords[k] * cb.stride_b[k];
                    c_off -= coords[k] * cb.stride_c[k];
                    coords[k] = 0u;
                }
            }
        },
        workers);
    return BitsetStatus::Ok;
}

#define KEEL_VMATH_BITWISE_INST_FOR(IntT)                                                                 \
    template BitwiseCheckStatus try_double_to_int_checked<IntT>(                                          \
        const f64*, IntT*, usize) noexcept;                                                               \
    template void bit_binary_nd<IntT>(                                                                    \
        BitwiseBinaryOp, const IntT*, ArrayRef<usize>, const IntT*, ArrayRef<usize>,                      \
        IntT*, ArrayRef<usize>) noexcept;                                                                 \
    template void bit_not_n<IntT>(const IntT*, IntT*, usize) noexcept;                                    \
    template void bit_cmp_width_n<IntT>(const IntT*, IntT*, usize, i32) noexcept;                         \
    template bool bitshift_broadcast_nd<IntT>(                                                            \
        const IntT*, ArrayRef<usize>, const f64*, ArrayRef<usize>, IntT*, ArrayRef<usize>) noexcept;      \
    template bool bitget_broadcast_nd<IntT>(                                                              \
        const IntT*, ArrayRef<usize>, const f64*, ArrayRef<usize>, IntT*, ArrayRef<usize>) noexcept;      \
    template BitsetStatus bitset_broadcast_nd<IntT>(                                                      \
        const IntT*, ArrayRef<usize>, const f64*, ArrayRef<usize>, const f64*, ArrayRef<usize>,           \
        IntT*, ArrayRef<usize>) noexcept;

KEEL_VMATH_BITWISE_INST_FOR(i8)
KEEL_VMATH_BITWISE_INST_FOR(i16)
KEEL_VMATH_BITWISE_INST_FOR(i32)
KEEL_VMATH_BITWISE_INST_FOR(i64)
KEEL_VMATH_BITWISE_INST_FOR(u8)
KEEL_VMATH_BITWISE_INST_FOR(u16)
KEEL_VMATH_BITWISE_INST_FOR(u32)
KEEL_VMATH_BITWISE_INST_FOR(u64)

#undef KEEL_VMATH_BITWISE_INST_FOR

} // namespace keel::vmath
