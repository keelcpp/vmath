#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/bits.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/radix_sort.h"
#include "keel/vmath.h"
#include "vmath_internal.h"

namespace keel::vmath {

namespace {

template <ComplexScalar C>
[[nodiscard]] inline bool is_nan_cx(C z) noexcept {
    return keel::is_nan(z.re) || keel::is_nan(z.im);
}

template <ComplexScalar C>
[[nodiscard]] inline bool complex_mag_angle_less(C a, C b) noexcept {
    using R = RealOf<C>;
    const R ma = a.re * a.re + a.im * a.im;
    const R mb = b.re * b.re + b.im * b.im;
    if (ma != mb) return ma < mb;
    return keel::atan2(a.im, a.re) < keel::atan2(b.im, b.re);
}

template <ComplexScalar C>
[[nodiscard]] inline bool complex_minmax_better(C v, C best, bool is_max, bool use_real) noexcept {
    if (use_real) {
        if (v.re != best.re) return is_max ? (v.re > best.re) : (v.re < best.re);
        return is_max ? (v.im > best.im) : (v.im < best.im);
    }
    return is_max ? complex_mag_angle_less(best, v)
                  : complex_mag_angle_less(v, best);
}

template <ComplexScalar C>
[[nodiscard]] inline bool complex_cum_better(C v, C best, bool is_max) noexcept {
    using R = RealOf<C>;
    const R av = keel::abs(v);
    const R ab = keel::abs(best);
    if (av != ab) return is_max ? (av > ab) : (av < ab);
    const R gv = keel::arg(v);
    const R gb = keel::arg(best);
    return is_max ? (gv > gb) : (gv < gb);
}

[[nodiscard]] inline RadixNanOrder to_radix_nan_order(SortNanPlacement nan_place) noexcept {
    switch (nan_place) {
        case SortNanPlacement::Auto: return RadixNanOrder::Auto;
        case SortNanPlacement::First: return RadixNanOrder::First;
        case SortNanPlacement::Last: return RadixNanOrder::Last;
    }
    return RadixNanOrder::Auto;
}

template <typename T>
[[nodiscard]] inline constexpr T quiet_nan_for() noexcept {
    if constexpr (IsSame<T, f32>) {
        return kNaNF;
    } else if constexpr (IsSame<T, f64>) {
        return kNaN;
    } else {
        return T{};
    }
}

template <typename T>
[[nodiscard]] inline constexpr bool elem_is_nan(T v) noexcept {
    if constexpr (IsFloatingPoint<T>) {
        return keel::is_nan(v);
    } else {
        keel::unused(v);
        return false;
    }
}

template <typename T>
[[nodiscard]] inline bool minmax_better(T v, T best, bool is_max,
                                        MinMaxCompareMode cmp_mode = MinMaxCompareMode::Auto) noexcept {
    if (cmp_mode == MinMaxCompareMode::Abs) {
        if constexpr (IsFloatingPoint<T>) {
            const T av = keel::abs(v);
            const T ab = keel::abs(best);
            if (av != ab) return is_max ? (av > ab) : (av < ab);
            return is_max ? (v > best) : (v < best);
        } else if constexpr (IsSigned<T>) {
            const auto av = keel::unsigned_abs(v);
            const auto ab = keel::unsigned_abs(best);
            if (av != ab) return is_max ? (av > ab) : (av < ab);
            return is_max ? (v > best) : (v < best);
        }
    }
    return is_max ? (v > best) : (v < best);
}

template <typename T>
void scan_minmax_slice(const T* col, usize n, bool is_max, bool omit_nan,
                       MinMaxCompareMode cmp_mode, T& out_val, f64& out_idx_1based) noexcept {
    if (!omit_nan || !IsFloatingPoint<T>) {
        T best = col[0];
        if (elem_is_nan(best)) {
            out_val = best;
            out_idx_1based = 1.0;
            return;
        }
        usize bi = 0u;
        for (usize k = 1u; k < n; ++k) {
            const T v = col[k];
            if (elem_is_nan(v)) {
                best = v;
                bi = k;
                break;
            }
            if (minmax_better(v, best, is_max, cmp_mode)) {
                best = v;
                bi = k;
            }
        }
        out_val = best;
        out_idx_1based = keel::index_0_to_1_f64(bi);
        return;
    }

    usize first_valid = Limits<usize>::kMax;
    T best{};
    for (usize k = 0u; k < n; ++k) {
        const T v = col[k];
        if (elem_is_nan(v)) continue;
        if (first_valid == Limits<usize>::kMax || minmax_better(v, best, is_max, cmp_mode)) {
            best = v;
            first_valid = k;
        }
    }
    if (first_valid == Limits<usize>::kMax) {
        out_val = quiet_nan_for<T>();
        out_idx_1based = 1.0;
    } else {
        out_val = best;
        out_idx_1based = keel::index_0_to_1_f64(first_valid);
    }
}

template <ComplexScalar C>
void scan_minmax_complex_strided(const C* src, usize base_off, usize stride, usize n,
                                 bool is_max, bool omit_nan, bool all_real,
                                 C& out_val, f64& out_idx_1based) noexcept {
    using R = RealOf<C>;
    if (!omit_nan) {
        C best = src[base_off];
        usize bi = 0u;
        for (usize k = 1u; k < n; ++k) {
            const C v = src[base_off + k * stride];
            if (complex_minmax_better(v, best, is_max, all_real)) {
                best = v;
                bi = k;
            }
        }
        out_val = best;
        out_idx_1based = keel::index_0_to_1_f64(bi);
        return;
    }

    usize first_valid = Limits<usize>::kMax;
    C best{};
    for (usize k = 0u; k < n; ++k) {
        const C v = src[base_off + k * stride];
        if (is_nan_cx(v)) continue;
        if (first_valid == Limits<usize>::kMax || complex_minmax_better(v, best, is_max, all_real)) {
            best = v;
            first_valid = k;
        }
    }
    if (first_valid == Limits<usize>::kMax) {
        out_val = C(Limits<R>::quiet_nan(), as<R>(0));
        out_idx_1based = 1.0;
    } else {
        out_val = best;
        out_idx_1based = keel::index_0_to_1_f64(first_valid);
    }
}

template <RealScalar T>
void cumscan_1d_real(CumScanOp op, const T* s, usize n, bool reverse, bool omit_nan, T* d) noexcept {
    if (n == 0u) return;
    if (!reverse && !omit_nan) {
        if (op == CumScanOp::Sum) {
            keel::vmath::cumsum<T>(s, d, n);
            return;
        }
        if (op == CumScanOp::Prod) {
            keel::vmath::cumprod<T>(s, d, n);
            return;
        }
    }
    if (!reverse && omit_nan) {
        if (op == CumScanOp::Min) {
            keel::vmath::cummin_nan<T>(s, d, n);
            return;
        }
        if (op == CumScanOp::Max) {
            keel::vmath::cummax_nan<T>(s, d, n);
            return;
        }
    }

    if (op == CumScanOp::Sum) {
        T acc = as<T>(0);
        for (usize k = 0u; k < n; ++k) {
            const usize idx = reverse ? (n - 1u - k) : k;
            const T v = s[idx];
            if (!omit_nan || !keel::is_nan(v)) acc += v;
            d[idx] = acc;
        }
        return;
    }
    if (op == CumScanOp::Prod) {
        T acc = as<T>(1);
        for (usize k = 0u; k < n; ++k) {
            const usize idx = reverse ? (n - 1u - k) : k;
            const T v = s[idx];
            if (!omit_nan || !keel::is_nan(v)) acc *= v;
            d[idx] = acc;
        }
        return;
    }

    const bool is_max = (op == CumScanOp::Max);
    if (omit_nan) {
        bool has_valid = false;
        T acc = quiet_nan_for<T>();
        for (usize k = 0u; k < n; ++k) {
            const usize idx = reverse ? (n - 1u - k) : k;
            const T v = s[idx];
            if (!keel::is_nan(v)) {
                if (!has_valid) {
                    acc = v;
                    has_valid = true;
                } else if (is_max ? (v > acc) : (v < acc)) {
                    acc = v;
                }
            }
            d[idx] = acc;
        }
        return;
    }

    const usize first_idx = reverse ? (n - 1u) : 0u;
    T acc = s[first_idx];
    d[first_idx] = acc;
    for (usize k = 1u; k < n; ++k) {
        const usize idx = reverse ? (n - 1u - k) : k;
        const T v = s[idx];
        if (!keel::is_nan(acc)) {
            if (keel::is_nan(v)) {
                acc = v;
            } else if (is_max ? (v > acc) : (v < acc)) {
                acc = v;
            }
        }
        d[idx] = acc;
    }
}

template <ComplexScalar C>
void cumscan_1d_cx(CumScanOp op, const C* s, usize n, bool reverse, bool omit_nan, C* d) noexcept {
    using R = RealOf<C>;
    if (n == 0u) return;
    if (op == CumScanOp::Sum) {
        C acc(as<R>(0), as<R>(0));
        for (usize k = 0u; k < n; ++k) {
            const usize idx = reverse ? (n - 1u - k) : k;
            const C v = s[idx];
            if (!omit_nan || !is_nan_cx(v)) acc += v;
            d[idx] = acc;
        }
        return;
    }
    if (op == CumScanOp::Prod) {
        C acc(as<R>(1), as<R>(0));
        for (usize k = 0u; k < n; ++k) {
            const usize idx = reverse ? (n - 1u - k) : k;
            const C v = s[idx];
            if (!omit_nan || !is_nan_cx(v)) acc *= v;
            d[idx] = acc;
        }
        return;
    }

    const bool is_max = (op == CumScanOp::Max);
    const usize first_idx = reverse ? (n - 1u) : 0u;
    C acc = s[first_idx];
    d[first_idx] = acc;
    for (usize k = 1u; k < n; ++k) {
        const usize idx = reverse ? (n - 1u - k) : k;
        const C v = s[idx];
        if (omit_nan) {
            if (!is_nan_cx(v)) {
                if (is_nan_cx(acc) || complex_cum_better(v, acc, is_max)) acc = v;
            }
        } else {
            if (!is_nan_cx(acc)) {
                if (is_nan_cx(v) || complex_cum_better(v, acc, is_max)) acc = v;
            }
        }
        d[idx] = acc;
    }
}

template <typename IdxT>
void sort_with_indices_1d_impl(const f64* src, usize n, bool descend, RadixNanOrder nan_ord,
                               f64* dst_val, f64* dst_idx_1based, u32 max_workers) noexcept {
    ArenaTemp scratch = keel::get_scratch();
    MutArrayRef<IdxT> perm = scratch.alloc_slice<IdxT>(n, kCacheLineSize);
    IdxT* perm_ptr = perm.data();
    const usize par_thresh = (max_workers == 1u) ? Limits<usize>::kMax : usize{65536};
    detail::parallel_run(n, par_thresh,
        [=](usize s, usize e) noexcept {
            keel::copy_n(src + s, e - s, dst_val + s);
            for (usize k = s; k < e; ++k) perm_ptr[k] = as<IdxT>(k);
        },
        max_workers);
    keel::radix_sort_by_key(dst_val, perm_ptr, n, descend, nan_ord);
    if (dst_idx_1based != nullptr) {
        detail::parallel_run(n, par_thresh,
            [=](usize s, usize e) noexcept {
                keel::vmath::indices_0_to_1_f64(perm_ptr + s, dst_idx_1based + s, e - s);
            },
            max_workers);
    }
}

template <typename IdxT>
void sort_with_indices_bno_tile_impl(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                                     bool descend, RadixNanOrder nan_ord,
                                     f64* dst_val, f64* dst_idx_1based, u32 max_workers) noexcept {
    constexpr usize kTileB = 32u;
    constexpr usize kTileK = 32u;
    const usize n_b_tiles = (b_inner + kTileB - 1u) / kTileB;
    const usize n_tasks = o_outer * n_b_tiles;
    const usize total_bytes = b_inner * n_slice * o_outer * sizeof(f64);
    const usize thresh = (total_bytes >= 256u * 1024u && n_tasks >= 2u && max_workers != 1u)
                             ? usize{2}
                             : (n_tasks + 1u);

    detail::parallel_run(n_tasks, thresh,
        [=](usize t0, usize t1) noexcept {
            ArenaTemp scratch = keel::get_scratch();
            const usize tile_cap = keel::min(b_inner, kTileB) * n_slice;
            MutArrayRef<f64> val_buf = scratch.alloc_slice<f64>(tile_cap, kCacheLineSize);
            MutArrayRef<IdxT> perm_buf = scratch.alloc_slice<IdxT>(tile_cap, kCacheLineSize);
            MutArrayRef<f64> idx_buf = scratch.alloc_slice<f64>(n_slice, kCacheLineSize);
            f64* v_ptr = val_buf.data();
            IdxT* p_ptr = perm_buf.data();
            f64* i_ptr = idx_buf.data();

            for (usize t = t0; t < t1; ++t) {
                const usize o = t / n_b_tiles;
                const usize bt = t % n_b_tiles;
                const usize b0 = bt * kTileB;
                const usize b_len = keel::min(kTileB, b_inner - b0);
                const usize o_base = o * n_slice * b_inner + b0;

                for (usize k0 = 0u; k0 < n_slice; k0 += kTileK) {
                    const usize k_len = keel::min(kTileK, n_slice - k0);
                    for (usize dk = 0u; dk < k_len; ++dk) {
                        const usize k = k0 + dk;
                        const f64* row = src + o_base + k * b_inner;
                        for (usize db = 0u; db < b_len; ++db) {
                            v_ptr[db * n_slice + k] = row[db];
                            p_ptr[db * n_slice + k] = as<IdxT>(k);
                        }
                    }
                }

                for (usize db = 0u; db < b_len; ++db) {
                    f64* sv = v_ptr + db * n_slice;
                    IdxT* sp = p_ptr + db * n_slice;
                    keel::radix_sort_by_key(sv, sp, n_slice, descend, nan_ord);
                    if (dst_idx_1based != nullptr) {
                        keel::vmath::indices_0_to_1_f64(sp, i_ptr, n_slice);
                        f64* idx_dst_base = dst_idx_1based + o_base + db;
                        for (usize k = 0u; k < n_slice; ++k) {
                            idx_dst_base[k * b_inner] = i_ptr[k];
                        }
                    }
                }

                for (usize k0 = 0u; k0 < n_slice; k0 += kTileK) {
                    const usize k_len = keel::min(kTileK, n_slice - k0);
                    for (usize dk = 0u; dk < k_len; ++dk) {
                        const usize k = k0 + dk;
                        f64* row = dst_val + o_base + k * b_inner;
                        for (usize db = 0u; db < b_len; ++db) {
                            row[db] = v_ptr[db * n_slice + k];
                        }
                    }
                }
            }
        },
        max_workers);
}

} // namespace

// ============================================================================
// 2. Sum & Mean Reductions
// ============================================================================

f64 sum_f32_as_f64(const f32* p, usize n) noexcept {
    return sum_f32_as_f64(p, n, false);
}

f64 sum_f32_as_f64(const f32* p, usize n, bool omit_nan) noexcept {
    if (n == 0u || p == nullptr) return 0.0;
    f64 a0 = 0.0;
    f64 a1 = 0.0;
    f64 a2 = 0.0;
    f64 a3 = 0.0;
    usize i = 0u;
    if (!omit_nan) {
        for (; i + 4u <= n; i += 4u) {
            a0 += as<f64>(p[i + 0u]);
            a1 += as<f64>(p[i + 1u]);
            a2 += as<f64>(p[i + 2u]);
            a3 += as<f64>(p[i + 3u]);
        }
        f64 acc = (a0 + a1) + (a2 + a3);
        for (; i < n; ++i) {
            acc += as<f64>(p[i]);
        }
        return acc;
    }
    for (; i + 4u <= n; i += 4u) {
        const f32 x0 = p[i + 0u];
        const f32 x1 = p[i + 1u];
        const f32 x2 = p[i + 2u];
        const f32 x3 = p[i + 3u];
        a0 += keel::is_nan(x0) ? 0.0 : as<f64>(x0);
        a1 += keel::is_nan(x1) ? 0.0 : as<f64>(x1);
        a2 += keel::is_nan(x2) ? 0.0 : as<f64>(x2);
        a3 += keel::is_nan(x3) ? 0.0 : as<f64>(x3);
    }
    f64 acc = (a0 + a1) + (a2 + a3);
    for (; i < n; ++i) {
        if (!keel::is_nan(p[i])) acc += as<f64>(p[i]);
    }
    return acc;
}

f64 sum_f64_parallel(const f64* p, usize n, u32 max_workers) noexcept {
    if (n == 0u || p == nullptr) return 0.0;
#if defined(KEEL_VMATH_WITH_THREADS)
    if (n >= 262144u && max_workers != 1u) {
        constexpr usize kChunk = 65536u;
        const usize n_chunks = (n + kChunk - 1u) / kChunk;
        ArenaTemp scratch = keel::get_scratch();
        MutArrayRef<f64> partials = scratch.alloc_slice<f64>(n_chunks, kCacheLineSize);
        f64* p_out = partials.data();
        keel::parallel_for(n_chunks, usize{2},
            [=](usize c0, usize c1) noexcept {
                for (usize c = c0; c < c1; ++c) {
                    const usize s = c * kChunk;
                    const usize len = keel::min(kChunk, n - s);
                    p_out[c] = keel::vmath::sum<f64>(p + s, len);
                }
            },
            max_workers);
        f64 total = 0.0;
        for (usize c = 0u; c < n_chunks; ++c) {
            total += p_out[c];
        }
        return total;
    }
#else
    keel::unused(max_workers);
#endif
    return keel::vmath::sum<f64>(p, n);
}

f64 sum_f32_as_f64_parallel(const f32* p, usize n, bool omit_nan, u32 max_workers) noexcept {
    if (n == 0u || p == nullptr) return 0.0;
#if defined(KEEL_VMATH_WITH_THREADS)
    if (n >= 262144u && max_workers != 1u) {
        constexpr usize kChunk = 65536u;
        const usize n_chunks = (n + kChunk - 1u) / kChunk;
        ArenaTemp scratch = keel::get_scratch();
        MutArrayRef<f64> partials = scratch.alloc_slice<f64>(n_chunks, kCacheLineSize);
        f64* p_out = partials.data();
        keel::parallel_for(n_chunks, usize{2},
            [=](usize c0, usize c1) noexcept {
                for (usize c = c0; c < c1; ++c) {
                    const usize s = c * kChunk;
                    const usize len = keel::min(kChunk, n - s);
                    p_out[c] = sum_f32_as_f64(p + s, len, omit_nan);
                }
            },
            max_workers);
        f64 total = 0.0;
        for (usize c = 0u; c < n_chunks; ++c) {
            total += p_out[c];
        }
        return total;
    }
#else
    keel::unused(max_workers);
#endif
    return sum_f32_as_f64(p, n, omit_nan);
}

SumCount64 nan_sum_count_f64_parallel(const f64* p, usize n, u32 max_workers) noexcept {
    if (n == 0u || p == nullptr) return SumCount64{0.0, 0u};
#if defined(KEEL_VMATH_WITH_THREADS)
    if (n >= 262144u && max_workers != 1u) {
        constexpr usize kChunk = 65536u;
        const usize n_chunks = (n + kChunk - 1u) / kChunk;
        ArenaTemp scratch = keel::get_scratch();
        MutArrayRef<f64> p_sums = scratch.alloc_slice<f64>(n_chunks, kCacheLineSize);
        MutArrayRef<usize> p_cnts = scratch.alloc_slice<usize>(n_chunks, kCacheLineSize);
        f64* ps = p_sums.data();
        usize* pc = p_cnts.data();
        keel::parallel_for(n_chunks, usize{2},
            [=](usize c0, usize c1) noexcept {
                for (usize c = c0; c < c1; ++c) {
                    const usize s = c * kChunk;
                    const usize len = keel::min(kChunk, n - s);
                    const NanSumCount<f64> sc = keel::vmath::nan_sum_count<f64>(p + s, len);
                    ps[c] = sc.sum;
                    pc[c] = sc.count;
                }
            },
            max_workers);
        SumCount64 total{0.0, 0u};
        for (usize c = 0u; c < n_chunks; ++c) {
            total.sum += ps[c];
            total.count += pc[c];
        }
        return total;
    }
#else
    keel::unused(max_workers);
#endif
    const NanSumCount<f64> sc = keel::vmath::nan_sum_count<f64>(p, n);
    return SumCount64{sc.sum, sc.count};
}

SumCount64 nan_sum_count_f32_as_f64_parallel(const f32* p, usize n, u32 max_workers) noexcept {
    if (n == 0u || p == nullptr) return SumCount64{0.0, 0u};
    auto scan_chunk = [](const f32* cp, usize len) noexcept -> SumCount64 {
        f64 a0 = 0.0;
        f64 a1 = 0.0;
        usize c0 = 0u;
        usize c1 = 0u;
        usize i = 0u;
        for (; i + 1u < len; i += 2u) {
            const f32 x0 = cp[i + 0u];
            const f32 x1 = cp[i + 1u];
            if (!keel::is_nan(x0)) { a0 += as<f64>(x0); ++c0; }
            if (!keel::is_nan(x1)) { a1 += as<f64>(x1); ++c1; }
        }
        f64 acc = a0 + a1;
        usize cnt = c0 + c1;
        if (i < len && !keel::is_nan(cp[i])) {
            acc += as<f64>(cp[i]);
            ++cnt;
        }
        return SumCount64{acc, cnt};
    };
#if defined(KEEL_VMATH_WITH_THREADS)
    if (n >= 262144u && max_workers != 1u) {
        constexpr usize kChunk = 65536u;
        const usize n_chunks = (n + kChunk - 1u) / kChunk;
        ArenaTemp scratch = keel::get_scratch();
        MutArrayRef<f64> p_sums = scratch.alloc_slice<f64>(n_chunks, kCacheLineSize);
        MutArrayRef<usize> p_cnts = scratch.alloc_slice<usize>(n_chunks, kCacheLineSize);
        f64* ps = p_sums.data();
        usize* pc = p_cnts.data();
        keel::parallel_for(n_chunks, usize{2},
            [=](usize c0, usize c1) noexcept {
                for (usize c = c0; c < c1; ++c) {
                    const usize s = c * kChunk;
                    const usize len = keel::min(kChunk, n - s);
                    const SumCount64 sc = scan_chunk(p + s, len);
                    ps[c] = sc.sum;
                    pc[c] = sc.count;
                }
            },
            max_workers);
        SumCount64 total{0.0, 0u};
        for (usize c = 0u; c < n_chunks; ++c) {
            total.sum += ps[c];
            total.count += pc[c];
        }
        return total;
    }
#else
    keel::unused(max_workers);
#endif
    return scan_chunk(p, n);
}

template <typename SrcT>
void reduce_sum_mean_bno_inner_gt1(const SrcT* src, usize b_inner, usize n_slice, usize o_outer,
                                   bool is_mean, bool omit_nan, f64* dst, u32 max_workers) noexcept {
    const usize total = b_inner * n_slice * o_outer;
    const f64 denom = is_mean ? as<f64>(n_slice) : 1.0;

    constexpr usize kStrip = 128u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;
    const usize n_tasks = o_outer * n_strips;

#if defined(KEEL_VMATH_WITH_THREADS)
    if (total >= 262144u && n_tasks < 8u && n_slice >= 8192u && max_workers != 1u
        && b_inner <= 1024u && o_outer * b_inner <= 4096u) {
        const usize n_kchunks = keel::min<usize>(usize{64}, (n_slice + usize{4095}) / usize{4096});
        const usize b_stride = (b_inner + usize{7}) & ~usize{7};
        const usize total_chunks = o_outer * n_kchunks;
        ArenaTemp scratch = keel::get_scratch();
        MutArrayRef<f64> part_sum = scratch.alloc_slice<f64>(total_chunks * b_stride, kCacheLineSize);
        f64* ps = part_sum.data();
        usize* pc = nullptr;
        MutArrayRef<usize> part_cnt;
        if (omit_nan && is_mean) {
            part_cnt = scratch.alloc_slice<usize>(total_chunks * b_stride, kCacheLineSize);
            pc = part_cnt.data();
        }
        const usize chunk_len = (n_slice + n_kchunks - 1u) / n_kchunks;

        keel::parallel_for(total_chunks, usize{1},
            [=](usize t0, usize t1) noexcept {
                for (usize t = t0; t < t1; ++t) {
                    const usize o = t / n_kchunks;
                    const usize c = t % n_kchunks;
                    const usize k0 = c * chunk_len;
                    const usize k1 = keel::min(n_slice, k0 + chunk_len);
                    f64* __restrict p_dst = ps + t * b_stride;
                    keel::mem_zero(p_dst, b_inner * sizeof(f64));
                    usize* __restrict c_dst = pc ? (pc + t * b_stride) : nullptr;
                    if (c_dst) keel::mem_zero(c_dst, b_inner * sizeof(usize));

                    const SrcT* __restrict o_base = src + o * n_slice * b_inner;
                    if (!omit_nan) {
                        if (b_inner <= 16u) {
                            f64 a0[16] = {};
                            f64 a1[16] = {};
                            usize k = k0;
                            for (; k + 1u < k1; k += 2u) {
                                const SrcT* __restrict r0 = o_base + k * b_inner;
                                const SrcT* __restrict r1 = r0 + b_inner;
                                for (usize i = 0u; i < b_inner; ++i) {
                                    a0[i] += as<f64>(r0[i]);
                                    a1[i] += as<f64>(r1[i]);
                                }
                            }
                            for (; k < k1; ++k) {
                                const SrcT* __restrict r0 = o_base + k * b_inner;
                                for (usize i = 0u; i < b_inner; ++i) a0[i] += as<f64>(r0[i]);
                            }
                            for (usize i = 0u; i < b_inner; ++i) p_dst[i] = a0[i] + a1[i];
                        } else {
                            for (usize k = k0; k < k1; ++k) {
                                const SrcT* __restrict row = o_base + k * b_inner;
                                for (usize i = 0u; i < b_inner; ++i) p_dst[i] += as<f64>(row[i]);
                            }
                        }
                    } else {
                        for (usize k = k0; k < k1; ++k) {
                            const SrcT* __restrict row = o_base + k * b_inner;
                            for (usize i = 0u; i < b_inner; ++i) {
                                const SrcT v = row[i];
                                if (!keel::is_nan(v)) {
                                    p_dst[i] += as<f64>(v);
                                    if (c_dst) ++c_dst[i];
                                }
                            }
                        }
                    }
                }
            },
            max_workers);

        for (usize o = 0u; o < o_outer; ++o) {
            f64* __restrict out_ptr = dst + o * b_inner;
            if (!omit_nan || !is_mean) {
                for (usize i = 0u; i < b_inner; ++i) {
                    f64 sum = 0.0;
                    for (usize c = 0u; c < n_kchunks; ++c) {
                        sum += ps[(o * n_kchunks + c) * b_stride + i];
                    }
                    out_ptr[i] = is_mean ? (sum / denom) : sum;
                }
            } else {
                for (usize i = 0u; i < b_inner; ++i) {
                    f64 sum = 0.0;
                    usize cnt = 0u;
                    for (usize c = 0u; c < n_kchunks; ++c) {
                        const usize idx = (o * n_kchunks + c) * b_stride + i;
                        sum += ps[idx];
                        cnt += pc[idx];
                    }
                    out_ptr[i] = (cnt == 0u) ? kNaN : (sum / as<f64>(cnt));
                }
            }
        }
        return;
    }
#endif

    const usize thresh = (total >= 65536u && n_tasks >= 2u && max_workers != 1u)
                             ? usize{2}
                             : (n_tasks + 1u);
    detail::parallel_run(n_tasks, thresh,
        [=](usize t0, usize t1) noexcept {
            f64 acc_buf[kStrip];
            usize cnt_buf[kStrip];
            for (usize t = t0; t < t1; ++t) {
                const usize o = t / n_strips;
                const usize s = t % n_strips;
                const usize b0 = s * kStrip;
                const usize len = keel::min(kStrip, b_inner - b0);
                keel::mem_zero(acc_buf, len * sizeof(f64));
                const SrcT* o_base = src + o * n_slice * b_inner + b0;
                f64* out_ptr = dst + o * b_inner + b0;

                if (!omit_nan) {
                    for (usize k = 0u; k < n_slice; ++k) {
                        const SrcT* row = o_base + k * b_inner;
                        for (usize i = 0u; i < len; ++i) {
                            acc_buf[i] += as<f64>(row[i]);
                        }
                    }
                    if (is_mean) {
                        for (usize i = 0u; i < len; ++i) out_ptr[i] = acc_buf[i] / denom;
                    } else {
                        keel::copy_n(acc_buf, len, out_ptr);
                    }
                } else {
                    if (is_mean) keel::mem_zero(cnt_buf, len * sizeof(usize));
                    for (usize k = 0u; k < n_slice; ++k) {
                        const SrcT* row = o_base + k * b_inner;
                        for (usize i = 0u; i < len; ++i) {
                            const SrcT v = row[i];
                            if (!keel::is_nan(v)) {
                                acc_buf[i] += as<f64>(v);
                                if (is_mean) ++cnt_buf[i];
                            }
                        }
                    }
                    if (is_mean) {
                        for (usize i = 0u; i < len; ++i) {
                            out_ptr[i] = (cnt_buf[i] == 0u) ? kNaN : (acc_buf[i] / as<f64>(cnt_buf[i]));
                        }
                    } else {
                        keel::copy_n(acc_buf, len, out_ptr);
                    }
                }
            }
        },
        max_workers);
}

void reduce_sum_mean_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                             bool is_mean, bool omit_nan, f64* dst, u32 max_workers) noexcept {
    if (b_inner == 0u || o_outer == 0u || dst == nullptr) return;
    if (n_slice == 0u) {
        keel::fill_n(dst, b_inner * o_outer, is_mean ? kNaN : 0.0);
        return;
    }
    if (src == nullptr) return;

    const usize total = b_inner * n_slice * o_outer;
    const f64 denom = is_mean ? as<f64>(n_slice) : 1.0;

    if (b_inner == 1u) {
        const usize thresh = (total >= 65536u && o_outer >= 2u && max_workers != 1u)
                                 ? usize{2}
                                 : (o_outer + 1u);
        detail::parallel_run(o_outer, thresh,
            [=](usize o0, usize o1) noexcept {
                for (usize o = o0; o < o1; ++o) {
                    const f64* col = src + o * n_slice;
                    if (omit_nan) {
                        if (is_mean) {
                            const NanSumCount<f64> sc = keel::vmath::nan_sum_count<f64>(col, n_slice);
                            dst[o] = (sc.count == 0u) ? kNaN : (sc.sum / as<f64>(sc.count));
                        } else {
                            dst[o] = keel::vmath::nan_sum<f64>(col, n_slice);
                        }
                    } else if (!is_mean && n_slice == 2u) {
                        dst[o] = col[0] + col[1];
                    } else if (!is_mean && n_slice == 3u) {
                        dst[o] = (col[0] + col[1]) + col[2];
                    } else if (n_slice >= 64u) {
                        const f64 s = keel::vmath::sum<f64>(col, n_slice);
                        dst[o] = is_mean ? (s / denom) : s;
                    } else {
                        f64 acc = 0.0;
                        for (usize i = 0u; i < n_slice; ++i) acc += col[i];
                        dst[o] = is_mean ? (acc / denom) : acc;
                    }
                }
            },
            max_workers);
        return;
    }

    reduce_sum_mean_bno_inner_gt1<f64>(src, b_inner, n_slice, o_outer, is_mean, omit_nan, dst, max_workers);
}

void reduce_sum_mean_bno_f32_to_f64(const f32* src, usize b_inner, usize n_slice, usize o_outer,
                                    bool is_mean, bool omit_nan, f64* dst, u32 max_workers) noexcept {
    if (b_inner == 0u || o_outer == 0u || dst == nullptr) return;
    if (n_slice == 0u) {
        keel::fill_n(dst, b_inner * o_outer, is_mean ? kNaN : 0.0);
        return;
    }
    if (src == nullptr) return;

    const usize total = b_inner * n_slice * o_outer;
    const f64 denom = is_mean ? as<f64>(n_slice) : 1.0;

    if (b_inner == 1u) {
        const usize thresh = (total >= 65536u && o_outer >= 2u && max_workers != 1u)
                                 ? usize{2}
                                 : (o_outer + 1u);
        detail::parallel_run(o_outer, thresh,
            [=](usize o0, usize o1) noexcept {
                for (usize o = o0; o < o1; ++o) {
                    const f32* col = src + o * n_slice;
                    if (!omit_nan) {
                        const f64 s = sum_f32_as_f64(col, n_slice, false);
                        dst[o] = is_mean ? (s / denom) : s;
                    } else if (!is_mean) {
                        dst[o] = sum_f32_as_f64(col, n_slice, true);
                    } else {
                        f64 acc = 0.0;
                        usize cnt = 0u;
                        for (usize i = 0u; i < n_slice; ++i) {
                            const f32 v = col[i];
                            if (!keel::is_nan(v)) {
                                acc += as<f64>(v);
                                ++cnt;
                            }
                        }
                        dst[o] = (cnt == 0u) ? kNaN : (acc / as<f64>(cnt));
                    }
                }
            },
            max_workers);
        return;
    }

    reduce_sum_mean_bno_inner_gt1<f32>(src, b_inner, n_slice, o_outer, is_mean, omit_nan, dst, max_workers);
}

void reduce_sum_mean_bno_u8_to_f64(const u8* src, usize b_inner, usize n_slice, usize o_outer,
                                   bool is_mean, f64* dst, u32 max_workers) noexcept {
    if (b_inner == 0u || o_outer == 0u || dst == nullptr) return;
    if (n_slice == 0u) {
        keel::fill_n(dst, b_inner * o_outer, is_mean ? kNaN : 0.0);
        return;
    }
    if (src == nullptr) return;

    const usize total = b_inner * n_slice * o_outer;
    const f64 denom = is_mean ? as<f64>(n_slice) : 1.0;

    if (b_inner == 1u) {
        const usize thresh = (total >= 65536u && o_outer >= 2u && max_workers != 1u)
                                 ? usize{2}
                                 : (o_outer + 1u);
        detail::parallel_run(o_outer, thresh,
            [=](usize o0, usize o1) noexcept {
                for (usize o = o0; o < o1; ++o) {
                    const u8* col = src + o * n_slice;
                    usize cnt = 0u;
                    for (usize i = 0u; i < n_slice; ++i) {
                        cnt += as<usize>(col[i] != 0u);
                    }
                    const f64 val = as<f64>(cnt);
                    dst[o] = is_mean ? (val / denom) : val;
                }
            },
            max_workers);
        return;
    }

    constexpr usize kStrip = 256u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;
    const usize n_tasks = o_outer * n_strips;
    const usize thresh = (total >= 65536u && n_tasks >= 2u && max_workers != 1u)
                             ? usize{2}
                             : (n_tasks + 1u);
    detail::parallel_run(n_tasks, thresh,
        [=](usize t0, usize t1) noexcept {
            usize counts[kStrip];
            for (usize t = t0; t < t1; ++t) {
                const usize o = t / n_strips;
                const usize s = t % n_strips;
                const usize b0 = s * kStrip;
                const usize len = keel::min(kStrip, b_inner - b0);
                keel::mem_zero(counts, len * sizeof(usize));
                const u8* o_base = src + o * n_slice * b_inner + b0;
                for (usize k = 0u; k < n_slice; ++k) {
                    const u8* row = o_base + k * b_inner;
                    for (usize i = 0u; i < len; ++i) {
                        counts[i] += as<usize>(row[i] != 0u);
                    }
                }
                f64* out_ptr = dst + o * b_inner + b0;
                if (is_mean) {
                    for (usize i = 0u; i < len; ++i) out_ptr[i] = as<f64>(counts[i]) / denom;
                } else {
                    for (usize i = 0u; i < len; ++i) out_ptr[i] = as<f64>(counts[i]);
                }
            }
        },
        max_workers);
}

// ============================================================================
// 3. Min / Max Reductions with 1-Based Indices
// ============================================================================

template <typename T>
void reduce_minmax_1d(const T* src, usize n, bool is_max, bool omit_nan,
                      T& out_val, f64& out_idx_1based, u32 max_workers,
                      MinMaxCompareMode cmp_mode) noexcept {
    if (n == 0u || src == nullptr) {
        out_val = quiet_nan_for<T>();
        out_idx_1based = 1.0;
        return;
    }

    const bool use_omit = omit_nan && IsFloatingPoint<T>;

#if defined(KEEL_VMATH_WITH_THREADS)
    if (n >= 65536u && max_workers != 1u) {
        constexpr usize kChunk = 65536u;
        const usize n_chunks = (n + kChunk - 1u) / kChunk;
        ArenaTemp scratch = keel::get_scratch();
        MutArrayRef<T> chunk_best = scratch.alloc_slice<T>(n_chunks, kCacheLineSize);
        MutArrayRef<usize> chunk_idx = scratch.alloc_slice<usize>(n_chunks, kCacheLineSize);
        T* cb_ptr = chunk_best.data();
        usize* ci_ptr = chunk_idx.data();

        if (!use_omit) {
            keel::parallel_for(n_chunks, usize{1},
                [=](usize c0, usize c1) noexcept {
                    for (usize c = c0; c < c1; ++c) {
                        const usize s = c * kChunk;
                        const usize e = keel::min(n, s + kChunk);
                        T b_val = src[s];
                        usize b_idx = s;
                        if (!elem_is_nan(b_val)) {
                            for (usize i = s + 1u; i < e; ++i) {
                                const T v = src[i];
                                if (elem_is_nan(v)) {
                                    b_val = v;
                                    b_idx = i;
                                    break;
                                }
                                if (minmax_better(v, b_val, is_max, cmp_mode)) {
                                    b_val = v;
                                    b_idx = i;
                                }
                            }
                        }
                        cb_ptr[c] = b_val;
                        ci_ptr[c] = b_idx;
                    }
                },
                max_workers);
            T best = cb_ptr[0];
            usize bi = ci_ptr[0];
            if (!elem_is_nan(best)) {
                for (usize c = 1u; c < n_chunks; ++c) {
                    if (elem_is_nan(cb_ptr[c])) {
                        best = cb_ptr[c];
                        bi = ci_ptr[c];
                        break;
                    }
                    if (minmax_better(cb_ptr[c], best, is_max, cmp_mode)) {
                        best = cb_ptr[c];
                        bi = ci_ptr[c];
                    }
                }
            }
            out_val = best;
            out_idx_1based = keel::index_0_to_1_f64(bi);
            return;
        }

        keel::parallel_for(n_chunks, usize{1},
            [=](usize c0, usize c1) noexcept {
                for (usize c = c0; c < c1; ++c) {
                    const usize s = c * kChunk;
                    const usize e = keel::min(n, s + kChunk);
                    usize fv = Limits<usize>::kMax;
                    T b_val{};
                    for (usize i = s; i < e; ++i) {
                        const T v = src[i];
                        if (elem_is_nan(v)) continue;
                        if (fv == Limits<usize>::kMax || minmax_better(v, b_val, is_max, cmp_mode)) {
                            b_val = v;
                            fv = i;
                        }
                    }
                    cb_ptr[c] = b_val;
                    ci_ptr[c] = fv;
                }
            },
            max_workers);
        usize first_valid = Limits<usize>::kMax;
        T best{};
        for (usize c = 0u; c < n_chunks; ++c) {
            const usize ci = ci_ptr[c];
            if (ci == Limits<usize>::kMax) continue;
            if (first_valid == Limits<usize>::kMax || minmax_better(cb_ptr[c], best, is_max, cmp_mode)) {
                best = cb_ptr[c];
                first_valid = ci;
            }
        }
        if (first_valid == Limits<usize>::kMax) {
            out_val = quiet_nan_for<T>();
            out_idx_1based = 1.0;
        } else {
            out_val = best;
            out_idx_1based = keel::index_0_to_1_f64(first_valid);
        }
        return;
    }
#else
    keel::unused(max_workers);
#endif

    scan_minmax_slice(src, n, is_max, use_omit, cmp_mode, out_val, out_idx_1based);
}

template <typename T>
void reduce_minmax_bno(const T* src, usize b_inner, usize n_slice, usize o_outer,
                       bool is_max, bool omit_nan, T* dst_val, f64* dst_idx_1based,
                       u32 max_workers, MinMaxCompareMode cmp_mode) noexcept {
    if (src == nullptr || dst_val == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) {
        return;
    }

    const bool use_omit = omit_nan && IsFloatingPoint<T>;
    if (b_inner == 1u && o_outer == 1u) {
        f64 idx_tmp = 1.0;
        reduce_minmax_1d<T>(src, n_slice, is_max, use_omit, dst_val[0], idx_tmp, max_workers, cmp_mode);
        if (dst_idx_1based != nullptr) dst_idx_1based[0] = idx_tmp;
        return;
    }

    const usize total = b_inner * n_slice * o_outer;
    if (b_inner == 1u) {
        const usize thresh = (total >= 65536u && o_outer >= 2u && max_workers != 1u)
                                 ? usize{2}
                                 : (o_outer + 1u);
        detail::parallel_run(o_outer, thresh,
            [=](usize o0, usize o1) noexcept {
                for (usize o = o0; o < o1; ++o) {
                    f64 idx_tmp = 1.0;
                    scan_minmax_slice(src + o * n_slice, n_slice, is_max, use_omit, cmp_mode,
                                      dst_val[o], idx_tmp);
                    if (dst_idx_1based != nullptr) dst_idx_1based[o] = idx_tmp;
                }
            },
            max_workers);
        return;
    }

    constexpr usize kStrip = 64u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;
    const usize n_tasks = o_outer * n_strips;
    const usize thresh = (total >= 65536u && n_tasks >= 2u && max_workers != 1u)
                             ? usize{2}
                             : (n_tasks + 1u);

    detail::parallel_run(n_tasks, thresh,
        [=](usize t0, usize t1) noexcept {
            T best_buf[kStrip];
            usize idx_buf[kStrip];
            for (usize t = t0; t < t1; ++t) {
                const usize o = t / n_strips;
                const usize s = t % n_strips;
                const usize b0 = s * kStrip;
                const usize len = keel::min(kStrip, b_inner - b0);
                const usize o_base = o * n_slice * b_inner + b0;
                const usize out_base = o * b_inner + b0;

                if (!use_omit) {
                    const T* r0 = src + o_base;
                    for (usize i = 0u; i < len; ++i) {
                        best_buf[i] = r0[i];
                        idx_buf[i] = 0u;
                    }
                    for (usize k = 1u; k < n_slice; ++k) {
                        const T* rk = src + o_base + k * b_inner;
                        for (usize i = 0u; i < len; ++i) {
                            if (elem_is_nan(best_buf[i])) continue;
                            const T v = rk[i];
                            if (elem_is_nan(v) || minmax_better(v, best_buf[i], is_max, cmp_mode)) {
                                best_buf[i] = v;
                                idx_buf[i] = k;
                            }
                        }
                    }
                    for (usize i = 0u; i < len; ++i) {
                        dst_val[out_base + i] = best_buf[i];
                        if (dst_idx_1based != nullptr) {
                            dst_idx_1based[out_base + i] = keel::index_0_to_1_f64(idx_buf[i]);
                        }
                    }
                } else {
                    for (usize i = 0u; i < len; ++i) {
                        best_buf[i] = T{};
                        idx_buf[i] = Limits<usize>::kMax;
                    }
                    for (usize k = 0u; k < n_slice; ++k) {
                        const T* rk = src + o_base + k * b_inner;
                        for (usize i = 0u; i < len; ++i) {
                            const T v = rk[i];
                            if (elem_is_nan(v)) continue;
                            if (idx_buf[i] == Limits<usize>::kMax ||
                                minmax_better(v, best_buf[i], is_max, cmp_mode)) {
                                best_buf[i] = v;
                                idx_buf[i] = k;
                            }
                        }
                    }
                    for (usize i = 0u; i < len; ++i) {
                        if (idx_buf[i] == Limits<usize>::kMax) {
                            dst_val[out_base + i] = quiet_nan_for<T>();
                            if (dst_idx_1based != nullptr) dst_idx_1based[out_base + i] = 1.0;
                        } else {
                            dst_val[out_base + i] = best_buf[i];
                            if (dst_idx_1based != nullptr) {
                                dst_idx_1based[out_base + i] = keel::index_0_to_1_f64(idx_buf[i]);
                            }
                        }
                    }
                }
            }
        },
        max_workers);
}

template <ComplexScalar C>
[[nodiscard]] inline bool resolve_complex_use_real(const C* src, usize total, bool omit_nan,
                                                   MinMaxCompareMode cmp_mode) noexcept {
    if (cmp_mode == MinMaxCompareMode::Real) return true;
    if (cmp_mode == MinMaxCompareMode::Abs) return false;
    using R = RealOf<C>;
    if (omit_nan) {
        for (usize i = 0u; i < total; ++i) {
            if (is_nan_cx(src[i])) continue;
            if (src[i].im != as<R>(0)) return false;
        }
        return true;
    }
    return keel::vmath::all_imag_zero<C>(src, total);
}

template <ComplexScalar C>
void reduce_minmax_complex_1d_impl(const C* src, usize n, bool is_max, bool omit_nan,
                                   C& out_val, f64& out_idx_1based,
                                   MinMaxCompareMode cmp_mode) noexcept {
    using R = RealOf<C>;
    if (n == 0u || src == nullptr) {
        out_val = C(Limits<R>::quiet_nan(), as<R>(0));
        out_idx_1based = 1.0;
        return;
    }

    const bool use_real = resolve_complex_use_real(src, n, omit_nan, cmp_mode);
    scan_minmax_complex_strided(src, 0u, 1u, n, is_max, omit_nan, use_real, out_val, out_idx_1based);
}

template <ComplexScalar C>
void reduce_minmax_complex_bno_impl(const C* src, usize b_inner, usize n_slice, usize o_outer,
                                    bool is_max, bool omit_nan, C* dst_val, f64* dst_idx_1based,
                                    MinMaxCompareMode cmp_mode) noexcept {
    if (src == nullptr || dst_val == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) {
        return;
    }

    const usize total = b_inner * n_slice * o_outer;
    const bool use_real = resolve_complex_use_real(src, total, omit_nan, cmp_mode);

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            f64 idx_tmp = 1.0;
            scan_minmax_complex_strided(src, o * n_slice, 1u, n_slice, is_max, omit_nan, use_real,
                                        dst_val[o], idx_tmp);
            if (dst_idx_1based != nullptr) dst_idx_1based[o] = idx_tmp;
        }
        return;
    }

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_src = o * n_slice * b_inner;
        const usize o_dst = o * b_inner;
        for (usize b = 0u; b < b_inner; ++b) {
            f64 idx_tmp = 1.0;
            scan_minmax_complex_strided(src, o_src + b, b_inner, n_slice, is_max, omit_nan, use_real,
                                        dst_val[o_dst + b], idx_tmp);
            if (dst_idx_1based != nullptr) dst_idx_1based[o_dst + b] = idx_tmp;
        }
    }
}

void reduce_minmax_complex_1d(const c32* src, usize n, bool is_max, bool omit_nan,
                              c32& out_val, f64& out_idx_1based, MinMaxCompareMode cmp_mode) noexcept {
    reduce_minmax_complex_1d_impl(src, n, is_max, omit_nan, out_val, out_idx_1based, cmp_mode);
}

void reduce_minmax_complex_1d(const c64* src, usize n, bool is_max, bool omit_nan,
                              c64& out_val, f64& out_idx_1based, MinMaxCompareMode cmp_mode) noexcept {
    reduce_minmax_complex_1d_impl(src, n, is_max, omit_nan, out_val, out_idx_1based, cmp_mode);
}

void reduce_minmax_complex_bno(const c32* src, usize b_inner, usize n_slice, usize o_outer,
                               bool is_max, bool omit_nan, c32* dst_val, f64* dst_idx_1based,
                               MinMaxCompareMode cmp_mode) noexcept {
    reduce_minmax_complex_bno_impl(src, b_inner, n_slice, o_outer, is_max, omit_nan,
                                   dst_val, dst_idx_1based, cmp_mode);
}

void reduce_minmax_complex_bno(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                               bool is_max, bool omit_nan, c64* dst_val, f64* dst_idx_1based,
                               MinMaxCompareMode cmp_mode) noexcept {
    reduce_minmax_complex_bno_impl(src, b_inner, n_slice, o_outer, is_max, omit_nan,
                                   dst_val, dst_idx_1based, cmp_mode);
}

template void reduce_minmax_1d<f64>(const f64*, usize, bool, bool, f64&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<f32>(const f32*, usize, bool, bool, f32&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<i8>(const i8*, usize, bool, bool, i8&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<i16>(const i16*, usize, bool, bool, i16&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<i32>(const i32*, usize, bool, bool, i32&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<i64>(const i64*, usize, bool, bool, i64&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<u8>(const u8*, usize, bool, bool, u8&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<u16>(const u16*, usize, bool, bool, u16&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<u32>(const u32*, usize, bool, bool, u32&, f64&, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_1d<u64>(const u64*, usize, bool, bool, u64&, f64&, u32, MinMaxCompareMode) noexcept;

template void reduce_minmax_bno<f64>(const f64*, usize, usize, usize, bool, bool, f64*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<f32>(const f32*, usize, usize, usize, bool, bool, f32*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<i8>(const i8*, usize, usize, usize, bool, bool, i8*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<i16>(const i16*, usize, usize, usize, bool, bool, i16*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<i32>(const i32*, usize, usize, usize, bool, bool, i32*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<i64>(const i64*, usize, usize, usize, bool, bool, i64*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<u8>(const u8*, usize, usize, usize, bool, bool, u8*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<u16>(const u16*, usize, usize, usize, bool, bool, u16*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<u32>(const u32*, usize, usize, usize, bool, bool, u32*, f64*, u32, MinMaxCompareMode) noexcept;
template void reduce_minmax_bno<u64>(const u64*, usize, usize, usize, bool, bool, u64*, f64*, u32, MinMaxCompareMode) noexcept;

// ============================================================================
// 4. Strided B x N x O Logical Any / All Reductions
// ============================================================================

void reduce_any_all_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                            bool is_any, u8* dst) noexcept {
    if (b_inner == 0u || o_outer == 0u || dst == nullptr) return;
    if (n_slice == 0u) {
        keel::fill_n(dst, b_inner * o_outer, is_any ? u8{0} : u8{1});
        return;
    }
    if (src == nullptr) return;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const f64* col = src + o * n_slice;
            dst[o] = is_any
                         ? (keel::vmath::any_nonzero<f64>(col, n_slice) ? u8{1} : u8{0})
                         : (keel::vmath::all_nonzero<f64>(col, n_slice) ? u8{1} : u8{0});
        }
        return;
    }

    constexpr usize kStrip = 64u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;
    const u8 init_val = is_any ? u8{0} : u8{1};
    const u8 done_val = is_any ? u8{1} : u8{0};

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_src = o * n_slice * b_inner;
        const usize o_dst = o * b_inner;
        for (usize s = 0u; s < n_strips; ++s) {
            const usize b0 = s * kStrip;
            const usize len = keel::min(kStrip, b_inner - b0);
            u8 acc[kStrip];
            for (usize i = 0u; i < len; ++i) acc[i] = init_val;
            usize rem = len;

            for (usize k = 0u; k < n_slice && rem > 0u; ++k) {
                const f64* row = src + o_src + k * b_inner + b0;
                for (usize i = 0u; i < len; ++i) {
                    if (acc[i] == done_val) continue;
                    const bool nz = !keel::is_nan(row[i]) && (row[i] != 0.0);
                    if (is_any ? nz : !nz) {
                        acc[i] = done_val;
                        --rem;
                    }
                }
            }
            keel::copy_n(acc, len, dst + o_dst + b0);
        }
    }
}

void reduce_any_all_bno_u8(const u8* src, usize b_inner, usize n_slice, usize o_outer,
                           bool is_any, u8* dst) noexcept {
    if (b_inner == 0u || o_outer == 0u || dst == nullptr) return;
    if (n_slice == 0u) {
        keel::fill_n(dst, b_inner * o_outer, is_any ? u8{0} : u8{1});
        return;
    }
    if (src == nullptr) return;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const u8* col = src + o * n_slice;
            dst[o] = is_any
                         ? (keel::vmath::any_nonzero<u8>(col, n_slice) ? u8{1} : u8{0})
                         : (keel::vmath::all_nonzero<u8>(col, n_slice) ? u8{1} : u8{0});
        }
        return;
    }

    constexpr usize kStrip = 64u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;
    const u8 init_val = is_any ? u8{0} : u8{1};
    const u8 done_val = is_any ? u8{1} : u8{0};

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_src = o * n_slice * b_inner;
        const usize o_dst = o * b_inner;
        for (usize s = 0u; s < n_strips; ++s) {
            const usize b0 = s * kStrip;
            const usize len = keel::min(kStrip, b_inner - b0);
            u8 acc[kStrip];
            for (usize i = 0u; i < len; ++i) acc[i] = init_val;
            usize rem = len;

            for (usize k = 0u; k < n_slice && rem > 0u; ++k) {
                const u8* row = src + o_src + k * b_inner + b0;
                for (usize i = 0u; i < len; ++i) {
                    if (acc[i] == done_val) continue;
                    const bool nz = (row[i] != 0u);
                    if (is_any ? nz : !nz) {
                        acc[i] = done_val;
                        --rem;
                    }
                }
            }
            keel::copy_n(acc, len, dst + o_dst + b0);
        }
    }
}

template <ComplexScalar C>
void reduce_any_all_bno_cx_impl(const C* src, usize b_inner, usize n_slice, usize o_outer,
                                bool is_any, u8* dst) noexcept {
    using R = RealOf<C>;
    if (b_inner == 0u || o_outer == 0u || dst == nullptr) return;
    if (n_slice == 0u) {
        keel::fill_n(dst, b_inner * o_outer, is_any ? u8{0} : u8{1});
        return;
    }
    if (src == nullptr) return;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const C* col = src + o * n_slice;
            u8 res = is_any ? u8{0} : u8{1};
            for (usize k = 0u; k < n_slice; ++k) {
                if (is_nan_cx(col[k])) continue;
                const bool nz = (col[k].re != as<R>(0)) || (col[k].im != as<R>(0));
                if (is_any) {
                    if (nz) {
                        res = u8{1};
                        break;
                    }
                } else {
                    if (!nz) {
                        res = u8{0};
                        break;
                    }
                }
            }
            dst[o] = res;
        }
        return;
    }

    constexpr usize kStrip = 64u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;
    const u8 init_val = is_any ? u8{0} : u8{1};
    const u8 done_val = is_any ? u8{1} : u8{0};

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_src = o * n_slice * b_inner;
        const usize o_dst = o * b_inner;
        for (usize s = 0u; s < n_strips; ++s) {
            const usize b0 = s * kStrip;
            const usize len = keel::min(kStrip, b_inner - b0);
            u8 acc[kStrip];
            for (usize i = 0u; i < len; ++i) acc[i] = init_val;
            usize rem = len;

            for (usize k = 0u; k < n_slice && rem > 0u; ++k) {
                const C* row = src + o_src + k * b_inner + b0;
                for (usize i = 0u; i < len; ++i) {
                    if (acc[i] == done_val) continue;
                    if (is_nan_cx(row[i])) continue;
                    const bool nz = (row[i].re != as<R>(0)) || (row[i].im != as<R>(0));
                    if (is_any ? nz : !nz) {
                        acc[i] = done_val;
                        --rem;
                    }
                }
            }
            keel::copy_n(acc, len, dst + o_dst + b0);
        }
    }
}

void reduce_any_all_bno_c32(const c32* src, usize b_inner, usize n_slice, usize o_outer,
                            bool is_any, u8* dst) noexcept {
    reduce_any_all_bno_cx_impl(src, b_inner, n_slice, o_outer, is_any, dst);
}

void reduce_any_all_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                            bool is_any, u8* dst) noexcept {
    reduce_any_all_bno_cx_impl(src, b_inner, n_slice, o_outer, is_any, dst);
}

// ============================================================================
// 5. Cumulative Scans & Discrete Differences
// ============================================================================

template <RealScalar T>
void cumscan_bno_real(CumScanOp op, const T* src, usize b_inner, usize n_slice, usize o_outer,
                      bool reverse, bool omit_nan, T* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const usize base = o * n_slice;
            cumscan_1d_real<T>(op, src + base, n_slice, reverse, omit_nan, dst + base);
        }
        return;
    }

    constexpr usize kStrip = 64u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_base = o * n_slice * b_inner;
        for (usize s = 0u; s < n_strips; ++s) {
            const usize b0 = s * kStrip;
            const usize len = keel::min(kStrip, b_inner - b0);

            if (op == CumScanOp::Sum) {
                T acc[kStrip];
                keel::mem_zero(acc, len * sizeof(T));
                for (usize k = 0u; k < n_slice; ++k) {
                    const usize idx_k = reverse ? (n_slice - 1u - k) : k;
                    const T* r_src = src + o_base + idx_k * b_inner + b0;
                    T* r_dst = dst + o_base + idx_k * b_inner + b0;
                    for (usize i = 0u; i < len; ++i) {
                        const T v = r_src[i];
                        if (!omit_nan || !keel::is_nan(v)) acc[i] += v;
                        r_dst[i] = acc[i];
                    }
                }
            } else if (op == CumScanOp::Prod) {
                T acc[kStrip];
                for (usize i = 0u; i < len; ++i) acc[i] = as<T>(1);
                for (usize k = 0u; k < n_slice; ++k) {
                    const usize idx_k = reverse ? (n_slice - 1u - k) : k;
                    const T* r_src = src + o_base + idx_k * b_inner + b0;
                    T* r_dst = dst + o_base + idx_k * b_inner + b0;
                    for (usize i = 0u; i < len; ++i) {
                        const T v = r_src[i];
                        if (!omit_nan || !keel::is_nan(v)) acc[i] *= v;
                        r_dst[i] = acc[i];
                    }
                }
            } else {
                const bool is_max = (op == CumScanOp::Max);
                T acc[kStrip];
                if (omit_nan) {
                    u8 valid[kStrip]{};
                    for (usize i = 0u; i < len; ++i) acc[i] = quiet_nan_for<T>();
                    for (usize k = 0u; k < n_slice; ++k) {
                        const usize idx_k = reverse ? (n_slice - 1u - k) : k;
                        const T* r_src = src + o_base + idx_k * b_inner + b0;
                        T* r_dst = dst + o_base + idx_k * b_inner + b0;
                        for (usize i = 0u; i < len; ++i) {
                            const T v = r_src[i];
                            if (!keel::is_nan(v)) {
                                if (valid[i] == 0u) {
                                    acc[i] = v;
                                    valid[i] = 1u;
                                } else if (is_max ? (v > acc[i]) : (v < acc[i])) {
                                    acc[i] = v;
                                }
                            }
                            r_dst[i] = acc[i];
                        }
                    }
                } else {
                    const usize k_first = reverse ? (n_slice - 1u) : 0u;
                    const T* r_first = src + o_base + k_first * b_inner + b0;
                    T* w_first = dst + o_base + k_first * b_inner + b0;
                    for (usize i = 0u; i < len; ++i) {
                        acc[i] = r_first[i];
                        w_first[i] = acc[i];
                    }
                    for (usize k = 1u; k < n_slice; ++k) {
                        const usize idx_k = reverse ? (n_slice - 1u - k) : k;
                        const T* r_src = src + o_base + idx_k * b_inner + b0;
                        T* r_dst = dst + o_base + idx_k * b_inner + b0;
                        for (usize i = 0u; i < len; ++i) {
                            const T v = r_src[i];
                            if (!keel::is_nan(acc[i])) {
                                if (keel::is_nan(v)) {
                                    acc[i] = v;
                                } else if (is_max ? (v > acc[i]) : (v < acc[i])) {
                                    acc[i] = v;
                                }
                            }
                            r_dst[i] = acc[i];
                        }
                    }
                }
            }
        }
    }
}

void cumscan_bno_f32(CumScanOp op, const f32* src, usize b_inner, usize n_slice, usize o_outer,
                     bool reverse, bool omit_nan, f32* dst) noexcept {
    cumscan_bno_real<f32>(op, src, b_inner, n_slice, o_outer, reverse, omit_nan, dst);
}

void cumscan_bno_f64(CumScanOp op, const f64* src, usize b_inner, usize n_slice, usize o_outer,
                     bool reverse, bool omit_nan, f64* dst) noexcept {
    cumscan_bno_real<f64>(op, src, b_inner, n_slice, o_outer, reverse, omit_nan, dst);
}

template <ComplexScalar C>
void cumscan_bno_cx_impl(CumScanOp op, const C* src, usize b_inner, usize n_slice, usize o_outer,
                         bool reverse, bool omit_nan, C* dst) noexcept {
    using R = RealOf<C>;
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const usize base = o * n_slice;
            cumscan_1d_cx(op, src + base, n_slice, reverse, omit_nan, dst + base);
        }
        return;
    }

    constexpr usize kStrip = 64u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_base = o * n_slice * b_inner;
        for (usize s = 0u; s < n_strips; ++s) {
            const usize b0 = s * kStrip;
            const usize len = keel::min(kStrip, b_inner - b0);
            C acc[kStrip];

            if (op == CumScanOp::Sum) {
                for (usize i = 0u; i < len; ++i) acc[i] = C(as<R>(0), as<R>(0));
                for (usize k = 0u; k < n_slice; ++k) {
                    const usize idx_k = reverse ? (n_slice - 1u - k) : k;
                    const C* r_src = src + o_base + idx_k * b_inner + b0;
                    C* r_dst = dst + o_base + idx_k * b_inner + b0;
                    for (usize i = 0u; i < len; ++i) {
                        const C v = r_src[i];
                        if (!omit_nan || !is_nan_cx(v)) acc[i] += v;
                        r_dst[i] = acc[i];
                    }
                }
            } else if (op == CumScanOp::Prod) {
                for (usize i = 0u; i < len; ++i) acc[i] = C(as<R>(1), as<R>(0));
                for (usize k = 0u; k < n_slice; ++k) {
                    const usize idx_k = reverse ? (n_slice - 1u - k) : k;
                    const C* r_src = src + o_base + idx_k * b_inner + b0;
                    C* r_dst = dst + o_base + idx_k * b_inner + b0;
                    for (usize i = 0u; i < len; ++i) {
                        const C v = r_src[i];
                        if (!omit_nan || !is_nan_cx(v)) acc[i] *= v;
                        r_dst[i] = acc[i];
                    }
                }
            } else {
                const bool is_max = (op == CumScanOp::Max);
                const usize k_first = reverse ? (n_slice - 1u) : 0u;
                const C* r_first = src + o_base + k_first * b_inner + b0;
                C* w_first = dst + o_base + k_first * b_inner + b0;
                for (usize i = 0u; i < len; ++i) {
                    acc[i] = r_first[i];
                    w_first[i] = acc[i];
                }
                for (usize k = 1u; k < n_slice; ++k) {
                    const usize idx_k = reverse ? (n_slice - 1u - k) : k;
                    const C* r_src = src + o_base + idx_k * b_inner + b0;
                    C* r_dst = dst + o_base + idx_k * b_inner + b0;
                    for (usize i = 0u; i < len; ++i) {
                        const C v = r_src[i];
                        if (omit_nan) {
                            if (!is_nan_cx(v)) {
                                if (is_nan_cx(acc[i]) || complex_cum_better(v, acc[i], is_max)) {
                                    acc[i] = v;
                                }
                            }
                        } else {
                            if (!is_nan_cx(acc[i])) {
                                if (is_nan_cx(v) || complex_cum_better(v, acc[i], is_max)) {
                                    acc[i] = v;
                                }
                            }
                        }
                        r_dst[i] = acc[i];
                    }
                }
            }
        }
    }
}

void cumscan_bno_c32(CumScanOp op, const c32* src, usize b_inner, usize n_slice, usize o_outer,
                     bool reverse, bool omit_nan, c32* dst) noexcept {
    cumscan_bno_cx_impl(op, src, b_inner, n_slice, o_outer, reverse, omit_nan, dst);
}

void cumscan_bno_c64(CumScanOp op, const c64* src, usize b_inner, usize n_slice, usize o_outer,
                     bool reverse, bool omit_nan, c64* dst) noexcept {
    cumscan_bno_cx_impl(op, src, b_inner, n_slice, o_outer, reverse, omit_nan, dst);
}

template <typename IntT>
void cumscan_bno_int_sat(CumScanOp op, const IntT* src, usize b_inner, usize n_slice, usize o_outer,
                         bool reverse, IntT* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const usize base = o * n_slice;
            const usize first_idx = reverse ? (n_slice - 1u) : 0u;
            IntT acc = src[base + first_idx];
            dst[base + first_idx] = acc;
            for (usize k = 1u; k < n_slice; ++k) {
                const usize idx = reverse ? (n_slice - 1u - k) : k;
                const IntT cur = src[base + idx];
                switch (op) {
                    case CumScanOp::Sum: acc = keel::sat_add<IntT>(acc, cur); break;
                    case CumScanOp::Prod: acc = keel::sat_mul<IntT>(acc, cur); break;
                    case CumScanOp::Min: acc = (cur < acc) ? cur : acc; break;
                    case CumScanOp::Max: acc = (cur > acc) ? cur : acc; break;
                }
                dst[base + idx] = acc;
            }
        }
        return;
    }

    constexpr usize kStrip = 64u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_base = o * n_slice * b_inner;
        for (usize s = 0u; s < n_strips; ++s) {
            const usize b0 = s * kStrip;
            const usize len = keel::min(kStrip, b_inner - b0);
            IntT acc[kStrip];
            const usize k_first = reverse ? (n_slice - 1u) : 0u;
            const IntT* r_first = src + o_base + k_first * b_inner + b0;
            IntT* w_first = dst + o_base + k_first * b_inner + b0;
            for (usize i = 0u; i < len; ++i) {
                acc[i] = r_first[i];
                w_first[i] = acc[i];
            }
            for (usize k = 1u; k < n_slice; ++k) {
                const usize idx_k = reverse ? (n_slice - 1u - k) : k;
                const IntT* r_src = src + o_base + idx_k * b_inner + b0;
                IntT* r_dst = dst + o_base + idx_k * b_inner + b0;
                for (usize i = 0u; i < len; ++i) {
                    const IntT cur = r_src[i];
                    switch (op) {
                        case CumScanOp::Sum: acc[i] = keel::sat_add<IntT>(acc[i], cur); break;
                        case CumScanOp::Prod: acc[i] = keel::sat_mul<IntT>(acc[i], cur); break;
                        case CumScanOp::Min: acc[i] = (cur < acc[i]) ? cur : acc[i]; break;
                        case CumScanOp::Max: acc[i] = (cur > acc[i]) ? cur : acc[i]; break;
                    }
                    r_dst[i] = acc[i];
                }
            }
        }
    }
}

template void cumscan_bno_int_sat<i8>(CumScanOp, const i8*, usize, usize, usize, bool, i8*) noexcept;
template void cumscan_bno_int_sat<i16>(CumScanOp, const i16*, usize, usize, usize, bool, i16*) noexcept;
template void cumscan_bno_int_sat<i32>(CumScanOp, const i32*, usize, usize, usize, bool, i32*) noexcept;
template void cumscan_bno_int_sat<i64>(CumScanOp, const i64*, usize, usize, usize, bool, i64*) noexcept;
template void cumscan_bno_int_sat<u8>(CumScanOp, const u8*, usize, usize, usize, bool, u8*) noexcept;
template void cumscan_bno_int_sat<u16>(CumScanOp, const u16*, usize, usize, usize, bool, u16*) noexcept;
template void cumscan_bno_int_sat<u32>(CumScanOp, const u32*, usize, usize, usize, bool, u32*) noexcept;
template void cumscan_bno_int_sat<u64>(CumScanOp, const u64*, usize, usize, usize, bool, u64*) noexcept;

void diff_once_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer, f64* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice < 2u || o_outer == 0u) return;
    const usize out_slice = n_slice - 1u;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const f64* s = src + o * n_slice;
            f64* t = dst + o * out_slice;
            for (usize k = 0u; k < out_slice; ++k) {
                t[k] = s[k + 1u] - s[k];
            }
        }
        return;
    }

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_src = o * n_slice * b_inner;
        const usize o_dst = o * out_slice * b_inner;
        for (usize k = 0u; k < out_slice; ++k) {
            const f64* s0 = src + o_src + k * b_inner;
            const f64* s1 = s0 + b_inner;
            f64* t = dst + o_dst + k * b_inner;
            for (usize b = 0u; b < b_inner; ++b) {
                t[b] = s1[b] - s0[b];
            }
        }
    }
}

template <ComplexScalar C>
void diff_once_bno_cx_impl(const C* src, usize b_inner, usize n_slice, usize o_outer, C* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice < 2u || o_outer == 0u) return;
    const usize out_slice = n_slice - 1u;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const C* s = src + o * n_slice;
            C* t = dst + o * out_slice;
            for (usize k = 0u; k < out_slice; ++k) {
                t[k] = s[k + 1u] - s[k];
            }
        }
        return;
    }

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_src = o * n_slice * b_inner;
        const usize o_dst = o * out_slice * b_inner;
        for (usize k = 0u; k < out_slice; ++k) {
            const C* s0 = src + o_src + k * b_inner;
            const C* s1 = s0 + b_inner;
            C* t = dst + o_dst + k * b_inner;
            for (usize b = 0u; b < b_inner; ++b) {
                t[b] = s1[b] - s0[b];
            }
        }
    }
}

void diff_once_bno_c32(const c32* src, usize b_inner, usize n_slice, usize o_outer, c32* dst) noexcept {
    diff_once_bno_cx_impl(src, b_inner, n_slice, o_outer, dst);
}

void diff_once_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer, c64* dst) noexcept {
    diff_once_bno_cx_impl(src, b_inner, n_slice, o_outer, dst);
}

template <typename IntT>
void diff_once_bno_int_sat(const IntT* src, usize b_inner, usize n_slice, usize o_outer, IntT* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice < 2u || o_outer == 0u) return;
    const usize out_slice = n_slice - 1u;

    if (b_inner == 1u) {
        for (usize o = 0u; o < o_outer; ++o) {
            const IntT* s = src + o * n_slice;
            IntT* t = dst + o * out_slice;
            for (usize k = 0u; k < out_slice; ++k) {
                t[k] = keel::sat_sub<IntT>(s[k + 1u], s[k]);
            }
        }
        return;
    }

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_src = o * n_slice * b_inner;
        const usize o_dst = o * out_slice * b_inner;
        for (usize k = 0u; k < out_slice; ++k) {
            const IntT* s0 = src + o_src + k * b_inner;
            const IntT* s1 = s0 + b_inner;
            IntT* t = dst + o_dst + k * b_inner;
            for (usize b = 0u; b < b_inner; ++b) {
                t[b] = keel::sat_sub<IntT>(s1[b], s0[b]);
            }
        }
    }
}

template void diff_once_bno_int_sat<i8>(const i8*, usize, usize, usize, i8*) noexcept;
template void diff_once_bno_int_sat<i16>(const i16*, usize, usize, usize, i16*) noexcept;
template void diff_once_bno_int_sat<i32>(const i32*, usize, usize, usize, i32*) noexcept;
template void diff_once_bno_int_sat<i64>(const i64*, usize, usize, usize, i64*) noexcept;
template void diff_once_bno_int_sat<u8>(const u8*, usize, usize, usize, u8*) noexcept;
template void diff_once_bno_int_sat<u16>(const u16*, usize, usize, usize, u16*) noexcept;
template void diff_once_bno_int_sat<u32>(const u32*, usize, usize, usize, u32*) noexcept;
template void diff_once_bno_int_sat<u64>(const u64*, usize, usize, usize, u64*) noexcept;

// ============================================================================
// 6. Sorting, Row Permutations & Nonzero Counting / Indexing
// ============================================================================

template <typename T>
void sort_values_bno(const T* src, usize b_inner, usize n_slice, usize o_outer,
                     bool descend, SortNanPlacement nan_place, T* dst, u32 max_workers) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;
    if (n_slice == 1u) {
        keel::copy_n(src, b_inner * o_outer, dst);
        return;
    }

    const RadixNanOrder nan_ord = to_radix_nan_order(nan_place);
    const usize total = b_inner * n_slice * o_outer;
    const usize total_bytes = total * sizeof(T);

    if (b_inner == 1u) {
        if (o_outer == 1u) {
            const usize copy_thresh = (max_workers == 1u) ? Limits<usize>::kMax : usize{65536};
            detail::parallel_run(n_slice, copy_thresh,
                [=](usize s, usize e) noexcept {
                    keel::copy_n(src + s, e - s, dst + s);
                },
                max_workers);
            keel::radix_sort(dst, n_slice, descend, nan_ord);
            return;
        }
        const usize thresh = (total_bytes >= 256u * 1024u && o_outer >= 2u && max_workers != 1u)
                                 ? usize{2}
                                 : (o_outer + 1u);
        detail::parallel_run(o_outer, thresh,
            [=](usize o0, usize o1) noexcept {
                for (usize o = o0; o < o1; ++o) {
                    T* col_dst = dst + o * n_slice;
                    keel::copy_n(src + o * n_slice, n_slice, col_dst);
                    keel::radix_sort(col_dst, n_slice, descend, nan_ord);
                }
            },
            max_workers);
        return;
    }

    constexpr usize kTileB = 32u;
    constexpr usize kTileK = 32u;
    const usize n_b_tiles = (b_inner + kTileB - 1u) / kTileB;
    const usize n_tasks = o_outer * n_b_tiles;
    const usize thresh = (total_bytes >= 256u * 1024u && n_tasks >= 2u && max_workers != 1u)
                             ? usize{2}
                             : (n_tasks + 1u);

    detail::parallel_run(n_tasks, thresh,
        [=](usize t0, usize t1) noexcept {
            ArenaTemp scratch = keel::get_scratch();
            const usize tile_cap = keel::min(b_inner, kTileB) * n_slice;
            MutArrayRef<T> tile_buf = scratch.alloc_slice<T>(tile_cap, kCacheLineSize);
            T* t_ptr = tile_buf.data();

            for (usize t = t0; t < t1; ++t) {
                const usize o = t / n_b_tiles;
                const usize bt = t % n_b_tiles;
                const usize b0 = bt * kTileB;
                const usize b_len = keel::min(kTileB, b_inner - b0);
                const usize o_base = o * n_slice * b_inner + b0;

                for (usize k0 = 0u; k0 < n_slice; k0 += kTileK) {
                    const usize k_len = keel::min(kTileK, n_slice - k0);
                    for (usize dk = 0u; dk < k_len; ++dk) {
                        const usize k = k0 + dk;
                        const T* row = src + o_base + k * b_inner;
                        for (usize db = 0u; db < b_len; ++db) {
                            t_ptr[db * n_slice + k] = row[db];
                        }
                    }
                }

                for (usize db = 0u; db < b_len; ++db) {
                    keel::radix_sort(t_ptr + db * n_slice, n_slice, descend, nan_ord);
                }

                for (usize k0 = 0u; k0 < n_slice; k0 += kTileK) {
                    const usize k_len = keel::min(kTileK, n_slice - k0);
                    for (usize dk = 0u; dk < k_len; ++dk) {
                        const usize k = k0 + dk;
                        T* row = dst + o_base + k * b_inner;
                        for (usize db = 0u; db < b_len; ++db) {
                            row[db] = t_ptr[db * n_slice + k];
                        }
                    }
                }
            }
        },
        max_workers);
}

template void sort_values_bno<f64>(const f64*, usize, usize, usize, bool, SortNanPlacement, f64*, u32) noexcept;
template void sort_values_bno<f32>(const f32*, usize, usize, usize, bool, SortNanPlacement, f32*, u32) noexcept;
template void sort_values_bno<i8>(const i8*, usize, usize, usize, bool, SortNanPlacement, i8*, u32) noexcept;
template void sort_values_bno<i16>(const i16*, usize, usize, usize, bool, SortNanPlacement, i16*, u32) noexcept;
template void sort_values_bno<i32>(const i32*, usize, usize, usize, bool, SortNanPlacement, i32*, u32) noexcept;
template void sort_values_bno<i64>(const i64*, usize, usize, usize, bool, SortNanPlacement, i64*, u32) noexcept;
template void sort_values_bno<u8>(const u8*, usize, usize, usize, bool, SortNanPlacement, u8*, u32) noexcept;
template void sort_values_bno<u16>(const u16*, usize, usize, usize, bool, SortNanPlacement, u16*, u32) noexcept;
template void sort_values_bno<u32>(const u32*, usize, usize, usize, bool, SortNanPlacement, u32*, u32) noexcept;
template void sort_values_bno<u64>(const u64*, usize, usize, usize, bool, SortNanPlacement, u64*, u32) noexcept;

void sort_with_indices_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                               bool descend, SortNanPlacement nan_place,
                               f64* dst_val, f64* dst_idx_1based, u32 max_workers) noexcept {
    if (src == nullptr || dst_val == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;
    if (n_slice == 1u) {
        keel::copy_n(src, b_inner * o_outer, dst_val);
        if (dst_idx_1based != nullptr) {
            keel::fill_n(dst_idx_1based, b_inner * o_outer, 1.0);
        }
        return;
    }

    const RadixNanOrder nan_ord = to_radix_nan_order(nan_place);

    if (b_inner == 1u && o_outer == 1u) {
        if (n_slice <= 0xFFFFFFFFULL) {
            sort_with_indices_1d_impl<u32>(src, n_slice, descend, nan_ord, dst_val, dst_idx_1based, max_workers);
        } else {
            sort_with_indices_1d_impl<usize>(src, n_slice, descend, nan_ord, dst_val, dst_idx_1based, max_workers);
        }
        return;
    }

    if (b_inner == 1u) {
        const usize total_bytes = n_slice * o_outer * sizeof(f64);
        const usize thresh = (total_bytes >= 256u * 1024u && o_outer >= 2u && max_workers != 1u)
                                 ? usize{2}
                                 : (o_outer + 1u);
        detail::parallel_run(o_outer, thresh,
            [=](usize o0, usize o1) noexcept {
                ArenaTemp scratch = keel::get_scratch();
                if (n_slice <= 0xFFFFFFFFULL) {
                    MutArrayRef<u32> perm = scratch.alloc_slice<u32>(n_slice, kCacheLineSize);
                    u32* ps = perm.data();
                    for (usize o = o0; o < o1; ++o) {
                        const f64* s_col = src + o * n_slice;
                        f64* d_col = dst_val + o * n_slice;
                        keel::copy_n(s_col, n_slice, d_col);
                        for (usize k = 0u; k < n_slice; ++k) ps[k] = as<u32>(k);
                        keel::radix_sort_by_key(d_col, ps, n_slice, descend, nan_ord);
                        if (dst_idx_1based != nullptr) {
                            keel::vmath::indices_0_to_1_f64(ps, dst_idx_1based + o * n_slice, n_slice);
                        }
                    }
                } else {
                    MutArrayRef<usize> perm = scratch.alloc_slice<usize>(n_slice, kCacheLineSize);
                    usize* ps = perm.data();
                    for (usize o = o0; o < o1; ++o) {
                        const f64* s_col = src + o * n_slice;
                        f64* d_col = dst_val + o * n_slice;
                        keel::copy_n(s_col, n_slice, d_col);
                        for (usize k = 0u; k < n_slice; ++k) ps[k] = k;
                        keel::radix_sort_by_key(d_col, ps, n_slice, descend, nan_ord);
                        if (dst_idx_1based != nullptr) {
                            keel::vmath::indices_0_to_1_f64(ps, dst_idx_1based + o * n_slice, n_slice);
                        }
                    }
                }
            },
            max_workers);
        return;
    }

    if (n_slice <= 0xFFFFFFFFULL) {
        sort_with_indices_bno_tile_impl<u32>(src, b_inner, n_slice, o_outer, descend, nan_ord,
                                             dst_val, dst_idx_1based, max_workers);
    } else {
        sort_with_indices_bno_tile_impl<usize>(src, b_inner, n_slice, o_outer, descend, nan_ord,
                                               dst_val, dst_idx_1based, max_workers);
    }
}

template <ComplexScalar C>
void sort_complex_bno_impl(const C* src, usize b_inner, usize n_slice, usize o_outer,
                           bool descend, SortNanPlacement nan_place,
                           C* dst_val, f64* dst_idx_1based) noexcept {
    if (src == nullptr || dst_val == nullptr || b_inner == 0u || n_slice == 0u || o_outer == 0u) return;
    if (n_slice == 1u) {
        keel::copy_n(src, b_inner * o_outer, dst_val);
        if (dst_idx_1based != nullptr) {
            keel::fill_n(dst_idx_1based, b_inner * o_outer, 1.0);
        }
        return;
    }

    const bool nan_first = (nan_place == SortNanPlacement::Auto)
                               ? descend
                               : (nan_place == SortNanPlacement::First);

    struct ComplexEntry {
        C val;
        usize idx;
    };

    ArenaTemp scratch = keel::get_scratch();
    MutArrayRef<ComplexEntry> buf = scratch.alloc_slice<ComplexEntry>(n_slice);
    ComplexEntry* b_ptr = buf.data();

    auto less_fn = [descend, nan_first](const ComplexEntry& a, const ComplexEntry& b) noexcept {
        const bool an = is_nan_cx(a.val);
        const bool bn = is_nan_cx(b.val);
        if (an || bn) {
            if (an && bn) return false;
            return nan_first ? an : bn;
        }
        return descend ? complex_mag_angle_less(b.val, a.val)
                       : complex_mag_angle_less(a.val, b.val);
    };

    for (usize o = 0u; o < o_outer; ++o) {
        const usize o_base = o * n_slice * b_inner;
        for (usize b = 0u; b < b_inner; ++b) {
            const usize base = o_base + b;
            for (usize k = 0u; k < n_slice; ++k) {
                b_ptr[k] = ComplexEntry{src[base + k * b_inner], k};
            }
            keel::stable_sort(b_ptr, n_slice, less_fn, scratch.allocator());
            for (usize k = 0u; k < n_slice; ++k) {
                const usize lin = base + k * b_inner;
                dst_val[lin] = b_ptr[k].val;
                if (dst_idx_1based != nullptr) {
                    dst_idx_1based[lin] = keel::index_0_to_1_f64(b_ptr[k].idx);
                }
            }
        }
    }
}

void sort_complex_bno(const c32* src, usize b_inner, usize n_slice, usize o_outer,
                      bool descend, SortNanPlacement nan_place,
                      c32* dst_val, f64* dst_idx_1based) noexcept {
    sort_complex_bno_impl(src, b_inner, n_slice, o_outer, descend, nan_place, dst_val, dst_idx_1based);
}

void sort_complex_bno(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                      bool descend, SortNanPlacement nan_place,
                      c64* dst_val, f64* dst_idx_1based) noexcept {
    sort_complex_bno_impl(src, b_inner, n_slice, o_outer, descend, nan_place, dst_val, dst_idx_1based);
}

void sortrows_perm_f64(const f64* data, usize rows, usize cols, ArrayRef<i32> signed_cols_1based,
                       usize* perm_out, Allocator* scratch_alloc) noexcept {
    if (rows == 0u || perm_out == nullptr) return;
    for (usize i = 0u; i < rows; ++i) perm_out[i] = i;
    if (data == nullptr || cols == 0u) return;

    ArenaTemp scratch = keel::get_scratch(scratch_alloc);
    const i32* keys_ptr = signed_cols_1based.data();
    usize n_keys = signed_cols_1based.size();

    if (signed_cols_1based.empty()) {
        MutArrayRef<i32> def_keys = scratch.alloc_slice<i32>(cols);
        for (usize c = 0u; c < cols; ++c) {
            def_keys[c] = as<i32>(c + 1u);
        }
        keys_ptr = def_keys.data();
        n_keys = cols;
    }

    keel::stable_sort(perm_out, rows,
        [data, rows, cols, keys_ptr, n_keys](usize a, usize b) noexcept {
            return keel::vmath::cmp_rows_by_keys_colmajor(data, rows, cols, a, b, keys_ptr, n_keys) < 0;
        },
        scratch.allocator());
}

template <ComplexScalar C>
void sortrows_perm_cx_impl(const C* data, usize rows, usize cols, ArrayRef<i32> signed_cols_1based,
                           usize* perm_out) noexcept {
    if (rows == 0u || perm_out == nullptr) return;
    for (usize i = 0u; i < rows; ++i) perm_out[i] = i;
    if (data == nullptr || cols == 0u) return;

    ArenaTemp scratch = keel::get_scratch();
    const i32* keys_ptr = signed_cols_1based.data();
    usize n_keys = signed_cols_1based.size();

    if (signed_cols_1based.empty()) {
        MutArrayRef<i32> def_keys = scratch.alloc_slice<i32>(cols);
        for (usize c = 0u; c < cols; ++c) {
            def_keys[c] = as<i32>(c + 1u);
        }
        keys_ptr = def_keys.data();
        n_keys = cols;
    }

    auto cx_row_less = [](C a, C b) noexcept {
        const bool an = is_nan_cx(a);
        const bool bn = is_nan_cx(b);
        if (an || bn) {
            if (an && bn) return false;
            return bn;
        }
        return complex_mag_angle_less(a, b);
    };

    keel::stable_sort(perm_out, rows,
        [data, rows, cols, keys_ptr, n_keys, cx_row_less](usize a, usize b) noexcept {
            for (usize k = 0u; k < n_keys; ++k) {
                const i32 raw_col = keys_ptr[k];
                if (raw_col == 0) continue;
                const bool desc = raw_col < 0;
                const usize c = as<usize>(desc ? -raw_col : raw_col) - 1u;
                if (c >= cols) continue;
                const C va = data[c * rows + a];
                const C vb = data[c * rows + b];
                if (cx_row_less(va, vb)) return !desc;
                if (cx_row_less(vb, va)) return desc;
            }
            return false;
        },
        scratch.allocator());
}

void sortrows_perm_c32(const c32* data, usize rows, usize cols, ArrayRef<i32> signed_cols_1based,
                       usize* perm_out) noexcept {
    sortrows_perm_cx_impl(data, rows, cols, signed_cols_1based, perm_out);
}

void sortrows_perm_c64(const c64* data, usize rows, usize cols, ArrayRef<i32> signed_cols_1based,
                       usize* perm_out) noexcept {
    sortrows_perm_cx_impl(data, rows, cols, signed_cols_1based, perm_out);
}

void topkrows_perm_f64(const f64* data, usize rows, usize cols, usize k,
                       ArrayRef<usize> key_cols_0based, ArrayRef<u8> descend_flags,
                       usize* perm_out, Allocator* scratch_alloc) noexcept {
    const usize kk = keel::min(k, rows);
    if (kk == 0u || perm_out == nullptr) return;
    if (data == nullptr || cols == 0u) {
        for (usize i = 0u; i < kk; ++i) perm_out[i] = i;
        return;
    }

    ArenaTemp scratch = keel::get_scratch(scratch_alloc);
    const usize* keys_ptr = key_cols_0based.data();
    usize n_keys = key_cols_0based.size();

    if (key_cols_0based.empty()) {
        MutArrayRef<usize> def_keys = scratch.alloc_slice<usize>(cols);
        for (usize c = 0u; c < cols; ++c) def_keys[c] = c;
        keys_ptr = def_keys.data();
        n_keys = cols;
    }

    MutArrayRef<u8> desc_buf = scratch.alloc_slice<u8>(n_keys);
    if (descend_flags.empty()) {
        for (usize j = 0u; j < n_keys; ++j) desc_buf[j] = u8{1};
    } else if (descend_flags.size() == 1u) {
        const u8 d = descend_flags[0] != 0u ? u8{1} : u8{0};
        for (usize j = 0u; j < n_keys; ++j) desc_buf[j] = d;
    } else {
        for (usize j = 0u; j < n_keys; ++j) {
            desc_buf[j] = (j < descend_flags.size()) ? (descend_flags[j] != 0u ? u8{1} : u8{0}) : u8{1};
        }
    }
    const u8* desc_ptr = desc_buf.data();

    MutArrayRef<usize> idx = scratch.alloc_slice<usize>(rows);
    for (usize i = 0u; i < rows; ++i) idx[i] = i;

    keel::stable_sort(idx.data(), rows,
        [data, rows, cols, keys_ptr, desc_ptr, n_keys](usize a, usize b) noexcept {
            for (usize j = 0u; j < n_keys; ++j) {
                const usize c = keys_ptr[j];
                if (c >= cols) continue;
                const f64 va = data[c * rows + a];
                const f64 vb = data[c * rows + b];
                const bool a_nan = keel::is_nan(va);
                const bool b_nan = keel::is_nan(vb);
                if (a_nan && b_nan) continue;
                if (a_nan) return false;
                if (b_nan) return true;
                if (va == vb) continue;
                return (desc_ptr[j] != 0u) ? (va > vb) : (va < vb);
            }
            return false;
        },
        scratch.allocator());

    keel::copy_n(idx.data(), kk, perm_out);
}

template <ComplexScalar C>
void topkrows_perm_cx_impl(const C* data, usize rows, usize cols, usize k,
                           ArrayRef<usize> key_cols_0based, ArrayRef<u8> descend_flags,
                           bool compare_real_first, usize* perm_out,
                           Allocator* scratch_alloc) noexcept {
    using R = RealOf<C>;
    const usize kk = keel::min(k, rows);
    if (kk == 0u || perm_out == nullptr) return;
    if (data == nullptr || cols == 0u) {
        for (usize i = 0u; i < kk; ++i) perm_out[i] = i;
        return;
    }

    ArenaTemp scratch = keel::get_scratch(scratch_alloc);
    const usize* keys_ptr = key_cols_0based.data();
    usize n_keys = key_cols_0based.size();

    if (key_cols_0based.empty()) {
        MutArrayRef<usize> def_keys = scratch.alloc_slice<usize>(cols);
        for (usize c = 0u; c < cols; ++c) def_keys[c] = c;
        keys_ptr = def_keys.data();
        n_keys = cols;
    }

    MutArrayRef<u8> desc_buf = scratch.alloc_slice<u8>(n_keys);
    if (descend_flags.empty()) {
        for (usize j = 0u; j < n_keys; ++j) desc_buf[j] = u8{1};
    } else if (descend_flags.size() == 1u) {
        const u8 d = descend_flags[0] != 0u ? u8{1} : u8{0};
        for (usize j = 0u; j < n_keys; ++j) desc_buf[j] = d;
    } else {
        for (usize j = 0u; j < n_keys; ++j) {
            desc_buf[j] = (j < descend_flags.size()) ? (descend_flags[j] != 0u ? u8{1} : u8{0}) : u8{1};
        }
    }
    const u8* desc_ptr = desc_buf.data();

    MutArrayRef<usize> idx = scratch.alloc_slice<usize>(rows);
    for (usize i = 0u; i < rows; ++i) idx[i] = i;

    keel::stable_sort(idx.data(), rows,
        [data, rows, cols, keys_ptr, desc_ptr, n_keys, compare_real_first](usize a, usize b) noexcept {
            for (usize j = 0u; j < n_keys; ++j) {
                const usize c = keys_ptr[j];
                if (c >= cols) continue;
                const C za = data[c * rows + a];
                const C zb = data[c * rows + b];
                const bool a_nan = is_nan_cx(za);
                const bool b_nan = is_nan_cx(zb);
                if (a_nan && b_nan) continue;
                if (a_nan) return false;
                if (b_nan) return true;
                R ka1 = as<R>(0);
                R ka2 = as<R>(0);
                R kb1 = as<R>(0);
                R kb2 = as<R>(0);
                if (compare_real_first) {
                    ka1 = za.re;
                    ka2 = za.im;
                    kb1 = zb.re;
                    kb2 = zb.im;
                } else {
                    ka1 = keel::abs(za);
                    ka2 = keel::atan2(za.im, za.re);
                    kb1 = keel::abs(zb);
                    kb2 = keel::atan2(zb.im, zb.re);
                }
                const bool desc = (desc_ptr[j] != 0u);
                if (ka1 != kb1) return desc ? (ka1 > kb1) : (ka1 < kb1);
                if (ka2 != kb2) return desc ? (ka2 > kb2) : (ka2 < kb2);
            }
            return false;
        },
        scratch.allocator());

    keel::copy_n(idx.data(), kk, perm_out);
}

void topkrows_perm_c32(const c32* data, usize rows, usize cols, usize k,
                       ArrayRef<usize> key_cols_0based, ArrayRef<u8> descend_flags,
                       bool compare_real_first, usize* perm_out,
                       Allocator* scratch_alloc) noexcept {
    topkrows_perm_cx_impl(data, rows, cols, k, key_cols_0based, descend_flags, compare_real_first, perm_out, scratch_alloc);
}

void topkrows_perm_c64(const c64* data, usize rows, usize cols, usize k,
                       ArrayRef<usize> key_cols_0based, ArrayRef<u8> descend_flags,
                       bool compare_real_first, usize* perm_out,
                       Allocator* scratch_alloc) noexcept {
    topkrows_perm_cx_impl(data, rows, cols, k, key_cols_0based, descend_flags, compare_real_first, perm_out, scratch_alloc);
}

template <typename T>
usize count_nonzero(const T* data, usize n) noexcept {
    if (n == 0u || data == nullptr) return 0u;
    usize cnt = 0u;
    if constexpr (IsSame<T, c32> || IsSame<T, c64>) {
        using R = RealOf<T>;
        for (usize i = 0u; i < n; ++i) {
            if (data[i].re != as<R>(0) || data[i].im != as<R>(0)) ++cnt;
        }
    } else {
        for (usize i = 0u; i < n; ++i) {
            cnt += as<usize>(data[i] != as<T>(0));
        }
    }
    return cnt;
}

template usize count_nonzero<f64>(const f64*, usize) noexcept;
template usize count_nonzero<f32>(const f32*, usize) noexcept;
template usize count_nonzero<c32>(const c32*, usize) noexcept;
template usize count_nonzero<c64>(const c64*, usize) noexcept;
template usize count_nonzero<i8>(const i8*, usize) noexcept;
template usize count_nonzero<i16>(const i16*, usize) noexcept;
template usize count_nonzero<i32>(const i32*, usize) noexcept;
template usize count_nonzero<i64>(const i64*, usize) noexcept;
template usize count_nonzero<u8>(const u8*, usize) noexcept;
template usize count_nonzero<u16>(const u16*, usize) noexcept;
template usize count_nonzero<u32>(const u32*, usize) noexcept;
template usize count_nonzero<u64>(const u64*, usize) noexcept;

void write_nonzero_1based_u8(const u8* data, usize n, f64* out_1based) noexcept {
    if (n == 0u || data == nullptr || out_1based == nullptr) return;
    usize w = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (data[i] != 0u) {
            out_1based[w++] = keel::index_0_to_1_f64(i);
        }
    }
}

void write_nonzero_1based_f64(const f64* data, usize n, f64* out_1based) noexcept {
    if (n == 0u || data == nullptr || out_1based == nullptr) return;
    usize w = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (data[i] != 0.0) {
            out_1based[w++] = keel::index_0_to_1_f64(i);
        }
    }
}

// ============================================================================
// 7. Spacing & Grid Generators
// ============================================================================

void linspace_f64(f64 a, f64 b, usize n, f64* out) noexcept {
    if (n == 0u || out == nullptr) return;
    if (n == 1u) {
        out[0] = b;
        return;
    }
    const f64 n1 = as<f64>(n - 1u);
    if (a == -b && b != 0.0) {
        const f64 step = b / n1;
        for (usize i = 0u; i < n; ++i) {
            out[i] = (2.0 * as<f64>(i) - n1) * step;
        }
        out[0] = a;
        out[n - 1u] = b;
        if ((n & 1u) != 0u) out[n / 2u] = 0.0;
        return;
    }
    for (usize i = 0u; i < n; ++i) {
        out[i] = a + (b - a) * as<f64>(i) / n1;
    }
    out[0] = a;
    out[n - 1u] = b;
}

void linspace_c64(c64 d1, c64 d2, usize n, c64* out) noexcept {
    if (n == 0u || out == nullptr) return;
    if (n == 1u) {
        out[0] = d2;
        return;
    }
    const c64 span = d2 - d1;
    const f64 denom = as<f64>(n - 1u);
    detail::parallel_run(
        n, detail::kElementwiseThreshold,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                out[i] = d1 + span * (as<f64>(i) / denom);
            }
        },
        detail::kCheapMaxWorkers);
    out[0] = d1;
    out[n - 1u] = d2;
}

void logspace_f64(f64 a, f64 b, usize n, f64* out) noexcept {
    if (n == 0u || out == nullptr) return;
    if (n == 1u) {
        out[0] = keel::pow(10.0, b);
        return;
    }
    const f64 n1 = as<f64>(n - 1u);
    for (usize i = 0u; i < n; ++i) {
        const f64 exponent = a + (b - a) * as<f64>(i) / n1;
        out[i] = keel::pow(10.0, exponent);
    }
}

void logspace_c64(c64 d1, c64 d2, usize n, c64* out) noexcept {
    if (n == 0u || out == nullptr) return;
    if (n == 1u) {
        const f64 mag = keel::pow(10.0, d2.re);
        const f64 ang = d2.im * kLn10;
        f64 sa = 0.0;
        f64 ca = 0.0;
        keel::sincos(ang, sa, ca);
        out[0] = c64(mag * ca, mag * sa);
        return;
    }
    const c64 span = d2 - d1;
    const f64 denom = as<f64>(n - 1u);
    detail::parallel_run(n, detail::kTranscendentalThreshold, [=](usize s, usize e) noexcept {
        for (usize i = s; i < e; ++i) {
            const c64 ep = (i + 1u == n) ? d2 : ((i == 0u) ? d1 : (d1 + span * (as<f64>(i) / denom)));
            const f64 mag = keel::pow(10.0, ep.re);
            const f64 ang = ep.im * kLn10;
            f64 sa = 0.0;
            f64 ca = 0.0;
            keel::sincos(ang, sa, ca);
            out[i] = c64(mag * ca, mag * sa);
        }
    });
}

void logspace_pi_f64(f64 d1, f64 d2, usize n, f64* out, bool allow_single_pi) noexcept {
    logspace_f64(d1, logspace_adjust_pi_endpoint(d2, allow_single_pi), n, out);
}

void logspace_pi_c64(c64 d1, c64 d2, usize n, c64* out, bool allow_single_pi) noexcept {
    if (d2.im == 0.0) {
        d2 = c64(logspace_adjust_pi_endpoint(d2.re, allow_single_pi), 0.0);
    }
    logspace_c64(d1, d2, n, out);
}

void meshgrid_2d_f64(ArrayRef<f64> x, ArrayRef<f64> y, f64* x_out, f64* y_out) noexcept {
    const usize nx = x.size();
    const usize ny = y.size();
    if (nx == 0u || ny == 0u || x_out == nullptr || y_out == nullptr) return;
    for (usize c = 0u; c < nx; ++c) {
        const usize col_off = c * ny;
        keel::fill_n(x_out + col_off, ny, x[c]);
        keel::copy_n(y.data(), ny, y_out + col_off);
    }
}

void meshgrid_3d_f64(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                     f64* x_out, f64* y_out, f64* z_out) noexcept {
    const usize nx = x.size();
    const usize ny = y.size();
    const usize nz = z.size();
    if (nx == 0u || ny == 0u || nz == 0u || x_out == nullptr || y_out == nullptr || z_out == nullptr) {
        return;
    }
    const usize plane = nx * ny;
    for (usize p = 0u; p < nz; ++p) {
        const f64 zp = z[p];
        const usize p_off = p * plane;
        for (usize c = 0u; c < nx; ++c) {
            const usize col_off = p_off + c * ny;
            keel::fill_n(x_out + col_off, ny, x[c]);
            keel::copy_n(y.data(), ny, y_out + col_off);
            keel::fill_n(z_out + col_off, ny, zp);
        }
    }
}

void ndgrid_2d_f64(ArrayRef<f64> x, ArrayRef<f64> y, f64* x_out, f64* y_out) noexcept {
    const usize nx = x.size();
    const usize ny = y.size();
    if (nx == 0u || ny == 0u || x_out == nullptr || y_out == nullptr) return;
    for (usize c = 0u; c < ny; ++c) {
        const usize col_off = c * nx;
        keel::copy_n(x.data(), nx, x_out + col_off);
        keel::fill_n(y_out + col_off, nx, y[c]);
    }
}

void ndgrid_3d_f64(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                     f64* x_out, f64* y_out, f64* z_out) noexcept {
    const usize nx = x.size();
    const usize ny = y.size();
    const usize nz = z.size();
    if (nx == 0u || ny == 0u || nz == 0u || x_out == nullptr || y_out == nullptr || z_out == nullptr) {
        return;
    }
    const usize plane = nx * ny;
    for (usize p = 0u; p < nz; ++p) {
        const f64 zp = z[p];
        const usize p_off = p * plane;
        for (usize c = 0u; c < ny; ++c) {
            const usize col_off = p_off + c * nx;
            keel::copy_n(x.data(), nx, x_out + col_off);
            keel::fill_n(y_out + col_off, nx, y[c]);
            keel::fill_n(z_out + col_off, nx, zp);
        }
    }
}

template <ComplexScalar C>
void sign(const C* in, C* out, usize n) noexcept {
    using R = RealOf<C>;
    if (n == 0u || in == nullptr || out == nullptr) return;
    detail::parallel_run(n, usize{4096},
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                const C z = in[i];
                const R m = keel::abs(z);
                out[i] = (m == as<R>(0)) ? C(as<R>(0), as<R>(0)) : (z / m);
            }
        },
        detail::kCheapMaxWorkers);
}

template void sign<c32>(const c32*, c32*, usize) noexcept;
template void sign<c64>(const c64*, c64*, usize) noexcept;

template <RealScalar T>
void pack_complex_strided(
    const T* re, usize re_stride,
    const T* im, usize im_stride,
    Complex<T>* out, usize n) noexcept {
    if (n == 0u || out == nullptr) return;
    if (re != nullptr && im != nullptr && re_stride == 1u && im_stride == 1u) {
        pack_complex<T>(re, im, out, n);
        return;
    }
    if (re != nullptr && im == nullptr && re_stride == 1u) {
        pack_complex_real<T>(re, out, n);
        return;
    }
    detail::parallel_run(n, detail::kCheapThreshold / 2u,
        [=](usize s, usize e) noexcept {
            const T zr = (re != nullptr && re_stride == 0u) ? re[0] : as<T>(0);
            const T zi = (im != nullptr && im_stride == 0u) ? im[0] : as<T>(0);
            for (usize i = s; i < e; ++i) {
                const T r = (re != nullptr) ? ((re_stride == 0u) ? zr : re[i]) : as<T>(0);
                const T m = (im != nullptr) ? ((im_stride == 0u) ? zi : im[i]) : as<T>(0);
                out[i] = Complex<T>(r, m);
            }
        },
        detail::kCheapMaxWorkers);
}

template void pack_complex_strided<f32>(const f32*, usize, const f32*, usize, c32*, usize) noexcept;
template void pack_complex_strided<f64>(const f64*, usize, const f64*, usize, c64*, usize) noexcept;

void widen_f32_to_c64(const f32* re, c64* out, usize n) noexcept {
    if (n == 0u || re == nullptr || out == nullptr) return;
    detail::parallel_run(n, detail::kCheapThreshold / 2u,
        [=](usize s, usize e) noexcept {
            for (usize i = s; i < e; ++i) {
                out[i] = c64(as<f64>(re[i]), 0.0);
            }
        },
        detail::kCheapMaxWorkers);
}

void widen_c32_to_c64(const c32* in, c64* out, usize n) noexcept {
    static_assert(sizeof(c32) == 2u * sizeof(f32));
    static_assert(sizeof(c64) == 2u * sizeof(f64));
    if (n == 0u || in == nullptr || out == nullptr) return;
    convert<f32, f64>(reinterpret_cast<const f32*>(in), reinterpret_cast<f64*>(out), 2u * n);
}

void narrow_c64_to_c32(const c64* in, c32* out, usize n) noexcept {
    static_assert(sizeof(c32) == 2u * sizeof(f32));
    static_assert(sizeof(c64) == 2u * sizeof(f64));
    if (n == 0u || in == nullptr || out == nullptr) return;
    convert<f64, f32>(reinterpret_cast<const f64*>(in), reinterpret_cast<f32*>(out), 2u * n);
}

namespace {

inline const void* advance_mixed_ptr(const void* p, MixedOperandTag t, usize off) noexcept {
    switch (t) {
        case MixedOperandTag::Complex:   return static_cast<const c64*>(p) + off;
        case MixedOperandTag::Double:    return static_cast<const f64*>(p) + off;
        case MixedOperandTag::Single:    return static_cast<const f32*>(p) + off;
        case MixedOperandTag::Complex32: return static_cast<const c32*>(p) + off;
    }
    return p;
}

template <ComplexScalar OutCx, typename SpanFn>
bool broadcast_mixed_nd_impl(
    const void* a, MixedOperandTag ta, ArrayRef<usize> dims_a,
    const void* b, MixedOperandTag tb, ArrayRef<usize> dims_b,
    OutCx* out, ArrayRef<usize> out_dims, SpanFn span_fn) noexcept {
    usize total = 1u;
    for (usize i = 0u; i < out_dims.size(); ++i) total *= out_dims[i];
    if (out_dims.empty() || total == 0u) return false;

    const CoalescedBroadcast cb = coalesce_broadcast_nd(dims_a, dims_b, out_dims);
    if (cb.ndim == 0) {
        return span_fn(a, ta, usize{0}, b, tb, usize{0}, out, usize{1});
    }

    const usize n0 = cb.dim[0];
    const usize sa0 = cb.stride_a[0];
    const usize sb0 = cb.stride_b[0];
    constexpr usize kParThresh = detail::kCheapThreshold / 2u;

    if (cb.ndim == 1) {
        if (total < kParThresh) {
            return span_fn(a, ta, sa0, b, tb, sb0, out, n0);
        }
        Atomic<u8> any_imag{0u};
        detail::parallel_run(n0, kParThresh,
            [&](usize s, usize e) noexcept {
                const void* asub = (sa0 == 0u) ? a : advance_mixed_ptr(a, ta, s * sa0);
                const void* bsub = (sb0 == 0u) ? b : advance_mixed_ptr(b, tb, s * sb0);
                if (span_fn(asub, ta, sa0, bsub, tb, sb0, out + s, e - s)) {
                    if (any_imag.load(MemoryOrder::Relaxed) == u8{0}) any_imag.store(u8{1}, MemoryOrder::Relaxed);
                }
            },
            detail::kCheapMaxWorkers);
        return any_imag.load(MemoryOrder::Relaxed) != u8{0};
    }

    usize outer_count = 1u;
    for (i32 k = 1; k < cb.ndim; ++k) outer_count *= cb.dim[k];

    Atomic<u8> any_imag{0u};
    const bool do_par = (total >= kParThresh && outer_count >= 2u);
    const usize thresh = do_par ? usize{2} : (outer_count + usize{1});
    detail::parallel_run(outer_count, thresh,
        [&](usize u0, usize u1) noexcept {
            bool local_imag = false;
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
                const void* ap = advance_mixed_ptr(a, ta, a_off);
                const void* bp = advance_mixed_ptr(b, tb, b_off);
                if (span_fn(ap, ta, sa0, bp, tb, sb0, out + u * n0, n0)) {
                    local_imag = true;
                }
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
            if (local_imag && any_imag.load(MemoryOrder::Relaxed) == u8{0}) {
                any_imag.store(u8{1}, MemoryOrder::Relaxed);
            }
        },
        detail::kCheapMaxWorkers);
    return any_imag.load(MemoryOrder::Relaxed) != u8{0};
}

} // namespace

bool broadcast_mixed_complex_nd(
    BinaryOp op,
    const void* a, MixedOperandTag ta, ArrayRef<usize> dims_a,
    const void* b, MixedOperandTag tb, ArrayRef<usize> dims_b,
    c64* out, ArrayRef<usize> out_dims) noexcept {
    return broadcast_mixed_nd_impl<c64>(
        a, ta, dims_a, b, tb, dims_b, out, out_dims,
        [op](const void* ap, MixedOperandTag t1, usize sa,
             const void* bp, MixedOperandTag t2, usize sb, c64* dst, usize n) noexcept {
            return mixed_complex_span(op, ap, t1, sa, bp, t2, sb, dst, n);
        });
}

bool broadcast_mixed_complex32_2d(
    BinaryOp op,
    const void* a, MixedOperandTag ta, usize ar, usize ac,
    const void* b, MixedOperandTag tb, usize br, usize bc,
    c32* out, usize out_r, usize out_c) noexcept {
    const usize da[2] = {ar, ac};
    const usize db[2] = {br, bc};
    const usize od[2] = {out_r, out_c};
    return broadcast_mixed_complex32_nd(
        op, a, ta, ArrayRef<usize>(da, 2u),
        b, tb, ArrayRef<usize>(db, 2u),
        out, ArrayRef<usize>(od, 2u));
}

bool broadcast_mixed_complex32_nd(
    BinaryOp op,
    const void* a, MixedOperandTag ta, ArrayRef<usize> dims_a,
    const void* b, MixedOperandTag tb, ArrayRef<usize> dims_b,
    c32* out, ArrayRef<usize> out_dims) noexcept {
    return broadcast_mixed_nd_impl<c32>(
        a, ta, dims_a, b, tb, dims_b, out, out_dims,
        [op](const void* ap, MixedOperandTag t1, usize sa,
             const void* bp, MixedOperandTag t2, usize sb, c32* dst, usize n) noexcept {
            return mixed_complex32_span(op, ap, t1, sa, bp, t2, sb, dst, n);
        });
}

template <typename T>
void diff_bno(const T* src, usize b_inner, usize n_slice, usize o_outer, T* dst) noexcept {
    if (src == nullptr || dst == nullptr || b_inner == 0u || n_slice <= 1u || o_outer == 0u) return;
    const usize out_n = n_slice - 1u;
    for (usize o = 0u; o < o_outer; ++o) {
        const usize src_o = o * n_slice * b_inner;
        const usize dst_o = o * out_n * b_inner;
        for (usize k = 0u; k < out_n; ++k) {
            const T* s0 = src + src_o + k * b_inner;
            const T* s1 = s0 + b_inner;
            T* d = dst + dst_o + k * b_inner;
            for (usize bi = 0u; bi < b_inner; ++bi) {
                d[bi] = s1[bi] - s0[bi];
            }
        }
    }
}

template void diff_bno<f32>(const f32*, usize, usize, usize, f32*) noexcept;
template void diff_bno<f64>(const f64*, usize, usize, usize, f64*) noexcept;

} // namespace keel::vmath
