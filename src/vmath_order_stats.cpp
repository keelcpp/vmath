#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/atomic.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/thread_pool.h"
#include "keel/vmath.h"

namespace keel::vmath {

f64 slice_quantile(f64* s, usize n, f64 p) noexcept {
    if (n == 0) return Limits<f64>::quiet_nan();
    if (n == 1) return s[0];
    const f64 q = p * as<f64>(n) + 0.5;
    if (q <= 1.0) return *keel::min_element(s, s + n);
    if (q >= as<f64>(n)) return *keel::max_element(s, s + n);
    const usize lo = as<usize>(keel::floor(q)) - 1u;
    const f64 frac = q - keel::floor(q);
    keel::nth_element(s, s + lo, s + n);
    const f64 a = s[lo];
    const f64 b = *keel::min_element(s + lo + 1u, s + n);
    return a + frac * (b - a);
}

namespace {

inline constexpr u64 encode_ord_f64(f64 v) noexcept {
    const u64 u = keel::bit_cast<u64>(v);
    const u64 mask = ((u >> 63u) != 0ULL) ? 0xFFFFFFFFFFFFFFFFULL : 0x8000000000000000ULL;
    return u ^ mask;
}

inline constexpr f64 decode_ord_f64(u64 k) noexcept {
    const u64 mask = ((k >> 63u) != 0ULL) ? 0x8000000000000000ULL : 0xFFFFFFFFFFFFFFFFULL;
    return keel::bit_cast<f64>(k ^ mask);
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(push)
#pragma warning(disable : 4324)
#endif
struct alignas(kCacheLineSize) SelectThreadHist {
    usize h[65536];
    u64 min_k;
    u64 max_k;
};
#if defined(_MSC_VER) && !defined(__clang__)
#pragma warning(pop)
#endif

void select_rank_pair_from_hist0(
    const f64* src,
    usize n,
    const usize* hist0,
    usize rank,
    bool want_next,
    SelectThreadHist* work,
    u32 req_threads,
    ArenaTemp& scratch,
    f64& out_lo,
    f64& out_hi,
    bool& got_both
) noexcept {
    got_both = false;
    usize cum = 0;
    usize b0 = 0;
    for (; b0 < 65536u; ++b0) {
        if (cum + hist0[b0] > rank) break;
        cum += hist0[b0];
    }
    usize rem = rank - cum;
    usize cnt = hist0[b0];
    u64 prefix_val = as<u64>(b0) << 48u;
    u32 shift = 48u;

    constexpr usize kGatherCutoff = 32768u;

    while (true) {
        if (cnt <= kGatherCutoff) {
            usize t_counts[16]{};
            usize t_offs[16]{};
            auto sub = scratch.alloc_slice<u64>(cnt, kCacheLineSize);
            const u64 target_prefix = prefix_val >> shift;

            keel::parallel_team(req_threads, [&](u32 tid, u32 nt, TeamBarrier& barrier) noexcept {
                u32 sense = 0u;
                const usize chunk = (n + as<usize>(nt) - 1u) / as<usize>(nt);
                const usize c0 = keel::min(n, as<usize>(tid) * chunk);
                const usize c1 = keel::min(n, c0 + chunk);

                usize my_cnt = 0;
                for (usize i = c0; i < c1; ++i) {
                    const u64 k = encode_ord_f64(src[i]);
                    if ((k >> shift) == target_prefix) ++my_cnt;
                }
                t_counts[tid] = my_cnt;
                barrier.wait(sense);
                if (tid == 0u) {
                    usize s = 0;
                    for (u32 t = 0; t < nt; ++t) {
                        t_offs[t] = s;
                        s += t_counts[t];
                    }
                }
                barrier.wait(sense);
                if (my_cnt > 0) {
                    u64* dst = sub.data() + t_offs[tid];
                    usize pos = 0;
                    for (usize i = c0; i < c1; ++i) {
                        const u64 k = encode_ord_f64(src[i]);
                        if ((k >> shift) == target_prefix) dst[pos++] = k;
                    }
                }
            });

            keel::nth_element(sub.data(), sub.data() + rem, sub.data() + cnt);
            out_lo = decode_ord_f64(sub[rem]);
            if (want_next && rem + 1u < cnt) {
                const u64 next_k = *keel::min_element(sub.data() + rem + 1u, sub.data() + cnt);
                out_hi = decode_ord_f64(next_k);
                got_both = true;
            }
            return;
        }

        if (shift == 0u) {
            out_lo = decode_ord_f64(prefix_val);
            if (want_next && rem + 1u < cnt) {
                out_hi = out_lo;
                got_both = true;
            }
            return;
        }

        const u32 next_shift = shift - 16u;
        const u64 target_prefix = prefix_val >> shift;
        u64 global_min = 0xFFFFFFFFFFFFFFFFULL;
        u64 global_max = 0ULL;

        keel::parallel_team(req_threads, [&](u32 tid, u32 nt, TeamBarrier& barrier) noexcept {
            u32 sense = 0u;
            const usize chunk = (n + as<usize>(nt) - 1u) / as<usize>(nt);
            const usize c0 = keel::min(n, as<usize>(tid) * chunk);
            const usize c1 = keel::min(n, c0 + chunk);

            SelectThreadHist& my = work[tid];
            keel::mem_zero(my.h, sizeof(my.h));
            u64 lmin = 0xFFFFFFFFFFFFFFFFULL;
            u64 lmax = 0ULL;

            for (usize i = c0; i < c1; ++i) {
                const u64 k = encode_ord_f64(src[i]);
                if ((k >> shift) == target_prefix) {
                    my.h[as<usize>((k >> next_shift) & 0xFFFFULL)] += 1u;
                    if (k < lmin) lmin = k;
                    if (k > lmax) lmax = k;
                }
            }
            my.min_k = lmin;
            my.max_k = lmax;
            barrier.wait(sense);
            if (tid == 0u) {
                for (u32 t = 0; t < nt; ++t) {
                    if (work[t].min_k < global_min) global_min = work[t].min_k;
                    if (work[t].max_k > global_max) global_max = work[t].max_k;
                    if (t > 0u) {
                        for (usize b = 0; b < 65536u; ++b) work[0].h[b] += work[t].h[b];
                    }
                }
            }
        });

        if (global_min == global_max) {
            out_lo = decode_ord_f64(global_min);
            if (want_next && rem + 1u < cnt) {
                out_hi = out_lo;
                got_both = true;
            }
            return;
        }

        usize sub_cum = 0;
        usize b_next = 0;
        for (; b_next < 65536u; ++b_next) {
            if (sub_cum + work[0].h[b_next] > rem) break;
            sub_cum += work[0].h[b_next];
        }
        rem -= sub_cum;
        cnt = work[0].h[b_next];
        prefix_val |= (as<u64>(b_next) << next_shift);
        shift = next_shift;
    }
}

} // namespace

f64 median_readonly(const f64* src, usize n) noexcept {
    if (n == 0) return Limits<f64>::quiet_nan();
    if (n == 1) return src[0];

    const u32 hw = keel::hardware_concurrency();
    if (n < 65536u || hw <= 1u || keel::in_parallel_region()) {
        for (usize i = 0; i < n; ++i) {
            if (keel::is_nan(src[i])) return Limits<f64>::quiet_nan();
        }
        ArenaTemp scratch = keel::get_scratch();
        auto buf = scratch.copy_slice(ArrayRef<f64>(src, n));
        f64* data = buf.data();
        const usize mid = n / 2u;
        keel::nth_element(data, data + mid, data + n);
        if ((n & 1u) != 0u) return data[mid];
        const f64 upper = data[mid];
        const f64 lower = *keel::max_element(data, data + mid);
        return 0.5 * (lower + upper);
    }

    const u32 req_threads = keel::min<u32>(hw, 8u);
    ArenaTemp scratch = keel::get_scratch();
    auto work_slice = scratch.alloc_slice<SelectThreadHist>(as<usize>(req_threads), kCacheLineSize);
    auto hist0_slice = scratch.alloc_slice<usize>(65536u, kCacheLineSize);
    SelectThreadHist* work = work_slice.data();
    usize* hist0 = hist0_slice.data();

    Atomic<u32> has_nan{0u};

    keel::parallel_team(req_threads, [&](u32 tid, u32 nt, TeamBarrier& barrier) noexcept {
        u32 sense = 0u;
        const usize chunk = (n + as<usize>(nt) - 1u) / as<usize>(nt);
        const usize c0 = keel::min(n, as<usize>(tid) * chunk);
        const usize c1 = keel::min(n, c0 + chunk);

        SelectThreadHist& my = work[tid];
        keel::mem_zero(my.h, sizeof(my.h));
        bool local_nan = false;

        for (usize i = c0; i < c1; ++i) {
            const u64 u = keel::bit_cast<u64>(src[i]);
            if ((u << 1u) > 0xFFE0000000000000ULL) {
                local_nan = true;
                break;
            }
            const u64 k = encode_ord_f64(src[i]);
            my.h[as<usize>(k >> 48u)] += 1u;
        }
        if (local_nan) has_nan.store(1u, MemoryOrder::Relaxed);
        barrier.wait(sense);
        if (has_nan.load(MemoryOrder::Relaxed) != 0u) return;

        const usize b_chunk = (65536u + as<usize>(nt) - 1u) / as<usize>(nt);
        const usize b0 = keel::min<usize>(65536u, as<usize>(tid) * b_chunk);
        const usize b1 = keel::min<usize>(65536u, b0 + b_chunk);
        for (usize b = b0; b < b1; ++b) {
            usize s = 0;
            for (u32 t = 0; t < nt; ++t) s += work[t].h[b];
            hist0[b] = s;
        }
    });

    if (has_nan.load(MemoryOrder::Relaxed) != 0u) return Limits<f64>::quiet_nan();

    if ((n & 1u) != 0u) {
        f64 lo = 0.0;
        f64 hi = 0.0;
        bool both = false;
        select_rank_pair_from_hist0(src, n, hist0, n / 2u, false, work, req_threads, scratch, lo, hi, both);
        return lo;
    }

    const usize rank_lo = n / 2u - 1u;
    f64 lo = 0.0;
    f64 hi = 0.0;
    bool both = false;
    select_rank_pair_from_hist0(src, n, hist0, rank_lo, true, work, req_threads, scratch, lo, hi, both);
    if (both) return 0.5 * (lo + hi);

    f64 dummy = 0.0;
    bool dummy_both = false;
    select_rank_pair_from_hist0(src, n, hist0, rank_lo + 1u, false, work, req_threads, scratch, hi, dummy, dummy_both);
    return 0.5 * (lo + hi);
}

bool edges_are_uniform(const f64* edges, usize n_edges, f64& out_step) noexcept {
    if (n_edges < 3u) return false;
    const f64 step = edges[1] - edges[0];
    if (!(step > 0.0)) return false;
    const f64 tol = keel::abs(step) * 1e-12;
    for (usize i = 2u; i < n_edges; ++i) {
        const f64 g = edges[i] - edges[i - 1u];
        if (keel::abs(g - step) > tol) return false;
    }
    out_step = step;
    return true;
}

void histcounts_1d(
    const f64* x,
    usize n,
    const f64* edges,
    usize n_edges,
    f64* counts_out,
    usize* bin_idx_out
) noexcept {
    if (n_edges < 2u) return;
    const usize n_bins = n_edges - 1u;
    if (counts_out != nullptr) {
        keel::fill_n(counts_out, n_bins, 0.0);
    }
    if (n == 0u) return;

    const f64 e0 = edges[0];
    const f64 e_last = edges[n_bins];
    f64 step = 0.0;
    if (edges_are_uniform(edges, n_edges, step)) {
        const f64 inv_step = 1.0 / step;
        for (usize i = 0u; i < n; ++i) {
            const f64 v = x[i];
            if (v >= e0 && v <= e_last) {
                usize bin = (v == e_last) ? (n_bins - 1u) : as<usize>((v - e0) * inv_step);
                if (bin >= n_bins) bin = n_bins - 1u;
                if (counts_out != nullptr) counts_out[bin] += 1.0;
                if (bin_idx_out != nullptr) bin_idx_out[i] = bin;
            } else if (bin_idx_out != nullptr) {
                bin_idx_out[i] = Limits<usize>::kMax;
            }
        }
        return;
    }

    if (n_bins <= 8u) {
        for (usize i = 0u; i < n; ++i) {
            const f64 v = x[i];
            if (!(v >= e0 && v <= e_last)) {
                if (bin_idx_out != nullptr) bin_idx_out[i] = Limits<usize>::kMax;
                continue;
            }
            usize bin = 0u;
            if (v == e_last) {
                bin = n_bins - 1u;
            } else {
                while (bin + 1u < n_bins && edges[bin + 1u] <= v) ++bin;
            }
            if (counts_out != nullptr) counts_out[bin] += 1.0;
            if (bin_idx_out != nullptr) bin_idx_out[i] = bin;
        }
        return;
    }

    for (usize i = 0u; i < n; ++i) {
        const f64 v = x[i];
        if (!(v >= e0 && v <= e_last)) {
            if (bin_idx_out != nullptr) bin_idx_out[i] = Limits<usize>::kMax;
            continue;
        }
        usize bin = 0u;
        if (v == e_last) {
            bin = n_bins - 1u;
        } else {
            const f64* it = keel::upper_bound(edges, edges + n_edges, v);
            bin = as<usize>(it - edges) - 1u;
        }
        if (counts_out != nullptr) counts_out[bin] += 1.0;
        if (bin_idx_out != nullptr) bin_idx_out[i] = bin;
    }
}

usize compact_non_nan(f64* data, usize n) noexcept {
    usize w = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (!keel::is_nan(data[i])) {
            if (w != i) data[w] = data[i];
            ++w;
        }
    }
    return w;
}

usize compact_non_nan(const f64* in, f64* out, usize n) noexcept {
    usize w = 0u;
    for (usize i = 0u; i < n; ++i) {
        if (!keel::is_nan(in[i])) {
            out[w++] = in[i];
        }
    }
    return w;
}

i32 cmp_rows_colmajor(const f64* data, usize rows, usize cols,
                      usize row_a, usize row_b) noexcept {
    for (usize c = 0u; c < cols; ++c) {
        const f64 av = data[c * rows + row_a];
        const f64 bv = data[c * rows + row_b];
        const bool a_nan = keel::is_nan(av);
        const bool b_nan = keel::is_nan(bv);
        if (a_nan && b_nan) continue;
        if (a_nan) return 1;
        if (b_nan) return -1;
        if (av < bv) return -1;
        if (av > bv) return 1;
    }
    return 0;
}

i32 cmp_rows_by_keys_colmajor(const f64* data, usize rows, usize cols,
                              usize row_a, usize row_b,
                              const i32* signed_cols_1based, usize n_keys) noexcept {
    for (usize k = 0u; k < n_keys; ++k) {
        const i32 raw_col = signed_cols_1based[k];
        const bool desc = raw_col < 0;
        const usize c_idx = as<usize>(desc ? -raw_col : raw_col) - 1u;
        if (c_idx >= cols) continue;
        const f64 av = data[c_idx * rows + row_a];
        const f64 bv = data[c_idx * rows + row_b];
        const bool a_nan = keel::is_nan(av);
        const bool b_nan = keel::is_nan(bv);
        if (a_nan && b_nan) continue;
        if (a_nan) return desc ? -1 : 1;
        if (b_nan) return desc ? 1 : -1;
        if (av < bv) return desc ? 1 : -1;
        if (av > bv) return desc ? -1 : 1;
    }
    return 0;
}

bool row_has_nan_colmajor(const f64* data, usize rows, usize cols, usize row) noexcept {
    for (usize c = 0u; c < cols; ++c) {
        if (keel::is_nan(data[c * rows + row])) return true;
    }
    return false;
}

CoalescedBroadcast coalesce_broadcast_nd(ArrayRef<usize> dims_a,
                                           ArrayRef<usize> dims_b,
                                           ArrayRef<usize> out_dims) noexcept {
    CoalescedBroadcast cb{};
    const usize na = dims_a.size();
    const usize nb = dims_b.size();
    const usize n_out = out_dims.size();

    usize raw_a = 1u;
    usize raw_b = 1u;
    i32 m = 0;
    for (usize i = 0u; i < n_out; ++i) {
        const usize len = out_dims[i];
        const usize a_len = (i < na) ? dims_a[i] : 1u;
        const usize b_len = (i < nb) ? dims_b[i] : 1u;
        const usize eff_a = (a_len == 1u) ? 0u : raw_a;
        const usize eff_b = (b_len == 1u) ? 0u : raw_b;
        raw_a *= a_len;
        raw_b *= b_len;
        if (len == 1u) continue;
        if (m > 0 && eff_a == cb.stride_a[m - 1] * cb.dim[m - 1] &&
            eff_b == cb.stride_b[m - 1] * cb.dim[m - 1]) {
            cb.dim[m - 1] *= len;
        } else {
            if (as<usize>(m) >= kMaxBroadcastRank) break;
            cb.dim[m] = len;
            cb.stride_a[m] = eff_a;
            cb.stride_b[m] = eff_b;
            ++m;
        }
    }
    cb.ndim = m;
    return cb;
}

namespace {

template <RealScalar T>
T variance_mean_two_pass_impl(const T* p, usize n, i32 norm_flag, T* out_mean) noexcept {
    if (n == 0u) {
        if (out_mean != nullptr) *out_mean = Limits<T>::quiet_nan();
        return Limits<T>::quiet_nan();
    }
    const T mean_val = sum<T>(p, n) / as<T>(n);
    if (out_mean != nullptr) *out_mean = mean_val;
    if (n == 1u) return as<T>(0);
    const T ss = sum_sq_dev<T>(p, n, mean_val);
    const T denom = (norm_flag == 1) ? as<T>(n) : as<T>(n - 1u);
    return ss / denom;
}

template <RealScalar T>
T nan_variance_mean_two_pass_impl(const T* p, usize n, i32 norm_flag, T* out_mean) noexcept {
    if (n == 0u) {
        if (out_mean != nullptr) *out_mean = Limits<T>::quiet_nan();
        return Limits<T>::quiet_nan();
    }
    const NanSumCount<T> sc = nan_sum_count<T>(p, n);
    if (sc.count == 0u) {
        if (out_mean != nullptr) *out_mean = Limits<T>::quiet_nan();
        return Limits<T>::quiet_nan();
    }
    const T mean_val = sc.sum / as<T>(sc.count);
    if (out_mean != nullptr) *out_mean = mean_val;
    if (sc.count == 1u) return as<T>(0);
    const T ss = nan_sum_sq_dev<T>(p, n, mean_val);
    const T denom = (norm_flag == 1) ? as<T>(sc.count) : as<T>(sc.count - 1u);
    return ss / denom;
}

} // namespace

f64 variance_two_pass(const f64* p, usize n, i32 norm_flag) noexcept {
    return variance_mean_two_pass_impl<f64>(p, n, norm_flag, nullptr);
}

f64 nan_variance_two_pass(const f64* p, usize n, i32 norm_flag) noexcept {
    return nan_variance_mean_two_pass_impl<f64>(p, n, norm_flag, nullptr);
}

f32 variance_mean_two_pass_f32(const f32* p, usize n, i32 norm_flag, f32* out_mean) noexcept {
    return variance_mean_two_pass_impl<f32>(p, n, norm_flag, out_mean);
}

f64 variance_mean_two_pass_f64(const f64* p, usize n, i32 norm_flag, f64* out_mean) noexcept {
    return variance_mean_two_pass_impl<f64>(p, n, norm_flag, out_mean);
}

f32 nan_variance_mean_two_pass_f32(const f32* p, usize n, i32 norm_flag, f32* out_mean) noexcept {
    return nan_variance_mean_two_pass_impl<f32>(p, n, norm_flag, out_mean);
}

f64 nan_variance_mean_two_pass_f64(const f64* p, usize n, i32 norm_flag, f64* out_mean) noexcept {
    return nan_variance_mean_two_pass_impl<f64>(p, n, norm_flag, out_mean);
}

} // namespace keel::vmath
