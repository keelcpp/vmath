#pragma once

#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/thread_pool.h"

namespace keel::vmath {

// ============================================================================
// 1. Rank-Agnostic B x N x O Slice Visitor
// ============================================================================

// Visits every slice along an arbitrary middle axis in a column-major B x N x O tensor.
// When B == 1, copies each contiguous slice into a mutable scratch buffer before calling
// `fn(out_idx, slice_ptr, n_slice)`. When B > 1, uses 32x32 cache-blocked transpose gather.
template <typename T, typename SliceFn>
void for_each_slice_bno(const T* src, usize b_inner, usize n_slice, usize o_outer,
                        SliceFn&& fn, Allocator* scratch_alloc = nullptr) {
    if (b_inner == 0u || o_outer == 0u) return;
    if (n_slice == 0u) {
        const usize n_out = b_inner * o_outer;
        T* empty_ptr = nullptr;
        for (usize idx = 0u; idx < n_out; ++idx) {
            fn(idx, empty_ptr, usize{0});
        }
        return;
    }
    if (src == nullptr) return;

    const usize total = b_inner * n_slice * o_outer;

    if (b_inner == 1u) {
#ifdef KEEL_VMATH_WITH_THREADS
        if (total >= 32768u && o_outer >= 2u) {
            keel::parallel_for(o_outer, usize{2},
                [&](usize o0, usize o1) {
                    ArenaTemp w_arena = keel::get_scratch();
                    if constexpr (IsTriviallyDestructible<T>) {
                        MutArrayRef<T> buf = w_arena.alloc_slice<T>(n_slice);
                        T* s_ptr = buf.data();
                        for (usize o = o0; o < o1; ++o) {
                            const usize base = o * n_slice;
                            keel::copy_n(src + base, n_slice, s_ptr);
                            fn(o, s_ptr, n_slice);
                        }
                    } else {
                        Array<T> buf(n_slice, w_arena.allocator());
                        T* s_ptr = buf.data();
                        for (usize o = o0; o < o1; ++o) {
                            const usize base = o * n_slice;
                            keel::copy_n(src + base, n_slice, s_ptr);
                            fn(o, s_ptr, n_slice);
                        }
                    }
                },
                u32{6});
            return;
        }
#endif
        ArenaTemp src_scratch = keel::get_scratch(scratch_alloc);
        if constexpr (IsTriviallyDestructible<T>) {
            MutArrayRef<T> buf = src_scratch.alloc_slice<T>(n_slice);
            T* s_ptr = buf.data();
            for (usize o = 0u; o < o_outer; ++o) {
                const usize base = o * n_slice;
                keel::copy_n(src + base, n_slice, s_ptr);
                fn(o, s_ptr, n_slice);
            }
        } else {
            Array<T> buf(n_slice, src_scratch.allocator());
            T* s_ptr = buf.data();
            for (usize o = 0u; o < o_outer; ++o) {
                const usize base = o * n_slice;
                keel::copy_n(src + base, n_slice, s_ptr);
                fn(o, s_ptr, n_slice);
            }
        }
        return;
    }

    constexpr usize kTileB = 32u;
    constexpr usize kTileK = 32u;
    const usize n_b_tiles = (b_inner + kTileB - 1u) / kTileB;
    const usize n_tasks = o_outer * n_b_tiles;

    auto run_tile_range = [&](usize t0, usize t1, ArenaTemp& arena) {
        const usize buf_cap = keel::min(b_inner, kTileB) * n_slice;
        auto fill_and_visit = [&](T* t_ptr) {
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
                    const usize out_idx = o * b_inner + b0 + db;
                    fn(out_idx, t_ptr + db * n_slice, n_slice);
                }
            }
        };

        if constexpr (IsTriviallyDestructible<T>) {
            MutArrayRef<T> tile_buf = arena.alloc_slice<T>(buf_cap);
            fill_and_visit(tile_buf.data());
        } else {
            Array<T> tile_buf(buf_cap, arena.allocator());
            fill_and_visit(tile_buf.data());
        }
    };

#ifdef KEEL_VMATH_WITH_THREADS
    if (total >= 32768u && n_tasks >= 2u) {
        keel::parallel_for(n_tasks, usize{2},
            [&](usize t0, usize t1) {
                ArenaTemp w_arena = keel::get_scratch();
                run_tile_range(t0, t1, w_arena);
            },
            u32{6});
        return;
    }
#else
    keel::unused(total);
#endif
    ArenaTemp scratch = keel::get_scratch(scratch_alloc);
    run_tile_range(0u, n_tasks, scratch);
}

// ============================================================================
// 2. Sum & Mean Reductions (1-D and Strided B x N x O)
// ============================================================================

struct SumCount64 {
    f64 sum;
    usize count;
};

[[nodiscard]] f64 sum_f32_as_f64(const f32* p, usize n) noexcept;
[[nodiscard]] f64 sum_f32_as_f64(const f32* p, usize n, bool omit_nan) noexcept;
[[nodiscard]] f64 sum_f32_as_f64_parallel(const f32* p, usize n, bool omit_nan = false,
                                          u32 max_workers = 6u) noexcept;
[[nodiscard]] f64 sum_f64_parallel(const f64* p, usize n, u32 max_workers = 6u) noexcept;
[[nodiscard]] SumCount64 nan_sum_count_f64_parallel(const f64* p, usize n,
                                                    u32 max_workers = 6u) noexcept;
[[nodiscard]] SumCount64 nan_sum_count_f32_as_f64_parallel(const f32* p, usize n,
                                                           u32 max_workers = 6u) noexcept;

void reduce_sum_mean_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                             bool is_mean, bool omit_nan, f64* dst, u32 max_workers = 6u) noexcept;
void reduce_sum_mean_bno_f32_to_f64(const f32* src, usize b_inner, usize n_slice, usize o_outer,
                                    bool is_mean, bool omit_nan, f64* dst, u32 max_workers = 6u) noexcept;
void reduce_sum_mean_bno_u8_to_f64(const u8* src, usize b_inner, usize n_slice, usize o_outer,
                                   bool is_mean, f64* dst, u32 max_workers = 6u) noexcept;

template <typename SrcT, typename InitFn, typename AccumFn, typename FinalFn>
[[nodiscard]] inline auto reduce_1d_op(const SrcT* src, usize n,
                                       InitFn init_fn, AccumFn accum_fn, FinalFn final_fn) noexcept {
    auto acc = init_fn();
    if (src != nullptr) {
        for (usize i = 0u; i < n; ++i) {
            acc = accum_fn(acc, src[i]);
        }
    }
    return final_fn(acc, n);
}

// Generic parallel strip-mined B x N x O accumulator reduction (covers sum/prod/mean/omitnan).
template <typename SrcT, typename OutT, typename InitFn, typename AccumFn, typename FinalFn>
inline void reduce_bno_op(const SrcT* src, usize b_inner, usize n_slice, usize o_outer,
                          OutT* dst, usize par_thresh,
                          InitFn init_fn, AccumFn accum_fn, FinalFn final_fn,
                          u32 max_workers = 6u) noexcept {
    if (b_inner == 0u || o_outer == 0u || dst == nullptr) return;
    using AccT = RemoveCvRef<decltype(init_fn())>;
    if (n_slice == 0u || src == nullptr) {
        const usize n_out = b_inner * o_outer;
        for (usize idx = 0u; idx < n_out; ++idx) {
            dst[idx] = final_fn(init_fn());
        }
        return;
    }

    const usize total = b_inner * n_slice * o_outer;
    if (b_inner == 1u) {
        const usize thresh = (total >= par_thresh && o_outer >= 2u && max_workers != 1u)
                                 ? usize{2}
                                 : (o_outer + usize{1});
        keel::parallel_for(o_outer, thresh,
            [=](usize o0, usize o1) noexcept {
                for (usize o = o0; o < o1; ++o) {
                    const usize base_off = o * n_slice;
                    AccT acc = init_fn();
                    for (usize k = 0u; k < n_slice; ++k) {
                        acc = accum_fn(acc, src[base_off + k]);
                    }
                    dst[o] = final_fn(acc);
                }
            },
            max_workers);
        return;
    }

    constexpr usize kStrip = 128u;
    const usize n_strips = (b_inner + kStrip - 1u) / kStrip;
    const usize n_tasks = o_outer * n_strips;
    const usize thresh = (total >= par_thresh && n_tasks >= 2u && max_workers != 1u)
                             ? usize{2}
                             : (n_tasks + usize{1});
    keel::parallel_for(n_tasks, thresh,
        [=](usize t0, usize t1) noexcept {
            AccT acc_buf[kStrip];
            for (usize t = t0; t < t1; ++t) {
                const usize o = t / n_strips;
                const usize s = t % n_strips;
                const usize b0 = s * kStrip;
                const usize len = keel::min(kStrip, b_inner - b0);
                for (usize i = 0u; i < len; ++i) acc_buf[i] = init_fn();
                const usize base_off = o * n_slice * b_inner + b0;
                for (usize k = 0u; k < n_slice; ++k) {
                    const usize row_off = base_off + k * b_inner;
                    for (usize i = 0u; i < len; ++i) {
                        acc_buf[i] = accum_fn(acc_buf[i], src[row_off + i]);
                    }
                }
                const usize out_off = o * b_inner + b0;
                for (usize i = 0u; i < len; ++i) {
                    dst[out_off + i] = final_fn(acc_buf[i]);
                }
            }
        },
        max_workers);
}

// ============================================================================
// 3. Min / Max Reductions with 1-Based Indices
// ============================================================================

enum class MinMaxCompareMode : u8 { Auto = 0, Real = 1, Abs = 2 };

template <typename T>
void reduce_minmax_1d(const T* src, usize n, bool is_max, bool omit_nan,
                      T& out_val, f64& out_idx_1based, u32 max_workers = 6u,
                      MinMaxCompareMode cmp_mode = MinMaxCompareMode::Auto) noexcept;

template <typename T>
void reduce_minmax_bno(const T* src, usize b_inner, usize n_slice, usize o_outer,
                       bool is_max, bool omit_nan, T* dst_val, f64* dst_idx_1based,
                       u32 max_workers = 6u,
                       MinMaxCompareMode cmp_mode = MinMaxCompareMode::Auto) noexcept;

extern template void reduce_minmax_1d<f64>(const f64*, usize, bool, bool, f64&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<f32>(const f32*, usize, bool, bool, f32&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<i8>(const i8*, usize, bool, bool, i8&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<i16>(const i16*, usize, bool, bool, i16&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<i32>(const i32*, usize, bool, bool, i32&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<i64>(const i64*, usize, bool, bool, i64&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<u8>(const u8*, usize, bool, bool, u8&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<u16>(const u16*, usize, bool, bool, u16&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<u32>(const u32*, usize, bool, bool, u32&, f64&, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_1d<u64>(const u64*, usize, bool, bool, u64&, f64&, u32, MinMaxCompareMode) noexcept;

extern template void reduce_minmax_bno<f64>(const f64*, usize, usize, usize, bool, bool, f64*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<f32>(const f32*, usize, usize, usize, bool, bool, f32*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<i8>(const i8*, usize, usize, usize, bool, bool, i8*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<i16>(const i16*, usize, usize, usize, bool, bool, i16*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<i32>(const i32*, usize, usize, usize, bool, bool, i32*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<i64>(const i64*, usize, usize, usize, bool, bool, i64*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<u8>(const u8*, usize, usize, usize, bool, bool, u8*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<u16>(const u16*, usize, usize, usize, bool, bool, u16*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<u32>(const u32*, usize, usize, usize, bool, bool, u32*, f64*, u32, MinMaxCompareMode) noexcept;
extern template void reduce_minmax_bno<u64>(const u64*, usize, usize, usize, bool, bool, u64*, f64*, u32, MinMaxCompareMode) noexcept;

void reduce_minmax_complex_1d(const c32* src, usize n, bool is_max, bool omit_nan,
                              c32& out_val, f64& out_idx_1based,
                              MinMaxCompareMode cmp_mode = MinMaxCompareMode::Auto) noexcept;
void reduce_minmax_complex_1d(const c64* src, usize n, bool is_max, bool omit_nan,
                              c64& out_val, f64& out_idx_1based,
                              MinMaxCompareMode cmp_mode = MinMaxCompareMode::Auto) noexcept;
void reduce_minmax_complex_bno(const c32* src, usize b_inner, usize n_slice, usize o_outer,
                               bool is_max, bool omit_nan, c32* dst_val, f64* dst_idx_1based,
                               MinMaxCompareMode cmp_mode = MinMaxCompareMode::Auto) noexcept;
void reduce_minmax_complex_bno(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                               bool is_max, bool omit_nan, c64* dst_val, f64* dst_idx_1based,
                               MinMaxCompareMode cmp_mode = MinMaxCompareMode::Auto) noexcept;

// ============================================================================
// 4. Strided B x N x O Logical Any / All Reductions
// ============================================================================

void reduce_any_all_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                            bool is_any, u8* dst) noexcept;
void reduce_any_all_bno_u8(const u8* src, usize b_inner, usize n_slice, usize o_outer,
                           bool is_any, u8* dst) noexcept;
void reduce_any_all_bno_c32(const c32* src, usize b_inner, usize n_slice, usize o_outer,
                            bool is_any, u8* dst) noexcept;
void reduce_any_all_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                            bool is_any, u8* dst) noexcept;

// ============================================================================
// 5. Cumulative Scans & Discrete Differences (B x N x O)
// ============================================================================

enum class CumScanOp : u8 { Sum = 0, Prod = 1, Min = 2, Max = 3 };

void cumscan_bno_f32(CumScanOp op, const f32* src, usize b_inner, usize n_slice, usize o_outer,
                     bool reverse, bool omit_nan, f32* dst) noexcept;
void cumscan_bno_f64(CumScanOp op, const f64* src, usize b_inner, usize n_slice, usize o_outer,
                     bool reverse, bool omit_nan, f64* dst) noexcept;
void cumscan_bno_c32(CumScanOp op, const c32* src, usize b_inner, usize n_slice, usize o_outer,
                     bool reverse, bool omit_nan, c32* dst) noexcept;
void cumscan_bno_c64(CumScanOp op, const c64* src, usize b_inner, usize n_slice, usize o_outer,
                     bool reverse, bool omit_nan, c64* dst) noexcept;

template <typename IntT>
void cumscan_bno_int_sat(CumScanOp op, const IntT* src, usize b_inner, usize n_slice, usize o_outer,
                         bool reverse, IntT* dst) noexcept;

extern template void cumscan_bno_int_sat<i8>(CumScanOp, const i8*, usize, usize, usize, bool, i8*) noexcept;
extern template void cumscan_bno_int_sat<i16>(CumScanOp, const i16*, usize, usize, usize, bool, i16*) noexcept;
extern template void cumscan_bno_int_sat<i32>(CumScanOp, const i32*, usize, usize, usize, bool, i32*) noexcept;
extern template void cumscan_bno_int_sat<i64>(CumScanOp, const i64*, usize, usize, usize, bool, i64*) noexcept;
extern template void cumscan_bno_int_sat<u8>(CumScanOp, const u8*, usize, usize, usize, bool, u8*) noexcept;
extern template void cumscan_bno_int_sat<u16>(CumScanOp, const u16*, usize, usize, usize, bool, u16*) noexcept;
extern template void cumscan_bno_int_sat<u32>(CumScanOp, const u32*, usize, usize, usize, bool, u32*) noexcept;
extern template void cumscan_bno_int_sat<u64>(CumScanOp, const u64*, usize, usize, usize, bool, u64*) noexcept;

void diff_once_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer, f64* dst) noexcept;
void diff_once_bno_c32(const c32* src, usize b_inner, usize n_slice, usize o_outer, c32* dst) noexcept;
void diff_once_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer, c64* dst) noexcept;

template <typename IntT>
void diff_once_bno_int_sat(const IntT* src, usize b_inner, usize n_slice, usize o_outer, IntT* dst) noexcept;

extern template void diff_once_bno_int_sat<i8>(const i8*, usize, usize, usize, i8*) noexcept;
extern template void diff_once_bno_int_sat<i16>(const i16*, usize, usize, usize, i16*) noexcept;
extern template void diff_once_bno_int_sat<i32>(const i32*, usize, usize, usize, i32*) noexcept;
extern template void diff_once_bno_int_sat<i64>(const i64*, usize, usize, usize, i64*) noexcept;
extern template void diff_once_bno_int_sat<u8>(const u8*, usize, usize, usize, u8*) noexcept;
extern template void diff_once_bno_int_sat<u16>(const u16*, usize, usize, usize, u16*) noexcept;
extern template void diff_once_bno_int_sat<u32>(const u32*, usize, usize, usize, u32*) noexcept;
extern template void diff_once_bno_int_sat<u64>(const u64*, usize, usize, usize, u64*) noexcept;

// ============================================================================
// 6. Sorting, Row Permutations & Nonzero Counting / Indexing
// ============================================================================

enum class SortNanPlacement : u8 { Auto = 0, First = 1, Last = 2 };

template <typename T>
void sort_values_bno(const T* src, usize b_inner, usize n_slice, usize o_outer,
                     bool descend, SortNanPlacement nan_place, T* dst, u32 max_workers = 6u) noexcept;

extern template void sort_values_bno<f64>(const f64*, usize, usize, usize, bool, SortNanPlacement, f64*, u32) noexcept;
extern template void sort_values_bno<f32>(const f32*, usize, usize, usize, bool, SortNanPlacement, f32*, u32) noexcept;
extern template void sort_values_bno<i8>(const i8*, usize, usize, usize, bool, SortNanPlacement, i8*, u32) noexcept;
extern template void sort_values_bno<i16>(const i16*, usize, usize, usize, bool, SortNanPlacement, i16*, u32) noexcept;
extern template void sort_values_bno<i32>(const i32*, usize, usize, usize, bool, SortNanPlacement, i32*, u32) noexcept;
extern template void sort_values_bno<i64>(const i64*, usize, usize, usize, bool, SortNanPlacement, i64*, u32) noexcept;
extern template void sort_values_bno<u8>(const u8*, usize, usize, usize, bool, SortNanPlacement, u8*, u32) noexcept;
extern template void sort_values_bno<u16>(const u16*, usize, usize, usize, bool, SortNanPlacement, u16*, u32) noexcept;
extern template void sort_values_bno<u32>(const u32*, usize, usize, usize, bool, SortNanPlacement, u32*, u32) noexcept;
extern template void sort_values_bno<u64>(const u64*, usize, usize, usize, bool, SortNanPlacement, u64*, u32) noexcept;

void sort_with_indices_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                               bool descend, SortNanPlacement nan_place,
                               f64* dst_val, f64* dst_idx_1based, u32 max_workers = 6u) noexcept;

void sort_complex_bno(const c32* src, usize b_inner, usize n_slice, usize o_outer,
                      bool descend, SortNanPlacement nan_place,
                      c32* dst_val, f64* dst_idx_1based) noexcept;
void sort_complex_bno(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                      bool descend, SortNanPlacement nan_place,
                      c64* dst_val, f64* dst_idx_1based) noexcept;

void sortrows_perm_f64(const f64* data, usize rows, usize cols, ArrayRef<i32> signed_cols_1based,
                       usize* perm_out, Allocator* scratch_alloc = nullptr) noexcept;
void sortrows_perm_c32(const c32* data, usize rows, usize cols, ArrayRef<i32> signed_cols_1based,
                       usize* perm_out) noexcept;
void sortrows_perm_c64(const c64* data, usize rows, usize cols, ArrayRef<i32> signed_cols_1based,
                       usize* perm_out) noexcept;
void topkrows_perm_f64(const f64* data, usize rows, usize cols, usize k,
                       ArrayRef<usize> key_cols_0based, ArrayRef<u8> descend_flags,
                       usize* perm_out, Allocator* scratch_alloc = nullptr) noexcept;
void topkrows_perm_c32(const c32* data, usize rows, usize cols, usize k,
                       ArrayRef<usize> key_cols_0based, ArrayRef<u8> descend_flags,
                       bool compare_real_first, usize* perm_out,
                       Allocator* scratch_alloc = nullptr) noexcept;
void topkrows_perm_c64(const c64* data, usize rows, usize cols, usize k,
                       ArrayRef<usize> key_cols_0based, ArrayRef<u8> descend_flags,
                       bool compare_real_first, usize* perm_out,
                       Allocator* scratch_alloc = nullptr) noexcept;

template <typename T>
[[nodiscard]] usize count_nonzero(const T* data, usize n) noexcept;

extern template usize count_nonzero<f64>(const f64*, usize) noexcept;
extern template usize count_nonzero<f32>(const f32*, usize) noexcept;
extern template usize count_nonzero<c32>(const c32*, usize) noexcept;
extern template usize count_nonzero<c64>(const c64*, usize) noexcept;
extern template usize count_nonzero<i8>(const i8*, usize) noexcept;
extern template usize count_nonzero<i16>(const i16*, usize) noexcept;
extern template usize count_nonzero<i32>(const i32*, usize) noexcept;
extern template usize count_nonzero<i64>(const i64*, usize) noexcept;
extern template usize count_nonzero<u8>(const u8*, usize) noexcept;
extern template usize count_nonzero<u16>(const u16*, usize) noexcept;
extern template usize count_nonzero<u32>(const u32*, usize) noexcept;
extern template usize count_nonzero<u64>(const u64*, usize) noexcept;

void write_nonzero_1based_u8(const u8* data, usize n, f64* out_1based) noexcept;
void write_nonzero_1based_f64(const f64* data, usize n, f64* out_1based) noexcept;

// ============================================================================
// 7. Spacing & Grid Generators
// ============================================================================

[[nodiscard]] inline f64 logspace_adjust_pi_endpoint(f64 b, bool allow_single_pi = false) noexcept {
    if (b == kPi || (allow_single_pi && b == as<f64>(kPiF))) {
        return keel::log10(b);
    }
    return b;
}

void linspace_f64(f64 a, f64 b, usize n, f64* out) noexcept;
void linspace_c64(c64 d1, c64 d2, usize n, c64* out) noexcept;
void logspace_f64(f64 a, f64 b, usize n, f64* out) noexcept;
void logspace_c64(c64 d1, c64 d2, usize n, c64* out) noexcept;
void logspace_pi_f64(f64 d1, f64 d2, usize n, f64* out, bool allow_single_pi = false) noexcept;
void logspace_pi_c64(c64 d1, c64 d2, usize n, c64* out, bool allow_single_pi = false) noexcept;
void meshgrid_2d_f64(ArrayRef<f64> x, ArrayRef<f64> y, f64* x_out, f64* y_out) noexcept;
void meshgrid_3d_f64(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                     f64* x_out, f64* y_out, f64* z_out) noexcept;
void ndgrid_2d_f64(ArrayRef<f64> x, ArrayRef<f64> y, f64* x_out, f64* y_out) noexcept;
void ndgrid_3d_f64(ArrayRef<f64> x, ArrayRef<f64> y, ArrayRef<f64> z,
                     f64* x_out, f64* y_out, f64* z_out) noexcept;
void ndgrid_nd_f64(ArrayRef<ArrayRef<f64>> axes, ArrayRef<f64*> outs) noexcept;

// ============================================================================
// 8. Complex Pairing, Cumulative Helpers & Masked NaN Propagation
// ============================================================================

[[nodiscard]] bool cplxpair_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                                    f64 tol, c64* dst, Allocator* scratch_alloc = nullptr) noexcept;

void cum_propagate_nan_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer, f64* dst) noexcept;
void cum_propagate_nan_bno_c32(const c32* src, usize b_inner, usize n_slice, usize o_outer, c32* dst) noexcept;
void cum_propagate_nan_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer, c64* dst) noexcept;

void cum_extrema_indices_bno_f64(const f64* src, usize b_inner, usize n_slice, usize o_outer,
                                 bool is_max, bool reverse, bool include_nan, f64* out_idx_1based) noexcept;
void cum_extrema_indices_bno_c64(const c64* src, usize b_inner, usize n_slice, usize o_outer,
                                 bool is_max, bool reverse, bool include_nan, f64* out_idx_1based) noexcept;

void remap_linear_minmax_index_f64(f64* idx_1based, usize total,
                                   ArrayRef<usize> non_listed_dims, ArrayRef<usize> non_listed_strides,
                                   ArrayRef<usize> listed_dims, ArrayRef<usize> listed_strides) noexcept;

void mask_binary_includenan_f64(const f64* a, ArrayRef<usize> dims_a,
                                const f64* b, ArrayRef<usize> dims_b,
                                f64* dst, ArrayRef<usize> out_dims) noexcept;
void mask_binary_includenan_f32(const f32* a, ArrayRef<usize> dims_a,
                                const f32* b, ArrayRef<usize> dims_b,
                                f32* dst, ArrayRef<usize> out_dims) noexcept;

// ============================================================================
// 9. Bitwise N-D Broadcast & Checked Integer Kernels
// ============================================================================

enum class BitwiseBinaryOp : u8 { And = 0, Or = 1, Xor = 2 };

enum class BitwiseCheckStatus : u8 {
    Ok = 0,
    NonIntDouble = 1,
    OutOfRange = 2,
};

enum class BitsetStatus : u8 {
    Ok = 0,
    BitOutOfRange = 1,
    BadBitVal = 2,
};

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
[[nodiscard]] BitwiseCheckStatus try_double_to_int_checked(const f64* src, IntT* dst, usize n) noexcept;

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
void bit_binary_nd(BitwiseBinaryOp op,
                   const IntT* a, ArrayRef<usize> dims_a,
                   const IntT* b, ArrayRef<usize> dims_b,
                   IntT* out, ArrayRef<usize> out_dims) noexcept;

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
void bit_not_n(const IntT* src, IntT* dst, usize n) noexcept;

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
void bit_cmp_width_n(const IntT* src, IntT* dst, usize n, i32 width) noexcept;

[[nodiscard]] BitwiseCheckStatus try_bit_cmp_width_f64(const f64* src, f64* dst, usize n, i32 width) noexcept;

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
[[nodiscard]] bool bitshift_broadcast_nd(const IntT* a, ArrayRef<usize> dims_a,
                                         const f64* k, ArrayRef<usize> dims_k,
                                         IntT* out, ArrayRef<usize> out_dims) noexcept;

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
[[nodiscard]] bool bitget_broadcast_nd(const IntT* a, ArrayRef<usize> dims_a,
                                       const f64* bit, ArrayRef<usize> dims_bit,
                                       IntT* out, ArrayRef<usize> out_dims) noexcept;

template <typename IntT>
    requires(IsIntegral<IntT> && !IsSame<RemoveCv<IntT>, bool>)
[[nodiscard]] BitsetStatus bitset_broadcast_nd(const IntT* a, ArrayRef<usize> dims_a,
                                               const f64* bit, ArrayRef<usize> dims_bit,
                                               const f64* val, ArrayRef<usize> dims_val,
                                               IntT* out, ArrayRef<usize> out_dims) noexcept;

#define KEEL_VMATH_BITWISE_EXTERN_FOR(IntT)                                                               \
    extern template BitwiseCheckStatus try_double_to_int_checked<IntT>(                                   \
        const f64*, IntT*, usize) noexcept;                                                               \
    extern template void bit_binary_nd<IntT>(                                                             \
        BitwiseBinaryOp, const IntT*, ArrayRef<usize>, const IntT*, ArrayRef<usize>,                      \
        IntT*, ArrayRef<usize>) noexcept;                                                                 \
    extern template void bit_not_n<IntT>(const IntT*, IntT*, usize) noexcept;                             \
    extern template void bit_cmp_width_n<IntT>(const IntT*, IntT*, usize, i32) noexcept;                  \
    extern template bool bitshift_broadcast_nd<IntT>(                                                     \
        const IntT*, ArrayRef<usize>, const f64*, ArrayRef<usize>, IntT*, ArrayRef<usize>) noexcept;      \
    extern template bool bitget_broadcast_nd<IntT>(                                                       \
        const IntT*, ArrayRef<usize>, const f64*, ArrayRef<usize>, IntT*, ArrayRef<usize>) noexcept;      \
    extern template BitsetStatus bitset_broadcast_nd<IntT>(                                               \
        const IntT*, ArrayRef<usize>, const f64*, ArrayRef<usize>, const f64*, ArrayRef<usize>,           \
        IntT*, ArrayRef<usize>) noexcept;

KEEL_VMATH_BITWISE_EXTERN_FOR(i8)
KEEL_VMATH_BITWISE_EXTERN_FOR(i16)
KEEL_VMATH_BITWISE_EXTERN_FOR(i32)
KEEL_VMATH_BITWISE_EXTERN_FOR(i64)
KEEL_VMATH_BITWISE_EXTERN_FOR(u8)
KEEL_VMATH_BITWISE_EXTERN_FOR(u16)
KEEL_VMATH_BITWISE_EXTERN_FOR(u32)
KEEL_VMATH_BITWISE_EXTERN_FOR(u64)

#undef KEEL_VMATH_BITWISE_EXTERN_FOR

template <typename T>
void diff_bno(const T* src, usize b_inner, usize n_slice, usize o_outer, T* dst) noexcept;

extern template void diff_bno<f32>(const f32*, usize, usize, usize, f32*) noexcept;
extern template void diff_bno<f64>(const f64*, usize, usize, usize, f64*) noexcept;

} // namespace keel::vmath
