# keel_vmath

**keel_vmath** (`keel::vmath`) is a zero-STL, exception/RTTI-neutral C++20 SIMD and multi-threaded vector math library built on [`keel`](https://github.com/keelcpp/keel) and [Google Highway](https://github.com/google/highway).

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Features

- **Full `f32`, `f64`, `c32`, and `c64` vector math**: Trigonometric (`sin`, `cos`, `sincos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `hypot`), degree & $\pi$-scaled (`sind`..`atan2d`, `sinpi`, `cospi`), reciprocal trig, hyperbolic, exponential/logarithmic (`exp`, `exp2`, `expm1`, `log`, `log2`, `log10`, `log1p`), roots/powers, IEEE-754/MATLAB rounding (`ceil`, `floor`, `trunc`, `round`), modulo (`mod`, `rem`), and coordinate transforms (`pol2cart`, `cart2pol`).
- **Single-pass optimistic domain-checked kernels** (`try_asin`, `try_acos`, `try_atanh`, `try_acosh`, `try_sqrt`, `try_log`, `try_log2`, `try_log10`, `try_log1p`): zero pre-scan overhead for in-domain real arrays, with early atomic bailout on complex-promoting inputs.
- **Interleaved complex SIMD** (`c32` / `c64`) and fast `all_imag_zero` predicate.
- **Fused affine & shift-divide kernels** (`unary_affine`, `unary_shift_div`, `try_unary_affine`, `try_unary_shift_div`).
- **Dual backend**: Runtime-dispatched Google Highway SIMD (`KEEL_VMATH_WITH_HIGHWAY=ON`) + portable scalar fallback (`OFF`), parallelized via `keel::parallel_for` (`KEEL_VMATH_WITH_THREADS=ON`).

## License

Zero-Clause BSD ([0BSD](LICENSE)).
