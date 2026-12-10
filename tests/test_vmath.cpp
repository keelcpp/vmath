#include "keel/array.h"
#include "keel/bits.h"
#include "keel/format.h"
#include "keel/math.h"
#include "keel/static_array.h"
#include "keel/vmath.h"
#include "keel/vmath_fused.h"

namespace {

using namespace keel;

// Compile-time ContiguousIn / ContiguousOut concept verification
static_assert(vmath::detail::ContiguousIn<Array<f64>&, f64>);
static_assert(vmath::detail::ContiguousIn<const Array<f64>&, f64>);
static_assert(vmath::detail::ContiguousIn<Array<f64>, f64>);
static_assert(vmath::detail::ContiguousIn<ArrayRef<f64>, f64>);
static_assert(vmath::detail::ContiguousIn<MutArrayRef<f64>, f64>);
static_assert(vmath::detail::ContiguousIn<StaticArray<f64, 4>&, f64>);
static_assert(vmath::detail::ContiguousIn<f64 (&)[4], f64>);
static_assert(vmath::detail::ContiguousIn<const f64 (&)[4], f64>);

static_assert(vmath::detail::ContiguousOut<Array<f64>&, f64>);
static_assert(vmath::detail::ContiguousOut<StaticArray<f64, 4>&, f64>);
static_assert(vmath::detail::ContiguousOut<MutArrayRef<f64>&, f64>);
static_assert(vmath::detail::ContiguousOut<MutArrayRef<f64>, f64>);
static_assert(vmath::detail::ContiguousOut<f64 (&)[4], f64>);

static_assert(!vmath::detail::ContiguousOut<const Array<f64>&, f64>);
static_assert(!vmath::detail::ContiguousOut<Array<f64>, f64>);
static_assert(!vmath::detail::ContiguousOut<ArrayRef<f64>, f64>);
static_assert(!vmath::detail::ContiguousOut<const f64 (&)[4], f64>);
static_assert(!vmath::detail::ContiguousOut<f64*, f64>);

i32 g_passed = 0;
i32 g_failed = 0;

void check_impl(bool cond, const char* expr, i32 line) noexcept {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        eprintln("FAIL line {}: {}", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

template <typename T>
bool near_rel_abs(T got, T ref, T rel_tol, T abs_tol) noexcept {
    if (is_nan(got) && is_nan(ref)) return true;
    if (is_inf(got) && is_inf(ref)) return signbit(got) == signbit(ref);
    const T diff = keel::abs(got - ref);
    return diff <= abs_tol + rel_tol * keel::abs(ref);
}

template <typename T>
void test_real_trig_suite() {
    constexpr usize kN = 10013; // crosses kTranscendentalThreshold (4096) + non-multiple SIMD tail
    Array<T> x;
    Array<T> x_unit;
    Array<T> x_deg;
    Array<T> x_pi;
    Array<T> y1;
    Array<T> y2;
    x.resize(kN);
    x_unit.resize(kN);
    x_deg.resize(kN);
    x_pi.resize(kN);
    y1.resize(kN);
    y2.resize(kN);

    for (usize i = 0; i < kN; ++i) {
        const f64 t = -25.0 + 50.0 * (as<f64>(i) / as<f64>(kN - 1));
        x[i] = as<T>(t);
        x_unit[i] = as<T>(-0.99 + 1.98 * (as<f64>(i) / as<f64>(kN - 1)));
        x_deg[i] = as<T>(-720.0 + 1440.0 * (as<f64>(i) / as<f64>(kN - 1)));
        x_pi[i] = as<T>(-16.0 + 32.0 * (as<f64>(i) / as<f64>(kN - 1)));
    }
    // Inject exact multiples of 90 deg and integer/half-integer pi multiples inside SIMD body & tail
    x_deg[0] = as<T>(0);
    x_deg[1] = as<T>(90);
    x_deg[2] = as<T>(180);
    x_deg[3] = as<T>(270);
    x_deg[4] = as<T>(-90);
    x_deg[5] = as<T>(-180);
    x_deg[kN - 1] = as<T>(360);

    x_pi[0] = as<T>(0);
    x_pi[1] = as<T>(0.5);
    x_pi[2] = as<T>(1);
    x_pi[3] = as<T>(-1);
    x_pi[4] = as<T>(-0.5);
    x_pi[kN - 1] = as<T>(2);

    const T rtol = IsSame<T, f64> ? as<T>(1e-13) : as<T>(2e-5f);
    const T atol = IsSame<T, f64> ? as<T>(1e-14) : as<T>(2e-6f);

    vmath::sin(x, y1);
    vmath::cos(x, y2);
    bool sin_ok = true;
    bool cos_ok = true;
    for (usize i = 0; i < kN; ++i) {
        if (!near_rel_abs(y1[i], keel::sin(x[i]), rtol, atol)) sin_ok = false;
        if (!near_rel_abs(y2[i], keel::cos(x[i]), rtol, atol)) cos_ok = false;
    }
    CHECK(sin_ok);
    CHECK(cos_ok);

    Array<T> sc_s;
    Array<T> sc_c;
    sc_s.resize(kN);
    sc_c.resize(kN);
    vmath::sincos(x, sc_s, sc_c);
    bool sincos_ok = true;
    for (usize i = 0; i < kN; ++i) {
        if (!near_rel_abs(sc_s[i], y1[i], rtol, atol) || !near_rel_abs(sc_c[i], y2[i], rtol, atol)) {
            sincos_ok = false;
        }
    }
    CHECK(sincos_ok);

    vmath::tan(x_unit, y1);
    bool tan_ok = true;
    for (usize i = 0; i < kN; ++i) {
        if (!near_rel_abs(y1[i], keel::tan(x_unit[i]), rtol, atol)) tan_ok = false;
    }
    CHECK(tan_ok);

    CHECK(vmath::try_asin(x_unit, y1));
    CHECK(vmath::try_acos(x_unit, y2));
    bool inv_ok = true;
    for (usize i = 0; i < kN; ++i) {
        if (!near_rel_abs(y1[i], keel::asin(x_unit[i]), rtol, atol)) inv_ok = false;
        if (!near_rel_abs(y2[i], keel::acos(x_unit[i]), rtol, atol)) inv_ok = false;
    }
    CHECK(inv_ok);

    // Out-of-domain must return false
    x_unit[kN / 2] = as<T>(1.5);
    CHECK(!vmath::try_asin(x_unit, y1));
    CHECK(!vmath::try_acos(x_unit, y2));
    x_unit[kN / 2] = Limits<T>::quiet_nan(); // NaN stays in real domain!
    CHECK(vmath::try_asin(x_unit, y1));
    CHECK(is_nan(y1[kN / 2]));

    // Degree exact multiples in SIMD body AND tail
    vmath::sind(x_deg, y1);
    vmath::cosd(x_deg, y2);
    CHECK(y1[0] == as<T>(0) && y1[1] == as<T>(1) && y1[2] == as<T>(0) && y1[3] == as<T>(-1));
    CHECK(y1[4] == as<T>(-1) && y1[5] == as<T>(0) && y1[kN - 1] == as<T>(0));
    CHECK(y2[0] == as<T>(1) && y2[1] == as<T>(0) && y2[2] == as<T>(-1) && y2[3] == as<T>(0));

    vmath::tand(x_deg, y1);
    CHECK(y1[0] == as<T>(0) && is_inf(y1[1]) && y1[1] > as<T>(0) && y1[2] == as<T>(0));
    CHECK(is_inf(y1[4]) && y1[4] < as<T>(0));

    // sinpi / cospi exact zeros & signs
    vmath::sinpi(x_pi, y1);
    vmath::cospi(x_pi, y2);
    CHECK(y1[0] == as<T>(0) && y1[1] == as<T>(1) && y1[2] == as<T>(0) && !signbit(y1[2]));
    CHECK(y1[3] == as<T>(0) && signbit(y1[3]) && y1[4] == as<T>(-1) && y1[kN - 1] == as<T>(0));
    CHECK(y2[0] == as<T>(1) && y2[1] == as<T>(0) && y2[2] == as<T>(-1) && y2[4] == as<T>(0) && !signbit(y2[4]));
}

template <typename T>
void test_exp_log_and_fused_suite() {
    constexpr usize kN = 9007;
    Array<T> x;
    Array<T> pos;
    Array<T> out1;
    Array<T> out2;
    x.resize(kN);
    pos.resize(kN);
    out1.resize(kN);
    out2.resize(kN);

    for (usize i = 0; i < kN; ++i) {
        x[i] = as<T>(-5.0 + 10.0 * (as<f64>(i) / as<f64>(kN - 1)));
        pos[i] = as<T>(0.01 + 20.0 * (as<f64>(i) / as<f64>(kN - 1)));
    }

    const T rtol = IsSame<T, f64> ? as<T>(1e-13) : as<T>(2e-5f);
    const T atol = IsSame<T, f64> ? as<T>(1e-14) : as<T>(2e-6f);

    vmath::exp(x, out1);
    vmath::exp2(x, out2);
    bool exp_ok = true;
    for (usize i = 0; i < kN; ++i) {
        if (!near_rel_abs(out1[i], keel::exp(x[i]), rtol, atol)) exp_ok = false;
        if (!near_rel_abs(out2[i], keel::exp2(x[i]), rtol, atol)) exp_ok = false;
    }
    CHECK(exp_ok);

    CHECK(vmath::try_log(pos, out1));
    CHECK(vmath::try_sqrt(pos, out2));
    bool log_sqrt_ok = true;
    for (usize i = 0; i < kN; ++i) {
        if (!near_rel_abs(out1[i], keel::log(pos[i]), rtol, atol)) log_sqrt_ok = false;
        if (!near_rel_abs(out2[i], keel::sqrt(pos[i]), rtol, atol)) log_sqrt_ok = false;
    }
    CHECK(log_sqrt_ok);

    pos[kN - 2] = as<T>(-0.1);
    CHECK(!vmath::try_log(pos, out1));
    CHECK(!vmath::try_sqrt(pos, out2));

    // Bit-identity check between unfused `t = x * scale + offset; sin(t)` and `unary_affine(Sin, ...)`
    const T scale = as<T>(2.25);
    const T offset = as<T>(-0.375);
    Array<T> inner;
    inner.resize(kN);
    for (usize i = 0; i < kN; ++i) {
        inner[i] = x[i] * scale + offset;
    }
    vmath::sin(inner, out1);
    vmath::unary_affine(vmath::UnaryOp::Sin, x.data(), scale, offset, out2.data(), kN);
    bool bit_exact = true;
    for (usize i = 0; i < kN; ++i) {
        if (out1[i] != out2[i]) bit_exact = false;
    }
    CHECK(bit_exact);

    vmath::tan(inner, out1);
    vmath::unary_affine(vmath::UnaryOp::Tan, x.data(), scale, offset, out2.data(), kN);
    bool tan_bit_exact = true;
    for (usize i = 0; i < kN; ++i) {
        if (out1[i] != out2[i]) tan_bit_exact = false;
    }
    CHECK(tan_bit_exact);
}

template <typename T>
void test_complex_suite() {
    constexpr usize kN = 8501;
    Array<Complex<T>> zin;
    Array<Complex<T>> zout;
    Array<T> mag;
    zin.resize(kN);
    zout.resize(kN);
    mag.resize(kN);

    for (usize i = 0; i < kN; ++i) {
        const T re = as<T>(-2.0 + 4.0 * (as<f64>(i) / as<f64>(kN - 1)));
        const T im = as<T>(-1.5 + 3.0 * (as<f64>(i) / as<f64>(kN - 1)));
        zin[i] = Complex<T>(re, im);
    }

    const T rtol = IsSame<T, f64> ? as<T>(1e-13) : as<T>(3e-5f);
    const T atol = IsSame<T, f64> ? as<T>(1e-14) : as<T>(3e-6f);

    vmath::sin(zin, zout);
    bool csin_ok = true;
    for (usize i = 0; i < kN; ++i) {
        const Complex<T> ref = {keel::sin(zin[i].re) * keel::cosh(zin[i].im),
                                keel::cos(zin[i].re) * keel::sinh(zin[i].im)};
        if (!near_rel_abs(zout[i].re, ref.re, rtol, atol) || !near_rel_abs(zout[i].im, ref.im, rtol, atol)) {
            csin_ok = false;
        }
    }
    CHECK(csin_ok);

    vmath::exp(zin, zout);
    bool cexp_ok = true;
    for (usize i = 0; i < kN; ++i) {
        const T er = keel::exp(zin[i].re);
        const Complex<T> ref = {er * keel::cos(zin[i].im), er * keel::sin(zin[i].im)};
        if (!near_rel_abs(zout[i].re, ref.re, rtol, atol) || !near_rel_abs(zout[i].im, ref.im, rtol, atol)) {
            cexp_ok = false;
        }
    }
    CHECK(cexp_ok);

    vmath::abs(zin, mag);
    bool cab_ok = true;
    for (usize i = 0; i < kN; ++i) {
        if (!near_rel_abs(mag[i], keel::hypot(zin[i].re, zin[i].im), rtol, atol)) cab_ok = false;
    }
    CHECK(cab_ok);

    CHECK(!vmath::all_imag_zero(zin));
    for (usize i = 0; i < kN; ++i) zout[i] = Complex<T>(zin[i].re, as<T>(0));
    CHECK(vmath::all_imag_zero(zout));
    zout[kN - 1].im = as<T>(1);
    CHECK(!vmath::all_imag_zero(zout));

    // Explicit template arguments on pointers & ranges
    vmath::sin<Complex<T>>(zin.data(), zout.data(), kN);
    vmath::sin<Complex<T>>(zin, zout);
    vmath::abs<Complex<T>>(zin, mag);

    // Inject branch-cut, tiny, and special values for full complex elementary suite
    zin[0] = Complex<T>(as<T>(-4), as<T>(0));
    zin[1] = Complex<T>(as<T>(-4), -as<T>(0));
    zin[2] = Complex<T>(as<T>(2), as<T>(0));
    zin[3] = Complex<T>(as<T>(-2), as<T>(0));
    zin[4] = Complex<T>(as<T>(0), as<T>(2));
    zin[5] = Complex<T>(as<T>(0), as<T>(-2));
    zin[6] = Complex<T>(as<T>(1e-5), as<T>(-2e-5));
    zin[7] = Complex<T>(as<T>(0), as<T>(0));

    auto check_cx = [&](const char* label, auto vfn, auto sfn) {
        vfn(zin, zout);
        bool ok = true;
        for (usize i = 0; i < kN; ++i) {
            const Complex<T> ref = sfn(zin[i]);
            if (!near_rel_abs(zout[i].re, ref.re, rtol, atol) ||
                !near_rel_abs(zout[i].im, ref.im, rtol, atol)) {
                if (ok) {
                    eprintln("Mismatch in {}: idx={} in=({},{}) got=({},{}) ref=({},{})",
                             label, i, zin[i].re, zin[i].im, zout[i].re, zout[i].im, ref.re, ref.im);
                }
                ok = false;
            }
        }
        CHECK(ok);
    };

    check_cx("cos",   [](const auto& a, auto& b) { vmath::cos(a, b); },   [](Complex<T> z) { return keel::cos(z); });
    check_cx("tan",   [](const auto& a, auto& b) { vmath::tan(a, b); },   [](Complex<T> z) { return keel::tan(z); });
    check_cx("asin",  [](const auto& a, auto& b) { vmath::asin(a, b); },  [](Complex<T> z) { return keel::asin(z); });
    check_cx("acos",  [](const auto& a, auto& b) { vmath::acos(a, b); },  [](Complex<T> z) { return keel::acos(z); });
    check_cx("atan",  [](const auto& a, auto& b) { vmath::atan(a, b); },  [](Complex<T> z) { return keel::atan(z); });
    check_cx("sinh",  [](const auto& a, auto& b) { vmath::sinh(a, b); },  [](Complex<T> z) { return keel::sinh(z); });
    check_cx("cosh",  [](const auto& a, auto& b) { vmath::cosh(a, b); },  [](Complex<T> z) { return keel::cosh(z); });
    check_cx("tanh",  [](const auto& a, auto& b) { vmath::tanh(a, b); },  [](Complex<T> z) { return keel::tanh(z); });
    check_cx("asinh", [](const auto& a, auto& b) { vmath::asinh(a, b); }, [](Complex<T> z) { return keel::asinh(z); });
    check_cx("acosh", [](const auto& a, auto& b) { vmath::acosh(a, b); }, [](Complex<T> z) { return keel::acosh(z); });
    check_cx("atanh", [](const auto& a, auto& b) { vmath::atanh(a, b); }, [](Complex<T> z) { return keel::atanh(z); });
    check_cx("expm1", [](const auto& a, auto& b) { vmath::expm1(a, b); }, [](Complex<T> z) {
        const Complex<f64> zd(as<f64>(z.re), as<f64>(z.im));
        const f64 er = keel::exp(zd.re);
        const f64 sh = keel::sin(0.5 * zd.im);
        return Complex<T>(as<T>(keel::expm1(zd.re) - 2.0 * er * sh * sh), as<T>(er * keel::sin(zd.im)));
    });
    check_cx("log",   [](const auto& a, auto& b) { vmath::log(a, b); },   [](Complex<T> z) { return keel::log(z); });
    check_cx("log2",  [](const auto& a, auto& b) { vmath::log2(a, b); },  [](Complex<T> z) {
        const Complex<T> w = keel::log(z);
        return Complex<T>(w.re / ln2<T>, w.im / ln2<T>);
    });
    check_cx("log10", [](const auto& a, auto& b) { vmath::log10(a, b); }, [](Complex<T> z) { return keel::log10(z); });
    check_cx("log1p", [](const auto& a, auto& b) { vmath::log1p(a, b); }, [](Complex<T> z) {
        const Complex<f64> zd(as<f64>(z.re), as<f64>(z.im));
        const Complex<f64> w = keel::log(Complex<f64>(1.0 + zd.re, zd.im));
        return Complex<T>(as<T>(w.re), as<T>(w.im));
    });
    check_cx("sqrt",  [](const auto& a, auto& b) { vmath::sqrt(a, b); },  [](Complex<T> z) { return keel::sqrt(z); });

    // Complex pow, pow_scalar (including ^2 and ^0.5 fast paths), scalar_pow
    Array<Complex<T>> zexp;
    zexp.resize(kN);
    for (usize i = 0; i < kN; ++i) {
        zexp[i] = Complex<T>(as<T>(0.25 + 0.5 * (as<f64>(i) / as<f64>(kN - 1))), as<T>(-0.2));
    }
    vmath::pow(zin, zexp, zout);
    bool cpow_ok = true;
    for (usize i = 0; i < kN; ++i) {
        const Complex<T> ref = keel::pow(zin[i], zexp[i]);
        if (!near_rel_abs(zout[i].re, ref.re, rtol, atol) || !near_rel_abs(zout[i].im, ref.im, rtol, atol)) {
            cpow_ok = false;
        }
    }
    CHECK(cpow_ok);

    vmath::pow_scalar(zin, Complex<T>(as<T>(2), as<T>(0)), zout);
    CHECK(near_rel_abs(zout[10].re, (zin[10] * zin[10]).re, rtol, atol));
    CHECK(near_rel_abs(zout[10].im, (zin[10] * zin[10]).im, rtol, atol));

    vmath::scalar_pow(Complex<T>(as<T>(1.5), as<T>(0.5)), zexp, zout);
    const Complex<T> sp_ref = keel::pow(Complex<T>(as<T>(1.5), as<T>(0.5)), zexp[10]);
    CHECK(near_rel_abs(zout[10].re, sp_ref.re, rtol, atol));
    CHECK(near_rel_abs(zout[10].im, sp_ref.im, rtol, atol));

    // Complex real / imag / conj / arg
    Array<T> re_part;
    Array<T> im_part;
    re_part.resize(kN);
    im_part.resize(kN);
    vmath::real(zin, re_part);
    vmath::imag(zin, im_part);
    vmath::arg(zin, mag);
    vmath::conj(zin, zout);
    bool parts_ok = true;
    for (usize i = 0; i < kN; ++i) {
        if (re_part[i] != zin[i].re || im_part[i] != zin[i].im) parts_ok = false;
        if (zout[i].re != zin[i].re || zout[i].im != -zin[i].im) parts_ok = false;
        if (i != 7 && !near_rel_abs(mag[i], keel::arg(zin[i]), rtol, atol)) parts_ok = false;
    }
    CHECK(parts_ok);
}

template <typename T>
void test_range_wrappers_suite() {
    StaticArray<T, 8> sa_in{};
    StaticArray<T, 8> sa_out{};
    T c_in[8]{};
    T c_out[8]{};
    for (usize i = 0; i < 8; ++i) {
        const T val = as<T>(0.25) * as<T>(i + 1);
        sa_in[i] = val;
        c_in[i] = val;
    }

    const T rtol = IsSame<T, f64> ? as<T>(1e-13) : as<T>(2e-5f);
    const T atol = IsSame<T, f64> ? as<T>(1e-14) : as<T>(2e-6f);

    vmath::sin(sa_in, sa_out);
    vmath::sin<T>(c_in, c_out);
    for (usize i = 0; i < 8; ++i) {
        CHECK(near_rel_abs(sa_out[i], keel::sin(sa_in[i]), rtol, atol));
        CHECK(near_rel_abs(c_out[i], keel::sin(c_in[i]), rtol, atol));
    }

    // Rvalue MutArrayRef slice destination + mixed scalar-vector wrappers
    Array<T> buf;
    buf.resize(16);
    MutArrayRef<T> buf_view(buf);
    vmath::pow_scalar(sa_in, as<T>(2), buf_view.slice(0, 8));
    vmath::scalar_pow(as<T>(2), sa_in, buf_view.slice(8, 8));
    for (usize i = 0; i < 8; ++i) {
        CHECK(near_rel_abs(buf[i], sa_in[i] * sa_in[i], rtol, atol));
        CHECK(near_rel_abs(buf[8 + i], keel::pow(as<T>(2), sa_in[i]), rtol, atol));
    }

    vmath::unary_affine(vmath::UnaryOp::Cos, sa_in, as<T>(2), as<T>(-0.5), sa_out);
    for (usize i = 0; i < 8; ++i) {
        CHECK(near_rel_abs(sa_out[i], keel::cos(sa_in[i] * as<T>(2) - as<T>(0.5)), rtol, atol));
    }
}

template <typename T>
void test_exp10_and_fast_dsp_suite() {
    const T rtol = IsSame<T, f64> ? as<T>(1e-13) : as<T>(2e-5f);
    const T atol = IsSame<T, f64> ? as<T>(1e-14) : as<T>(2e-6f);

    // 1. Real & Complex exp10 + UnaryOp::Exp10
    constexpr usize kN = 9013;
    Array<T> x;
    Array<T> y1;
    Array<T> y2;
    x.resize(kN);
    y1.resize(kN);
    y2.resize(kN);
    for (usize i = 0; i < kN; ++i) {
        x[i] = as<T>(-6.0 + 12.0 * (as<f64>(i) / as<f64>(kN - 1)));
    }
    x[0] = as<T>(0);
    x[1] = as<T>(1);
    x[2] = as<T>(2);
    x[3] = as<T>(-3);

    vmath::exp10(x, y1);
    bool exp10_ok = true;
    for (usize i = 0; i < kN; ++i) {
        const T ref = as<T>(keel::pow(10.0, as<f64>(x[i])));
        if (!near_rel_abs(y1[i], ref, rtol, atol)) exp10_ok = false;
    }
    CHECK(exp10_ok);
    CHECK(y1[0] == as<T>(1));

    // Special values for exp10
    StaticArray<T, 4> sp_in{Limits<T>::infinity(), -Limits<T>::infinity(), Limits<T>::quiet_nan(),
                            IsSame<T, f64> ? as<T>(400.0) : as<T>(50.0f)};
    StaticArray<T, 4> sp_out{};
    vmath::exp10(sp_in, sp_out);
    CHECK(is_inf(sp_out[0]) && sp_out[0] > as<T>(0));
    CHECK(sp_out[1] == as<T>(0));
    CHECK(is_nan(sp_out[2]));
    CHECK(is_inf(sp_out[3]) && sp_out[3] > as<T>(0));

    // UnaryOp::Exp10 in unary_affine & unary_shift_div
    vmath::unary_affine(vmath::UnaryOp::Exp10, x, as<T>(0.5), as<T>(-0.25), y1);
    vmath::unary_shift_div(vmath::UnaryOp::Exp10, x, as<T>(0.5), as<T>(2.0), y2);
    bool fused_exp10_ok = true;
    for (usize i = 0; i < kN; ++i) {
        const T r1 = as<T>(keel::pow(10.0, as<f64>(x[i] * as<T>(0.5) - as<T>(0.25))));
        const T r2 = as<T>(keel::pow(10.0, as<f64>((x[i] - as<T>(0.5)) / as<T>(2.0))));
        if (!near_rel_abs(y1[i], r1, rtol, atol) || !near_rel_abs(y2[i], r2, rtol, atol)) {
            fused_exp10_ok = false;
        }
    }
    CHECK(fused_exp10_ok);

    // Complex exp10
    Array<Complex<T>> cz_in;
    Array<Complex<T>> cz_out;
    cz_in.resize(517);
    cz_out.resize(517);
    for (usize i = 0; i < cz_in.size(); ++i) {
        cz_in[i] = Complex<T>(as<T>(-2.0 + 4.0 * (as<f64>(i) / 516.0)),
                              as<T>(-1.5 + 3.0 * (as<f64>(i) / 516.0)));
    }
    cz_in[0] = Complex<T>(as<T>(2), as<T>(0));
    vmath::exp10(cz_in, cz_out);
    CHECK(cz_out[0].im == as<T>(0));
    bool cexp10_ok = true;
    for (usize i = 0; i < cz_in.size(); ++i) {
        const f64 mag = keel::pow(10.0, as<f64>(cz_in[i].re));
        const f64 ang = as<f64>(cz_in[i].im) * kLn10;
        const Complex<T> ref(as<T>(mag * keel::cos(ang)), as<T>(mag * keel::sin(ang)));
        if (!near_rel_abs(cz_out[i].re, ref.re, rtol, atol) ||
            !near_rel_abs(cz_out[i].im, ref.im, rtol, atol)) {
            cexp10_ok = false;
        }
    }
    CHECK(cexp10_ok);

    // 2. Fast branchless DSP approximations across edge sizes {0, 1, 2, 7, 64, 512, 4096, 10013}
    constexpr usize kSizes[] = {0, 1, 2, 7, 64, 512, 4096, 10013};
    for (usize sz : kSizes) {
        Array<T> ang;
        Array<T> e_in;
        Array<T> l_in;
        Array<T> os;
        Array<T> oc;
        Array<T> sc_s;
        Array<T> sc_c;
        Array<T> oe;
        Array<T> ol;
        ang.resize(sz);
        e_in.resize(sz);
        l_in.resize(sz);
        os.resize(sz);
        oc.resize(sz);
        sc_s.resize(sz);
        sc_c.resize(sz);
        oe.resize(sz);
        ol.resize(sz);

        for (usize i = 0; i < sz; ++i) {
            const f64 u = (sz > 1) ? (as<f64>(i) / as<f64>(sz - 1)) : 0.25;
            ang[i] = as<T>(-20.0 + 40.0 * u);
            e_in[i] = as<T>(-10.0 + 20.0 * u);
            l_in[i] = as<T>(0.00390625 + 256.0 * u);
        }
        vmath::fast_sin(ang, os);
        vmath::fast_cos(ang, oc);
        vmath::fast_sincos(ang, sc_s, sc_c);
        vmath::fast_exp2(e_in, oe);
        vmath::fast_log2(l_in, ol);

        bool fast_ok = true;
        for (usize i = 0; i < sz; ++i) {
            if (!near_rel_abs(os[i], keel::sin(ang[i]), as<T>(1.5e-5), as<T>(2.5e-6))) fast_ok = false;
            if (!near_rel_abs(oc[i], keel::cos(ang[i]), as<T>(1.5e-5), as<T>(2.5e-6))) fast_ok = false;
            if (!near_rel_abs(sc_s[i], os[i], as<T>(1e-6), as<T>(1e-6))) fast_ok = false;
            if (!near_rel_abs(sc_c[i], oc[i], as<T>(1e-6), as<T>(1e-6))) fast_ok = false;
            if (!near_rel_abs(oe[i], keel::exp2(e_in[i]), as<T>(1.5e-5), as<T>(0))) fast_ok = false;
            if (!near_rel_abs(ol[i], keel::log2(l_in[i]), as<T>(1.5e-5), as<T>(6e-6))) fast_ok = false;
        }
        CHECK(fast_ok);
    }

    // Exact power-of-2 & boundary checks for fast_exp2 / fast_log2
    StaticArray<T, 5> p2_exp{as<T>(-3), as<T>(0), as<T>(4), Limits<T>::infinity(), -Limits<T>::infinity()};
    StaticArray<T, 5> p2_val{};
    vmath::fast_exp2(p2_exp, p2_val);
    CHECK(p2_val[0] == as<T>(0.125) && p2_val[1] == as<T>(1) && p2_val[2] == as<T>(16));
    CHECK(is_inf(p2_val[3]) && p2_val[3] > as<T>(0) && p2_val[4] == as<T>(0));

    StaticArray<T, 5> l2_in{as<T>(0.25), as<T>(1), as<T>(8), as<T>(0), as<T>(-1)};
    StaticArray<T, 5> l2_val{};
    vmath::fast_log2(l2_in, l2_val);
    CHECK(l2_val[0] == as<T>(-2) && l2_val[1] == as<T>(0) && l2_val[2] == as<T>(3));
    CHECK(is_inf(l2_val[3]) && l2_val[3] < as<T>(0) && is_nan(l2_val[4]));
}

template <typename T>
void test_fused_dsp_and_reductions_suite() {
    using C = Complex<T>;
    const T rtol = IsSame<T, f64> ? as<T>(1e-12) : as<T>(2e-5f);
    const T atol = IsSame<T, f64> ? as<T>(1e-13) : as<T>(2e-6f);

    // Test across edge sizes + > kCheapThreshold (300003) for parallel execution
    constexpr usize kSizes[] = {0, 1, 2, 7, 64, 512, 4096, 300003};
    for (usize sz : kSizes) {
        Array<T> a;
        Array<T> b;
        Array<T> c;
        Array<T> out;
        Array<T> acc;
        a.resize(sz);
        b.resize(sz);
        c.resize(sz);
        out.resize(sz);
        acc.resize(sz);
        for (usize i = 0; i < sz; ++i) {
            a[i] = as<T>(keel::sin(0.01 * as<f64>(i + 1)));
            b[i] = as<T>(keel::cos(0.013 * as<f64>(i + 2)));
            c[i] = as<T>(-0.5 + 0.001 * as<f64>(i % 97));
            acc[i] = c[i];
        }

        vmath::fma(a, b, c, out);
        vmath::add_mul(a, b, acc);
        bool fma_ok = true;
        for (usize i = 0; i < sz; ++i) {
            const T ref = a[i] * b[i] + c[i];
            if (!near_rel_abs(out[i], ref, rtol, atol) || !near_rel_abs(acc[i], ref, rtol, atol)) {
                fma_ok = false;
            }
        }
        CHECK(fma_ok);

        const T alpha = as<T>(1.75);
        const T beta = as<T>(-0.625);
        vmath::linear_comb(alpha, a, beta, b, out);
        vmath::mag_sqr(a, acc);
        bool lc_ok = true;
        for (usize i = 0; i < sz; ++i) {
            if (!near_rel_abs(out[i], alpha * a[i] + beta * b[i], rtol, atol)) lc_ok = false;
            if (!near_rel_abs(acc[i], a[i] * a[i], rtol, atol)) lc_ok = false;
        }
        CHECK(lc_ok);

        // Real reductions vs f64 reference
        f64 ref_sum = 0.0;
        f64 ref_s2 = 0.0;
        f64 ref_dot = 0.0;
        T ref_min = Limits<T>::infinity();
        T ref_max = -Limits<T>::infinity();
        T ref_amax = as<T>(0);
        for (usize i = 0; i < sz; ++i) {
            const f64 ai = as<f64>(a[i]);
            const f64 bi = as<f64>(b[i]);
            ref_sum += ai;
            ref_s2 += ai * ai;
            ref_dot += ai * bi;
            if (a[i] < ref_min) ref_min = a[i];
            if (a[i] > ref_max) ref_max = a[i];
            const T aa = keel::abs(a[i]);
            if (aa > ref_amax) ref_amax = aa;
        }
        CHECK(near_rel_abs(vmath::sum(a), as<T>(ref_sum), rtol, atol));
        const T exp_mean = (sz == 0) ? as<T>(0) : as<T>(ref_sum / as<f64>(sz));
        const T exp_rms = (sz == 0) ? as<T>(0) : as<T>(keel::sqrt(ref_s2 / as<f64>(sz)));
        CHECK(near_rel_abs(vmath::mean(a), exp_mean, rtol, atol));
        CHECK(near_rel_abs(vmath::sum_sqr(a), as<T>(ref_s2), rtol, atol));
        CHECK(near_rel_abs(vmath::rms(a), exp_rms, rtol, atol));
        CHECK(vmath::min_value(a) == ref_min);
        CHECK(vmath::max_value(a) == ref_max);
        CHECK(vmath::abs_max(a) == ref_amax);
        CHECK(near_rel_abs(vmath::dot(a, b), as<T>(ref_dot), rtol, atol));
    }

    // Complex fused DSP & reductions across {0, 1, 7, 64, 512, 4096}
    constexpr usize kCxSizes[] = {0, 1, 7, 64, 512, 4096};
    for (usize sz : kCxSizes) {
        Array<C> za;
        Array<C> zb;
        Array<C> zc;
        Array<C> zout;
        Array<C> zacc;
        Array<T> ms;
        za.resize(sz);
        zb.resize(sz);
        zc.resize(sz);
        zout.resize(sz);
        zacc.resize(sz);
        ms.resize(sz);

        for (usize i = 0; i < sz; ++i) {
            za[i] = C(as<T>(keel::sin(0.03 * as<f64>(i + 1))), as<T>(keel::cos(0.05 * as<f64>(i + 2))));
            zb[i] = C(as<T>(keel::cos(0.02 * as<f64>(i + 3))), as<T>(-keel::sin(0.04 * as<f64>(i + 1))));
            zc[i] = C(as<T>(0.25), as<T>(-0.125));
        }

        vmath::fma(za, zb, zc, zout);
        for (usize i = 0; i < sz; ++i) zacc[i] = zc[i];
        vmath::add_mul(za, zb, zacc);
        bool cfma_ok = true;
        for (usize i = 0; i < sz; ++i) {
            const C ref = za[i] * zb[i] + zc[i];
            if (!near_rel_abs(zout[i].re, ref.re, rtol, atol) || !near_rel_abs(zout[i].im, ref.im, rtol, atol) ||
                !near_rel_abs(zacc[i].re, ref.re, rtol, atol) || !near_rel_abs(zacc[i].im, ref.im, rtol, atol)) {
                cfma_ok = false;
            }
        }
        CHECK(cfma_ok);

        vmath::mul_conj(za, zb, zout);
        for (usize i = 0; i < sz; ++i) zacc[i] = zc[i];
        vmath::add_mul_conj(za, zb, zacc);
        vmath::mag_sqr(za, ms);
        bool conj_ok = true;
        for (usize i = 0; i < sz; ++i) {
            const C p = za[i] * keel::conj(zb[i]);
            const C pa = zc[i] + p;
            if (!near_rel_abs(zout[i].re, p.re, rtol, atol) || !near_rel_abs(zout[i].im, p.im, rtol, atol) ||
                !near_rel_abs(zacc[i].re, pa.re, rtol, atol) || !near_rel_abs(zacc[i].im, pa.im, rtol, atol) ||
                !near_rel_abs(ms[i], za[i].re * za[i].re + za[i].im * za[i].im, rtol, atol)) {
                conj_ok = false;
            }
        }
        CHECK(conj_ok);

        // Both complex-weighted and real-weighted linear_comb
        const C cal(as<T>(1.5), as<T>(-0.5));
        const C cbe(as<T>(-0.25), as<T>(0.75));
        vmath::linear_comb(cal, za, cbe, zb, zout);
        const C ral(as<T>(2.0), as<T>(0));
        const C rbe(as<T>(-1.0), as<T>(0));
        vmath::linear_comb(ral, za, rbe, zb, zacc);
        bool clc_ok = true;
        for (usize i = 0; i < sz; ++i) {
            const C rc = cal * za[i] + cbe * zb[i];
            const C rr = ral * za[i] + rbe * zb[i];
            if (!near_rel_abs(zout[i].re, rc.re, rtol, atol) || !near_rel_abs(zout[i].im, rc.im, rtol, atol) ||
                !near_rel_abs(zacc[i].re, rr.re, rtol, atol) || !near_rel_abs(zacc[i].im, rr.im, rtol, atol)) {
                clc_ok = false;
            }
        }
        CHECK(clc_ok);

        // Complex reductions: sum_sqr, rms, abs_max, dot, dot_conj
        f64 rs2 = 0.0;
        f64 rdot_r = 0.0;
        f64 rdot_i = 0.0;
        f64 rdc_r = 0.0;
        f64 rdc_i = 0.0;
        T ramax = as<T>(0);
        for (usize i = 0; i < sz; ++i) {
            const f64 ar = as<f64>(za[i].re);
            const f64 ai = as<f64>(za[i].im);
            const f64 br = as<f64>(zb[i].re);
            const f64 bi = as<f64>(zb[i].im);
            rs2 += ar * ar + ai * ai;
            rdot_r += ar * br - ai * bi;
            rdot_i += ar * bi + ai * br;
            rdc_r += ar * br + ai * bi;
            rdc_i += ai * br - ar * bi;
            const T m = keel::hypot(za[i].re, za[i].im);
            if (m > ramax) ramax = m;
        }
        CHECK(near_rel_abs(vmath::sum_sqr(za), as<T>(rs2), rtol, atol));
        const T c_rms = (sz == 0) ? as<T>(0) : as<T>(keel::sqrt(rs2 / as<f64>(sz)));
        CHECK(near_rel_abs(vmath::rms(za), c_rms, rtol, atol));
        CHECK(near_rel_abs(vmath::abs_max(za), ramax, rtol, atol));
        const C got_dot = vmath::dot(za, zb);
        const C got_dc = vmath::dot_conj(za, zb);
        CHECK(near_rel_abs(got_dot.re, as<T>(rdot_r), rtol, atol));
        CHECK(near_rel_abs(got_dot.im, as<T>(rdot_i), rtol, atol));
        CHECK(near_rel_abs(got_dc.re, as<T>(rdc_r), rtol, atol));
        CHECK(near_rel_abs(got_dc.im, as<T>(rdc_i), rtol, atol));
    }

    // NaN propagation & extreme scale abs_max checks
    StaticArray<T, 5> nan_arr{as<T>(1), as<T>(-3), Limits<T>::quiet_nan(), as<T>(5), as<T>(-2)};
    CHECK(is_nan(vmath::min_value(nan_arr)));
    CHECK(is_nan(vmath::max_value(nan_arr)));
    CHECK(is_nan(vmath::abs_max(nan_arr)));

    const T huge_v = IsSame<T, f32> ? as<T>(1e30f) : as<T>(1e220);
    const T tiny_v = IsSame<T, f32> ? as<T>(1e-30f) : as<T>(1e-220);
    StaticArray<C, 3> tiny_cx{C(as<T>(0), as<T>(0)), C(as<T>(3) * tiny_v, as<T>(4) * tiny_v), C(tiny_v, as<T>(0))};
    CHECK(near_rel_abs(vmath::abs_max(tiny_cx), as<T>(5) * tiny_v, rtol, as<T>(0)));
    StaticArray<C, 3> huge_cx{C(as<T>(1), as<T>(2)), C(as<T>(3) * huge_v, as<T>(4) * huge_v), C(as<T>(0), as<T>(0))};
    CHECK(near_rel_abs(vmath::abs_max(huge_cx), as<T>(5) * huge_v, rtol, as<T>(0)));
}

void test_pairwise_accuracy_f32() {
    // Sum 262,144 varied f32 values whose f32 representations are exact:
    // - Naive sequential f32 loop drifts by > 0.5 (> 250 ULPs) due to O(N * eps) error
    // - Pairwise O(log N * eps) sum stays within a few ULPs (< 0.02 at magnitude ~26214)!
    constexpr usize kCount = 262144;
    Array<f32> vals;
    vals.resize(kCount);
    f64 exact = 0.0;
    for (usize i = 0; i < kCount; ++i) {
        const f32 v = 0.1f + 0.0001f * as<f32>(i & 63u);
        vals[i] = v;
        exact += as<f64>(v);
    }
    const f32 got = vmath::sum(vals);
    CHECK(keel::abs(as<f64>(got) - exact) < 0.02);
}

template <typename T>
void test_binary_broadcast_and_scans_suite() {
    using C = Complex<T>;
    const T rtol = IsSame<T, f32> ? as<T>(1e-5f) : as<T>(1e-12);
    const T atol = IsSame<T, f32> ? as<T>(1e-5f) : as<T>(1e-12);

    constexpr usize kN = 109;
    Array<T> a(kN), b(kN), out(kN);
    for (usize i = 0; i < kN; ++i) {
        a[i] = as<T>(1) + as<T>(i) * as<T>(0.25);
        b[i] = as<T>(2) + as<T>(i % 7) * as<T>(0.5);
    }
    vmath::add(a, b, out);
    CHECK(near_rel_abs(out[37], a[37] + b[37], rtol, atol));
    vmath::sub(a, b, out);
    CHECK(near_rel_abs(out[37], a[37] - b[37], rtol, atol));
    vmath::mul(a, b, out);
    CHECK(near_rel_abs(out[37], a[37] * b[37], rtol, atol));
    vmath::div(a, b, out);
    CHECK(near_rel_abs(out[37], a[37] / b[37], rtol, atol));

    Array<C> ca(kN), cb(kN), cout(kN);
    for (usize i = 0; i < kN; ++i) {
        ca[i] = C(a[i], as<T>(-0.5) * b[i]);
        cb[i] = C(b[i], as<T>(1.25));
    }
    vmath::mul(ca, cb, cout);
    const C exp_mul = ca[19] * cb[19];
    CHECK(near_rel_abs(cout[19].re, exp_mul.re, rtol, atol));
    CHECK(near_rel_abs(cout[19].im, exp_mul.im, rtol, atol));
    vmath::div(ca, cb, cout);
    const C exp_div = ca[19] / cb[19];
    CHECK(near_rel_abs(cout[19].re, exp_div.re, rtol, atol));
    CHECK(near_rel_abs(cout[19].im, exp_div.im, rtol, atol));

    // 2D broadcast: [5 x 1] + [1 x 7] -> [5 x 7]
    StaticArray<T, 5> col{as<T>(1), as<T>(2), as<T>(3), as<T>(4), as<T>(5)};
    StaticArray<T, 7> row{as<T>(10), as<T>(20), as<T>(30), as<T>(40), as<T>(50), as<T>(60), as<T>(70)};
    StaticArray<T, 35> bmat{};
    vmath::broadcast_2d_colmajor<T>(vmath::BinaryOp::Add, col.data(), 5, 1, row.data(), 1, 7, bmat.data(), 5, 7);
    for (usize c = 0; c < 7; ++c) {
        for (usize r = 0; r < 5; ++r) {
            CHECK(near_rel_abs(bmat[r + c * 5], col[r] + row[c], rtol, atol));
        }
    }

    // Prefix scans + NaN reductions + predicate/boolean scans
    StaticArray<T, 6> s_in{Limits<T>::quiet_nan(), as<T>(3), as<T>(-1), Limits<T>::quiet_nan(), as<T>(7), as<T>(2)};
    StaticArray<T, 6> s_cmax{};
    StaticArray<T, 6> s_cmin{};
    vmath::cummax_nan(s_in, s_cmax);
    vmath::cummin_nan(s_in, s_cmin);
    CHECK(is_nan(s_cmax[0]) && s_cmax[1] == as<T>(3) && s_cmax[3] == as<T>(3) && s_cmax[4] == as<T>(7) && s_cmax[5] == as<T>(7));
    CHECK(is_nan(s_cmin[0]) && s_cmin[1] == as<T>(3) && s_cmin[2] == as<T>(-1) && s_cmin[3] == as<T>(-1) && s_cmin[5] == as<T>(-1));

    StaticArray<T, 4> p_in{as<T>(1), as<T>(2), as<T>(3), as<T>(4)};
    StaticArray<T, 4> p_sum{};
    StaticArray<T, 4> p_prod{};
    vmath::cumsum(p_in, p_sum);
    vmath::cumprod(p_in, p_prod);
    CHECK(p_sum[3] == as<T>(10));
    CHECK(p_prod[3] == as<T>(24));

    const auto nsc = vmath::nan_sum_count(s_in);
    CHECK(nsc.count == 4 && near_rel_abs(nsc.sum, as<T>(11), rtol, atol));
    CHECK(near_rel_abs(vmath::nan_sum(s_in), as<T>(11), rtol, atol));
    CHECK(vmath::nan_min(s_in) == as<T>(-1));
    CHECK(vmath::nan_max(s_in) == as<T>(7));
    CHECK(near_rel_abs(vmath::sum_sq_dev(p_in, as<T>(2.5)), as<T>(5), rtol, atol));
    CHECK(near_rel_abs(vmath::nan_sum_sq_dev(s_in, as<T>(2.75)), as<T>(32.75), rtol, atol));

    StaticArray<T, 3> pred_in{as<T>(1), Limits<T>::quiet_nan(), Limits<T>::infinity()};
    StaticArray<u8, 3> m_nan{}, m_inf{}, m_fin{};
    vmath::is_nan_mask(pred_in.data(), m_nan.data(), 3);
    vmath::is_inf_mask(pred_in.data(), m_inf.data(), 3);
    vmath::is_finite_mask(pred_in.data(), m_fin.data(), 3);
    CHECK(m_nan[0] == 0 && m_nan[1] == 1 && m_nan[2] == 0);
    CHECK(m_inf[0] == 0 && m_inf[1] == 0 && m_inf[2] == 1);
    CHECK(m_fin[0] == 1 && m_fin[1] == 0 && m_fin[2] == 0);
    CHECK(vmath::any_nonzero(m_nan.data(), 3));
    CHECK(!vmath::all_nonzero(m_nan.data(), 3));
    CHECK(vmath::all_nonzero(p_in.data(), 4));

    // Early-exit all_finite / any_nan + complex mask coverage (clean, mid-SIMD Inf/NaN, tail)
    CHECK(vmath::all_finite<T>(nullptr, 0));
    CHECK(!vmath::any_nan<T>(nullptr, 0));
    Array<T> fin_arr;
    fin_arr.resize(67);
    for (usize i = 0; i < 67; ++i) fin_arr[i] = as<T>(i);
    CHECK(vmath::all_finite(fin_arr));
    CHECK(!vmath::any_nan(fin_arr));
    fin_arr[19] = Limits<T>::infinity();
    CHECK(!vmath::all_finite(fin_arr));
    CHECK(!vmath::any_nan(fin_arr));
    fin_arr[19] = as<T>(19);
    fin_arr[66] = Limits<T>::quiet_nan();
    CHECK(!vmath::all_finite(fin_arr));
    CHECK(vmath::any_nan(fin_arr));

    CHECK(vmath::all_nonnegative<T>(nullptr, 0));
    fin_arr[66] = as<T>(66);
    CHECK(vmath::all_nonnegative(fin_arr));
    fin_arr[0] = as<T>(-0.0);
    CHECK(vmath::all_nonnegative(fin_arr));
    fin_arr[19] = as<T>(-0.5);
    CHECK(!vmath::all_nonnegative(fin_arr));
    fin_arr[19] = as<T>(19);
    fin_arr[66] = Limits<T>::quiet_nan();
    CHECK(!vmath::all_nonnegative(fin_arr));
    fin_arr[66] = Limits<T>::infinity();
    CHECK(vmath::all_nonnegative(fin_arr));
    fin_arr[66] = -Limits<T>::infinity();
    CHECK(!vmath::all_nonnegative(fin_arr));

    StaticArray<Complex<T>, 4> cz_pred{
        Complex<T>(as<T>(1), as<T>(2)),
        Complex<T>(Limits<T>::quiet_nan(), as<T>(0)),
        Complex<T>(as<T>(0), Limits<T>::infinity()),
        Complex<T>(as<T>(3), as<T>(-4))
    };
    StaticArray<u8, 4> cm_nan{}, cm_inf{}, cm_fin{};
    vmath::is_nan_mask(cz_pred.data(), cm_nan.data(), 4);
    vmath::is_inf_mask(cz_pred.data(), cm_inf.data(), 4);
    vmath::is_finite_mask(cz_pred.data(), cm_fin.data(), 4);
    CHECK(cm_nan[0] == 0 && cm_nan[1] == 1 && cm_nan[2] == 0 && cm_nan[3] == 0);
    CHECK(cm_inf[0] == 0 && cm_inf[1] == 0 && cm_inf[2] == 1 && cm_inf[3] == 0);
    CHECK(cm_fin[0] == 1 && cm_fin[1] == 0 && cm_fin[2] == 0 && cm_fin[3] == 1);
    CHECK(!vmath::all_finite<Complex<T>>(cz_pred.data(), 4));
    CHECK(vmath::any_nan<Complex<T>>(cz_pred.data(), 4));
    cz_pred[1] = Complex<T>(as<T>(1), as<T>(1));
    CHECK(!vmath::any_nan<Complex<T>>(cz_pred.data(), 4));
    cz_pred[2] = Complex<T>(as<T>(2), as<T>(2));
    CHECK(vmath::all_finite<Complex<T>>(cz_pred.data(), 4));

    // sum_sq_diff + gather/scatter/compact_mask + conj_scale + max_abs_imag + trunc convert
    StaticArray<T, 4> p_ref{as<T>(0), as<T>(2), as<T>(5), as<T>(1)};
    CHECK(near_rel_abs(vmath::sum_sq_diff(p_in, p_ref), as<T>(14), rtol, atol));

    StaticArray<i32, 3> g_idx{3, 0, 2};
    StaticArray<T, 3> g_out{};
    vmath::gather(ArrayRef<T>(p_in.data(), 4), ArrayRef<i32>(g_idx.data(), 3), MutArrayRef<T>(g_out.data(), 3));
    CHECK(g_out[0] == as<T>(4) && g_out[1] == as<T>(1) && g_out[2] == as<T>(3));

    StaticArray<u8, 4> keep{1, 0, 1, 1};
    StaticArray<T, 4> comp{};
    const usize cw = vmath::compact_mask(ArrayRef<T>(p_in.data(), 4), ArrayRef<u8>(keep.data(), 4), MutArrayRef<T>(comp.data(), 4));
    CHECK(cw == 3 && comp[0] == as<T>(1) && comp[1] == as<T>(3) && comp[2] == as<T>(4));

    StaticArray<Complex<T>, 2> cs_in{Complex<T>(as<T>(2), as<T>(-4)), Complex<T>(as<T>(-6), as<T>(8))};
    CHECK(vmath::max_abs_imag(cs_in.data(), 2) == as<T>(8));
    vmath::conj_scale(cs_in.data(), as<T>(0.5), cs_in.data(), 2);
    CHECK(cs_in[0].re == as<T>(1) && cs_in[0].im == as<T>(2));
    CHECK(cs_in[1].re == as<T>(-3) && cs_in[1].im == as<T>(-4));

    if constexpr (IsSame<T, f64>) {
        StaticArray<u64, 6> u64_vals{
            u64{0}, u64{1}, (u64{1} << 52) - u64{1}, u64{1} << 52, (u64{1} << 53) + u64{1}, Limits<u64>::kMax
        };
        StaticArray<f64, 6> f64_out{};
        vmath::convert<u64, f64>(u64_vals.data(), f64_out.data(), 6);
        for (usize k = 0; k < 6; ++k) CHECK(f64_out[k] == as<f64>(u64_vals[k]));

        StaticArray<i64, 6> i64_vals{
            i64{0}, i64{-1}, i64{-(i64{1} << 51)}, (i64{1} << 51) - i64{1}, i64{1} << 51, Limits<i64>::kMin
        };
        vmath::convert<i64, f64>(i64_vals.data(), f64_out.data(), 6);
        for (usize k = 0; k < 6; ++k) CHECK(f64_out[k] == as<f64>(i64_vals[k]));

        vmath::indices_0_to_1_f64(u64_vals.data(), f64_out.data(), 6);
        for (usize k = 0; k < 6; ++k) CHECK(f64_out[k] == as<f64>(u64_vals[k]) + 1.0);

        StaticArray<usize, 4> usize_vals{usize{0}, usize{7}, usize{15}, usize{42}};
        StaticArray<f64, 4> usize_out{};
        vmath::indices_0_to_1_f64(usize_vals.data(), usize_out.data(), 4);
        CHECK(usize_out[0] == 1.0 && usize_out[1] == 8.0 && usize_out[2] == 16.0 && usize_out[3] == 43.0);

        StaticArray<i32, 3> i32_vals{i32{0}, i32{5}, Limits<i32>::kMax};
        StaticArray<f64, 3> i32_out{};
        vmath::indices_0_to_1_f64(i32_vals.data(), i32_out.data(), 3);
        CHECK(i32_out[0] == 1.0 && i32_out[1] == 6.0 && i32_out[2] == as<f64>(Limits<i32>::kMax) + 1.0);

        StaticArray<u32, 3> u32_vals{u32{0}, u32{9}, Limits<u32>::kMax};
        StaticArray<f64, 3> u32_out{};
        vmath::indices_0_to_1_f64(u32_vals.data(), u32_out.data(), 3);
        CHECK(u32_out[0] == 1.0 && u32_out[1] == 10.0 && u32_out[2] == as<f64>(Limits<u32>::kMax) + 1.0);
    }
}

template <typename T>
void test_next_pow2_exp_suite() {
    Array<T> in(257);
    Array<T> out(257);
    const T denorm = Limits<T>::kDenormMin;
    const T inf = Limits<T>::infinity();
    const T nan = Limits<T>::quiet_nan();
    StaticArray<T, 10> seeds{
        as<T>(0.0), as<T>(-0.0), as<T>(1.0), as<T>(0.5), as<T>(-5.0),
        as<T>(8.0), as<T>(8.001), denorm, as<T>(3.0) * denorm, as<T>(12345.678)
    };
    for (usize i = 0; i < 257; ++i) {
        if (i == 13) in[i] = inf;
        else if (i == 14) in[i] = -inf;
        else if (i == 15) in[i] = nan;
        else if (i >= 16 && i < 160) in[i] = as<T>(i - 80) * as<T>(1.125); // all normal chunk for SIMD path
        else in[i] = seeds[i % 10];
    }
    vmath::next_pow2_exp(in.as_ref(), out.as_mut_ref());
    for (usize i = 0; i < 257; ++i) {
        const T expected = keel::next_pow2_exp(in[i]);
        if (keel::is_nan(expected)) {
            CHECK(keel::is_nan(out[i]));
        } else {
            CHECK(out[i] == expected);
        }
    }

    // Complex next_pow2_exp (real & c64_to_f32)
    Array<Complex<T>> cin(33);
    for (usize i = 0; i < 33; ++i) {
        cin[i] = Complex<T>(as<T>(i) * as<T>(0.5), as<T>(i % 5));
    }
    Array<T> cout(33);
    vmath::next_pow2_exp(cin.as_ref(), cout.as_mut_ref());
    for (usize i = 0; i < 33; ++i) {
        CHECK(cout[i] == keel::next_pow2_exp(cin[i]));
    }

    if constexpr (IsSame<T, f64>) {
        StaticArray<i8, 4> i8_in{i8{0}, i8{-5}, Limits<i8>::kMin, Limits<i8>::kMax};
        StaticArray<i8, 4> i8_out{};
        vmath::next_pow2_exp(i8_in.data(), i8_out.data(), 4);
        CHECK(i8_out[0] == i8{0} && i8_out[1] == i8{3} && i8_out[2] == i8{7} && i8_out[3] == i8{7});

        StaticArray<u64, 4> u64_in{u64{0}, u64{1}, (u64{1} << 63), Limits<u64>::kMax};
        StaticArray<u64, 4> u64_out{};
        vmath::next_pow2_exp(u64_in.data(), u64_out.data(), 4);
        CHECK(u64_out[0] == u64{0} && u64_out[1] == u64{0} && u64_out[2] == u64{63} && u64_out[3] == u64{64});

        StaticArray<c64, 3> c64_in{c64(0.0, 0.0), c64(3.0, 4.0), c64(-9.0, 0.0)};
        StaticArray<f32, 3> f32_out{};
        vmath::next_pow2_exp_c64_to_f32(c64_in.data(), f32_out.data(), 3);
        CHECK(f32_out[0] == 0.0f && f32_out[1] == 3.0f && f32_out[2] == 4.0f);
    }
}

void test_rows_compaction_and_broadcast_suite() {
    // sat_abs
    {
        StaticArray<i8, 4> in{Limits<i8>::kMin, i8{-5}, i8{0}, i8{12}};
        StaticArray<i8, 4> out{};
        vmath::sat_abs(in.data(), out.data(), 4);
        CHECK(out[0] == Limits<i8>::kMax && out[1] == i8{5} && out[2] == i8{0} && out[3] == i8{12});
    }

    // compact_non_nan, scale, scalar_sub, convert_f64_to_char_trunc
    {
        const f64 nanv = Limits<f64>::quiet_nan();
        f64 arr[5] = {1.0, nanv, 2.5, nanv, -4.0};
        const usize k = vmath::compact_non_nan(arr, 5);
        CHECK(k == 3u && arr[0] == 1.0 && arr[1] == 2.5 && arr[2] == -4.0);

        f64 out[3]{};
        vmath::scale<f64>(arr, 2.0, out, 3);
        CHECK(out[0] == 2.0 && out[1] == 5.0 && out[2] == -8.0);

        const f64 p[3] = {0.25, nanv, 0.75};
        f64 comp[3]{};
        vmath::scalar_sub<f64>(1.0, p, comp, 3);
        CHECK(comp[0] == 0.75 && keel::is_nan(comp[1]) && comp[2] == 0.25);

        const f64 codes[3] = {65.0, 66.9, 67.0};
        char ch[3]{};
        vmath::convert_f64_to_char_trunc(codes, ch, 3);
        CHECK(ch[0] == 'A' && ch[1] == 'B' && ch[2] == 'C');
    }

    // row comparators & gather_rows_colmajor (3 rows x 2 cols column-major)
    {
        const f64 nanv = Limits<f64>::quiet_nan();
        // row 0: [2, 10], row 1: [2, nan], row 2: [1, 99]
        const f64 mat[6] = {2.0, 2.0, 1.0, 10.0, nanv, 99.0};
        CHECK(vmath::cmp_rows_colmajor(mat, 3u, 2u, 2u, 0u) < 0);
        CHECK(vmath::cmp_rows_colmajor(mat, 3u, 2u, 0u, 1u) < 0); // NaN > 10
        CHECK(vmath::row_has_nan_colmajor(mat, 3u, 2u, 1u));
        CHECK(!vmath::row_has_nan_colmajor(mat, 3u, 2u, 0u));

        const i32 keys_asc[2] = {1, 2};
        CHECK(vmath::cmp_rows_by_keys_colmajor(mat, 3u, 2u, 0u, 1u, keys_asc, 2u) < 0);
        const i32 keys_desc[2] = {1, -2};
        CHECK(vmath::cmp_rows_by_keys_colmajor(mat, 3u, 2u, 0u, 1u, keys_desc, 2u) > 0);

        const usize idx[2] = {2u, 0u};
        f64 gathered[4]{};
        vmath::gather_rows_colmajor(mat, 3u, 2u, idx, 2u, gathered);
        CHECK(gathered[0] == 1.0 && gathered[1] == 2.0 && gathered[2] == 99.0 && gathered[3] == 10.0);
    }

    // coalesce_broadcast_nd & broadcast_nd (2x1x3 + 1x4x1 -> 2x4x3)
    {
        const usize da[3] = {2u, 1u, 3u};
        const usize db[3] = {1u, 4u, 1u};
        const usize do3[3] = {2u, 4u, 3u};
        const f64 a[6] = {1.0, 2.0, 10.0, 20.0, 100.0, 200.0};
        const f64 b[4] = {0.1, 0.2, 0.3, 0.4};
        f64 c[24]{};
        vmath::broadcast_nd(a, ArrayRef<usize>(da, 3), b, ArrayRef<usize>(db, 3),
                            c, ArrayRef<usize>(do3, 3), [](f64 x, f64 y) { return x + y; });
        CHECK(near_rel_abs(c[0], 1.1, 1e-12, 1e-12));
        CHECK(near_rel_abs(c[23], 200.4, 1e-12, 1e-12));
    }
}

void test_variance_two_pass_suite() {
    const f64 nanv = Limits<f64>::quiet_nan();
    CHECK(keel::is_nan(vmath::variance_two_pass(nullptr, 0u, 0)));
    CHECK(keel::is_nan(vmath::nan_variance_two_pass(nullptr, 0u, 0)));

    const f64 single[1] = {42.5};
    CHECK(vmath::variance_two_pass(single, 1u, 0) == 0.0);
    CHECK(vmath::variance_two_pass(single, 1u, 1) == 0.0);

    const f64 vals[5] = {2.0, 4.0, 4.0, 4.0, 5.0};
    // mean = 3.8, ss = 3.24 + 0.04*3 + 1.44 = 4.8
    CHECK(near_rel_abs(vmath::variance_two_pass(vals, 5u, 0), 4.8 / 4.0, 1e-12, 1e-12));
    CHECK(near_rel_abs(vmath::variance_two_pass(vals, 5u, 1), 4.8 / 5.0, 1e-12, 1e-12));

    const f64 all_nan[3] = {nanv, nanv, nanv};
    CHECK(keel::is_nan(vmath::nan_variance_two_pass(all_nan, 3u, 0)));

    const f64 one_valid[3] = {nanv, 7.0, nanv};
    CHECK(vmath::nan_variance_two_pass(one_valid, 3u, 0) == 0.0);
    CHECK(vmath::nan_variance_two_pass(one_valid, 3u, 1) == 0.0);

    const f64 nan_vals[7] = {nanv, 2.0, 4.0, nanv, 4.0, 4.0, 5.0};
    CHECK(near_rel_abs(vmath::nan_variance_two_pass(nan_vals, 7u, 0), 4.8 / 4.0, 1e-12, 1e-12));
    CHECK(near_rel_abs(vmath::nan_variance_two_pass(nan_vals, 7u, 1), 4.8 / 5.0, 1e-12, 1e-12));
}

template <typename T>
void test_cmp_real_type() {
    constexpr usize kN = 67u;
    Array<T> a(kN), b(kN);
    Array<u8> out(kN);
    for (usize i = 0u; i < kN; ++i) {
        a[i] = as<T>(i) - as<T>(30);
        b[i] = as<T>((i % 5u == 0u) ? (as<i32>(i) - 30) : (20 - as<i32>(i % 7u)));
    }
    a[11] = Limits<T>::quiet_nan();
    a[65] = Limits<T>::quiet_nan();
    b[65] = Limits<T>::quiet_nan();

    const vmath::CmpOp ops[6] = {
        vmath::CmpOp::Eq, vmath::CmpOp::Ne, vmath::CmpOp::Lt,
        vmath::CmpOp::Gt, vmath::CmpOp::Le, vmath::CmpOp::Ge
    };
    for (vmath::CmpOp op : ops) {
        vmath::cmp_vv<T>(op, a.data(), b.data(), out.data(), kN);
        bool ok_vv = true;
        for (usize i = 0u; i < kN; ++i) {
            bool exp = false;
            switch (op) {
                case vmath::CmpOp::Eq: exp = (a[i] == b[i]); break;
                case vmath::CmpOp::Ne: exp = (a[i] != b[i]); break;
                case vmath::CmpOp::Lt: exp = (a[i] < b[i]); break;
                case vmath::CmpOp::Gt: exp = (a[i] > b[i]); break;
                case vmath::CmpOp::Le: exp = (a[i] <= b[i]); break;
                case vmath::CmpOp::Ge: exp = (a[i] >= b[i]); break;
            }
            if (out[i] != (exp ? u8{1} : u8{0})) ok_vv = false;
        }
        CHECK(ok_vv);

        const T s = as<T>(-5);
        vmath::cmp_vs<T>(op, a.data(), s, out.data(), kN);
        bool ok_vs = true;
        for (usize i = 0u; i < kN; ++i) {
            bool exp = false;
            switch (op) {
                case vmath::CmpOp::Eq: exp = (a[i] == s); break;
                case vmath::CmpOp::Ne: exp = (a[i] != s); break;
                case vmath::CmpOp::Lt: exp = (a[i] < s); break;
                case vmath::CmpOp::Gt: exp = (a[i] > s); break;
                case vmath::CmpOp::Le: exp = (a[i] <= s); break;
                case vmath::CmpOp::Ge: exp = (a[i] >= s); break;
            }
            if (out[i] != (exp ? u8{1} : u8{0})) ok_vs = false;
        }
        CHECK(ok_vs);
    }
}

void test_cmp_suite() {
    CHECK(vmath::flip_cmp(vmath::CmpOp::Eq) == vmath::CmpOp::Eq);
    CHECK(vmath::flip_cmp(vmath::CmpOp::Ne) == vmath::CmpOp::Ne);
    CHECK(vmath::flip_cmp(vmath::CmpOp::Lt) == vmath::CmpOp::Gt);
    CHECK(vmath::flip_cmp(vmath::CmpOp::Gt) == vmath::CmpOp::Lt);
    CHECK(vmath::flip_cmp(vmath::CmpOp::Le) == vmath::CmpOp::Ge);
    CHECK(vmath::flip_cmp(vmath::CmpOp::Ge) == vmath::CmpOp::Le);

    test_cmp_real_type<f64>();
    test_cmp_real_type<f32>();

    // i32 & u8 vector/scalar + cmp_int_vs_f64 edge cases
    constexpr usize kN = 71u;
    Array<i32> ia(kN), ib(kN);
    Array<u8> ua(kN), ub(kN), out(kN);
    for (usize i = 0u; i < kN; ++i) {
        ia[i] = as<i32>(i) - 35;
        ib[i] = (i % 4u == 0u) ? ia[i] : (10 - as<i32>(i % 9u));
        ua[i] = as<u8>(i * 3u);
        ub[i] = (i % 3u == 0u) ? ua[i] : as<u8>(100u - (i % 50u));
    }
    ia[0] = Limits<i32>::kMin;
    ia[1] = Limits<i32>::kMax;
    ua[0] = u8{0};
    ua[1] = u8{255};

    const vmath::CmpOp ops[6] = {
        vmath::CmpOp::Eq, vmath::CmpOp::Ne, vmath::CmpOp::Lt,
        vmath::CmpOp::Gt, vmath::CmpOp::Le, vmath::CmpOp::Ge
    };
    const f64 f64_scalars[9] = {
        Limits<f64>::quiet_nan(), -Limits<f64>::infinity(), Limits<f64>::infinity(),
        -1.5, 0.0, 0.5, 10.0, 255.0, 255.5
    };

    for (vmath::CmpOp op : ops) {
        vmath::cmp_vv<i32>(op, ia.data(), ib.data(), out.data(), kN);
        bool i_vv_ok = true;
        for (usize i = 0u; i < kN; ++i) {
            const bool exp = (op == vmath::CmpOp::Eq) ? (ia[i] == ib[i]) :
                             (op == vmath::CmpOp::Ne) ? (ia[i] != ib[i]) :
                             (op == vmath::CmpOp::Lt) ? (ia[i] < ib[i]) :
                             (op == vmath::CmpOp::Gt) ? (ia[i] > ib[i]) :
                             (op == vmath::CmpOp::Le) ? (ia[i] <= ib[i]) : (ia[i] >= ib[i]);
            if (out[i] != (exp ? u8{1} : u8{0})) i_vv_ok = false;
        }
        CHECK(i_vv_ok);

        vmath::cmp_vv<u8>(op, ua.data(), ub.data(), out.data(), kN);
        bool u_vv_ok = true;
        for (usize i = 0u; i < kN; ++i) {
            const bool exp = (op == vmath::CmpOp::Eq) ? (ua[i] == ub[i]) :
                             (op == vmath::CmpOp::Ne) ? (ua[i] != ub[i]) :
                             (op == vmath::CmpOp::Lt) ? (ua[i] < ub[i]) :
                             (op == vmath::CmpOp::Gt) ? (ua[i] > ub[i]) :
                             (op == vmath::CmpOp::Le) ? (ua[i] <= ub[i]) : (ua[i] >= ub[i]);
            if (out[i] != (exp ? u8{1} : u8{0})) u_vv_ok = false;
        }
        CHECK(u_vv_ok);

        for (f64 s : f64_scalars) {
            vmath::cmp_int_vs_f64<i32>(op, ia.data(), s, out.data(), kN);
            bool i_d_ok = true;
            for (usize i = 0u; i < kN; ++i) {
                const f64 v = as<f64>(ia[i]);
                const bool exp = (op == vmath::CmpOp::Eq) ? (v == s) :
                                 (op == vmath::CmpOp::Ne) ? (v != s) :
                                 (op == vmath::CmpOp::Lt) ? (v < s) :
                                 (op == vmath::CmpOp::Gt) ? (v > s) :
                                 (op == vmath::CmpOp::Le) ? (v <= s) : (v >= s);
                if (out[i] != (exp ? u8{1} : u8{0})) i_d_ok = false;
            }
            CHECK(i_d_ok);

            vmath::cmp_int_vs_f64<u8>(op, ua.data(), s, out.data(), kN);
            bool u_d_ok = true;
            for (usize i = 0u; i < kN; ++i) {
                const f64 v = as<f64>(ua[i]);
                const bool exp = (op == vmath::CmpOp::Eq) ? (v == s) :
                                 (op == vmath::CmpOp::Ne) ? (v != s) :
                                 (op == vmath::CmpOp::Lt) ? (v < s) :
                                 (op == vmath::CmpOp::Gt) ? (v > s) :
                                 (op == vmath::CmpOp::Le) ? (v <= s) : (v >= s);
                if (out[i] != (exp ? u8{1} : u8{0})) u_d_ok = false;
            }
            CHECK(u_d_ok);
        }
    }
}

void test_mixed_complex_suite() {
    constexpr usize kN = 17u;
    Array<c64> ca(kN), cb(kN), cout(kN);
    Array<f64> da(kN);
    Array<f32> sa(kN);
    for (usize i = 0u; i < kN; ++i) {
        ca[i] = c64(as<f64>(i) + 1.0, as<f64>(i % 4u) - 1.5);
        cb[i] = c64(as<f64>(i) + 2.0, -(as<f64>(i % 4u) - 1.5));
        da[i] = 2.0 + 0.5 * as<f64>(i);
        sa[i] = 1.5f + 0.25f * as<f32>(i);
    }

    // Cancelling imaginary parts must report has_imag == false
    CHECK(!vmath::mixed_complex_span(vmath::BinaryOp::Add,
                                     ca.data(), vmath::MixedOperandTag::Complex, 1u,
                                     cb.data(), vmath::MixedOperandTag::Complex, 1u,
                                     cout.data(), kN));
    CHECK(near_rel_abs(cout[5].real(), ca[5].real() + cb[5].real(), 1e-12, 1e-12));
    CHECK(cout[5].imag() == 0.0);

    // Mixed Complex * Single and Double / Complex (with scalar stride 0)
    CHECK(vmath::mixed_complex_span(vmath::BinaryOp::Mul,
                                    ca.data(), vmath::MixedOperandTag::Complex, 1u,
                                    sa.data(), vmath::MixedOperandTag::Single, 1u,
                                    cout.data(), kN));
    for (usize i = 0u; i < kN; ++i) {
        const c64 ref = ca[i] * c64(as<f64>(sa[i]), 0.0);
        CHECK(near_rel_abs(cout[i].real(), ref.real(), 1e-12, 1e-12));
        CHECK(near_rel_abs(cout[i].imag(), ref.imag(), 1e-12, 1e-12));
    }

    CHECK(vmath::mixed_complex_span(vmath::BinaryOp::Div,
                                    da.data(), vmath::MixedOperandTag::Double, 0u,
                                    ca.data(), vmath::MixedOperandTag::Complex, 1u,
                                    cout.data(), kN));
    for (usize i = 0u; i < kN; ++i) {
        const c64 ref = c64(da[0], 0.0) / ca[i];
        CHECK(near_rel_abs(cout[i].real(), ref.real(), 1e-12, 1e-12));
        CHECK(near_rel_abs(cout[i].imag(), ref.imag(), 1e-12, 1e-12));
    }

    // Overflow-safe complex division fallback (1e200 scale)
    const c64 big_a[2] = {c64(1e200, -2e200), c64(3e-200, 4e-200)};
    const c64 big_b[2] = {c64(3e200, 4e200), c64(1e-200, -2e-200)};
    c64 big_out[2]{};
    CHECK(vmath::mixed_complex_span(vmath::BinaryOp::Div,
                                    big_a, vmath::MixedOperandTag::Complex, 1u,
                                    big_b, vmath::MixedOperandTag::Complex, 1u,
                                    big_out, 2u));
    CHECK(near_rel_abs(big_out[0].real(), (big_a[0] / big_b[0]).real(), 1e-12, 1e-12));
    CHECK(near_rel_abs(big_out[0].imag(), (big_a[0] / big_b[0]).imag(), 1e-12, 1e-12));
    CHECK(near_rel_abs(big_out[1].real(), (big_a[1] / big_b[1]).real(), 1e-12, 1e-12));
    CHECK(near_rel_abs(big_out[1].imag(), (big_a[1] / big_b[1]).imag(), 1e-12, 1e-12));

    // 2D broadcast mixed complex: (4x1) complex - (1x5) single -> (4x5) complex
    const c64 col_c[4] = {c64(1.0, 2.0), c64(3.0, -1.0), c64(-2.0, 0.5), c64(4.0, 0.0)};
    const f32 row_s[5] = {0.5f, 1.5f, -2.0f, 3.0f, 4.5f};
    c64 bcast_out[20]{};
    CHECK(vmath::broadcast_mixed_complex_2d(
        vmath::BinaryOp::Sub,
        col_c, vmath::MixedOperandTag::Complex, 4u, 1u,
        row_s, vmath::MixedOperandTag::Single, 1u, 5u,
        bcast_out, 4u, 5u));
    for (usize c = 0u; c < 5u; ++c) {
        for (usize r = 0u; r < 4u; ++r) {
            const c64 ref = col_c[r] - c64(as<f64>(row_s[c]), 0.0);
            CHECK(near_rel_abs(bcast_out[r + c * 4u].real(), ref.real(), 1e-12, 1e-12));
            CHECK(near_rel_abs(bcast_out[r + c * 4u].imag(), ref.imag(), 1e-12, 1e-12));
        }
    }

    // Large parallel broadcast_mixed_complex_2d & real_to_f32 (> kCheapThreshold/2)
    constexpr usize kLarge = 140000u;
    Array<c64> lc(kLarge), lout(kLarge);
    Array<f64> ld(kLarge);
    Array<f32> lf(kLarge);
    for (usize i = 0u; i < kLarge; ++i) {
        lc[i] = c64(as<f64>(i % 100u), 1.0);
        ld[i] = 2.0;
    }
    CHECK(vmath::broadcast_mixed_complex_2d(
        vmath::BinaryOp::Add,
        lc.data(), vmath::MixedOperandTag::Complex, kLarge, 1u,
        ld.data(), vmath::MixedOperandTag::Double, kLarge, 1u,
        lout.data(), kLarge, 1u));
    CHECK(lout[12345].real() == lc[12345].real() + 2.0 && lout[12345].imag() == 1.0);

    // widen_c32_to_c64, narrow_c64_to_c32, mixed_complex32_span, and broadcast_mixed_complex32_nd
    Array<c32> lc32(kLarge), lout32(kLarge);
    vmath::narrow_c64_to_c32(lc.data(), lc32.data(), kLarge);
    CHECK(lc32[12345].real() == as<f32>(lc[12345].real()) && lc32[12345].imag() == 1.0f);
    Array<c64> lwiden(kLarge);
    vmath::widen_c32_to_c64(lc32.data(), lwiden.data(), kLarge);
    CHECK(lwiden[12345].real() == as<f64>(lc32[12345].real()) && lwiden[12345].imag() == 1.0);

    for (usize i = 0u; i < kLarge; ++i) lf[i] = 2.0f;
    CHECK(vmath::mixed_complex32_span(
        vmath::BinaryOp::Mul,
        lc32.data(), vmath::MixedOperandTag::Complex32, 1u,
        lf.data(), vmath::MixedOperandTag::Single, 1u,
        lout32.data(), kLarge));
    CHECK(lout32[123].real() == 2.0f * lc32[123].real() && lout32[123].imag() == 2.0f);

    const usize nd_da[2] = {3u, 1u};
    const usize nd_db[2] = {1u, 4u};
    const usize nd_od[2] = {3u, 4u};
    c32 nd_a[3] = {c32(1.0f, 2.0f), c32(3.0f, -1.0f), c32(0.0f, 4.0f)};
    f32 nd_b[4] = {2.0f, 3.0f, 4.0f, 5.0f};
    c32 nd_out[12]{};
    CHECK(vmath::broadcast_mixed_complex32_nd(
        vmath::BinaryOp::Add,
        nd_a, vmath::MixedOperandTag::Complex32, ArrayRef<usize>(nd_da, 2u),
        nd_b, vmath::MixedOperandTag::Single, ArrayRef<usize>(nd_db, 2u),
        nd_out, ArrayRef<usize>(nd_od, 2u)));
    CHECK(nd_out[1 + 2 * 3].real() == 7.0f && nd_out[1 + 2 * 3].imag() == -1.0f);
}

void test_vmath_fused_suite() {
    const f64 nanv = Limits<f64>::quiet_nan();
    constexpr usize kN = 19u;
    StaticArray<f64, kN> x{}, y{}, out{};
    for (usize i = 0u; i < kN; ++i) {
        x[i] = -3.0 + 0.5 * as<f64>(i);
        y[i] = 1.5 - 0.25 * as<f64>(i);
    }
    x[5] = nanv;

    // Affine clamps (NaN differs between max-outer and min-outer)
    vmath::fused_affine_clamp(x.data(), 2.0, 0.5, -1.0, 3.0, out.data(), kN);
    // fmin(3.0, NaN) = 3.0, then fmax(-1.0, 3.0) = 3.0
    CHECK(out[5] == 3.0);
    CHECK(out[0] == -1.0);
    CHECK(near_rel_abs(out[6], 0.5, 1e-12, 1e-12));

    vmath::fused_affine_clamp_min_outer(x.data(), 2.0, 0.5, -1.0, 3.0, out.data(), kN);
    CHECK(out[5] == -1.0); // fmin(3, fmax(-1, NaN)) = fmin(3, -1) = -1.0

    vmath::fused_affine_clamp_shift_div(x.data(), 1.0, 2.0, -0.5, 1.5, out.data(), kN);
    CHECK(out[5] == 1.5);
    CHECK(near_rel_abs(out[6], -0.5, 1e-12, 1e-12));

    vmath::fused_affine_clamp_min_outer_shift_div(x.data(), 1.0, 2.0, -0.5, 1.5, out.data(), kN);
    CHECK(out[5] == -0.5);

    // Affine (NaN-preserving), axpby, shift_scale, rev_shift_scale
    vmath::fused_affine(x.data(), 2.0, -1.0, out.data(), kN);
    CHECK(keel::is_nan(out[5]) && out[6] == -1.0);

    vmath::fused_axpby(x.data(), 1.5, y.data(), -0.5, out.data(), kN);
    CHECK(near_rel_abs(out[6], 1.5 * x[6] - 0.5 * y[6], 1e-12, 1e-12));

    vmath::fused_shift_scale_mul(x.data(), 1.0, 3.0, out.data(), kN);
    CHECK(near_rel_abs(out[6], (x[6] - 1.0) * 3.0, 1e-12, 1e-12));

    vmath::fused_shift_scale_div(x.data(), 1.0, 4.0, out.data(), kN);
    CHECK(near_rel_abs(out[6], (x[6] - 1.0) / 4.0, 1e-12, 1e-12));

    vmath::fused_rev_shift_scale_mul(x.data(), 2.0, 3.0, out.data(), kN);
    CHECK(near_rel_abs(out[6], (2.0 - x[6]) * 3.0, 1e-12, 1e-12));

    // Abs & Sq & SqrtSumSq & SoftThreshold
    vmath::fused_abs_affine(x.data(), 2.0, -3.0, out.data(), kN);
    CHECK(out[6] == 3.0 && keel::is_nan(out[5]));
    vmath::fused_abs_diff(x.data(), y.data(), out.data(), kN);
    CHECK(near_rel_abs(out[6], keel::abs(x[6] - y[6]), 1e-12, 1e-12));
    vmath::fused_abs_shift_div(x.data(), 1.0, -2.0, out.data(), kN);
    CHECK(near_rel_abs(out[6], 0.5, 1e-12, 1e-12));

    vmath::fused_sq_affine(x.data(), 2.0, 1.0, out.data(), kN);
    CHECK(out[6] == 1.0 && keel::is_nan(out[5]));
    vmath::fused_sq_diff(x.data(), y.data(), out.data(), kN);
    CHECK(near_rel_abs(out[6], (x[6] - y[6]) * (x[6] - y[6]), 1e-12, 1e-12));
    vmath::fused_sq_shift_div(x.data(), 1.0, 2.0, out.data(), kN);
    CHECK(near_rel_abs(out[6], 0.25, 1e-12, 1e-12));

    x[5] = 3.0;
    y[5] = 4.0;
    vmath::fused_sqrt_sum_sq(x.data(), y.data(), out.data(), kN);
    CHECK(near_rel_abs(out[5], 5.0, 1e-12, 1e-12));

    x[5] = nanv;
    vmath::fused_soft_threshold(x.data(), 1.0, out.data(), kN);
    CHECK(out[0] == -2.0 && out[6] == 0.0 && out[10] == 1.0 && keel::is_nan(out[5]));

    // Large real affine (> kSimdInlineThreshold) to exercise Highway path
    constexpr usize kBig = 270000u;
    Array<f64> bx(kBig), bout(kBig);
    for (usize i = 0u; i < kBig; ++i) bx[i] = as<f64>(i % 100u);
    vmath::fused_affine(bx.data(), 2.0, 3.0, bout.data(), kBig);
    CHECK(bout[0] == 3.0 && bout[269999] == as<f64>(269999u % 100u) * 2.0 + 3.0);

    // Complex fused kernels
    StaticArray<c64, 4> zx{c64(1.0, 2.0), c64(-1.5, 0.5), c64(0.0, 0.0), c64(3.0, -4.0)};
    StaticArray<c64, 4> zy{c64(0.5, -1.0), c64(2.0, 1.0), c64(1.0, 0.0), c64(-1.0, 2.0)};
    StaticArray<c64, 4> zout{};
    StaticArray<f64, 4> rout{};

    const c64 csc(2.0, -1.0);
    const c64 coff(0.5, 0.25);
    vmath::fused_affine_cx(zx.data(), csc, coff, zout.data(), 4u);
    CHECK(near_rel_abs(zout[0].real(), (csc * zx[0] + coff).real(), 1e-12, 1e-12));
    CHECK(near_rel_abs(zout[0].imag(), (csc * zx[0] + coff).imag(), 1e-12, 1e-12));

    vmath::fused_axpby_cx(zx.data(), csc, zy.data(), coff, zout.data(), 4u);
    CHECK(near_rel_abs(zout[1].real(), (csc * zx[1] + coff * zy[1]).real(), 1e-12, 1e-12));
    CHECK(near_rel_abs(zout[1].imag(), (csc * zx[1] + coff * zy[1]).imag(), 1e-12, 1e-12));

    vmath::fused_shift_scale_mul_cx(zx.data(), coff, csc, zout.data(), 4u);
    CHECK(near_rel_abs(zout[0].real(), ((zx[0] - coff) * csc).real(), 1e-12, 1e-12));

    vmath::fused_shift_scale_div_cx(zx.data(), coff, csc, zout.data(), 4u);
    CHECK(near_rel_abs(zout[0].real(), ((zx[0] - coff) / csc).real(), 1e-12, 1e-12));

    vmath::fused_sq_affine_cx(zx.data(), c64(-1.0, 0.0), coff, false, zout.data(), 4u);
    const c64 neg_off = -zx[0] + coff;
    CHECK(near_rel_abs(zout[0].real(), (neg_off * neg_off).real(), 1e-12, 1e-12));

    vmath::fused_sq_diff_cx(zx.data(), zy.data(), zout.data(), 4u);
    CHECK(near_rel_abs(zout[0].real(), ((zx[0] - zy[0]) * (zx[0] - zy[0])).real(), 1e-12, 1e-12));

    vmath::fused_sq_diff_scalar_cx(zx.data(), coff, true, zout.data(), 4u);
    CHECK(near_rel_abs(zout[0].real(), ((coff - zx[0]) * (coff - zx[0])).real(), 1e-12, 1e-12));

    vmath::fused_sqrt_sum_sq_cx(zx.data(), zy.data(), zout.data(), 4u);
    const c64 sssq_ref = keel::sqrt(zx[0] * zx[0] + zy[0] * zy[0]);
    CHECK(near_rel_abs(zout[0].real(), sssq_ref.real(), 1e-12, 1e-12));
    CHECK(near_rel_abs(zout[0].imag(), sssq_ref.imag(), 1e-12, 1e-12));

    vmath::fused_sq_shift_div_cx(zx.data(), coff, csc, zout.data(), 4u);
    const c64 ssd = (zx[0] - coff) / csc;
    CHECK(near_rel_abs(zout[0].real(), (ssd * ssd).real(), 1e-12, 1e-12));

    vmath::fused_sqrt_affine_cx(zx.data(), csc, coff, true, zout.data(), 4u);
    CHECK(near_rel_abs(zout[0].real(), keel::sqrt(csc * zx[0] + coff).real(), 1e-12, 1e-12));

    vmath::fused_sqrt_shift_div_cx(zx.data(), coff, csc, zout.data(), 4u);
    CHECK(near_rel_abs(zout[0].real(), keel::sqrt((zx[0] - coff) / csc).real(), 1e-12, 1e-12));

    vmath::fused_round_like_affine_cx(zx.data(), c64(1.0, 0.0), c64(0.25, -0.75), false,
                                      vmath::UnaryOp::Trunc, zout.data(), 4u);
    CHECK(zout[1].real() == -1.0 && zout[1].imag() == 0.0);

    vmath::fused_round_like_shift_div_cx(zx.data(), c64(0.0, 0.0), c64(2.0, 0.0),
                                         vmath::UnaryOp::Round, zout.data(), 4u);
    CHECK(zout[0].real() == 1.0 && zout[0].imag() == 1.0);

    vmath::fused_trans_affine_cx(zx.data(), csc, coff, true, vmath::UnaryOp::Exp, zout.data(), 4u);
    const c64 exp_ref = keel::exp(csc * zx[0] + coff);
    CHECK(near_rel_abs(zout[0].real(), exp_ref.real(), 1e-12, 1e-12));
    CHECK(near_rel_abs(zout[0].imag(), exp_ref.imag(), 1e-12, 1e-12));

    vmath::fused_trans_shift_div_cx(zx.data(), coff, csc, vmath::UnaryOp::Sin, zout.data(), 4u);
    const c64 sin_ref = keel::sin((zx[0] - coff) / csc);
    CHECK(near_rel_abs(zout[0].real(), sin_ref.real(), 1e-12, 1e-12));
    CHECK(near_rel_abs(zout[0].imag(), sin_ref.imag(), 1e-12, 1e-12));

    vmath::fused_abs_affine_cx(zx.data(), csc, coff, true, rout.data(), 4u);
    CHECK(near_rel_abs(rout[0], keel::abs(csc * zx[0] + coff), 1e-12, 1e-12));
    vmath::fused_abs_shift_div_cx(zx.data(), coff, csc, rout.data(), 4u);
    CHECK(near_rel_abs(rout[0], keel::abs((zx[0] - coff) / csc), 1e-12, 1e-12));
    vmath::fused_abs_diff_cx(zx.data(), zy.data(), rout.data(), 4u);
    CHECK(near_rel_abs(rout[0], keel::abs(zx[0] - zy[0]), 1e-12, 1e-12));
    vmath::fused_abs_diff_scalar_cx(zx.data(), coff, rout.data(), 4u);
    CHECK(near_rel_abs(rout[0], keel::abs(zx[0] - coff), 1e-12, 1e-12));

    vmath::fused_soft_threshold_cx(zx.data(), 1.0, zout.data(), 4u);
    CHECK(zout[2].real() == 0.0 && zout[2].imag() == 0.0);
    CHECK(near_rel_abs(zout[3].real(), 2.4, 1e-12, 1e-12));
    CHECK(near_rel_abs(zout[3].imag(), -3.2, 1e-12, 1e-12));

    // abs_sq + dot_conj + stage3 + u8/u16 casts
    StaticArray<c64, 3> inf_z{c64(3.0, 4.0), c64(Limits<f64>::infinity(), nanv), c64(1.0, -2.0)};
    StaticArray<f64, 3> sq_out{};
    vmath::fused_abs_sq_cx(inf_z.data(), sq_out.data(), 3u);
    CHECK(sq_out[0] == 25.0 && is_inf(sq_out[1]) && sq_out[1] > 0.0 && sq_out[2] == 5.0);

    const f64 rx[3] = {2.0, -3.0, 4.0};
    vmath::fused_abs_sq_real(rx, sq_out.data(), 3u);
    CHECK(sq_out[0] == 4.0 && sq_out[1] == 9.0 && sq_out[2] == 16.0);

    // 3x4 complex matrices (R = 3 exercises fast FixedTag<f64,2> path)
    Array<c64> dc_a(12u), dc_b(12u);
    for (usize i = 0u; i < 12u; ++i) {
        dc_a[i] = c64(as<f64>(i + 1u), as<f64>(i % 3u) - 1.0);
        dc_b[i] = c64(0.5 * as<f64>(i), 2.0 - as<f64>(i % 4u));
    }
    f64 d1_out[4]{};
    f64 d2_out[3]{};
    vmath::fused_real_dot_conj_dim1(dc_a.data(), dc_b.data(), d1_out, 3u, 4u);
    vmath::fused_real_dot_conj_dim2(dc_a.data(), dc_b.data(), d2_out, 3u, 4u);
    for (usize c = 0u; c < 4u; ++c) {
        f64 ref = 0.0;
        for (usize r = 0u; r < 3u; ++r) {
            const c64 prod = keel::conj(dc_a[r + c * 3u]) * dc_b[r + c * 3u];
            ref += prod.real();
        }
        CHECK(near_rel_abs(d1_out[c], ref, 1e-12, 1e-12));
    }
    for (usize r = 0u; r < 3u; ++r) {
        f64 ref = 0.0;
        for (usize c = 0u; c < 4u; ++c) {
            const c64 prod = keel::conj(dc_a[r + c * 3u]) * dc_b[r + c * 3u];
            ref += prod.real();
        }
        CHECK(near_rel_abs(d2_out[r], ref, 1e-12, 1e-12));
    }

    // Real dot + mul_sum + sq_mul_sum
    const f64 ma[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const f64 mb[6] = {2.0, 0.5, 1.0, -1.0, 2.0, 3.0};
    f64 m1[2]{};
    f64 m2[3]{};
    vmath::fused_real_dot_dim1(ma, mb, m1, 3u, 2u);
    CHECK(m1[0] == 6.0 && m1[1] == 24.0);
    vmath::fused_mul_sum_dim1(ma, mb, m1, 3u, 2u);
    CHECK(m1[0] == 6.0 && m1[1] == 24.0);
    vmath::fused_mul_sum_dim2(ma, mb, m2, 3u, 2u);
    CHECK(m2[0] == -2.0 && m2[1] == 11.0 && m2[2] == 21.0);
    vmath::fused_sq_mul_sum_dim1(ma, mb, m1, 3u, 2u);
    CHECK(m1[0] == 13.0 && m1[1] == 142.0);
    vmath::fused_sq_mul_sum_dim2(ma, mb, m2, 3u, 2u);
    CHECK(m2[0] == -14.0 && m2[1] == 52.0 && m2[2] == 117.0);

    // fused_ratio_shift_clamp_scale & fused_blend_2d
    const f64 rx_n[3] = {1.0, 10.0, nanv};
    const f64 ry_n[3] = {2.0, 2.0, 1.0};
    f64 rout3[3]{};
    vmath::fused_ratio_shift_clamp_scale(rx_n, ry_n, 0.5, 0.0, 2.0, 3.0, false, rout3, 3u);
    CHECK(near_rel_abs(rout3[0], 3.0, 1e-12, 1e-12));
    CHECK(near_rel_abs(rout3[1], 6.0, 1e-12, 1e-12));
    CHECK(near_rel_abs(rout3[2], 6.0, 1e-12, 1e-12));

    const f64 bx_col[2] = {10.0, 20.0};
    const f64 bw1 = 0.5;
    const f64 by_row[3] = {1.0, 2.0, 3.0};
    const f64 bw2 = 2.0;
    const f64 bden = 2.0;
    f64 bout2d[6]{};
    vmath::fused_blend_2d(bx_col, 2u, 1u, &bw1, 1u, 1u,
                          by_row, 1u, 3u, &bw2, 1u, 1u,
                          &bden, 1u, 1u, -1.0, bout2d, 2u, 3u);
    CHECK(bout2d[0] == 1.5 && bout2d[5] == 2.0);

    // Narrowing casts u8 / u16
    const f64 cast_in[5] = {-1.0, 0.4, 0.5, 255.6, nanv};
    u8 u8_out[5]{};
    vmath::fused_affine_to_u8(cast_in, 1.0, 0.0, u8_out, 5u);
    CHECK(u8_out[0] == 0u && u8_out[1] == 0u && u8_out[2] == 1u && u8_out[3] == 255u && u8_out[4] == 0u);

    vmath::fused_rev_shift_scale_to_u8(cast_in, 10.0, 1.0, u8_out, 5u);
    CHECK(u8_out[0] == 11u && u8_out[2] == 10u && u8_out[3] == 0u && u8_out[4] == 0u);

    const f64 u16_in[4] = {-5.0, 12.9, 70000.0, nanv};
    u16 u16_out[4]{};
    vmath::fused_affine_floor_to_u16(u16_in, 1.0, 0.0, u16_out, 4u);
    CHECK(u16_out[0] == 0u && u16_out[1] == 12u && u16_out[2] == 65535u && u16_out[3] == 0u);

    vmath::fused_clamp_floor_to_u16(u16_in, 1.0, 100.0, true, u16_out, 4u);
    CHECK(u16_out[0] == 1u && u16_out[1] == 12u && u16_out[2] == 100u && u16_out[3] == 1u);
}

void test_tensor_ops_suite() {
    const f64 nanv = Limits<f64>::quiet_nan();
    const f32 nanf = Limits<f32>::quiet_nan();

    // 1. for_each_slice_bno: B=1 (mutates slice in place without corrupting src), B>1 (32x32 tiles), N=0, large parallel
    {
        const f64 src1[6] = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
        f64 sums1[2]{};
        vmath::for_each_slice_bno(src1, 1u, 3u, 2u, [&](usize out_idx, f64* slice, usize len) {
            CHECK(len == 3u);
            f64 s = 0.0;
            for (usize i = 0u; i < len; ++i) {
                s += slice[i];
                slice[i] = -999.0; // must not affect src1
            }
            sums1[out_idx] = s;
        });
        CHECK(sums1[0] == 60.0 && sums1[1] == 150.0);
        CHECK(src1[0] == 10.0 && src1[5] == 60.0);

        // N == 0 case
        usize empty_calls = 0u;
        vmath::for_each_slice_bno(src1, 3u, 0u, 2u, [&](usize out_idx, f64* slice, usize len) {
            CHECK(out_idx == empty_calls);
            CHECK(slice == nullptr && len == 0u);
            ++empty_calls;
        });
        CHECK(empty_calls == 6u);

        // B=35, N=37, O=2 (> 32x32 tile size AND total = 2590; also large > 32768)
        constexpr usize kB = 35u;
        constexpr usize kN = 37u;
        constexpr usize kO = 2u;
        Array<f64> tensor(kB * kN * kO);
        for (usize o = 0u; o < kO; ++o) {
            for (usize k = 0u; k < kN; ++k) {
                for (usize b = 0u; b < kB; ++b) {
                    tensor[(o * kN + k) * kB + b] = as<f64>(o * 10000u + b * 100u + k);
                }
            }
        }
        Array<f64> out_sums(kB * kO, 0.0);
        vmath::for_each_slice_bno(tensor.data(), kB, kN, kO, [&](usize out_idx, f64* slice, usize len) {
            CHECK(len == kN);
            f64 s = 0.0;
            for (usize k = 0u; k < len; ++k) s += slice[k];
            out_sums[out_idx] = s;
        });
        for (usize o = 0u; o < kO; ++o) {
            for (usize b = 0u; b < kB; ++b) {
                f64 expected = 0.0;
                for (usize k = 0u; k < kN; ++k) expected += as<f64>(o * 10000u + b * 100u + k);
                CHECK(out_sums[o * kB + b] == expected);
            }
        }

        // Large tensor (>= 32768) for parallel path
        constexpr usize kLB = 40u;
        constexpr usize kLN = 40u;
        constexpr usize kLO = 25u;
        Array<f64> big_t(kLB * kLN * kLO, 1.0);
        Array<f64> big_out(kLB * kLO, 0.0);
        vmath::for_each_slice_bno(big_t.data(), kLB, kLN, kLO, [&](usize out_idx, f64* slice, usize len) {
            f64 s = 0.0;
            for (usize k = 0u; k < len; ++k) s += slice[k];
            big_out[out_idx] = s;
        });
        CHECK(big_out[0] == 40.0 && big_out[kLB * kLO - 1u] == 40.0);
    }

    // 2. Sum / Mean kernels
    {
        const f32 sf[6] = {1.5f, nanf, 2.5f, 3.0f, -1.0f, 4.0f};
        CHECK(is_nan(vmath::sum_f32_as_f64(sf, 6u)));
        CHECK(is_nan(vmath::sum_f32_as_f64(sf, 6u, false)));
        CHECK(near_rel_abs(vmath::sum_f32_as_f64(sf, 6u, true), 10.0, 1e-12, 1e-12));
        CHECK(vmath::sum_f32_as_f64(nullptr, 0u) == 0.0);

        constexpr usize kParN = 262144u + 17u;
        Array<f64> par_vec(kParN, 0.5);
        CHECK(near_rel_abs(vmath::sum_f64_parallel(par_vec.data(), kParN), as<f64>(kParN) * 0.5, 1e-12, 1e-12));

        // BNO f64 sum/mean (omit_nan false/true, empty n_slice=0)
        // Shape 2x3x2: col-major
        const f64 d_bno[12] = {
            1.0, 2.0, 3.0, nanv, 5.0, 6.0,
            7.0, 8.0, nanv, nanv, 11.0, 12.0
        };
        f64 d_out[4]{};
        vmath::reduce_sum_mean_bno_f64(d_bno, 1u, 3u, 4u, false, false, d_out);
        CHECK(d_out[0] == 6.0 && is_nan(d_out[1]) && is_nan(d_out[2]) && is_nan(d_out[3]));
        vmath::reduce_sum_mean_bno_f64(d_bno, 1u, 3u, 4u, true, true, d_out);
        CHECK(d_out[0] == 2.0 && d_out[1] == 5.5 && d_out[2] == 7.5 && d_out[3] == 11.5);

        vmath::reduce_sum_mean_bno_f64(d_bno, 2u, 3u, 2u, true, true, d_out);
        CHECK(near_rel_abs(d_out[0], 3.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(d_out[1], 4.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(d_out[2], 9.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(d_out[3], 10.0, 1e-12, 1e-12));

        const f64 all_nan[3] = {nanv, nanv, nanv};
        f64 an_out[1]{};
        vmath::reduce_sum_mean_bno_f64(all_nan, 1u, 3u, 1u, false, true, an_out);
        CHECK(an_out[0] == 0.0);
        vmath::reduce_sum_mean_bno_f64(all_nan, 1u, 3u, 1u, true, true, an_out);
        CHECK(is_nan(an_out[0]));
        vmath::reduce_sum_mean_bno_f64(all_nan, 2u, 0u, 1u, false, false, d_out);
        CHECK(d_out[0] == 0.0 && d_out[1] == 0.0);
        vmath::reduce_sum_mean_bno_f64(all_nan, 2u, 0u, 1u, true, false, d_out);
        CHECK(is_nan(d_out[0]) && is_nan(d_out[1]));

        // BNO f32 -> f64
        const f32 f_bno[6] = {1.0f, nanf, 3.0f, 4.0f, 5.0f, 6.0f};
        f64 f_out[3]{};
        vmath::reduce_sum_mean_bno_f32_to_f64(f_bno, 1u, 2u, 3u, true, true, f_out);
        CHECK(f_out[0] == 1.0 && f_out[1] == 3.5 && f_out[2] == 5.5);
        vmath::reduce_sum_mean_bno_f32_to_f64(f_bno, 2u, 3u, 1u, false, true, f_out);
        CHECK(f_out[0] == 9.0 && f_out[1] == 10.0);

        // BNO u8 -> f64 (logical)
        const u8 u_bno[6] = {0u, 5u, 1u, 0u, 2u, 3u};
        f64 u_out[3]{};
        vmath::reduce_sum_mean_bno_u8_to_f64(u_bno, 1u, 2u, 3u, false, u_out);
        CHECK(u_out[0] == 1.0 && u_out[1] == 1.0 && u_out[2] == 2.0);
        vmath::reduce_sum_mean_bno_u8_to_f64(u_bno, 2u, 3u, 1u, true, u_out);
        CHECK(near_rel_abs(u_out[0], 2.0 / 3.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(u_out[1], 2.0 / 3.0, 1e-12, 1e-12));
    }

    // 3. Min/Max with 1-based index
    {
        const f64 mm1[5] = {nanv, 4.0, 1.0, 4.0, 2.0};
        f64 mv = 0.0;
        f64 mi = 0.0;
        vmath::reduce_minmax_1d(mm1, 5u, true, false, mv, mi);
        CHECK(is_nan(mv) && mi == 1.0);
        vmath::reduce_minmax_1d(mm1, 5u, true, true, mv, mi);
        CHECK(mv == 4.0 && mi == 2.0); // first index on tie
        vmath::reduce_minmax_1d(mm1, 5u, false, true, mv, mi);
        CHECK(mv == 1.0 && mi == 3.0);

        const f64 mm_allnan[3] = {nanv, nanv, nanv};
        vmath::reduce_minmax_1d(mm_allnan, 3u, false, true, mv, mi);
        CHECK(is_nan(mv) && mi == 1.0);

        // Large 1D parallel minmax (> 65536)
        constexpr usize kBigMM = 70000u;
        Array<f64> big_mm(kBigMM, 1.0);
        big_mm[0] = nanv;
        big_mm[66000] = 99.0;
        big_mm[67000] = 99.0;
        vmath::reduce_minmax_1d(big_mm.data(), kBigMM, true, true, mv, mi);
        CHECK(mv == 99.0 && mi == 66001.0);

        // Integer BNO
        const i32 imm[6] = {-5, 10, 3, -10, 7, 10};
        i32 ival[2]{};
        f64 iidx[2]{};
        vmath::reduce_minmax_bno(imm, 2u, 3u, 1u, true, false, ival, iidx);
        CHECK(ival[0] == 7 && iidx[0] == 3.0);
        CHECK(ival[1] == 10 && iidx[1] == 1.0);

        // Complex 1D and BNO (all-real vs complex mag/angle)
        const c64 cx_real[3] = {c64(-5.0, 0.0), c64(2.0, 0.0), c64(nanv, 0.0)};
        c64 cv{};
        f64 ci = 0.0;
        vmath::reduce_minmax_complex_1d(cx_real, 3u, true, true, cv, ci);
        CHECK(cv.re == 2.0 && cv.im == 0.0 && ci == 2.0);
        vmath::reduce_minmax_complex_1d(cx_real, 3u, false, true, cv, ci);
        CHECK(cv.re == -5.0 && cv.im == 0.0 && ci == 1.0);

        // Tie in magnitude: (0, -2) angle -pi/2 < (0, 2) angle +pi/2 < (-2, 0) angle pi
        const c64 cx_tie[3] = {c64(-2.0, 0.0), c64(0.0, 2.0), c64(0.0, -2.0)};
        vmath::reduce_minmax_complex_1d(cx_tie, 3u, true, false, cv, ci);
        CHECK(cv.re == -2.0 && cv.im == 0.0 && ci == 1.0);
        vmath::reduce_minmax_complex_1d(cx_tie, 3u, false, false, cv, ci);
        CHECK(cv.re == 0.0 && cv.im == -2.0 && ci == 3.0);

        c64 cb_out[2]{};
        f64 cb_idx[2]{};
        const c64 cb_in[6] = {c64(1.0, 1.0), c64(2.0, 0.0), c64(3.0, 0.0), c64(0.0, 1.0), c64(nanv, 0.0), c64(0.0, 5.0)};
        vmath::reduce_minmax_complex_bno(cb_in, 2u, 3u, 1u, true, true, cb_out, cb_idx);
        CHECK(cb_out[0].re == 3.0 && cb_idx[0] == 2.0);
        CHECK(cb_out[1].im == 5.0 && cb_idx[1] == 3.0);
    }

    // 4. Strided any/all
    {
        const f64 da[6] = {0.0, 1.0, nanv, 0.0, 2.0, 3.0};
        u8 dst_b[2]{};
        vmath::reduce_any_all_bno_f64(da, 2u, 3u, 1u, true, dst_b);
        CHECK(dst_b[0] == 1u && dst_b[1] == 1u);
        vmath::reduce_any_all_bno_f64(da, 2u, 3u, 1u, false, dst_b);
        CHECK(dst_b[0] == 0u && dst_b[1] == 0u);

        const u8 ua[4] = {1u, 0u, 1u, 2u};
        vmath::reduce_any_all_bno_u8(ua, 1u, 2u, 2u, false, dst_b);
        CHECK(dst_b[0] == 0u && dst_b[1] == 1u);
        vmath::reduce_any_all_bno_u8(ua, 2u, 0u, 1u, true, dst_b);
        CHECK(dst_b[0] == 0u && dst_b[1] == 0u);
        vmath::reduce_any_all_bno_u8(ua, 2u, 0u, 1u, false, dst_b);
        CHECK(dst_b[0] == 1u && dst_b[1] == 1u);

        const c64 ca[4] = {c64(0.0, 0.0), c64(0.0, 1.0), c64(1.0, 0.0), c64(0.0, 0.0)};
        vmath::reduce_any_all_bno_c64(ca, 2u, 2u, 1u, true, dst_b);
        CHECK(dst_b[0] == 1u && dst_b[1] == 1u);
        vmath::reduce_any_all_bno_c64(ca, 2u, 2u, 1u, false, dst_b);
        CHECK(dst_b[0] == 0u && dst_b[1] == 0u);
    }

    // 5. Cumulative scans & diff
    {
        const f64 cs_in[4] = {nanv, 2.0, nanv, 3.0};
        f64 cs_out[4]{};
        vmath::cumscan_bno_f64(vmath::CumScanOp::Sum, cs_in, 1u, 4u, 1u, false, true, cs_out);
        CHECK(cs_out[0] == 0.0 && cs_out[1] == 2.0 && cs_out[2] == 2.0 && cs_out[3] == 5.0);
        vmath::cumscan_bno_f64(vmath::CumScanOp::Prod, cs_in, 1u, 4u, 1u, true, true, cs_out);
        CHECK(cs_out[3] == 3.0 && cs_out[2] == 3.0 && cs_out[1] == 6.0 && cs_out[0] == 6.0);
        vmath::cumscan_bno_f64(vmath::CumScanOp::Max, cs_in, 1u, 4u, 1u, false, true, cs_out);
        CHECK(is_nan(cs_out[0]) && cs_out[1] == 2.0 && cs_out[2] == 2.0 && cs_out[3] == 3.0);
        vmath::cumscan_bno_f64(vmath::CumScanOp::Min, cs_in, 1u, 4u, 1u, false, false, cs_out);
        CHECK(is_nan(cs_out[0]) && is_nan(cs_out[1]) && is_nan(cs_out[2]) && is_nan(cs_out[3]));

        // Strided B=2 cumsum reverse
        const f64 bcs_in[6] = {1.0, 10.0, 2.0, 20.0, 3.0, 30.0};
        f64 bcs_out[6]{};
        vmath::cumscan_bno_f64(vmath::CumScanOp::Sum, bcs_in, 2u, 3u, 1u, true, false, bcs_out);
        CHECK(bcs_out[0] == 6.0 && bcs_out[2] == 5.0 && bcs_out[4] == 3.0);
        CHECK(bcs_out[1] == 60.0 && bcs_out[3] == 50.0 && bcs_out[5] == 30.0);

        // Complex cumsum/cummax
        const c64 cx_cs[3] = {c64(nanv, 0.0), c64(1.0, 2.0), c64(2.0, 0.0)};
        c64 cx_out[3]{};
        vmath::cumscan_bno_c64(vmath::CumScanOp::Sum, cx_cs, 1u, 3u, 1u, false, true, cx_out);
        CHECK(cx_out[0] == c64(0.0, 0.0) && cx_out[1] == c64(1.0, 2.0) && cx_out[2] == c64(3.0, 2.0));
        vmath::cumscan_bno_c64(vmath::CumScanOp::Max, cx_cs, 1u, 3u, 1u, false, true, cx_out);
        CHECK(is_nan(cx_out[0].re) && cx_out[1] == c64(1.0, 2.0) && cx_out[2] == c64(1.0, 2.0));

        // Saturating integer cumsum / cumprod
        const i8 is_in[3] = {100, 50, -30};
        i8 is_out[3]{};
        vmath::cumscan_bno_int_sat(vmath::CumScanOp::Sum, is_in, 1u, 3u, 1u, false, is_out);
        CHECK(is_out[0] == 100 && is_out[1] == 127 && is_out[2] == 97);
        const u8 us_in[3] = {20, 20, 2};
        u8 us_out[3]{};
        vmath::cumscan_bno_int_sat(vmath::CumScanOp::Prod, us_in, 1u, 3u, 1u, false, us_out);
        CHECK(us_out[0] == 20 && us_out[1] == 255 && us_out[2] == 255);

        // diff_once
        f64 df_out[4]{};
        vmath::diff_once_bno_f64(bcs_in, 2u, 3u, 1u, df_out);
        CHECK(df_out[0] == 1.0 && df_out[1] == 10.0 && df_out[2] == 1.0 && df_out[3] == 10.0);

        const i8 di_in[3] = {-100, 100, -120};
        i8 di_out[2]{};
        vmath::diff_once_bno_int_sat(di_in, 1u, 3u, 1u, di_out);
        CHECK(di_out[0] == 127 && di_out[1] == -128);
    }

    // 6. Sorting, sortrows, topkrows & nonzeros
    {
        const f64 s_in[6] = {3.0, nanv, 1.0, 2.0, 2.0, -1.0};
        f64 s_val[6]{};
        f64 s_idx[6]{};
        vmath::sort_values_bno(s_in, 1u, 6u, 1u, false, vmath::SortNanPlacement::First, s_val);
        CHECK(is_nan(s_val[0]) && s_val[1] == -1.0 && s_val[5] == 3.0);

        vmath::sort_with_indices_bno_f64(s_in, 1u, 6u, 1u, false, vmath::SortNanPlacement::Last, s_val, s_idx);
        CHECK(s_val[0] == -1.0 && s_idx[0] == 6.0);
        CHECK(s_val[1] == 1.0 && s_idx[1] == 3.0);
        CHECK(s_val[2] == 2.0 && s_idx[2] == 4.0);
        CHECK(s_val[3] == 2.0 && s_idx[3] == 5.0);
        CHECK(s_val[4] == 3.0 && s_idx[4] == 1.0);
        CHECK(is_nan(s_val[5]) && s_idx[5] == 2.0);

        // Strided B=2 sort_with_indices
        const f64 sb_in[6] = {3.0, 10.0, 1.0, 30.0, 2.0, 20.0};
        vmath::sort_with_indices_bno_f64(sb_in, 2u, 3u, 1u, true, vmath::SortNanPlacement::Auto, s_val, s_idx);
        CHECK(s_val[0] == 3.0 && s_val[2] == 2.0 && s_val[4] == 1.0);
        CHECK(s_idx[0] == 1.0 && s_idx[2] == 3.0 && s_idx[4] == 2.0);
        CHECK(s_val[1] == 30.0 && s_val[3] == 20.0 && s_val[5] == 10.0);
        CHECK(s_idx[1] == 2.0 && s_idx[3] == 3.0 && s_idx[5] == 1.0);

        // sort_complex_bno
        const c64 cx_s[4] = {c64(0.0, 2.0), c64(nanv, 0.0), c64(0.0, -2.0), c64(1.0, 0.0)};
        c64 cx_sv[4]{};
        f64 cx_si[4]{};
        vmath::sort_complex_bno(cx_s, 1u, 4u, 1u, false, vmath::SortNanPlacement::Auto, cx_sv, cx_si);
        CHECK(cx_sv[0] == c64(1.0, 0.0) && cx_si[0] == 4.0);
        CHECK(cx_sv[1] == c64(0.0, -2.0) && cx_si[1] == 3.0);
        CHECK(cx_sv[2] == c64(0.0, 2.0) && cx_si[2] == 1.0);
        CHECK(is_nan(cx_sv[3].re) && cx_si[3] == 2.0);

        // sortrows_perm_f64 (4x2 col-major)
        const f64 sr_mat[8] = {
            2.0, 1.0, 2.0, 1.0,
            10.0, 30.0, 5.0, 20.0
        };
        usize perm[4]{};
        const i32 sr_keys[2] = {1, -2};
        vmath::sortrows_perm_f64(sr_mat, 4u, 2u, ArrayRef<i32>(sr_keys, 2u), perm);
        CHECK(perm[0] == 1u && perm[1] == 3u && perm[2] == 0u && perm[3] == 2u);

        // sortrows_perm_c64
        const c64 src_mat[4] = {c64(0.0, 2.0), c64(1.0, 0.0), c64(0.0, -2.0), c64(nanv, 0.0)};
        vmath::sortrows_perm_c64(src_mat, 4u, 1u, ArrayRef<i32>(), perm);
        CHECK(perm[0] == 1u && perm[1] == 2u && perm[2] == 0u && perm[3] == 3u);

        // topkrows_perm_f64
        const f64 tk_mat[8] = {
            1.0, 3.0, nanv, 3.0,
            5.0, 1.0, 99.0, 2.0
        };
        const usize tk_cols[2] = {0u, 1u};
        const u8 tk_desc[2] = {1u, 0u};
        usize tk_perm[2]{};
        vmath::topkrows_perm_f64(tk_mat, 4u, 2u, 2u, ArrayRef<usize>(tk_cols, 2u), ArrayRef<u8>(tk_desc, 2u), tk_perm);
        CHECK(tk_perm[0] == 1u && tk_perm[1] == 3u);

        // topkrows_perm_c64 ("real" and "abs")
        const c64 tk_cmat[4] = {
            c64(-5.0, 0.0), c64(1.0, 3.0), c64(1.0, 4.0), c64(nanv, 0.0)
        };
        usize tk_cperm[3]{};
        vmath::topkrows_perm_c64(tk_cmat, 4u, 1u, 3u, ArrayRef<usize>(), ArrayRef<u8>(), true, tk_cperm);
        CHECK(tk_cperm[0] == 2u && tk_cperm[1] == 1u && tk_cperm[2] == 0u);
        vmath::topkrows_perm_c64(tk_cmat, 4u, 1u, 3u, ArrayRef<usize>(), ArrayRef<u8>(), false, tk_cperm);
        CHECK(tk_cperm[0] == 0u && tk_cperm[1] == 2u && tk_cperm[2] == 1u);

        // count_nonzero + write_nonzero_1based
        CHECK(vmath::count_nonzero(s_in, 6u) == 6u);
        const f64 nz_f[5] = {0.0, -0.0, 3.0, nanv, 0.0};
        CHECK(vmath::count_nonzero(nz_f, 5u) == 2u);
        f64 nz_idx[2]{};
        vmath::write_nonzero_1based_f64(nz_f, 5u, nz_idx);
        CHECK(nz_idx[0] == 3.0 && nz_idx[1] == 4.0);

        const u8 nz_u[4] = {0u, 1u, 0u, 7u};
        CHECK(vmath::count_nonzero(nz_u, 4u) == 2u);
        vmath::write_nonzero_1based_u8(nz_u, 4u, nz_idx);
        CHECK(nz_idx[0] == 2.0 && nz_idx[1] == 4.0);
    }

    // 7. Spacing & Grid generators
    {
        f64 ls[5]{};
        vmath::linspace_f64(-2.0, 2.0, 5u, ls);
        CHECK(ls[0] == -2.0 && ls[1] == -1.0 && ls[2] == 0.0 && ls[3] == 1.0 && ls[4] == 2.0);
        vmath::linspace_f64(3.0, 9.0, 1u, ls);
        CHECK(ls[0] == 9.0);

        f64 lg[3]{};
        vmath::logspace_f64(0.0, 2.0, 3u, lg);
        CHECK(near_rel_abs(lg[0], 1.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(lg[1], 10.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(lg[2], 100.0, 1e-12, 1e-12));

        const f64 gx[2] = {1.0, 2.0};
        const f64 gy[3] = {10.0, 20.0, 30.0};
        const f64 gz[2] = {100.0, 200.0};
        f64 mx[6]{}, my[6]{};
        vmath::meshgrid_2d_f64(ArrayRef<f64>(gx, 2u), ArrayRef<f64>(gy, 3u), mx, my);
        // [3, 2]: col 0 -> x=1, y=[10,20,30]; col 1 -> x=2, y=[10,20,30]
        CHECK(mx[0] == 1.0 && mx[2] == 1.0 && mx[3] == 2.0 && mx[5] == 2.0);
        CHECK(my[0] == 10.0 && my[2] == 30.0 && my[3] == 10.0 && my[5] == 30.0);

        vmath::ndgrid_2d_f64(ArrayRef<f64>(gx, 2u), ArrayRef<f64>(gy, 3u), mx, my);
        // [2, 3]: col c -> x=[1,2], y=gy[c]
        CHECK(mx[0] == 1.0 && mx[1] == 2.0 && mx[4] == 1.0 && mx[5] == 2.0);
        CHECK(my[0] == 10.0 && my[1] == 10.0 && my[4] == 30.0 && my[5] == 30.0);

        f64 mx3[12]{}, my3[12]{}, mz3[12]{};
        vmath::meshgrid_3d_f64(ArrayRef<f64>(gx, 2u), ArrayRef<f64>(gy, 3u), ArrayRef<f64>(gz, 2u),
                               mx3, my3, mz3);
        CHECK(mx3[0] == 1.0 && mx3[9] == 2.0 && my3[8] == 30.0 && mz3[0] == 100.0 && mz3[6] == 200.0);

        vmath::ndgrid_3d_f64(ArrayRef<f64>(gx, 2u), ArrayRef<f64>(gy, 3u), ArrayRef<f64>(gz, 2u),
                               mx3, my3, mz3);
        CHECK(mx3[0] == 1.0 && mx3[1] == 2.0 && my3[4] == 30.0 && mz3[0] == 100.0 && mz3[6] == 200.0);
    }

    // Complex single (<c32>) tensor ops, sign<c32|c64>, pack_complex_strided, Stage 2/3/VM kernels
    {
        c32 z4[4] = {c32(0.0f, 0.0f), c32(3.0f, 4.0f), c32(-5.0f, 0.0f), c32(0.0f, -2.0f)};
        c32 s4[4]{};
        vmath::sign<c32>(z4, s4, 4u);
        CHECK(s4[0].real() == 0.0f && s4[0].imag() == 0.0f);
        CHECK(near_rel_abs(s4[1].real(), 0.6f, 1e-6f, 1e-6f) && near_rel_abs(s4[1].imag(), 0.8f, 1e-6f, 1e-6f));
        CHECK(s4[2].real() == -1.0f && s4[3].imag() == -1.0f);

        const f32 rp[3] = {1.0f, 2.0f, 3.0f};
        const f32 ip_s = 7.0f;
        c32 pk[3]{};
        vmath::pack_complex_strided<f32>(rp, 1u, &ip_s, 0u, pk, 3u);
        CHECK(pk[0].real() == 1.0f && pk[2].real() == 3.0f && pk[1].imag() == 7.0f);

        // minmax_binary & count_nonzero<c32> & diff_once_bno_c32 & cumscan_bno_c32
        f32 ma[3] = {1.0f, Limits<f32>::quiet_nan(), 5.0f};
        f32 mb = 3.0f;
        f32 mout[3]{};
        vmath::minmax_binary<f32>(ma, 1u, &mb, 0u, mout, 3u, true, true);
        CHECK(mout[0] == 3.0f && mout[1] == 3.0f && mout[2] == 5.0f);
        CHECK(vmath::count_nonzero<c32>(z4, 4u) == 3u);
        c32 cdif[3]{};
        vmath::diff_once_bno_c32(z4, 1u, 4u, 1u, cdif);
        CHECK(cdif[0].real() == 3.0f && cdif[0].imag() == 4.0f);
        c32 csum[4]{};
        vmath::cumscan_bno_c32(vmath::CumScanOp::Sum, z4, 1u, 4u, 1u, false, false, csum);
        CHECK(csum[3].real() == -2.0f && csum[3].imag() == 2.0f);

        // Stage 2 Euler + conj-mul + abs_sq<c32> + VM fma
        const f32 th[2] = {0.0f, 1.0f};
        c32 eout[2]{};
        vmath::fused_exp_complex_affine_real<f32>(th, c32(0.0f, 1.0f), c32(0.0f, 0.0f), eout, 2u);
        CHECK(near_rel_abs(eout[0].real(), 1.0f, 1e-6f, 1e-6f));
        CHECK(near_rel_abs(eout[1].real(), keel::cos(1.0f), 1e-5f, 1e-5f));
        CHECK(near_rel_abs(eout[1].imag(), keel::sin(1.0f), 1e-5f, 1e-5f));

        f32 asq[2]{};
        vmath::fused_abs_sq_cx(z4 + 1, asq, 2u);
        CHECK(asq[0] == 25.0f && asq[1] == 25.0f);

        c32 fout[2]{};
        const bool hi = vmath::fused_fma_mixed_cx<c32>(
            eout, nullptr, c32(0.0f, 0.0f),
            z4 + 1, nullptr, c32(0.0f, 0.0f),
            nullptr, nullptr, c32(2.0f, 0.0f),
            true, fout, 2u);
        CHECK(hi && near_rel_abs(fout[0].real(), 7.0f, 1e-5f, 1e-5f));
    }
}

void test_num_kernels_suite() {
    {
        const c64 a[3] = {c64(1.0, 2.0), c64(3.0, 0.0), c64(2.0, -1.0)};
        const c64 b[3] = {c64(1.0, 2.0), c64(2.0, 9.0), c64(2.0, 5.0)};
        u8 out[3]{};
        vmath::cmp_complex_vv<c64>(vmath::CmpOp::Eq, a, 1u, b, 1u, out, 3u);
        CHECK(out[0] == 1u && out[1] == 0u && out[2] == 0u);
        vmath::cmp_complex_vv<c64>(vmath::CmpOp::Gt, a, 1u, b, 1u, out, 3u);
        CHECK(out[0] == 0u && out[1] == 1u && out[2] == 0u);
    }
    {
        const u8 lu[3] = {1u, 0u, 2u};
        u8 lo[3]{};
        vmath::logical_not_u8(lu, lo, 3u);
        CHECK(lo[0] == 0u && lo[1] == 1u && lo[2] == 0u);
        const f64 df[3] = {0.0, 2.5, -1.0};
        CHECK(vmath::logical_not_f64(df, lo, 3u));
        CHECK(lo[0] == 1u && lo[1] == 0u && lo[2] == 0u);
        const f64 dn[2] = {1.0, kNaN};
        CHECK(!vmath::logical_not_f64(dn, lo, 2u));
        const c64 cx[2] = {c64(0.0, 0.0), c64(0.0, 1.0)};
        CHECK(vmath::logical_not_c64(cx, lo, 2u));
        CHECK(lo[0] == 1u && lo[1] == 0u);
        CHECK(vmath::logical_truth_c64(cx, lo, 2u));
        CHECK(lo[0] == 0u && lo[1] == 1u);
        const u8 rhs[3] = {1u, 1u, 0u};
        vmath::logical_binary_u8(vmath::LogicalBinOp::Xor, lo, 1u, rhs, 1u, lo, 2u);
        CHECK(lo[0] == 1u && lo[1] == 0u);
    }
    {
        const f64 a[2] = {-2.0, 2.0};
        const f64 b_int[2] = {3.0, 0.5};
        const f64 b_frac[2] = {0.5, 0.5};
        CHECK(!vmath::any_pow_complex_f64(a, 1u, b_int, 1u, 2u));
        CHECK(vmath::any_pow_complex_f64(a, 1u, b_frac, 1u, 2u));
    }
    {
        const f64 src[2] = {0.0, 4.0};
        f64 mant[2]{}, expv[2]{};
        vmath::frexp_f64(src, mant, expv, 2u);
        CHECK(mant[0] == 0.0 && expv[0] == 0.0);
        CHECK(mant[1] == 0.5 && expv[1] == 3.0);

        const c64 zsrc[2] = {c64(4.0, 0.0), c64(0.0, 0.0)};
        c64 zmant[2]{};
        vmath::frexp_c64(zsrc, zmant, expv, 2u);
        CHECK(zmant[0].re == 0.5 && zmant[0].im == 0.0 && expv[0] == 3.0);
        CHECK(zmant[1].re == 0.0 && expv[1] == 0.0);

        const f64 ssrc[3] = {-2.0, 3.5, kNaN};
        f64 sout[3]{};
        vmath::subplus_f64(ssrc, sout, 3u);
        CHECK(sout[0] == 0.0 && sout[1] == 3.5 && keel::is_nan(sout[2]));

        vmath::atan2_zero_num_f64(src, sout, 2u);
        CHECK(sout[0] == 0.0 && sout[1] == 0.0);

        f64 uw[3] = {0.0, kTau - 0.1, kTau * 2.0 - 0.2};
        vmath::unwrap_1d_f64(uw, 3u, kPi);
        CHECK(near_rel_abs(uw[1], -0.1, 1e-12, 1e-12));
        CHECK(near_rel_abs(uw[2], -0.2, 1e-12, 1e-12));
    }
    {
        const f64 v[3] = {2.0, 3.0, 4.0};
        CHECK(vmath::prod_f64(v, 3u) == 24.0);
        const c64 z[2] = {c64(1.0, 2.0), c64(3.0, -1.0)};
        CHECK(vmath::sum_c64(z, 2u).re == 4.0 && vmath::sum_c64(z, 2u).im == 1.0);
        CHECK(vmath::prod_c64(z, 2u).re == 5.0 && vmath::prod_c64(z, 2u).im == 5.0);
        const f64 r1 = vmath::reduce_1d_op(
            v, 3u, []() noexcept { return 0.0; },
            [](f64 acc, f64 x) noexcept { return acc + x; },
            [](f64 acc, usize n) noexcept { return acc / as<f64>(n); });
        CHECK(r1 == 3.0);
    }
    {
        const f64 a0[2] = {10.0, 20.0};
        const f64 a1[2] = {1.0, 2.0};
        const ArrayRef<f64> axes[2] = {ArrayRef<f64>(a0, 2u), ArrayRef<f64>(a1, 2u)};
        f64 g0[4]{}, g1[4]{};
        f64* gouts[2] = {g0, g1};
        vmath::ndgrid_nd_f64(ArrayRef<ArrayRef<f64>>(axes, 2u), ArrayRef<f64*>(gouts, 2u));
        CHECK(g0[0] == 10.0 && g0[1] == 20.0 && g0[2] == 10.0 && g0[3] == 20.0);
        CHECK(g1[0] == 1.0 && g1[1] == 1.0 && g1[2] == 2.0 && g1[3] == 2.0);
    }
    {
        const c64 in[3] = {c64(5.0, 0.0), c64(1.0, 2.0), c64(1.0, -2.0)};
        c64 out[3]{};
        CHECK(vmath::cplxpair_bno_c64(in, 1u, 3u, 1u, 1e-12, out));
        CHECK(out[0].im == -2.0 && out[1].im == 2.0 && out[2].re == 5.0);
        const c64 bad[2] = {c64(1.0, 2.0), c64(5.0, 0.0)};
        c64 bad_out[2]{};
        CHECK(!vmath::cplxpair_bno_c64(bad, 1u, 2u, 1u, 1e-12, bad_out));
    }
    {
        const f64 src[3] = {1.0, kNaN, 2.0};
        f64 dst[3] = {1.0, 1.0, 3.0};
        vmath::cum_propagate_nan_bno_f64(src, 1u, 3u, 1u, dst);
        CHECK(dst[0] == 1.0 && keel::is_nan(dst[1]) && keel::is_nan(dst[2]));

        const f64 ex[3] = {3.0, 5.0, 2.0};
        f64 idx[3]{};
        vmath::cum_extrema_indices_bno_f64(ex, 1u, 3u, 1u, true, false, false, idx);
        CHECK(idx[0] == 1.0 && idx[1] == 2.0 && idx[2] == 2.0);
    }
    {
        f64 idx[2] = {1.0, 2.0};
        const usize nld[1] = {2u}, nls[1] = {1u};
        const usize ld[1] = {3u}, ls[1] = {2u};
        vmath::remap_linear_minmax_index_f64(
            idx, 2u, ArrayRef<usize>(nld, 1u), ArrayRef<usize>(nls, 1u),
            ArrayRef<usize>(ld, 1u), ArrayRef<usize>(ls, 1u));
        CHECK(idx[0] == 1.0 && idx[1] == 4.0);

        const f64 a[2] = {1.0, kNaN};
        const f64 b[1] = {2.0};
        f64 out[2] = {10.0, 20.0};
        const usize da[2] = {2u, 1u}, db[2] = {1u, 1u}, od[2] = {2u, 1u};
        vmath::mask_binary_includenan_f64(
            a, ArrayRef<usize>(da, 2u), b, ArrayRef<usize>(db, 2u),
            out, ArrayRef<usize>(od, 2u));
        CHECK(out[0] == 10.0 && keel::is_nan(out[1]));
    }
}

void test_wave21_math_kernels_suite() {
    // 1. Rounding tie modes + complex rounding
    {
        const f64 in[6] = {2.5, 3.5, -2.5, -3.5, 2.25, kNaN};
        f64 out[6]{};
        vmath::round_tie(in, out, 6u, RoundTieMode::FromZero);
        CHECK(out[0] == 3.0 && out[1] == 4.0 && out[2] == -3.0 && out[3] == -4.0 && out[4] == 2.0 && is_nan(out[5]));
        vmath::round_tie(in, out, 6u, RoundTieMode::Even);
        CHECK(out[0] == 2.0 && out[1] == 4.0 && out[2] == -2.0 && out[3] == -4.0);
        vmath::round_tie(in, out, 6u, RoundTieMode::ToZero);
        CHECK(out[0] == 2.0 && out[1] == 3.0 && out[2] == -2.0 && out[3] == -3.0);
        vmath::round_tie(in, out, 6u, RoundTieMode::PlusInf);
        CHECK(out[0] == 3.0 && out[1] == 4.0 && out[2] == -2.0 && out[3] == -3.0);
        vmath::round_tie(in, out, 6u, RoundTieMode::MinusInf);
        CHECK(out[0] == 2.0 && out[1] == 3.0 && out[2] == -3.0 && out[3] == -4.0);

        const f32 inf32[4] = {1.5f, 2.5f, -1.5f, -2.5f};
        f32 out32[4]{};
        vmath::round_tie(inf32, out32, 4u, RoundTieMode::Even);
        CHECK(out32[0] == 2.0f && out32[1] == 2.0f && out32[2] == -2.0f && out32[3] == -2.0f);

        const f64 dg_in[3] = {1.25, 1234.5, 0.0};
        vmath::round_digits_tie(dg_in, out, 3u, 1, false, RoundTieMode::Even);
        CHECK(out[0] == 1.2 && out[1] == 1234.5 && out[2] == 0.0);
        vmath::round_digits_tie(dg_in, out, 3u, 2, true, RoundTieMode::FromZero);
        CHECK(out[0] == 1.3 && out[1] == 1200.0 && out[2] == 0.0);
        vmath::round_digits_tie(dg_in, out, 3u, -2, false, RoundTieMode::FromZero);
        CHECK(out[1] == 1200.0);

        const f32 dg32[2] = {1.25f, 1234.5f};
        vmath::round_digits_tie(dg32, out32, 2u, 1, false, RoundTieMode::Even);
        CHECK(near_rel_abs(out32[0], 1.2f, 1e-6f, 1e-6f));

        const c64 cx_in[2] = {c64(2.5, 3.5), c64(-2.5, -3.5)};
        c64 cx_out[2]{};
        vmath::round_tie(cx_in, cx_out, 2u, RoundTieMode::Even);
        CHECK(cx_out[0] == c64(2.0, 4.0) && cx_out[1] == c64(-2.0, -4.0));
        vmath::round_digits_tie(cx_in, cx_out, 2u, 0, false, RoundTieMode::ToZero);
        CHECK(cx_out[0] == c64(2.0, 3.0) && cx_out[1] == c64(-2.0, -3.0));
        vmath::floor(cx_in, cx_out, 2u);
        CHECK(cx_out[0] == c64(2.0, 3.0) && cx_out[1] == c64(-3.0, -4.0));
        vmath::ceil(cx_in, cx_out, 2u);
        CHECK(cx_out[0] == c64(3.0, 4.0) && cx_out[1] == c64(-2.0, -3.0));
    }

    // 2. nthroot
    {
        const f64 x[4] = {-27.0, 16.0, 0.0, 8.0};
        const f64 n_ok[4] = {3.0, 4.0, 2.0, 0.0};
        f64 dst[4]{};
        CHECK(vmath::try_nthroot_f64(x, 1u, n_ok, 1u, dst, 4u));
        CHECK(near_rel_abs(dst[0], -3.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(dst[1], 2.0, 1e-12, 1e-12));
        CHECK(dst[2] == 0.0 && is_nan(dst[3]));

        const f64 n_scalar = 3.0;
        CHECK(vmath::try_nthroot_f64(x, 1u, &n_scalar, 0u, dst, 4u));
        CHECK(near_rel_abs(dst[0], -3.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(dst[3], 2.0, 1e-12, 1e-12));

        const f64 bad_n[4] = {3.0, 2.0, 2.0, 2.0};
        const f64 bad_x[4] = {1.0, -4.0, 9.0, 16.0};
        CHECK(!vmath::try_nthroot_f64(bad_x, 1u, bad_n, 1u, dst, 4u));

        // 2D broadcast nthroot
        const f64 bx[2] = {-8.0, 27.0};
        const f64 bn[2] = {3.0, 3.0};
        f64 bout[4]{};
        const usize dx[2] = {2u, 1u}, dn[2] = {1u, 2u}, do_dims[2] = {2u, 2u};
        CHECK(vmath::try_nthroot_nd_f64(bx, ArrayRef<usize>(dx, 2u), bn, ArrayRef<usize>(dn, 2u),
                                        bout, ArrayRef<usize>(do_dims, 2u)));
        CHECK(near_rel_abs(bout[0], -2.0, 1e-12, 1e-12) && near_rel_abs(bout[3], 3.0, 1e-12, 1e-12));
    }

    // 3. try_asecd, try_acscd, real_to_complex, atan_branch, atanh_branch, complex *d/recip/pi
    {
        const f64 deg_in[3] = {2.0, -2.0, kNaN};
        f64 deg_out[3]{};
        CHECK(vmath::try_asecd(deg_in, deg_out, 3u));
        CHECK(near_rel_abs(deg_out[0], 60.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(deg_out[1], 120.0, 1e-12, 1e-12));
        CHECK(is_nan(deg_out[2]));

        const f64 csc_in[3] = {2.0, 0.0, -2.0};
        CHECK(vmath::try_acscd(csc_in, deg_out, 3u));
        CHECK(near_rel_abs(deg_out[0], 30.0, 1e-12, 1e-12) && is_nan(deg_out[1]));
        CHECK(near_rel_abs(deg_out[2], -30.0, 1e-12, 1e-12));

        const f64 ood[2] = {2.0, 0.5};
        CHECK(!vmath::try_asecd(ood, deg_out, 2u));
        CHECK(!vmath::try_acscd(ood, deg_out, 2u));

        const f64 r_in[3] = {0.5, 2.0, -2.0};
        c64 c_out[3]{};
        vmath::asin_real_to_complex(r_in, c_out, 3u);
        CHECK(near_rel_abs(c_out[0].re, keel::asin(0.5), 1e-12, 1e-12) && c_out[0].im == 0.0);
        CHECK(near_rel_abs(c_out[1].re, kHalfPi, 1e-12, 1e-12) && c_out[1].im < 0.0);
        CHECK(near_rel_abs(c_out[2].re, -kHalfPi, 1e-12, 1e-12) && c_out[2].im > 0.0);

        vmath::acos_real_to_complex_f64(r_in, c_out, 3u);
        CHECK(c_out[1].re == 0.0 && c_out[1].im > 0.0);
        vmath::acosh_real_to_complex(r_in, c_out, 3u);
        CHECK(c_out[1].im == 0.0 && c_out[2].im > 0.0);
        vmath::atanh_real_to_complex(r_in, c_out, 3u);
        CHECK(c_out[1].im > 0.0 && c_out[2].im < 0.0);
        vmath::asec_real_to_complex(r_in, c_out, 3u);
        vmath::acsc_real_to_complex(r_in, c_out, 3u);
        vmath::asech_real_to_complex(r_in, c_out, 3u);
        vmath::acoth_real_to_complex(r_in, c_out, 3u);
        vmath::asecd_real_to_complex(r_in, c_out, 3u);
        vmath::acscd_real_to_complex(r_in, c_out, 3u);
        vmath::sqrt_real_to_complex(r_in, c_out, 3u);
        CHECK(near_rel_abs(c_out[2].im, keel::sqrt(2.0), 1e-12, 1e-12));
        vmath::log_real_to_complex(r_in, c_out, 3u);
        CHECK(near_rel_abs(c_out[2].im, kPi, 1e-12, 1e-12));
        vmath::log2_real_to_complex(r_in, c_out, 3u);
        vmath::log10_real_to_complex(r_in, c_out, 3u);
        vmath::log1p_real_to_complex(r_in, c_out, 3u);
        CHECK(near_rel_abs(c_out[2].im, kPi, 1e-12, 1e-12));

        const f32 rf_in[2] = {-4.0f, 9.0f};
        c32 cf_out[2]{};
        vmath::sqrt_real_to_complex_f32(rf_in, cf_out, 2u);
        CHECK(cf_out[0].re == 0.0f && cf_out[0].im == 2.0f && cf_out[1].re == 3.0f && cf_out[1].im == 0.0f);

        const c64 br_in[2] = {c64(0.0, 2.0), c64(2.0, 0.0)};
        c64 br_out[2]{};
        vmath::atan_branch(br_in, br_out, 2u);
        CHECK(near_rel_abs(br_out[0].re, -kHalfPi, 1e-12, 1e-12));
        vmath::atanh_branch(br_in, br_out, 2u);
        CHECK(near_rel_abs(br_out[1].im, kHalfPi, 1e-12, 1e-12));

        const c64 deg_cx[2] = {c64(30.0, 0.0), c64(60.0, 0.0)};
        vmath::sind(deg_cx, br_out, 2u);
        CHECK(near_rel_abs(br_out[0].re, 0.5, 1e-12, 1e-12));
        vmath::cosd(deg_cx, br_out, 2u);
        CHECK(near_rel_abs(br_out[1].re, 0.5, 1e-12, 1e-12));
        vmath::sinpi(c_out, br_out, 2u);
        vmath::cospi(c_out, br_out, 2u);
        vmath::sec(deg_cx, br_out, 2u);
        vmath::csc(deg_cx, br_out, 2u);
        vmath::cot(deg_cx, br_out, 2u);
        vmath::secd(deg_cx, br_out, 2u);
        CHECK(near_rel_abs(br_out[1].re, 2.0, 1e-12, 1e-12));
        vmath::cscd(deg_cx, br_out, 2u);
        CHECK(near_rel_abs(br_out[0].re, 2.0, 1e-12, 1e-12));
        vmath::cbrt(deg_cx, br_out, 2u);
        vmath::deg_to_rad(deg_cx, br_out, 2u);
        vmath::rad_to_deg(br_out, br_out, 2u);
        CHECK(near_rel_abs(br_out[0].re, 30.0, 1e-12, 1e-12));
    }

    // 4. Complex grid generators
    {
        c64 cls[4]{};
        vmath::linspace_c64(c64(1.0, 2.0), c64(4.0, -1.0), 4u, cls);
        CHECK(cls[0] == c64(1.0, 2.0) && cls[3] == c64(4.0, -1.0));
        CHECK(near_rel_abs(cls[1].re, 2.0, 1e-12, 1e-12) && near_rel_abs(cls[1].im, 1.0, 1e-12, 1e-12));
        vmath::linspace_c64(c64(1.0, 2.0), c64(9.0, 8.0), 1u, cls);
        CHECK(cls[0] == c64(9.0, 8.0));

        c64 clg[3]{};
        vmath::logspace_c64(c64(0.0, 0.0), c64(2.0, 0.0), 3u, clg);
        CHECK(near_rel_abs(clg[0].re, 1.0, 1e-12, 1e-12) && near_rel_abs(clg[1].re, 10.0, 1e-12, 1e-12));
        CHECK(near_rel_abs(clg[2].re, 100.0, 1e-12, 1e-12) && clg[2].im == 0.0);

        f64 lpi[3]{};
        vmath::logspace_pi_f64(0.0, kPi, 3u, lpi);
        CHECK(near_rel_abs(lpi[0], 1.0, 1e-12, 1e-12) && near_rel_abs(lpi[2], kPi, 1e-12, 1e-12));

        vmath::logspace_pi_c64(c64(0.0, 0.0), c64(as<f64>(kPiF), 0.0), 3u, clg, true);
        CHECK(near_rel_abs(clg[2].re, as<f64>(kPiF), 1e-12, 1e-12));
    }

    // 5. Bitwise N-D broadcast & checked integer kernels
    {
        const f64 dv[3] = {0.0, 5.0, 255.0};
        u8 uv[3]{};
        CHECK(vmath::try_double_to_int_checked<u8>(dv, uv, 3u) == vmath::BitwiseCheckStatus::Ok);
        CHECK(uv[0] == 0u && uv[1] == 5u && uv[2] == 255u);
        const f64 dv_bad_int[2] = {1.0, 1.5};
        CHECK(vmath::try_double_to_int_checked<u8>(dv_bad_int, uv, 2u) == vmath::BitwiseCheckStatus::NonIntDouble);
        const f64 dv_oor[2] = {1.0, 256.0};
        CHECK(vmath::try_double_to_int_checked<u8>(dv_oor, uv, 2u) == vmath::BitwiseCheckStatus::OutOfRange);

        const u8 ba[2] = {0x0Fu, 0xF0u};
        const u8 bb[2] = {0x33u, 0xCCu};
        u8 bout[4]{};
        const usize da[2] = {2u, 1u}, db[2] = {1u, 2u}, od[2] = {2u, 2u};
        vmath::bit_binary_nd<u8>(vmath::BitwiseBinaryOp::And, ba, ArrayRef<usize>(da, 2u),
                                 bb, ArrayRef<usize>(db, 2u), bout, ArrayRef<usize>(od, 2u));
        CHECK(bout[0] == 0x03u && bout[1] == 0x30u && bout[2] == 0x0Cu && bout[3] == 0xC0u);

        vmath::bit_cmp_width_n<u8>(ba, bout, 2u, 4);
        CHECK(bout[0] == 0x00u && bout[1] == 0x0Fu);

        f64 fcmp_out[3]{};
        CHECK(vmath::try_bit_cmp_width_f64(dv, fcmp_out, 3u, 8) == vmath::BitwiseCheckStatus::Ok);
        CHECK(fcmp_out[0] == 255.0 && fcmp_out[1] == 250.0 && fcmp_out[2] == 0.0);

        const f64 sh[2] = {1.0, -2.0};
        CHECK(vmath::bitshift_broadcast_nd<u8>(ba, ArrayRef<usize>(da, 2u), sh, ArrayRef<usize>(db, 2u),
                                               bout, ArrayRef<usize>(od, 2u)));
        CHECK(bout[0] == 0x1Eu && bout[1] == 0xE0u && bout[2] == 0x03u && bout[3] == 0x3Cu);

        const f64 bp[2] = {1.0, 5.0};
        CHECK(vmath::bitget_broadcast_nd<u8>(ba, ArrayRef<usize>(da, 2u), bp, ArrayRef<usize>(db, 2u),
                                             bout, ArrayRef<usize>(od, 2u)));
        CHECK(bout[0] == 1u && bout[1] == 0u && bout[2] == 0u && bout[3] == 1u);
        const f64 bad_bp[1] = {9.0};
        const usize d1[1] = {1u};
        CHECK(!vmath::bitget_broadcast_nd<u8>(ba, ArrayRef<usize>(da, 2u), bad_bp, ArrayRef<usize>(d1, 1u),
                                              bout, ArrayRef<usize>(da, 2u)));

        const f64 bv[2] = {0.0, 1.0};
        const usize dc[3] = {1u, 1u, 2u};
        const usize od3[3] = {2u, 2u, 2u};
        u8 bset_out[8]{};
        CHECK(vmath::bitset_broadcast_nd<u8>(
                  ba, ArrayRef<usize>(da, 2u),
                  bp, ArrayRef<usize>(db, 2u),
                  bv, ArrayRef<usize>(dc, 3u),
                  bset_out, ArrayRef<usize>(od3, 3u)) == vmath::BitsetStatus::Ok);
        CHECK(bset_out[0] == 0x0Eu && bset_out[4] == 0x0Fu && bset_out[3] == 0xE0u && bset_out[7] == 0xF0u);

        const f64 bad_bv[1] = {2.0};
        CHECK(vmath::bitset_broadcast_nd<u8>(
                  ba, ArrayRef<usize>(da, 2u),
                  bp, ArrayRef<usize>(db, 2u),
                  bad_bv, ArrayRef<usize>(d1, 1u),
                  bset_out, ArrayRef<usize>(od, 2u)) == vmath::BitsetStatus::BadBitVal);
    }
}

} // namespace

int main() {
    test_real_trig_suite<f32>();
    test_real_trig_suite<f64>();
    test_exp_log_and_fused_suite<f32>();
    test_exp_log_and_fused_suite<f64>();
    test_complex_suite<f32>();
    test_complex_suite<f64>();
    test_range_wrappers_suite<f32>();
    test_range_wrappers_suite<f64>();
    test_exp10_and_fast_dsp_suite<f32>();
    test_exp10_and_fast_dsp_suite<f64>();
    test_fused_dsp_and_reductions_suite<f32>();
    test_fused_dsp_and_reductions_suite<f64>();
    test_pairwise_accuracy_f32();
    test_binary_broadcast_and_scans_suite<f32>();
    test_binary_broadcast_and_scans_suite<f64>();
    test_next_pow2_exp_suite<f32>();
    test_next_pow2_exp_suite<f64>();
    test_rows_compaction_and_broadcast_suite();
    test_variance_two_pass_suite();
    test_cmp_suite();
    test_mixed_complex_suite();
    test_vmath_fused_suite();
    test_tensor_ops_suite();
    test_num_kernels_suite();
    test_wave21_math_kernels_suite();

    if (g_failed != 0) {
        eprintln("{} keel::vmath test check(s) FAILED ({} passed)", g_failed, g_passed);
        return 1;
    }
    println("All {} keel::vmath test checks passed.", g_passed);
    return 0;
}
