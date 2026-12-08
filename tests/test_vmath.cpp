#include "keel/array.h"
#include "keel/bits.h"
#include "keel/format.h"
#include "keel/math.h"
#include "keel/static_array.h"
#include "keel/vmath.h"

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

    if (g_failed != 0) {
        eprintln("{} keel::vmath test check(s) FAILED ({} passed)", g_failed, g_passed);
        return 1;
    }
    println("All {} keel::vmath test checks passed.", g_passed);
    return 0;
}
