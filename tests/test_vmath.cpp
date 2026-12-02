#include "keel/array.h"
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

    if (g_failed != 0) {
        eprintln("{} keel::vmath test check(s) FAILED ({} passed)", g_failed, g_passed);
        return 1;
    }
    println("All {} keel::vmath test checks passed.", g_passed);
    return 0;
}
