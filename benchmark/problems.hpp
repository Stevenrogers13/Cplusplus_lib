// The test problems. Each one is a struct with templated f, f', g so it can be evaluated in double
// (for the solvers) and in long double (to compute a high-precision reference root).
//
//   f(x)  : the equation f(x) = 0
//   df(x) : its derivative (for Newton)
//   g(x)  : a rearrangement x = g(x) (for fixed-point iteration); only valid if has_g
//   [a,b] : bracket (bisection / false position / Illinois / Brent); also the two secant start points
//   x0    : starting guess for Newton / Steffensen / fixed point
//   scan  : range of starting points used by the "basin of convergence" scan
//
// To add your own equation: copy a struct, edit the formulas, and append it to the list in benchmark.cpp.
#pragma once
#include <cmath>

namespace problems {

constexpr double kPi = 3.14159265358979323846;

struct CosMinusX {
    static constexpr const char* name = "cos(x) - x";
    static constexpr const char* note = "classic: unique root (Dottie number), smooth, g = cos x converges";
    static constexpr bool has_g = true;
    static constexpr double a = 0.0, b = 1.0, x0 = 0.5, scan_lo = -6.0, scan_hi = 6.0;
    template <class T> static T f(T x)  { return std::cos(x) - x; }
    template <class T> static T df(T x) { return -std::sin(x) - T(1); }
    template <class T> static T g(T x)  { return std::cos(x); }
};

struct XExpX {
    static constexpr const char* name = "x*exp(x) - 1";
    static constexpr const char* note = "omega constant W(1); g = exp(-x) converges slowly (|g'| = 0.57)";
    static constexpr bool has_g = true;
    static constexpr double a = 0.0, b = 1.0, x0 = 1.0, scan_lo = -3.0, scan_hi = 3.0;
    template <class T> static T f(T x)  { return x * std::exp(x) - T(1); }
    template <class T> static T df(T x) { return (T(1) + x) * std::exp(x); }
    template <class T> static T g(T x)  { return std::exp(-x); }
};

struct ExpMinus3x {
    static constexpr const char* name = "exp(x) - 3x";
    static constexpr const char* note = "two roots (0.619 and 1.512); the benchmark targets the smaller one";
    static constexpr bool has_g = true;
    static constexpr double a = 0.0, b = 1.0, x0 = 0.5, scan_lo = -2.0, scan_hi = 4.0;
    template <class T> static T f(T x)  { return std::exp(x) - T(3) * x; }
    template <class T> static T df(T x) { return std::exp(x) - T(3); }
    template <class T> static T g(T x)  { return std::exp(x) / T(3); }
};

struct SinMinusHalfX {
    static constexpr const char* name = "sin(x) - x/2";
    static constexpr const char* note = "roots at 0 and +-1.8955; g = 2 sin x oscillates into the root";
    static constexpr bool has_g = true;
    static constexpr double a = 1.5, b = 2.5, x0 = 2.0, scan_lo = -4.0, scan_hi = 4.0;
    template <class T> static T f(T x)  { return std::sin(x) - x / T(2); }
    template <class T> static T df(T x) { return std::cos(x) - T(0.5); }
    template <class T> static T g(T x)  { return T(2) * std::sin(x); }
};

struct TanMinusX {
    static constexpr const char* name = "tan(x) - x";
    static constexpr const char* note = "root 4.4934 sits next to a pole at 3pi/2 = 4.712: hard for open methods";
    static constexpr bool has_g = true;
    static constexpr double a = 4.2, b = 4.6, x0 = 4.4, scan_lo = 3.6, scan_hi = 6.0;
    template <class T> static T f(T x)  { return std::tan(x) - x; }
    template <class T> static T df(T x) { const T t = std::tan(x); return t * t; }
    template <class T> static T g(T x)  { return std::atan(x) + T(kPi); }
};

struct BeamCoshCos {
    static constexpr const char* name = "cosh(x)*cos(x) + 1";
    static constexpr const char* note = "clamped-free beam frequency equation, first root 1.8751";
    static constexpr bool has_g = true;
    static constexpr double a = 1.5, b = 2.5, x0 = 2.0, scan_lo = 0.5, scan_hi = 5.0;
    template <class T> static T f(T x)  { return std::cosh(x) * std::cos(x) + T(1); }
    template <class T> static T df(T x) { return std::sinh(x) * std::cos(x) - std::cosh(x) * std::sin(x); }
    template <class T> static T g(T x)  { return std::acos(T(-1) / std::cosh(x)); }
};

struct TripleRoot {
    static constexpr const char* name = "(x-1)^3 * exp(x)";
    static constexpr const char* note = "root of multiplicity 3: Newton/secant/Steffensen drop to linear convergence";
    static constexpr bool has_g = false;
    static constexpr double a = 0.0, b = 2.5, x0 = 2.0, scan_lo = -1.0, scan_hi = 3.0;
    template <class T> static T f(T x)  { const T u = x - T(1); return u * u * u * std::exp(x); }
    template <class T> static T df(T x) { const T u = x - T(1); return u * u * (x + T(2)) * std::exp(x); }
    template <class T> static T g(T x)  { return x; }
};

struct AtanX {
    static constexpr const char* name = "atan(x)";
    static constexpr const char* note = "Newton from |x0| > 1.39 diverges; bracketing methods are unaffected";
    static constexpr bool has_g = false;
    static constexpr double a = -2.0, b = 3.0, x0 = 1.5, scan_lo = -5.0, scan_hi = 5.0;
    template <class T> static T f(T x)  { return std::atan(x); }
    template <class T> static T df(T x) { return T(1) / (T(1) + x * x); }
    template <class T> static T g(T x)  { return x; }
};

struct KeplerE09 {
    static constexpr const char* name = "x - 0.9 sin(x) - 0.5";
    static constexpr const char* note = "Kepler's equation, eccentricity 0.9, mean anomaly 0.5; g converges slowly";
    static constexpr bool has_g = true;
    static constexpr double a = 0.0, b = kPi, x0 = 0.5, scan_lo = -6.0, scan_hi = 6.0;
    template <class T> static T f(T x)  { return x - T(0.9) * std::sin(x) - T(0.5); }
    template <class T> static T df(T x) { return T(1) - T(0.9) * std::cos(x); }
    template <class T> static T g(T x)  { return T(0.5) + T(0.9) * std::sin(x); }
};

}  // namespace problems
