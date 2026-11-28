// transeq - a small, dependency-free library of root finders for transcendental equations f(x) = 0.
//
// All solvers are templates over the callable type, so the compiler can inline your function
// (no std::function overhead).  Every solver returns a transeq::Result with the root estimate,
// the number of iterations, how many times f / f' were evaluated, and a Status code.
//
// Stopping rule shared by all methods:  |x_{k+1} - x_k| <= xtol   (bracketing methods: bracket width <= xtol)
//
//   Bracketing  (need a, b with f(a)*f(b) <= 0, always converge):  bisection, false_position, illinois, brent
//   Open        (need starting guess(es), may diverge)           :  secant, newton, steffensen, fixed_point
#pragma once

#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace transeq {

enum class Status {
    Converged,       // stopping rule satisfied (or f(x) == 0 exactly)
    MaxIterations,   // iteration limit reached first
    InvalidBracket,  // f(a) and f(b) have the same sign
    DerivativeZero,  // Newton met f'(x) == 0
    Stagnation,      // division by zero in a secant / Steffensen step
    Diverged,        // |x| grew beyond 1e150
    NonFinite        // f produced NaN or +-inf
};

enum class Method { Bisection, FalsePosition, Illinois, Secant, Newton, Steffensen, FixedPoint, Brent };

struct Options {
    double xtol = 1e-12;        // absolute tolerance on the step / bracket width
    int max_iter = 200;         // maximum number of iterations
    bool record_history = false;  // store every iterate in Result::history (costs an allocation; off for timing)
};

struct Result {
    double root = std::numeric_limits<double>::quiet_NaN();
    int iterations = 0;   // completed iterations (not counting the initial evaluations of f at the start points)
    int f_evals = 0;      // evaluations of f (or of g for fixed_point)
    int df_evals = 0;     // evaluations of f'
    double last_step = std::numeric_limits<double>::quiet_NaN();  // |x_{k+1}-x_k| or half bracket width at exit
    Status status = Status::MaxIterations;
    std::vector<double> history;  // iterates x_1, x_2, ... (only if Options::record_history)

    bool converged() const { return status == Status::Converged; }
    int total_evals() const { return f_evals + df_evals; }
};

// Names and method properties (implemented in src/transeq.cpp).
const char* to_string(Status s);
const char* to_string(Method m);
bool needs_bracket(Method m);
bool needs_derivative(Method m);
const std::vector<Method>& all_methods();

namespace detail {

constexpr double kDivergeLimit = 1e150;

inline bool finite(double x) { return std::isfinite(x); }

inline void record(Result& r, const Options& o, double x) {
    if (o.record_history) r.history.push_back(x);
}

// Common start-up checks for bracketing methods. Returns true if the solver can continue.
template <class F>
bool start_bracket(F& f, double& a, double& b, double& fa, double& fb, Result& r) {
    if (a > b) std::swap(a, b);
    fa = f(a);
    fb = f(b);
    r.f_evals = 2;
    if (!finite(fa) || !finite(fb)) { r.status = Status::NonFinite; return false; }
    if (fa == 0.0) { r.root = a; r.status = Status::Converged; r.last_step = 0.0; return false; }
    if (fb == 0.0) { r.root = b; r.status = Status::Converged; r.last_step = 0.0; return false; }
    if ((fa < 0.0) == (fb < 0.0)) { r.status = Status::InvalidBracket; return false; }
    return true;
}

template <class F>
Result false_position_impl(F&& f, double a, double b, const Options& opt, bool illinois) {
    Result r;
    double fa, fb;
    if (!start_bracket(f, a, b, fa, fb, r)) return r;
    double c_prev = std::numeric_limits<double>::infinity();
    int side = 0;  // which end was replaced last time: -1 = b, +1 = a
    for (int k = 1; k <= opt.max_iter; ++k) {
        const double c = (a * fb - b * fa) / (fb - fa);
        const double fc = f(c);
        ++r.f_evals;
        r.iterations = k;
        record(r, opt, c);
        if (!finite(c) || !finite(fc)) { r.root = c; r.status = Status::NonFinite; return r; }
        r.root = c;
        r.last_step = std::fabs(c - c_prev);
        if (fc == 0.0) { r.last_step = 0.0; r.status = Status::Converged; return r; }
        if ((fc < 0.0) == (fb < 0.0)) {  // root lies in [a, c]: replace b
            b = c; fb = fc;
            if (illinois && side == -1) fa *= 0.5;  // Illinois: halve the stagnant end's function value
            side = -1;
        } else {                          // root lies in [c, b]: replace a
            a = c; fa = fc;
            if (illinois && side == +1) fb *= 0.5;
            side = +1;
        }
        if (r.last_step <= opt.xtol) { r.status = Status::Converged; return r; }
        c_prev = c;
    }
    r.status = Status::MaxIterations;
    return r;
}

}  // namespace detail

// ---------------------------------------------------------------------------------------------
// Bisection: halves the bracket every step. Linear convergence (1 bit per evaluation), never fails.
template <class F>
Result bisection(F&& f, double a, double b, const Options& opt = {}) {
    Result r;
    double fa, fb;
    if (!detail::start_bracket(f, a, b, fa, fb, r)) return r;
    for (int k = 1; k <= opt.max_iter; ++k) {
        const double m = a + 0.5 * (b - a);
        const double fm = f(m);
        ++r.f_evals;
        r.iterations = k;
        detail::record(r, opt, m);
        r.root = m;
        if (!detail::finite(fm)) { r.status = Status::NonFinite; return r; }
        if (fm == 0.0) { r.last_step = 0.0; r.status = Status::Converged; return r; }
        if ((fm < 0.0) == (fa < 0.0)) { a = m; fa = fm; } else { b = m; fb = fm; }
        r.last_step = b - a;
        if (b - a <= opt.xtol) { r.status = Status::Converged; return r; }
    }
    r.status = Status::MaxIterations;
    return r;
}

// False position (regula falsi): secant line through the bracket ends. Superlinear in theory but one end
// often stays fixed, which makes plain regula falsi converge only linearly (and sometimes very slowly).
template <class F>
Result false_position(F&& f, double a, double b, const Options& opt = {}) {
    return detail::false_position_impl(std::forward<F>(f), a, b, opt, false);
}

// Illinois algorithm: regula falsi that halves the stagnant end's f-value, restoring superlinear
// convergence (order ~1.44 per evaluation) while keeping the bracket.
template <class F>
Result illinois(F&& f, double a, double b, const Options& opt = {}) {
    return detail::false_position_impl(std::forward<F>(f), a, b, opt, true);
}

// Secant method: needs two starting points (not necessarily a bracket). Order ~1.618, one f-evaluation per step.
template <class F>
Result secant(F&& f, double x0, double x1, const Options& opt = {}) {
    Result r;
    double f0 = f(x0), f1 = f(x1);
    r.f_evals = 2;
    if (!detail::finite(f0) || !detail::finite(f1)) { r.status = Status::NonFinite; return r; }
    if (f0 == 0.0) { r.root = x0; r.last_step = 0.0; r.status = Status::Converged; return r; }
    if (f1 == 0.0) { r.root = x1; r.last_step = 0.0; r.status = Status::Converged; return r; }
    r.root = x1;
    for (int k = 1; k <= opt.max_iter; ++k) {
        if (f1 == f0) { r.status = Status::Stagnation; return r; }
        const double x2 = x1 - f1 * (x1 - x0) / (f1 - f0);
        r.iterations = k;
        detail::record(r, opt, x2);
        r.root = x2;
        r.last_step = std::fabs(x2 - x1);
        if (!detail::finite(x2)) { r.status = Status::NonFinite; return r; }
        if (std::fabs(x2) > detail::kDivergeLimit) { r.status = Status::Diverged; return r; }
        const double f2 = f(x2);
        ++r.f_evals;
        if (!detail::finite(f2)) { r.status = Status::NonFinite; return r; }
        x0 = x1; f0 = f1; x1 = x2; f1 = f2;
        if (f1 == 0.0 || r.last_step <= opt.xtol) { r.status = Status::Converged; return r; }
    }
    r.status = Status::MaxIterations;
    return r;
}

// Newton-Raphson: x <- x - f(x)/f'(x). Quadratic convergence near a simple root (2 evaluations per step),
// but needs f', can leave the region of interest, and is only linear at multiple roots.
template <class F, class DF>
Result newton(F&& f, DF&& df, double x0, const Options& opt = {}) {
    Result r;
    double x = x0;
    r.root = x;
    for (int k = 1; k <= opt.max_iter; ++k) {
        const double fx = f(x);
        ++r.f_evals;
        if (!detail::finite(fx)) { r.status = Status::NonFinite; return r; }
        if (fx == 0.0) { r.root = x; r.last_step = 0.0; r.status = Status::Converged; return r; }
        const double d = df(x);
        ++r.df_evals;
        if (!detail::finite(d)) { r.status = Status::NonFinite; return r; }
        if (d == 0.0) { r.status = Status::DerivativeZero; return r; }
        const double dx = fx / d;
        x -= dx;
        r.iterations = k;
        r.root = x;
        r.last_step = std::fabs(dx);
        detail::record(r, opt, x);
        if (!detail::finite(x)) { r.status = Status::NonFinite; return r; }
        if (std::fabs(x) > detail::kDivergeLimit) { r.status = Status::Diverged; return r; }
        if (r.last_step <= opt.xtol) { r.status = Status::Converged; return r; }
    }
    r.status = Status::MaxIterations;
    return r;
}

// Steffensen's method: Newton-like quadratic convergence without a derivative, using
// f'(x) ~ (f(x+f(x)) - f(x)) / f(x). Two f-evaluations per step.
template <class F>
Result steffensen(F&& f, double x0, const Options& opt = {}) {
    Result r;
    double x = x0;
    r.root = x;
    for (int k = 1; k <= opt.max_iter; ++k) {
        const double fx = f(x);
        ++r.f_evals;
        if (!detail::finite(fx)) { r.status = Status::NonFinite; return r; }
        if (fx == 0.0) { r.root = x; r.last_step = 0.0; r.status = Status::Converged; return r; }
        const double fxx = f(x + fx);
        ++r.f_evals;
        if (!detail::finite(fxx)) { r.status = Status::NonFinite; return r; }
        const double denom = fxx - fx;
        if (denom == 0.0) { r.status = Status::Stagnation; return r; }
        const double dx = fx * fx / denom;
        x -= dx;
        r.iterations = k;
        r.root = x;
        r.last_step = std::fabs(dx);
        detail::record(r, opt, x);
        if (!detail::finite(x)) { r.status = Status::NonFinite; return r; }
        if (std::fabs(x) > detail::kDivergeLimit) { r.status = Status::Diverged; return r; }
        if (r.last_step <= opt.xtol) { r.status = Status::Converged; return r; }
    }
    r.status = Status::MaxIterations;
    return r;
}

// Fixed-point iteration x <- g(x) for a rearrangement x = g(x) of f(x) = 0. Converges (linearly,
// rate |g'(root)|) only if |g'| < 1 near the root. Evaluations of g are reported in f_evals.
template <class G>
Result fixed_point(G&& g, double x0, const Options& opt = {}) {
    Result r;
    double x = x0;
    r.root = x;
    for (int k = 1; k <= opt.max_iter; ++k) {
        const double xn = g(x);
        ++r.f_evals;
        r.iterations = k;
        r.root = xn;
        r.last_step = std::fabs(xn - x);
        detail::record(r, opt, xn);
        if (!detail::finite(xn)) { r.status = Status::NonFinite; return r; }
        if (std::fabs(xn) > detail::kDivergeLimit) { r.status = Status::Diverged; return r; }
        x = xn;
        if (r.last_step <= opt.xtol) { r.status = Status::Converged; return r; }
    }
    r.status = Status::MaxIterations;
    return r;
}

// Brent's method (zeroin): bracket + inverse quadratic interpolation / secant, with bisection as a safety net.
// Robust like bisection, usually as fast as the secant method.
template <class F>
Result brent(F&& f, double a, double b, const Options& opt = {}) {
    Result r;
    double fa, fb;
    if (!detail::start_bracket(f, a, b, fa, fb, r)) return r;
    const double eps = std::numeric_limits<double>::epsilon();
    double c = a, fc = fa;
    double d = b - a, e = d;
    r.root = b;
    for (int k = 1; k <= opt.max_iter; ++k) {
        if ((fb > 0.0 && fc > 0.0) || (fb < 0.0 && fc < 0.0)) { c = a; fc = fa; d = b - a; e = d; }
        if (std::fabs(fc) < std::fabs(fb)) { a = b; b = c; c = a; fa = fb; fb = fc; fc = fa; }
        const double tol1 = 2.0 * eps * std::fabs(b) + 0.5 * opt.xtol;
        const double xm = 0.5 * (c - b);
        r.root = b;
        r.last_step = std::fabs(xm);
        if (std::fabs(xm) <= tol1 || fb == 0.0) { r.status = Status::Converged; return r; }
        if (std::fabs(e) >= tol1 && std::fabs(fa) > std::fabs(fb)) {
            double p, q;
            const double s = fb / fa;
            if (a == c) {  // secant step
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {       // inverse quadratic interpolation
                const double qq = fa / fc, rr = fb / fc;
                p = s * (2.0 * xm * qq * (qq - rr) - (b - a) * (rr - 1.0));
                q = (qq - 1.0) * (rr - 1.0) * (s - 1.0);
            }
            if (p > 0.0) q = -q;
            p = std::fabs(p);
            const double min1 = 3.0 * xm * q - std::fabs(tol1 * q);
            const double min2 = std::fabs(e * q);
            if (2.0 * p < (min1 < min2 ? min1 : min2)) { e = d; d = p / q; }  // accept interpolation
            else { d = xm; e = d; }                                           // fall back to bisection
        } else {
            d = xm; e = d;
        }
        a = b; fa = fb;
        b += (std::fabs(d) > tol1) ? d : (xm >= 0.0 ? tol1 : -tol1);
        fb = f(b);
        ++r.f_evals;
        r.iterations = k;
        detail::record(r, opt, b);
        r.root = b;
        if (!detail::finite(fb)) { r.status = Status::NonFinite; return r; }
    }
    r.status = Status::MaxIterations;
    return r;
}

}  // namespace transeq
