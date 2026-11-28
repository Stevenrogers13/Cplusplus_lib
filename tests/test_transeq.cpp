// Self-contained tests (no framework). Exit code is the number of failed checks.
#include <cmath>
#include <cstdio>
#include <string>

#include "transeq/transeq.hpp"

using namespace transeq;

static int failures = 0;
#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::printf("FAILED  %s:%d  %s\n", __FILE__, __LINE__, #cond);          \
            ++failures;                                                            \
        }                                                                          \
    } while (0)

static const double kDottie = 0.7390851332151607;  // solution of cos(x) = x

int main() {
    auto f  = [](double x) { return std::cos(x) - x; };
    auto df = [](double x) { return -std::sin(x) - 1.0; };
    auto g  = [](double x) { return std::cos(x); };
    Options opt;
    opt.xtol = 1e-12;

    // Every method finds the root of cos(x) = x.
    CHECK(std::fabs(bisection(f, 0, 1, opt).root - kDottie) < 1e-11);
    CHECK(std::fabs(false_position(f, 0, 1, opt).root - kDottie) < 1e-11);
    CHECK(std::fabs(illinois(f, 0, 1, opt).root - kDottie) < 1e-11);
    CHECK(std::fabs(brent(f, 0, 1, opt).root - kDottie) < 1e-11);
    CHECK(std::fabs(secant(f, 0, 1, opt).root - kDottie) < 1e-11);
    CHECK(std::fabs(newton(f, df, 0.5, opt).root - kDottie) < 1e-12);
    CHECK(std::fabs(steffensen(f, 0.5, opt).root - kDottie) < 1e-12);
    CHECK(std::fabs(fixed_point(g, 0.5, opt).root - kDottie) < 1e-10);

    // Every one reports success and counts its work.
    CHECK(bisection(f, 0, 1, opt).converged());
    CHECK(brent(f, 0, 1, opt).converged());
    CHECK(newton(f, df, 0.5, opt).df_evals == newton(f, df, 0.5, opt).iterations);

    // Bisection needs about log2(width/tol) iterations.
    Result b = bisection(f, 0, 1, opt);
    CHECK(b.iterations >= 38 && b.iterations <= 41);
    CHECK(b.f_evals == b.iterations + 2);

    // Newton is quadratic: far fewer iterations than bisection; Brent needs fewer evaluations than bisection.
    CHECK(newton(f, df, 0.5, opt).iterations <= 6);
    CHECK(brent(f, 0, 1, opt).f_evals < b.f_evals);

    // History is recorded only on request and has one entry per iteration.
    CHECK(bisection(f, 0, 1, opt).history.empty());
    Options rec = opt;
    rec.record_history = true;
    CHECK(static_cast<int>(bisection(f, 0, 1, rec).history.size()) == b.iterations);
    CHECK(static_cast<int>(newton(f, df, 0.5, rec).history.size()) == newton(f, df, 0.5, opt).iterations);

    // Invalid bracket (f(2) and f(3) are both negative).
    CHECK(bisection(f, 2, 3, opt).status == Status::InvalidBracket);
    CHECK(brent(f, 2, 3, opt).status == Status::InvalidBracket);
    CHECK(illinois(f, 2, 3, opt).status == Status::InvalidBracket);

    // Root exactly at an endpoint is returned without iterating.
    auto lin = [](double x) { return x - 1.0; };
    Result e = bisection(lin, 1.0, 2.0, opt);
    CHECK(e.converged() && e.root == 1.0 && e.iterations == 0);

    // Reversed bracket is accepted.
    CHECK(std::fabs(brent(f, 1, 0, opt).root - kDottie) < 1e-11);

    // Newton: zero derivative is reported, divergence on atan(x) from 1.5 is detected (no false "Converged").
    auto sq = [](double x) { return x * x - 4.0; };
    auto dsq = [](double x) { return 2.0 * x; };
    CHECK(newton(sq, dsq, 0.0, opt).status == Status::DerivativeZero);
    auto at = [](double x) { return std::atan(x); };
    auto dat = [](double x) { return 1.0 / (1.0 + x * x); };
    CHECK(!newton(at, dat, 1.5, opt).converged());
    CHECK(newton(at, dat, 0.5, opt).converged());
    CHECK(brent(at, -2, 3, opt).converged() && std::fabs(brent(at, -2, 3, opt).root) < 1e-11);

    // Iteration limit.
    Options tight = opt;
    tight.max_iter = 5;
    CHECK(bisection(f, 0, 1, tight).status == Status::MaxIterations);

    // Fixed point that diverges (g(x) = 2x + 1 has fixed point -1 but |g'| = 2 > 1).
    auto bad = [](double x) { return 2.0 * x + 1.0; };
    CHECK(!fixed_point(bad, 0.0, opt).converged());

    // NaN from f is reported.
    auto nan_f = [](double) { return std::nan(""); };
    CHECK(bisection(nan_f, 0, 1, opt).status == Status::NonFinite);

    // Illinois beats plain regula falsi on a function where one end stagnates.
    auto stiff = [](double x) { return std::exp(10.0 * x) - 2.0; };  // root ln(2)/10
    CHECK(illinois(stiff, 0.0, 1.0, opt).f_evals < false_position(stiff, 0.0, 1.0, opt).f_evals);

    // Names.
    CHECK(std::string(to_string(Method::Brent)) == "Brent");
    CHECK(all_methods().size() == 8);

    if (failures == 0) std::printf("All tests passed.\n");
    return failures;
}
