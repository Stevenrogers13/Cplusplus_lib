// Minimal example: solve cos(x) = x with every method in the library.
#include <cmath>
#include <cstdio>

#include "transeq/transeq.hpp"

int main() {
    auto f  = [](double x) { return std::cos(x) - x; };
    auto df = [](double x) { return -std::sin(x) - 1.0; };
    auto g  = [](double x) { return std::cos(x); };  // x = g(x) form, for fixed-point iteration

    transeq::Options opt;
    opt.xtol = 1e-12;

    const transeq::Result results[] = {
        transeq::bisection(f, 0.0, 1.0, opt),   transeq::false_position(f, 0.0, 1.0, opt),
        transeq::illinois(f, 0.0, 1.0, opt),    transeq::brent(f, 0.0, 1.0, opt),
        transeq::secant(f, 0.0, 1.0, opt),      transeq::newton(f, df, 0.5, opt),
        transeq::steffensen(f, 0.5, opt),       transeq::fixed_point(g, 0.5, opt)};
    const transeq::Method methods[] = {
        transeq::Method::Bisection, transeq::Method::FalsePosition, transeq::Method::Illinois,
        transeq::Method::Brent,     transeq::Method::Secant,        transeq::Method::Newton,
        transeq::Method::Steffensen, transeq::Method::FixedPoint};

    std::printf("%-14s %-18s %6s %7s %8s  %s\n", "method", "root", "iters", "f-evals", "df-evals", "status");
    for (int i = 0; i < 8; ++i) {
        const auto& r = results[i];
        std::printf("%-14s %-18.15f %6d %7d %8d  %s\n", transeq::to_string(methods[i]), r.root,
                    r.iterations, r.f_evals, r.df_evals, transeq::to_string(r.status));
    }
    return 0;
}
