#include "transeq/transeq_c.h"

#include <algorithm>

#include "transeq/transeq.hpp"

extern "C" int transeq_solve(int method, transeq_fn f, transeq_fn df, void* user,
                             double a, double b, double x0, double xtol, int max_iter,
                             double* history, int history_cap, transeq_result* out) {
    using namespace transeq;
    if (!f || !out || method < 0 || method > 7) return -1;
    if (method == 4 && !df) return -1;

    Options opt;
    opt.xtol = xtol;
    opt.max_iter = max_iter;
    opt.record_history = history != nullptr && history_cap > 0;

    auto F = [&](double x) { return f(x, user); };
    auto DF = [&](double x) { return df(x, user); };

    Result r;
    switch (static_cast<Method>(method)) {
        case Method::Bisection: r = bisection(F, a, b, opt); break;
        case Method::FalsePosition: r = false_position(F, a, b, opt); break;
        case Method::Illinois: r = illinois(F, a, b, opt); break;
        case Method::Secant: r = secant(F, a, b, opt); break;
        case Method::Newton: r = newton(F, DF, x0, opt); break;
        case Method::Steffensen: r = steffensen(F, x0, opt); break;
        case Method::FixedPoint: r = fixed_point(F, x0, opt); break;
        case Method::Brent: r = brent(F, a, b, opt); break;
    }

    out->root = r.root;
    out->last_step = r.last_step;
    out->iterations = r.iterations;
    out->f_evals = r.f_evals;
    out->df_evals = r.df_evals;
    out->status = static_cast<int>(r.status);
    const int n = opt.record_history ? static_cast<int>(std::min<size_t>(r.history.size(), history_cap)) : 0;
    for (int i = 0; i < n; ++i) history[i] = r.history[i];
    out->history_len = n;
    return 0;
}
