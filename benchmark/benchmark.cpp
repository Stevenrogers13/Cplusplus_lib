// Runs every solver on every test problem and writes CSV files for python/analyze.py:
//
//   summary.csv    one row per (problem, method): status, error, iterations, evaluations, time per solve
//   history.csv    the iterates of every run (for convergence plots)
//   tolsweep.csv   cost and accuracy as the tolerance is tightened from 1e-1 to 1e-14
//   basin.csv      success/failure for hundreds of different starting points (open methods)
//   problems.csv   description of the test problems and their reference roots
//   meta.csv       run settings
//
// usage: transeq_benchmark [--out DIR] [--xtol 1e-12] [--max-iter 200] [--repeats 3100]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "problems.hpp"
#include "transeq/transeq.hpp"

using namespace transeq;
using Clock = std::chrono::steady_clock;

struct Config {
    std::string out = "results";
    double xtol = 1e-12;
    int max_iter = 200;
    int repeats = 3100;
};

struct Files {
    std::FILE *summary, *history, *tolsweep, *basin, *problems;
};

// High-precision reference root: long double bisection to full precision, then Newton polishing.
template <class P>
double reference_root() {
    long double a = P::a, b = P::b;
    long double fa = P::template f<long double>(a);
    for (int i = 0; i < 200; ++i) {
        const long double m = 0.5L * (a + b);
        const long double fm = P::template f<long double>(m);
        if (fm == 0.0L) { a = b = m; break; }
        if ((fm < 0.0L) == (fa < 0.0L)) { a = m; fa = fm; } else { b = m; }
    }
    long double x = 0.5L * (a + b);
    for (int i = 0; i < 5; ++i) {
        const long double d = P::template df<long double>(x);
        if (d == 0.0L) break;
        const long double nx = x - P::template f<long double>(x) / d;
        if (!std::isfinite(static_cast<double>(nx)) || std::fabs(static_cast<double>(nx - x)) > 1e-6) break;
        x = nx;
    }
    return static_cast<double>(x);
}

template <class Run>
void time_solver(Run&& run, int repeats, double& median_ns, double& min_ns) {
    const int batches = 31;
    const int inner = std::max(1, repeats / batches);
    volatile double sink = 0.0;
    for (int i = 0; i < std::min(inner, 50); ++i) sink = sink + run().root;  // warm-up
    std::vector<double> per_solve(batches);
    for (int b = 0; b < batches; ++b) {
        const auto t0 = Clock::now();
        for (int i = 0; i < inner; ++i) sink = sink + run().root;
        const auto t1 = Clock::now();
        per_solve[b] = std::chrono::duration<double, std::nano>(t1 - t0).count() / inner;
    }
    std::sort(per_solve.begin(), per_solve.end());
    median_ns = per_solve[batches / 2];
    min_ns = per_solve.front();
}

template <class P>
void run_problem(const Config& cfg, const Files& out, int id) {
    auto f  = [](double x) { return P::template f<double>(x); };
    auto df = [](double x) { return P::template df<double>(x); };
    auto g  = [](double x) { return P::template g<double>(x); };
    const double ref = reference_root<P>();

    auto solve = [&](Method m, const Options& o, double x0, double x1) -> Result {
        switch (m) {
            case Method::Bisection:     return bisection(f, P::a, P::b, o);
            case Method::FalsePosition: return false_position(f, P::a, P::b, o);
            case Method::Illinois:      return illinois(f, P::a, P::b, o);
            case Method::Brent:         return brent(f, P::a, P::b, o);
            case Method::Secant:        return secant(f, x0, x1, o);
            case Method::Newton:        return newton(f, df, x0, o);
            case Method::Steffensen:    return steffensen(f, x0, o);
            case Method::FixedPoint:    return fixed_point(g, x0, o);
        }
        return Result{};
    };
    auto applicable = [&](Method m) { return m != Method::FixedPoint || P::has_g; };

    std::fprintf(out.problems, "%d,\"%s\",\"%s\",%.17g,%g,%g,%g,%d,\"%s\"\n", id, P::name, P::name, ref, P::a, P::b, P::x0,
                 P::has_g ? 1 : 0, P::note);

    Options opt;
    opt.xtol = cfg.xtol;
    opt.max_iter = cfg.max_iter;

    for (Method m : all_methods()) {
        if (!applicable(m)) continue;

        // --- main run, with history, for accuracy / cost
        Options rec = opt;
        rec.record_history = true;
        const Result r = solve(m, rec, P::a, P::b);
        // (secant uses the bracket ends as its two start points; the others use P::x0 where relevant)
        const Result rr = (m == Method::Newton || m == Method::Steffensen || m == Method::FixedPoint)
                              ? solve(m, rec, P::x0, 0.0) : r;
        const double residual = std::fabs(f(rr.root));
        const double err = std::fabs(rr.root - ref);

        double med = 0.0, mn = 0.0;
        const bool open_x0 = (m == Method::Newton || m == Method::Steffensen || m == Method::FixedPoint);
        time_solver([&] { return open_x0 ? solve(m, opt, P::x0, 0.0) : solve(m, opt, P::a, P::b); }, cfg.repeats, med, mn);

        const int on_target = (rr.converged() && err < 1e-6) ? 1 : 0;  // converged AND at the intended root
        std::fprintf(out.summary, "%d,\"%s\",%s,%s,%d,%d,%.17g,%.17g,%.6e,%.6e,%d,%d,%d,%.1f,%.1f,%.6e\n", id, P::name, to_string(m),
                     to_string(rr.status), rr.converged() ? 1 : 0, on_target, rr.root, ref, err, residual, rr.iterations, rr.f_evals,
                     rr.df_evals, med, mn, rr.last_step);
        for (size_t k = 0; k < rr.history.size(); ++k)
            std::fprintf(out.history, "%d,%s,%zu,%.17g,%.6e\n", id, to_string(m), k + 1, rr.history[k],
                         std::fabs(rr.history[k] - ref));

        // --- tolerance sweep
        for (int e = 1; e <= 14; ++e) {
            Options o = opt;
            o.xtol = std::pow(10.0, -e);
            const Result t = open_x0 ? solve(m, o, P::x0, 0.0) : solve(m, o, P::a, P::b);
            std::fprintf(out.tolsweep, "%d,%s,%d,%s,%d,%d,%d,%d,%.6e\n", id, to_string(m), e, to_string(t.status),
                         t.converged() ? 1 : 0, t.iterations, t.f_evals, t.df_evals, std::fabs(t.root - ref));
        }
    }

    // --- basin-of-convergence scan: open methods from many starting points
    const int N = 601;
    for (Method m : {Method::Newton, Method::Secant, Method::Steffensen, Method::FixedPoint}) {
        if (!applicable(m)) continue;
        for (int i = 0; i < N; ++i) {
            const double x0 = P::scan_lo + (P::scan_hi - P::scan_lo) * i / (N - 1);
            const Result t = solve(m, opt, x0, x0 + 0.05);
            const int on_target = (t.converged() && std::fabs(t.root - ref) < 1e-6) ? 1 : 0;
            std::fprintf(out.basin, "%d,%s,%.10g,%s,%d,%d,%d\n", id, to_string(m), x0, to_string(t.status),
                         t.converged() ? 1 : 0, on_target, t.iterations);
        }
    }
}

int main(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0 && i + 1 < argc; };
        if (arg("--out")) cfg.out = argv[++i];
        else if (arg("--xtol")) cfg.xtol = std::atof(argv[++i]);
        else if (arg("--max-iter")) cfg.max_iter = std::atoi(argv[++i]);
        else if (arg("--repeats")) cfg.repeats = std::atoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s [--out DIR] [--xtol 1e-12] [--max-iter 200] [--repeats 3100]\n", argv[0]);
            return 2;
        }
    }
    if (!(cfg.xtol > 0.0) || cfg.max_iter < 1 || cfg.repeats < 1) {
        std::fprintf(stderr, "invalid option value\n");
        return 2;
    }

    auto open = [&](const char* name, const char* header) {
        const std::string path = cfg.out + "/" + name;
        std::FILE* fp = std::fopen(path.c_str(), "w");
        if (!fp) { std::fprintf(stderr, "cannot write %s (does the folder exist?)\n", path.c_str()); std::exit(1); }
        std::fputs(header, fp);
        return fp;
    };
    Files out;
    out.summary = open("summary.csv", "problem_id,problem,method,status,converged,on_target,root,ref_root,abs_error,residual,iterations,f_evals,df_evals,time_ns_median,time_ns_min,last_step\n");
    out.history = open("history.csv", "problem_id,method,iter,x,abs_error\n");
    out.tolsweep = open("tolsweep.csv", "problem_id,method,tol_exp,status,converged,iterations,f_evals,df_evals,abs_error\n");
    out.basin = open("basin.csv", "problem_id,method,x0,status,converged,on_target,iterations\n");
    out.problems = open("problems.csv", "problem_id,problem,equation,ref_root,a,b,x0,has_g,note\n");

    using namespace problems;
    int id = 0;
    std::printf("running benchmark: xtol=%g max_iter=%d repeats=%d\n", cfg.xtol, cfg.max_iter, cfg.repeats);
    // ---- list of problems: append your own struct here ----
    (run_problem<CosMinusX>(cfg, out, ++id), run_problem<XExpX>(cfg, out, ++id), run_problem<ExpMinus3x>(cfg, out, ++id),
     run_problem<SinMinusHalfX>(cfg, out, ++id), run_problem<TanMinusX>(cfg, out, ++id),
     run_problem<BeamCoshCos>(cfg, out, ++id), run_problem<TripleRoot>(cfg, out, ++id), run_problem<AtanX>(cfg, out, ++id),
     run_problem<KeplerE09>(cfg, out, ++id));

    for (std::FILE* fp : {out.summary, out.history, out.tolsweep, out.basin, out.problems}) std::fclose(fp);

    std::FILE* meta = open("meta.csv", "key,value\n");
    std::fprintf(meta, "xtol,%g\nmax_iter,%d\nrepeats,%d\nproblems,%d\ncompiler,\"%s\"\n", cfg.xtol, cfg.max_iter, cfg.repeats, id,
                 __VERSION__);
    std::fclose(meta);
    std::printf("wrote CSV files to %s/\n", cfg.out.c_str());
    return 0;
}
