TRANSEQ - a C++ library for solving transcendental equations f(x) = 0
plus a benchmark, Python plots and a method-by-method comparison
=====================================================================

CONTENTS
--------
include/transeq/transeq.hpp    the library (header-only, templated, C++17)
include/transeq/transeq_c.h    plain C API (used by Python through ctypes)
src/                           small non-template parts + C API implementation
examples/basic_usage.cpp       all 8 methods on cos(x) = x
tests/test_transeq.cpp         unit tests (no external framework)
benchmark/                     9 benchmark equations + timing/accuracy driver
python/analyze.py              reads the benchmark CSVs -> plots + report
python/solve_custom.py         solve and compare YOUR equation from the command line
python/transeq_py.py           ctypes wrapper around the C API
results/                       output of the last run (CSVs, report.txt, plots/)
build.sh, run_all.sh           build / do everything


QUICK START
-----------
Requirements: g++ or clang++ (C++17), CMake >= 3.14, Python 3 with numpy, pandas,
matplotlib (scipy optional, used by solve_custom.py for the reference root).

    ./run_all.sh                     build, run tests, benchmark, make plots
    ./run_all.sh 1e-8 100 2          same, with xtol=1e-8, max_iter=100, f' costs 2x f

Or step by step:
    ./build.sh
    ./build/test_transeq
    mkdir -p results && ./build/transeq_benchmark --out results --xtol 1e-12 --max-iter 200
    python3 python/analyze.py --results results --deriv-weight 1

Your own equation (no recompiling):
    python3 python/solve_custom.py "cos(x) - x" --a 0 --b 1 --x0 0.5
    python3 python/solve_custom.py "x**3 - 2*x - 5" --a 2 --b 3 --x0 2 --xtol 1e-10


THE METHODS (all in transeq.hpp)
--------------------------------
Method          Needs        Theoretical order   Notes
Bisection       bracket      1 (linear, 0.5)     always converges; ~log2((b-a)/tol) steps
False position  bracket      1                   can stall with one end stuck
Illinois        bracket      ~1.44               false position with the stuck-end fix
Brent           bracket      up to ~1.84         bisection safety + secant/inverse-quadratic speed
Secant          2 points     1.618               no derivative, no bracket needed
Newton-Raphson  f, f', x0    2                   fastest per step, needs f'; can diverge
Steffensen      x0           2                   Newton-like speed without f' (2 evals/step)
Fixed point     g, x0        1                   x = g(x); converges only if |g'| < 1

Every method stops when the last step (or the bracket width) is <= xtol, or after
max_iter iterations. Each returns a Result: root, iterations, f_evals, df_evals,
last_step, status (Converged, MaxIterations, InvalidBracket, DerivativeZero,
Stagnation, Diverged, NonFinite) and optionally the history of iterates.

C++ usage:
    #include <transeq/transeq.hpp>
    auto f  = [](double x){ return std::cos(x) - x; };
    auto df = [](double x){ return -std::sin(x) - 1; };
    transeq::Options opt;  opt.xtol = 1e-12;
    auto r1 = transeq::brent(f, 0.0, 1.0, opt);
    auto r2 = transeq::newton(f, df, 0.5, opt);
    // r1.root, r1.iterations, r1.f_evals, transeq::to_string(r1.status)

Link with CMake: add_subdirectory(transeq) and target_link_libraries(app transeq),
or just add include/ to the include path (the solvers are header-only).


THE BENCHMARK
-------------
9 equations, each with a bracket, a start point and a reference root (computed in
long double, so errors are measured against a trustworthy value):
 1 cos(x)-x           2 x*exp(x)-1          3 exp(x)-3x
 4 sin(x)-x/2         5 tan(x)-x (root near 4.49, pole nearby)
 6 cosh(x)cos(x)+1    7 (x-1)^3 exp(x) (triple root)
 8 atan(x) (Newton's classic divergence case)    9 Kepler: x-0.9 sin(x)-0.5

A method "solves" a problem only if it converged AND ended at the intended root
(|error| < 1e-6) - converging to some other root counts as a miss.
Measured: iterations, function and derivative evaluations, final error, residual,
wall-clock time (median of 31 batches), a tolerance sweep 1e-1 ... 1e-14, and a
"basin" scan of 601 start points per open method.

Adding your own equation: add a struct to benchmark/problems.hpp (copy an existing
one: f, df, optional g, a, b, x0, scan range), append it to the list in main() of
benchmark/benchmark.cpp, rebuild, rerun. The plots pick it up automatically.


PLOTS (results/plots/)
----------------------
fig1_convergence.png   error vs iteration, one panel per equation
fig2_cost.png          evaluations needed (heatmap; hatched = failed)
fig3_time.png          wall-clock time per solve (heatmap)
fig4_accuracy.png      final error actually achieved
fig5_tolerance_sweep   cost and accuracy as the requested tolerance tightens
fig6_basin.png         which start points work for Newton/Secant/Steffensen/Fixed point
fig7_order.png         measured order of convergence vs textbook value
fig8_overall.png       overall scorecard (cost, time, robustness)
Also: results/report.txt (full text report), scorecard.csv, per_problem_table.csv.
Every plot is regenerated from the CSVs, so changing xtol or the equations and
rerunning ./run_all.sh updates the whole comparison.


RESULTS FROM THE SHIPPED RUN (xtol = 1e-12, max 200 iterations)
---------------------------------------------------------------
Head-to-head on the 6 equations every method solves (geometric mean):

 Method           solved   evaluations   time/solve   vs bisection (evals)
 Bisection         9/9        42.3         ~340 ns        1.0x
 False position    8/9        24.2         ~450 ns        1.7x
 Illinois          9/9        10.6         ~175 ns        4.0x
 Brent             9/9         9.4         ~200 ns        4.5x
 Secant            9/9         9.9         ~180 ns        4.3x
 Newton            8/9        10.5         ~120 ns        4.0x
 Steffensen        6/9        13.0         ~190 ns        3.3x
 Fixed point       7/7        40.3         ~620 ns        1.0x
 (Fixed point was only attempted on the 7 equations with a convergent g(x).
  Newton's count includes derivative evaluations at weight 1.)

What this shows
 * Efficiency: Brent, Secant, Newton and Illinois all need ~10 evaluations where
   bisection needs ~42 - about 4x fewer. Newton is the fastest in wall-clock time
   because it needs the fewest iterations and no bracket bookkeeping, as long as
   f' is cheap (use --deriv-weight to see the effect of an expensive f').
 * Robustness: bisection and Brent never failed on a valid bracket. Newton fails
   on atan(x) from x0 = 1.5 (diverges); Steffensen stagnated on tan(x)-x and
   atan(x). Only ~60% of start points lead Newton/Secant to the intended root
   on average (fig6); Steffensen only ~37%. Fixed point is robust where g is a
   contraction (87%) but slow (~40-70 evaluations).
 * Multiple roots: on the triple root of (x-1)^3 exp(x) every method degrades to
   linear convergence. Bisection (44) beats Brent (122), Secant (96) and Newton
   (136); false position and Steffensen hit the iteration limit.
 * Accuracy: all converged runs reach the 1e-12 tolerance; the superlinear methods
   usually land on the exact double-precision root (fig4).
 * Observed order of convergence agrees with theory: Newton ~2.0, Steffensen ~2.0,
   Secant ~1.6, Brent ~1.6, Illinois ~1.1 (limited by few usable points), false
   position and fixed point ~1.0 (fig7).

Practical advice: use Brent when you have a bracket (safe and nearly as fast as
Newton); use Newton or Secant when you have a good starting guess; use
Bisection as a fallback for multiple roots or as a first stage to get close.


CAVEATS
-------
 * Evaluation counts are exact and repeatable. Timings are from one machine and one
   run (they vary a few percent, more on a busy machine) - rerun on your hardware.
   These test functions are very cheap, so times are in nanoseconds and partly
   measure bookkeeping; with an expensive f, evaluation counts matter most.
 * Cost = f evaluations + deriv_weight x f' evaluations; the default weight 1 is an
   assumption. Change it with --deriv-weight.
 * False position and fixed point can stop slightly before |error| <= xtol because
   they stop on the step size, not the true error.
 * "Said methods": your message did not list the methods explicitly, so I
   implemented the standard set above. Tell me if your project uses others
   (e.g. Muller, Halley, inverse quadratic interpolation) and they can be added
   the same way.
 * The unit tests, a clean rebuild and the benchmark were run successfully here
   with g++ 13.3 (no warnings). Other compilers and Windows were not tested.
