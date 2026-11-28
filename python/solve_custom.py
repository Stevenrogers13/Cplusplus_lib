#!/usr/bin/env python3
"""Solve YOUR OWN equation with every method and compare them.

examples:
  python3 python/solve_custom.py "cos(x) - x" --a 0 --b 1 --x0 0.5
  python3 python/solve_custom.py "exp(-x) - x" --a 0 --b 1 --x0 0.5 --xtol 1e-10 --plot out.png
  python3 python/solve_custom.py "x**3 - 2*x - 5" --a 2 --b 3 --x0 2 --dexpr "3*x**2 - 2" --gexpr "(2*x+5)**(1/3)"

Expressions use x and the math functions (sin, cos, tan, exp, log, sqrt, atan, cosh, pi, ...).
If --dexpr is omitted the derivative is taken by complex-step. If --gexpr is omitted, the fixed-point
form g(x) = x - f(x)/L is used with L = f'(x0) (works only when |1 - f'/L| < 1 near the root).
"""
import argparse
import cmath
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transeq_py as tq

NS = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
CNS = {k: getattr(cmath, k) for k in dir(cmath) if not k.startswith("_")}


def make(expr, ns):
    code = compile(expr, "<expr>", "eval")
    return lambda x: eval(code, {"__builtins__": {}}, dict(ns, x=x))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("expr")
    ap.add_argument("--a", type=float, required=True)
    ap.add_argument("--b", type=float, required=True)
    ap.add_argument("--x0", type=float, default=None)
    ap.add_argument("--xtol", type=float, default=1e-12)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--dexpr")
    ap.add_argument("--gexpr")
    ap.add_argument("--methods", default=",".join(tq.METHODS))
    ap.add_argument("--plot", default="custom_convergence.png")
    a = ap.parse_args()
    x0 = a.x0 if a.x0 is not None else 0.5 * (a.a + a.b)

    f = make(a.expr, NS)
    fc = make(a.expr, CNS)
    if a.dexpr:
        df = make(a.dexpr, NS)
    else:
        def df(x, h=1e-30):
            try:
                return fc(complex(x, h)).imag / h
            except Exception:
                h = 1e-6 * max(1.0, abs(x))
                return (f(x + h) - f(x - h)) / (2 * h)
    if a.gexpr:
        g = make(a.gexpr, NS)
    else:
        L = df(x0) or 1.0
        g = lambda x: x - f(x) / L

    # reference root: scipy brentq if available, else our own Brent at 1e-15
    try:
        from scipy.optimize import brentq
        ref = brentq(f, a.a, a.b, xtol=1e-15, rtol=4e-16)
    except Exception:
        ref = tq.solve("Brent", f, a.a, a.b, xtol=1e-15)["root"]

    rows = {}
    print(f"f(x) = {a.expr}   bracket [{a.a}, {a.b}]  x0 = {x0}  xtol = {a.xtol:g}  reference root = {ref:.15g}\n")
    print(f"{'method':<15}{'status':<16}{'root':>20}{'error':>11}{'iters':>6}{'f':>5}{'f_prime':>8}")
    for m in a.methods.split(","):
        fn = g if m == "FixedPoint" else f
        r = tq.solve(m, fn, a.a, a.b, x0, df, a.xtol, a.max_iter)
        rows[m] = r
        err = abs(r["root"] - ref)
        flag = "" if (r["status"] == "Converged" and err < 1e-6) else "   <-- not the intended root" if r["status"] == "Converged" else ""
        print(f"{m:<15}{r['status']:<16}{r['root']:>20.15g}{err:>11.2e}{r['iterations']:>6}{r['f_evals']:>5}{r['df_evals']:>8}{flag}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        for m, r in rows.items():
            h = [max(abs(v - ref), 1e-17) for v in r["history"]]
            if h:
                ax.plot(range(1, len(h) + 1), h, marker="o", ms=4, label=m, ls="-" if m in ("Bisection", "FalsePosition", "Illinois", "Brent") else "--")
        ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("|x - root|"); ax.legend(ncol=2, fontsize=8)
        ax.set_title(a.expr); fig.tight_layout(); fig.savefig(a.plot, dpi=140)
        print("\nplot written to", a.plot)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
