/* C interface to libtranseq, used by python/transeq_py.py (ctypes). Usable from any language with a C FFI. */
#ifndef TRANSEQ_C_H
#define TRANSEQ_C_H

#ifdef __cplusplus
extern "C" {
#endif

typedef double (*transeq_fn)(double x, void* user);

typedef struct {
    double root;
    double last_step;
    int iterations;
    int f_evals;
    int df_evals;
    int status;       /* 0 Converged, 1 MaxIterations, 2 InvalidBracket, 3 DerivativeZero, 4 Stagnation, 5 Diverged, 6 NonFinite */
    int history_len;  /* number of iterates copied into the history buffer */
} transeq_result;

/* method: 0 Bisection, 1 FalsePosition, 2 Illinois, 3 Secant, 4 Newton, 5 Steffensen, 6 FixedPoint, 7 Brent
 *
 * bracket methods (0,1,2,7):  uses [a, b]
 * secant (3):                 uses a and b as the two starting points
 * newton (4), steffensen (5): start at x0;  newton also needs df
 * fixed point (6):            start at x0;  `f` must be the iteration function g(x)
 *
 * Returns 0 on success, -1 if the arguments are invalid (unknown method, missing callback). */
int transeq_solve(int method, transeq_fn f, transeq_fn df, void* user,
                  double a, double b, double x0, double xtol, int max_iter,
                  double* history, int history_cap, transeq_result* out);

#ifdef __cplusplus
}
#endif
#endif
