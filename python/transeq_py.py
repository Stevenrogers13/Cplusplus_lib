"""ctypes wrapper around libtranseq_c (the C API of the transeq C++ library)."""
import ctypes
import math
import os

METHODS = ["Bisection", "FalsePosition", "Illinois", "Secant", "Newton", "Steffensen", "FixedPoint", "Brent"]
STATUS = ["Converged", "MaxIterations", "InvalidBracket", "DerivativeZero", "Stagnation", "Diverged", "NonFinite"]
FN = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double, ctypes.c_void_p)


class _Res(ctypes.Structure):
    _fields_ = [("root", ctypes.c_double), ("last_step", ctypes.c_double), ("iterations", ctypes.c_int),
                ("f_evals", ctypes.c_int), ("df_evals", ctypes.c_int), ("status", ctypes.c_int),
                ("history_len", ctypes.c_int)]


def _find_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ("libtranseq_c.so", "libtranseq_c.dylib", "transeq_c.dll"):
        for d in (os.path.join(here, "..", "build"), os.path.join(here, "..", "build", "Release")):
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    raise FileNotFoundError("libtranseq_c not found - build first (./build.sh)")


_lib = ctypes.CDLL(_find_lib())
_lib.transeq_solve.restype = ctypes.c_int
_lib.transeq_solve.argtypes = [ctypes.c_int, FN, FN, ctypes.c_void_p, ctypes.c_double, ctypes.c_double,
                               ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                               ctypes.c_int, ctypes.POINTER(_Res)]


def _wrap(fn):
    def cb(x, _user):
        try:
            return float(fn(x))
        except Exception:
            return math.nan
    return FN(cb) if fn is not None else ctypes.cast(None, FN)


def solve(method, f, a=0.0, b=1.0, x0=0.0, df=None, xtol=1e-12, max_iter=200, history=200):
    """Solve with one method. `method` is a name from METHODS. For FixedPoint pass g as `f`.
    Returns dict: root, iterations, f_evals, df_evals, status, last_step, history (list of iterates)."""
    cf, cdf = _wrap(f), _wrap(df)  # keep references alive during the call
    buf = (ctypes.c_double * history)()
    res = _Res()
    rc = _lib.transeq_solve(METHODS.index(method), cf, cdf, None, a, b, x0, xtol, max_iter, buf, history,
                            ctypes.byref(res))
    if rc != 0:
        raise ValueError("invalid arguments for " + method)
    return dict(root=res.root, iterations=res.iterations, f_evals=res.f_evals, df_evals=res.df_evals,
                status=STATUS[res.status], last_step=res.last_step, history=list(buf[:res.history_len]))
