#include "transeq/transeq.hpp"

namespace transeq {

const char* to_string(Status s) {
    switch (s) {
        case Status::Converged: return "Converged";
        case Status::MaxIterations: return "MaxIterations";
        case Status::InvalidBracket: return "InvalidBracket";
        case Status::DerivativeZero: return "DerivativeZero";
        case Status::Stagnation: return "Stagnation";
        case Status::Diverged: return "Diverged";
        case Status::NonFinite: return "NonFinite";
    }
    return "Unknown";
}

const char* to_string(Method m) {
    switch (m) {
        case Method::Bisection: return "Bisection";
        case Method::FalsePosition: return "FalsePosition";
        case Method::Illinois: return "Illinois";
        case Method::Secant: return "Secant";
        case Method::Newton: return "Newton";
        case Method::Steffensen: return "Steffensen";
        case Method::FixedPoint: return "FixedPoint";
        case Method::Brent: return "Brent";
    }
    return "Unknown";
}

bool needs_bracket(Method m) {
    return m == Method::Bisection || m == Method::FalsePosition || m == Method::Illinois || m == Method::Brent;
}

bool needs_derivative(Method m) { return m == Method::Newton; }

const std::vector<Method>& all_methods() {
    static const std::vector<Method> methods = {
        Method::Bisection, Method::FalsePosition, Method::Illinois, Method::Brent,
        Method::Secant,    Method::Newton,        Method::Steffensen, Method::FixedPoint};
    return methods;
}

}  // namespace transeq
