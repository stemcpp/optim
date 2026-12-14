#pragma once

#include "keel/array.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/function_ref.h"
#include "keel/math.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"

namespace stem::optim {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::f64;
using keel::FunctionRef;
using keel::i32;
using keel::Limits;
using keel::MatRef;
using keel::MutArrayRef;
using keel::Result;
using keel::usize;

using ScalarFn = FunctionRef<f64(f64)>;
using VectorFn = FunctionRef<f64(ArrayRef<f64>)>;
using GradFn = FunctionRef<bool(ArrayRef<f64> x, MutArrayRef<f64> grad_out)>;
using ResidualFn = FunctionRef<bool(ArrayRef<f64> x, Array<f64>& f_out)>;
using ResidualJacFn = FunctionRef<bool(ArrayRef<f64> x, Array<f64>& f_out, Array<f64>& J_out)>;
using NonlconFn = FunctionRef<bool(ArrayRef<f64> x, Array<f64>& c_out, Array<f64>& ceq_out)>;
using NonlconJacFn = FunctionRef<bool(ArrayRef<f64> x, Array<f64>& c_out, Array<f64>& ceq_out,
                                      Array<f64>& Jc_out, Array<f64>& Jceq_out)>;

struct BracketResult {
    f64 a = 0.0;
    f64 b = 0.0;
    f64 fa = 0.0;
    f64 fb = 0.0;
    usize func_count = 0;
};

struct ScalarResult {
    f64 x = 0.0;
    f64 fval = 0.0;
    i32 iterations = 0;
    usize func_count = 0;
    i32 exitflag = 1;
};

struct OptimStats {
    f64 fval = 0.0;
    i32 iterations = 0;
    usize func_count = 0;
    i32 exitflag = 1;
};

struct Multipliers {
    Array<f64> ineqlin;
    Array<f64> eqlin;
    Array<f64> ineqnonlin;
    Array<f64> eqnonlin;
    Array<f64> lower;
    Array<f64> upper;

    Multipliers() noexcept = default;
    explicit Multipliers(Allocator* alloc) noexcept
        : ineqlin(alloc), eqlin(alloc), ineqnonlin(alloc),
          eqnonlin(alloc), lower(alloc), upper(alloc) {}
};

struct VectorResult {
    Array<f64> x;
    f64 fval = 0.0;
    i32 iterations = 0;
    usize func_count = 0;
    i32 exitflag = 1;
    Array<f64> grad;
    Array<f64> hessian;
    Multipliers lambda;

    VectorResult() noexcept = default;
    explicit VectorResult(Allocator* alloc) noexcept
        : x(alloc), grad(alloc), hessian(alloc), lambda(alloc) {}
    VectorResult(Array<f64> x_in, f64 fval_in, i32 iterations_in, usize func_count_in = 0,
                 i32 exitflag_in = 1) noexcept
        : x(keel::move(x_in)), fval(fval_in), iterations(iterations_in),
          func_count(func_count_in), exitflag(exitflag_in) {}
};

struct ResidualResult {
    Array<f64> x;
    Array<f64> residual;
    f64 resnorm = 0.0;
    usize iterations = 0;
    usize func_count = 0;
    i32 exitflag = 1;
    Array<f64> jacobian;
    Multipliers lambda;

    ResidualResult() noexcept = default;
    explicit ResidualResult(Allocator* alloc) noexcept
        : x(alloc), residual(alloc), jacobian(alloc), lambda(alloc) {}
    ResidualResult(Array<f64> x_in, Array<f64> residual_in, f64 resnorm_in, usize iterations_in,
                   usize func_count_in = 0, i32 exitflag_in = 1) noexcept
        : x(keel::move(x_in)), residual(keel::move(residual_in)), resnorm(resnorm_in),
          iterations(iterations_in), func_count(func_count_in), exitflag(exitflag_in) {}
};

struct NelderMeadOptions {
    f64 tol_x = 1e-4;
    f64 tol_fun = 1e-4;
    i32 max_iter = 0;       ///< 0 means 200 * n.
    i32 max_fun_evals = 0;  ///< 0 means 200 * n.
};

struct BfgsOptions {
    f64 grad_tol = 1e-7;
    f64 step_tol = 1e-12;
    i32 max_iter = 400;
    i32 max_fun_evals = 0;  ///< 0 means unlimited (bounded by max_iter).
    GradFn grad = {};       ///< Optional analytic gradient; empty uses central differences.
};

struct LmOptions {
    bool central_diff = false; ///< false: forward diff (fsolve); true: central diff (lsqnonlin).
    f64 res_tol = 1e-12;
    f64 grad_tol = 1e-12;
    f64 step_tol = 1e-13;
    f64 lambda0 = 1e-2;
    i32 max_iter = 400;
    i32 max_tries = 25;
    f64 func_tol = -1.0;            ///< Optional MATLAB FunctionTolerance (0.5*||F||^2 <= func_tol).
    bool pure_newton_first = false; ///< Try undamped Gauss-Newton/Newton step first when square & unbounded.
    ResidualJacFn jac_fn = {};      ///< Optional analytic residual + col-major Jacobian callback.
};

struct QpOptions {
    f64 tol = 1e-9;
    i32 max_iter = 4000;
};

struct LpOptions {
    f64 tol = 1e-9;
    f64 reg = 1e-9;
    i32 max_iter = 4000;
};

struct SqpOptions {
    f64 step_tol = 1e-10;
    f64 merit_penalty = 100.0;
    i32 max_iter = 200;
    i32 max_ls_iter = 40;
    f64 grad_tol = 1e-7;
    f64 con_tol = 1e-6;
    GradFn grad = {};
    NonlconJacFn nonlcon_jac = {};
};

/// Expand an interval outward from `x0` until a sign change is found.
/// Returns `a == b` if an exact root is hit during expansion, `ErrorCode::InvalidArgument` if `fn`
/// evaluates to NaN/Inf, or `ErrorCode::NotConverged` if no sign change is found within `max_expansions`.
[[nodiscard]] Result<BracketResult> find_bracket(ScalarFn fn, f64 x0, i32 max_expansions = 200);

/// Brent's method root finder on `[a, b]` (requires `f(a)` and `f(b)` to have
/// opposite signs, or one endpoint to be an exact root).
[[nodiscard]] Result<ScalarResult> brent_root(ScalarFn fn, f64 a, f64 b,
                                              f64 tol = Limits<f64>::kEpsilon, i32 max_iter = 200);

/// Scalar root finder starting from initial guess `x0` (auto-brackets then runs `brent_root`).
[[nodiscard]] Result<ScalarResult> fzero(ScalarFn fn, f64 x0, f64 tol = Limits<f64>::kEpsilon,
                                         i32 max_iter = 200);

/// Bounded 1D minimization on `[a, b]` via Brent's golden-section + parabolic hybrid.
[[nodiscard]] Result<ScalarResult> brent_min(ScalarFn fn, f64 a, f64 b, f64 tol = 1e-6,
                                             i32 max_iter = 200);

/// Unconstrained multi-dimensional minimization via Nelder-Mead simplex into `out_x` (`out_x.size() >= x0.size()`).
[[nodiscard]] Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0,
                                                  MutArrayRef<f64> out_x,
                                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0, f64 tol,
                                                  i32 max_iter, MutArrayRef<f64> out_x,
                                                  Allocator* alloc = nullptr);
[[nodiscard]] Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0,
                                                  const NelderMeadOptions& opts,
                                                  MutArrayRef<f64> out_x,
                                                  Allocator* alloc = nullptr);

/// Unconstrained multi-dimensional minimization via Nelder-Mead simplex.
[[nodiscard]] Result<VectorResult> nelder_mead(VectorFn fn, ArrayRef<f64> x0, f64 tol = 1e-4,
                                               i32 max_iter = 500, Allocator* alloc = nullptr);
[[nodiscard]] Result<VectorResult> nelder_mead(VectorFn fn, ArrayRef<f64> x0,
                                               const NelderMeadOptions& opts,
                                               Allocator* alloc = nullptr);

/// Unconstrained smooth minimization via BFGS quasi-Newton with Armijo backtracking line search.
[[nodiscard]] Result<VectorResult> bfgs(VectorFn fn, ArrayRef<f64> x0, const BfgsOptions& opts = {},
                                        Allocator* alloc = nullptr);

/// Nonlinear system / least-squares solver via Levenberg-Marquardt (`fsolve` / `lsqnonlin`).
[[nodiscard]] Result<ResidualResult> levenberg_marquardt(ResidualFn fn, ArrayRef<f64> x0,
                                                         const LmOptions& opts = {},
                                                         Allocator* alloc = nullptr);

/// Box-constrained nonlinear least-squares solver (`lb <= x <= ub`).
[[nodiscard]] Result<ResidualResult> levenberg_marquardt(ResidualFn fn, ArrayRef<f64> x0,
                                                         ArrayRef<f64> lb, ArrayRef<f64> ub,
                                                         const LmOptions& opts = {},
                                                         Allocator* alloc = nullptr);

/// Constrained linear least squares: min 0.5*||C*x - d||_2^2 s.t. A*x <= b, Aeq*x = beq, lb <= x <= ub.
[[nodiscard]] Result<ResidualResult> lsqlin(MatRef<f64> C, ArrayRef<f64> d, MatRef<f64> A = {},
                                            ArrayRef<f64> b = {}, MatRef<f64> Aeq = {},
                                            ArrayRef<f64> beq = {}, ArrayRef<f64> lb = {},
                                            ArrayRef<f64> ub = {}, const QpOptions& opts = {},
                                            Allocator* alloc = nullptr);

/// Strictly-convex quadratic program: min 0.5*x'*H*x + f'*x s.t. A*x <= b, Aeq*x = beq, lb <= x <= ub.
[[nodiscard]] Result<VectorResult> quadprog(MatRef<f64> H, ArrayRef<f64> f, MatRef<f64> A = {},
                                            ArrayRef<f64> b = {}, MatRef<f64> Aeq = {},
                                            ArrayRef<f64> beq = {}, ArrayRef<f64> lb = {},
                                            ArrayRef<f64> ub = {}, const QpOptions& opts = {},
                                            Allocator* alloc = nullptr);

/// Linear program: min f'*x s.t. A*x <= b, Aeq*x = beq, lb <= x <= ub.
[[nodiscard]] Result<VectorResult> linprog(ArrayRef<f64> f, MatRef<f64> A = {},
                                           ArrayRef<f64> b = {}, MatRef<f64> Aeq = {},
                                           ArrayRef<f64> beq = {}, ArrayRef<f64> lb = {},
                                           ArrayRef<f64> ub = {}, const LpOptions& opts = {},
                                           Allocator* alloc = nullptr);

/// Constrained nonlinear minimization via SQP with L1 merit line search and BFGS Hessian update.
[[nodiscard]] Result<VectorResult> sqp(VectorFn fn, ArrayRef<f64> x0, MatRef<f64> A = {},
                                       ArrayRef<f64> b = {}, MatRef<f64> Aeq = {},
                                       ArrayRef<f64> beq = {}, ArrayRef<f64> lb = {},
                                       ArrayRef<f64> ub = {}, NonlconFn nonlcon = {},
                                       const SqpOptions& opts = {}, Allocator* alloc = nullptr);

} // namespace stem::optim
