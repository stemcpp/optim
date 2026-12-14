#include "keel/format.h"
#include "keel/math.h"
#include "keel/string.h"
#include <stem/optim.h>

namespace {

keel::i32 g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        keel::eprintln("FAIL: %s", msg);
        ++g_failures;
    }
}

void check_near(keel::f64 got, keel::f64 expected, keel::f64 tol, const char* msg) {
    if (keel::abs(got - expected) > tol || keel::is_nan(got)) {
        keel::eprintln("FAIL: %s (got %.15g, expected %.15g, tol %.3g)", msg, got, expected, tol);
        ++g_failures;
    }
}

void test_brent_root_and_fzero() {
    auto f = [](keel::f64 x) { return x * x - 2.0; };
    auto r1 = stem::optim::brent_root(f, 0.0, 2.0);
    check(r1.is_ok(), "brent_root ok");
    check_near(r1.value().x, keel::sqrt(2.0), 1e-14, "brent_root sqrt(2)");
    check(r1.value().func_count > 2, "brent_root func_count > 2");
    check(r1.value().exitflag == 1, "brent_root exitflag == 1");

    auto r2 = stem::optim::fzero([](keel::f64 x) { return keel::cos(x) - x; }, 0.5);
    check(r2.is_ok(), "fzero cos(x)-x ok");
    check_near(r2.value().x, 0.7390851332151607, 1e-14, "fzero Dottie number");
    check(r2.value().func_count > 0, "fzero func_count > 0");
    check(r2.value().exitflag == 1, "fzero exitflag == 1");

    auto r_neg = stem::optim::fzero([](keel::f64 x) { return x + 3.5; }, -2.0);
    check(r_neg.is_ok(), "fzero negative x0 ok");
    check_near(r_neg.value().x, -3.5, 1e-14, "fzero negative root");

    auto r_even = stem::optim::fzero([](keel::f64 x) { return x * x - 4.0; }, 0.0);
    check(r_even.is_ok(), "fzero symmetric x^2-4 from 0");
    check_near(keel::abs(r_even.value().x), 2.0, 1e-14, "fzero |x|==2");

    auto r_exact = stem::optim::fzero([](keel::f64 x) { return x - 5.0; }, 5.0);
    check(r_exact.is_ok(), "fzero exact initial guess");
    check_near(r_exact.value().x, 5.0, 1e-15, "fzero exact x");
    check(r_exact.value().func_count == 1, "fzero exact func_count == 1");

    auto r_big = stem::optim::brent_root([](keel::f64 x) { return x - 1234.567890123456; }, 1000.0,
                                         1500.0, 1e-15);
    check(r_big.is_ok(), "brent_root large root ok");
    check_near(r_big.value().x, 1234.567890123456, 1e-12, "brent_root large root precision");

    auto r_nan =
        stem::optim::brent_root([](keel::f64 x) { return (x > 0.5) ? keel::kNaN : -1.0; }, 0.0, 1.0);
    check(r_nan.error() == keel::ErrorCode::InvalidArgument, "brent_root NaN endpoint rejected");

    auto br_nan =
        stem::optim::find_bracket([](keel::f64 x) { return (x > 0.0) ? keel::kNaN : -1.0; }, 0.0, 10);
    check(br_nan.error() == keel::ErrorCode::InvalidArgument,
          "find_bracket NaN returns InvalidArgument");

    auto bad = stem::optim::brent_root([](keel::f64 x) { return x * x + 1.0; }, -1.0, 1.0);
    check(bad.error() == keel::ErrorCode::InvalidArgument, "brent_root no sign change");

    auto nobr = stem::optim::find_bracket([](keel::f64 x) { return x * x + 1.0; }, 0.0, 10);
    check(nobr.error() == keel::ErrorCode::NotConverged, "find_bracket NotConverged");
}

void test_brent_min() {
    auto f = [](keel::f64 x) { return (x - 1.25) * (x - 1.25) + 3.0; };
    auto r = stem::optim::brent_min(f, -2.0, 5.0, 1e-10);
    check(r.is_ok(), "brent_min ok");
    check_near(r.value().x, 1.25, 1e-7, "brent_min argmin");
    check_near(r.value().fval, 3.0, 1e-12, "brent_min fval");
    check(r.value().func_count > 1, "brent_min func_count > 1");
    check(r.value().exitflag == 1, "brent_min exitflag == 1");

    auto f0 = [](keel::f64 x) { return x * x; };
    auto r0 = stem::optim::brent_min(f0, -1.0, 2.0, 1e-12);
    check(r0.is_ok(), "brent_min near zero ok");
    check_near(r0.value().x, 0.0, 1e-11, "brent_min tight tol near zero");

    auto r_max = stem::optim::brent_min(f, -2.0, 5.0, 1e-12, 2);
    check(r_max.error() == keel::ErrorCode::NotConverged, "brent_min NotConverged");

    check(stem::optim::brent_min(f, 2.0, 1.0).error() == keel::ErrorCode::InvalidArgument,
          "brent_min bad bounds");
}

void test_nelder_mead() {
    auto rosen = [](keel::ArrayRef<keel::f64> x) {
        const keel::f64 a = 1.0 - x[0];
        const keel::f64 b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    };
    const keel::f64 x0[2] = {-1.2, 1.0};
    auto r = stem::optim::nelder_mead(rosen, x0, 1e-8, 2000);
    check(r.is_ok(), "nelder_mead rosenbrock ok");
    check(r.value().x.size() == 2, "nelder_mead dim == 2");
    check_near(r.value().x[0], 1.0, 1e-4, "nelder_mead x[0]");
    check_near(r.value().x[1], 1.0, 1e-4, "nelder_mead x[1]");
    check_near(r.value().fval, 0.0, 1e-7, "nelder_mead fval");
    check(r.value().func_count > 3, "nelder_mead func_count > 3");
    check(r.value().exitflag == 1, "nelder_mead exitflag == 1");

    stem::optim::NelderMeadOptions nm_opts{1e-8, 1e-8, 2000, 4000};
    auto r_opts = stem::optim::nelder_mead(rosen, x0, nm_opts);
    check(r_opts.is_ok(), "nelder_mead opts ok");
    check_near(r_opts.value().x[0], 1.0, 1e-4, "nelder_mead opts x[0]");
    check_near(r_opts.value().x[1], 1.0, 1e-4, "nelder_mead opts x[1]");
    check(r_opts.value().exitflag == 1, "nelder_mead opts exitflag == 1");

    stem::optim::NelderMeadOptions nm_budget{1e-12, 1e-12, 200, 20};
    auto r_budget = stem::optim::nelder_mead(rosen, x0, nm_budget);
    check(r_budget.is_ok(), "nelder_mead budget returns best point");
    check(r_budget.value().exitflag == 0, "nelder_mead budget exitflag == 0");

    keel::f64 out_x[2] = {};
    auto r_into = stem::optim::nelder_mead_into(rosen, x0, 1e-8, 2000, out_x);
    check(r_into.is_ok(), "nelder_mead_into ok");
    check_near(out_x[0], r.value().x[0], 1e-15, "nelder_mead_into x[0]");
    check_near(out_x[1], r.value().x[1], 1e-15, "nelder_mead_into x[1]");

    auto r_max = stem::optim::nelder_mead(rosen, x0, 1e-12, 5);
    check(r_max.error() == keel::ErrorCode::NotConverged, "nelder_mead NotConverged");

    const keel::f64 x_nan[2] = {1.0, keel::kNaN};
    check(stem::optim::nelder_mead(rosen, x_nan).error() == keel::ErrorCode::InvalidArgument,
          "nelder_mead NaN x0");
    check(stem::optim::nelder_mead(rosen, {}).error() == keel::ErrorCode::InvalidArgument,
          "nelder_mead empty x0");
}

void test_bfgs() {
    auto rosen = [](keel::ArrayRef<keel::f64> x) {
        const keel::f64 a = 1.0 - x[0];
        const keel::f64 b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    };
    const keel::f64 x0[2] = {-1.2, 1.0};

    auto r = stem::optim::bfgs(rosen, x0);
    check(r.is_ok(), "bfgs rosenbrock ok");
    check_near(r.value().x[0], 1.0, 1e-5, "bfgs rosen x[0]");
    check_near(r.value().x[1], 1.0, 1e-5, "bfgs rosen x[1]");
    check_near(r.value().fval, 0.0, 1e-9, "bfgs rosen fval");
    check(r.value().exitflag == 1, "bfgs rosen exitflag == 1");
    check(r.value().func_count > 5, "bfgs rosen func_count > 5");

    // Analytic gradient test.
    auto rosen_grad = [](keel::ArrayRef<keel::f64> x, keel::MutArrayRef<keel::f64> g) {
        const keel::f64 t1 = x[1] - x[0] * x[0];
        g[0] = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * t1;
        g[1] = 200.0 * t1;
        return true;
    };
    stem::optim::BfgsOptions opts_g{};
    opts_g.grad = rosen_grad;
    auto rg = stem::optim::bfgs(rosen, x0, opts_g);
    check(rg.is_ok(), "bfgs analytic grad ok");
    check_near(rg.value().x[0], 1.0, 1e-6, "bfgs analytic x[0]");
    check_near(rg.value().x[1], 1.0, 1e-6, "bfgs analytic x[1]");
    check(rg.value().func_count < r.value().func_count, "bfgs analytic uses fewer f evals");

    // Cancellation from GradFn.
    stem::optim::BfgsOptions opts_cancel{};
    opts_cancel.grad = [](keel::ArrayRef<keel::f64>, keel::MutArrayRef<keel::f64>) { return false; };
    check(stem::optim::bfgs(rosen, x0, opts_cancel).error() == keel::ErrorCode::Cancelled,
          "bfgs GradFn false returns Cancelled");
}

void test_levenberg_marquardt() {
    // 1) Nonlinear system (fsolve mode: forward diff).
    auto sys_fn = [](keel::ArrayRef<keel::f64> x, keel::Array<keel::f64>& out) {
        out.resize(2);
        out[0] = x[0] * x[0] + x[1] * x[1] - 4.0;
        out[1] = keel::exp(x[0]) + x[1] - 1.0;
        return true;
    };
    const keel::f64 x0_sys[2] = {1.0, -1.0};
    stem::optim::LmOptions fsolve_opts{};
    fsolve_opts.central_diff = false;
    fsolve_opts.lambda0 = 1e-2;
    auto r_sys = stem::optim::levenberg_marquardt(sys_fn, x0_sys, fsolve_opts);
    check(r_sys.is_ok(), "LM fsolve ok");
    check(r_sys.value().exitflag == 1, "LM fsolve exitflag == 1");
    check(r_sys.value().residual.size() == 2, "LM fsolve residual size == 2");
    check_near(r_sys.value().resnorm, 0.0, 1e-18, "LM fsolve resnorm");
    check_near(r_sys.value().residual[0], 0.0, 1e-10, "LM fsolve res[0]");
    check_near(r_sys.value().residual[1], 0.0, 1e-10, "LM fsolve res[1]");

    // 2) Nonlinear least-squares curve fitting (lsqnonlin mode: central diff).
    // Fit y = a * exp(b * t) to noisy observations generated from (a=2.5, b=-0.7) plus slight noise.
    const keel::f64 ts[6] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0};
    const keel::f64 ys[6] = {
        2.5 * keel::exp(-0.7 * 0.0) + 0.01,
        2.5 * keel::exp(-0.7 * 0.5) - 0.01,
        2.5 * keel::exp(-0.7 * 1.0) + 0.015,
        2.5 * keel::exp(-0.7 * 1.5) - 0.015,
        2.5 * keel::exp(-0.7 * 2.0) + 0.005,
        2.5 * keel::exp(-0.7 * 3.0) - 0.005,
    };
    auto fit_fn = [&](keel::ArrayRef<keel::f64> p, keel::Array<keel::f64>& r) {
        r.resize(6);
        for (keel::usize i = 0; i < 6; ++i) {
            r[i] = p[0] * keel::exp(p[1] * ts[i]) - ys[i];
        }
        return true;
    };
    const keel::f64 p0[2] = {1.0, -0.2};
    stem::optim::LmOptions lsq_opts{};
    lsq_opts.central_diff = true;
    lsq_opts.lambda0 = 1e-3;
    lsq_opts.max_tries = 30;
    auto r_fit = stem::optim::levenberg_marquardt(fit_fn, p0, lsq_opts);
    check(r_fit.is_ok(), "LM curve fit ok");
    check(r_fit.value().exitflag == 1, "LM curve fit exitflag == 1");
    check_near(r_fit.value().x[0], 2.5, 0.05, "LM curve fit param a");
    check_near(r_fit.value().x[1], -0.7, 0.05, "LM curve fit param b");
    check(r_fit.value().resnorm < 1e-3, "LM curve fit resnorm small");
}

void test_quadprog() {
    // 1) Inequality + equality + bounds:
    // min 0.5*(x1^2 + x2^2) - 2*x1 - 3*x2
    // s.t. x1 + x2 <= 3, x1 >= 0, x2 >= 0
    // Unconstrained optimum is (2, 3), sum = 5 > 3, so active constraint x1 + x2 = 3.
    // On x1 + x2 = 3, min 0.5*(x1^2 + (3-x1)^2) - 2*x1 - 3*(3-x1) -> 2*x1 - 3 + 1 = 0 -> x1 = 1, x2 = 2.
    // fval = 0.5*(1 + 4) - 2 - 6 = 2.5 - 8 = -5.5.
    const keel::f64 H_data[4] = {1.0, 0.0, 0.0, 1.0};
    const keel::f64 f_data[2] = {-2.0, -3.0};
    const keel::f64 A_data[2] = {1.0, 1.0}; // 1 x 2 col-major
    const keel::f64 b_data[1] = {3.0};
    const keel::f64 lb_data[2] = {0.0, 0.0};

    keel::MatRef<keel::f64> H(H_data, 2, 2);
    keel::MatRef<keel::f64> A(A_data, 1, 2);
    auto r1 = stem::optim::quadprog(H, f_data, A, b_data, {}, {}, lb_data, {});
    check(r1.is_ok(), "quadprog ineq+lb ok");
    check(r1.value().exitflag == 1, "quadprog ineq+lb exitflag == 1");
    check_near(r1.value().x[0], 1.0, 1e-7, "quadprog x[0]");
    check_near(r1.value().x[1], 2.0, 1e-7, "quadprog x[1]");
    check_near(r1.value().fval, -5.5, 1e-7, "quadprog fval");

    // 2) Equality + bounds + inequality (3D):
    // min 0.5*(2*x0^2 + x1^2 + 3*x2^2) - x0 - 2*x1 - x2
    // s.t. x0 + x1 + x2 = 2, x0 - x1 <= 0.5, 0 <= x <= [1.5, 1.5, 1.5]
    const keel::f64 H3_data[9] = {2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0};
    const keel::f64 f3_data[3] = {-1.0, -2.0, -1.0};
    const keel::f64 A3_data[3] = {1.0, -1.0, 0.0};
    const keel::f64 b3_data[1] = {0.5};
    const keel::f64 Aeq_data[3] = {1.0, 1.0, 1.0};
    const keel::f64 beq_data[1] = {2.0};
    const keel::f64 lb3_data[3] = {0.0, 0.0, 0.0};
    const keel::f64 ub3_data[3] = {1.5, 1.5, 1.5};

    auto r2 = stem::optim::quadprog(keel::MatRef<keel::f64>(H3_data, 3, 3), f3_data,
                                    keel::MatRef<keel::f64>(A3_data, 1, 3), b3_data,
                                    keel::MatRef<keel::f64>(Aeq_data, 1, 3), beq_data,
                                    lb3_data, ub3_data);
    check(r2.is_ok(), "quadprog 3D eq+ineq+bounds ok");
    check(r2.value().exitflag == 1, "quadprog 3D exitflag == 1");
    const auto& x3 = r2.value().x;
    check_near(x3[0] + x3[1] + x3[2], 2.0, 1e-8, "quadprog 3D eq satisfied");
    check(x3[0] - x3[1] <= 0.5 + 1e-8, "quadprog 3D ineq satisfied");
    // Analytical KKT solution: 2*x0 + mu + lam = 1; x1 + mu - lam = 2; 3*x2 + mu = 1.
    // Check unconstrained-ineq: lam = 0 -> x0 = (1-mu)/2, x1 = 2-mu, x2 = (1-mu)/3 -> sum = 2.5+1/3 - 11/6*mu = 2
    // -> 11/6*mu = 5/6 -> mu = 5/11 -> x0 = 3/11, x1 = 17/11 > 1.5! So ub[1]=1.5 is active!
    // With x1 = 1.5: x0 + x2 = 0.5, 2*x0 + mu = 1, 3*x2 + mu = 1 -> 2*x0 = 3*x2 -> x0 = 0.3, x2 = 0.2!
    // Check x0 - x1 = -1.2 <= 0.5, all in [0, 1.5]!
    check_near(x3[0], 0.3, 1e-7, "quadprog 3D x[0]");
    check_near(x3[1], 1.5, 1e-7, "quadprog 3D x[1]");
    check_near(x3[2], 0.2, 1e-7, "quadprog 3D x[2]");

    // 3) Unconstrained QP:
    auto r3 = stem::optim::quadprog(H, f_data);
    check(r3.is_ok(), "quadprog unconstrained ok");
    check_near(r3.value().x[0], 2.0, 1e-12, "quadprog unconstrained x[0]");
    check_near(r3.value().x[1], 3.0, 1e-12, "quadprog unconstrained x[1]");

    // 4) Infeasible QP:
    const keel::f64 lb_bad[2] = {2.0, 0.0};
    const keel::f64 ub_bad[2] = {1.0, 1.0};
    auto r_inf = stem::optim::quadprog(H, f_data, {}, {}, {}, {}, lb_bad, ub_bad);
    check(r_inf.is_ok(), "quadprog infeasible returns VectorResult");
    check(r_inf.value().exitflag == -2, "quadprog infeasible exitflag == -2");
}

void test_lsqlin_weakly_active_bound() {
    // Strictly convex lsqlin with weakly active upper bound x[0] == 2 (lam_ub[0] == 0).
    // Exact unique KKT optimum: x* = [2.0, 0.0, -0.5], residual norm^2 = 2.5.
    const keel::f64 C_data[12] = {
        2.0, 1.0, 0.0, 1.0,   // col 0
        1.0, 3.0, 1.0, -1.0,  // col 1
        0.0, 1.0, 2.0, 1.0,   // col 2
    };
    const keel::f64 d_data[4] = {4.0, 2.0, -1.0, 3.0};
    const keel::f64 Aeq_data[3] = {1.0, 1.0, 1.0};
    const keel::f64 beq_data[1] = {1.5};
    const keel::f64 lb_data[3] = {0.0, 0.0, -1.0};
    const keel::f64 ub_data[3] = {2.0, 2.0, 2.0};

    auto r = stem::optim::lsqlin(keel::MatRef<keel::f64>(C_data, 4, 3), d_data, {}, {},
                                 keel::MatRef<keel::f64>(Aeq_data, 1, 3), beq_data,
                                 lb_data, ub_data);
    check(r.is_ok(), "lsqlin weakly-active-bound ok");
    check(r.value().exitflag == 1, "lsqlin weakly-active-bound exitflag == 1");
    check_near(r.value().x[0], 2.0, 1e-9, "lsqlin weakly-active x[0]");
    check_near(r.value().x[1], 0.0, 1e-9, "lsqlin weakly-active x[1]");
    check_near(r.value().x[2], -0.5, 1e-9, "lsqlin weakly-active x[2]");
    check_near(r.value().resnorm, 2.5, 1e-9, "lsqlin weakly-active resnorm");
}

void test_linprog() {
    // 1) Standard 2D LP:
    // min -x0 - 2*x1 s.t. x0 + x1 <= 4, x0 + 3*x1 <= 6, x >= 0
    // Vertices: (0,0)->0, (4,0)->-4, (0,2)->-4, (3,1)->-5. Optimal: (3, 1), fval = -5.
    const keel::f64 f[2] = {-1.0, -2.0};
    // Column-major 2x2 A: row0=[1, 1], row1=[1, 3]
    const keel::f64 A_data[4] = {1.0, 1.0, 1.0, 3.0};
    const keel::f64 b[2] = {4.0, 6.0};
    const keel::f64 lb[2] = {0.0, 0.0};
    auto r1 = stem::optim::linprog(f, keel::MatRef<keel::f64>(A_data, 2, 2), b, {}, {}, lb, {});
    check(r1.is_ok(), "linprog 2D ok");
    check(r1.value().exitflag == 1, "linprog 2D exitflag == 1");
    check_near(r1.value().x[0], 3.0, 1e-5, "linprog 2D x[0]");
    check_near(r1.value().x[1], 1.0, 1e-5, "linprog 2D x[1]");
    check_near(r1.value().fval, -5.0, 1e-5, "linprog 2D fval");

    // 2) LP with equality + bounds:
    // min 2*x0 + x1 + 3*x2 s.t. x0 + x1 + x2 = 10, x0 >= 1, x1 <= 6, x2 >= 2
    // Optimal: x0=1, x1=6, x2=3? Wait: cost of x1 is 1 < cost of x0 (2) < cost of x2 (3)!
    // So push x1 as high as possible (6), x0 as low as possible (1), x2 = 3? Wait: x2>=2 so x0 = 2, x1 = 6, x2 = 2 -> fval = 4 + 6 + 6 = 16!
    const keel::f64 f3[3] = {2.0, 1.0, 3.0};
    const keel::f64 Aeq3[3] = {1.0, 1.0, 1.0};
    const keel::f64 beq3[1] = {10.0};
    const keel::f64 lb3[3] = {1.0, -keel::kInf, 2.0};
    const keel::f64 ub3[3] = {keel::kInf, 6.0, keel::kInf};
    auto r2 = stem::optim::linprog(f3, {}, {}, keel::MatRef<keel::f64>(Aeq3, 1, 3), beq3, lb3, ub3);
    check(r2.is_ok(), "linprog 3D eq+inf-bounds ok");
    check(r2.value().exitflag == 1, "linprog 3D exitflag == 1");
    check_near(r2.value().x[0], 2.0, 1e-5, "linprog 3D x[0]");
    check_near(r2.value().x[1], 6.0, 1e-5, "linprog 3D x[1]");
    check_near(r2.value().x[2], 2.0, 1e-5, "linprog 3D x[2]");
    check_near(r2.value().fval, 16.0, 1e-5, "linprog 3D fval");

    // 3) Unbounded LP:
    const keel::f64 f_unb[2] = {-1.0, -1.0};
    auto r_unb = stem::optim::linprog(f_unb, {}, {}, {}, {}, lb, {});
    check(r_unb.is_ok(), "linprog unbounded returns VectorResult");
    check(r_unb.value().exitflag == -3, "linprog unbounded exitflag == -3");
}

void test_sqp() {
    // 1) Linearly constrained nonlinear minimization:
    // min (x0 - 2)^2 + (x1 - 2)^2 s.t. x0 + x1 <= 2, x0 >= 0, x1 >= 0 -> optimum (1, 1), fval = 2.
    auto quad_obj = [](keel::ArrayRef<keel::f64> x) {
        return (x[0] - 2.0) * (x[0] - 2.0) + (x[1] - 2.0) * (x[1] - 2.0);
    };
    const keel::f64 A_lin[2] = {1.0, 1.0};
    const keel::f64 b_lin[1] = {2.0};
    const keel::f64 lb_lin[2] = {0.0, 0.0};
    const keel::f64 x0_lin[2] = {0.2, 0.2};
    auto r_lin = stem::optim::sqp(quad_obj, x0_lin, keel::MatRef<keel::f64>(A_lin, 1, 2), b_lin,
                                  {}, {}, lb_lin, {});
    check(r_lin.is_ok(), "sqp linear constraints ok");
    check(r_lin.value().exitflag == 1, "sqp linear exitflag == 1");
    check_near(r_lin.value().x[0], 1.0, 1e-5, "sqp linear x[0]");
    check_near(r_lin.value().x[1], 1.0, 1e-5, "sqp linear x[1]");
    check_near(r_lin.value().fval, 2.0, 1e-5, "sqp linear fval");

    // 2) Nonlinear inequality + equality constraints:
    // min x0^2 + x1^2 s.t. x0 + x1 - 1 >= 0 (i.e. 1 - x0 - x1 <= 0) and x0^2 + x1^2 = 1?
    // Let's test: min (x0 - 2)^2 + (x1 - 1)^2 s.t. x0^2 + x1^2 <= 1 (ineq) and x0 = 2*x1 (eq)
    // On line x0 = 2*x1, circle x0^2 + x1^2 <= 1 gives 5*x1^2 <= 1 -> x1 <= 1/sqrt(5) ~ 0.4472136,
    // x0 <= 2/sqrt(5) ~ 0.8944272. Since unconstrained min on line is close to (2, 1) which is outside unit disk,
    // the optimum is at (2/sqrt(5), 1/sqrt(5)).
    auto obj2 = [](keel::ArrayRef<keel::f64> x) {
        return (x[0] - 2.0) * (x[0] - 2.0) + (x[1] - 1.0) * (x[1] - 1.0);
    };
    auto nonlcon = [](keel::ArrayRef<keel::f64> x, keel::Array<keel::f64>& c,
                      keel::Array<keel::f64>& ceq) {
        c.resize(1);
        c[0] = x[0] * x[0] + x[1] * x[1] - 1.0;
        ceq.resize(1);
        ceq[0] = x[0] - 2.0 * x[1];
        return true;
    };
    const keel::f64 x0_nl[2] = {0.5, 0.25};
    auto r_nl = stem::optim::sqp(obj2, x0_nl, {}, {}, {}, {}, {}, {}, nonlcon);
    check(r_nl.is_ok(), "sqp nonlinear constraints ok");
    check(r_nl.value().exitflag == 1, "sqp nonlinear exitflag == 1");
    const keel::f64 inv_sqrt5 = 1.0 / keel::sqrt(5.0);
    check_near(r_nl.value().x[0], 2.0 * inv_sqrt5, 1e-4, "sqp nonlinear x[0]");
    check_near(r_nl.value().x[1], inv_sqrt5, 1e-4, "sqp nonlinear x[1]");
}

void dump_reference() {
    auto r1 =
        stem::optim::brent_root([](keel::f64 x) { return keel::exp(-x) - x; }, 0.0, 2.0, 1e-15)
            .value();
    auto r2 =
        stem::optim::fzero([](keel::f64 x) { return x * x * x - 2.0 * x - 5.0; }, 2.0, 1e-15)
            .value();
    auto r3 = stem::optim::brent_root([](keel::f64 x) { return keel::sin(x) - 0.5 * x; }, 1.0, 3.0,
                                      1e-15)
                  .value();
    keel::println("root_exp_x: %.17g", r1.x);
    keel::println("root_cubic: %.17g", r2.x);
    keel::println("root_sin_halfx: %.17g", r3.x);

    auto m1 = stem::optim::brent_min([](keel::f64 x) { return keel::exp(x) - 3.0 * x; }, 0.0, 3.0,
                                     1e-10)
                  .value();
    auto m2 = stem::optim::brent_min(
                  [](keel::f64 x) { return x * keel::sin(x) + x * x * 0.25; }, -2.0, 4.0, 1e-10)
                  .value();
    keel::println("min_exp_3x: %.17g %.17g", m1.x, m1.fval);
    keel::println("min_xsinx: %.17g %.17g", m2.x, m2.fval);

    auto rosen = [](keel::ArrayRef<keel::f64> x) {
        const keel::f64 a = 1.0 - x[0];
        const keel::f64 b = x[1] - x[0] * x[0];
        return a * a + 100.0 * b * b;
    };
    const keel::f64 x0_r[2] = {-1.2, 1.0};
    auto nm1 = stem::optim::nelder_mead(rosen, x0_r, 1e-10, 4000).value();
    keel::println("nm_rosen: %.17g %.17g %.17g", nm1.x[0], nm1.x[1], nm1.fval);

    auto himmel_like = [](keel::ArrayRef<keel::f64> x) {
        return (x[0] - 2.0) * (x[0] - 2.0) + 3.0 * (x[1] + 1.5) * (x[1] + 1.5) +
               0.5 * (x[2] - 0.75) * (x[2] - 0.75) + 0.2 * (x[0] - 2.0) * (x[1] + 1.5);
    };
    const keel::f64 x0_3[3] = {0.0, 0.0, 0.0};
    auto nm2 = stem::optim::nelder_mead(himmel_like, x0_3, 1e-10, 4000).value();
    keel::println("nm_quad3d: %.17g %.17g %.17g %.17g", nm2.x[0], nm2.x[1], nm2.x[2], nm2.fval);
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && keel::StringRef(argv[1]) == "--dump-ref") {
        dump_reference();
        return 0;
    }
    test_brent_root_and_fzero();
    test_brent_min();
    test_nelder_mead();
    test_bfgs();
    test_levenberg_marquardt();
    test_quadprog();
    test_lsqlin_weakly_active_bound();
    test_linprog();
    test_sqp();
    if (g_failures == 0) {
        keel::println("ALL stem::optim TESTS PASSED");
        return 0;
    }
    keel::eprintln("%d FAILURE(S)", g_failures);
    return 1;
}
