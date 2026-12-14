#include "stem/optim.h"

#include "keel/arena.h"
#include "keel/linalg.h"

using namespace keel;

namespace stem::optim {

namespace {

[[nodiscard]] bool all_finite(ArrayRef<f64> v) noexcept {
    for (usize i = 0; i < v.size(); ++i) {
        if (!is_finite(v[i])) return false;
    }
    return true;
}

[[nodiscard]] bool has_nan(ArrayRef<f64> v) noexcept {
    for (usize i = 0; i < v.size(); ++i) {
        if (is_nan(v[i])) return true;
    }
    return false;
}

[[nodiscard]] bool has_nan_mat(MatRef<f64> m) noexcept {
    return has_nan(m.flat());
}

[[nodiscard]] f64 compute_feas_violation(ArrayRef<f64> x, MatRef<f64> A, ArrayRef<f64> b,
                                         MatRef<f64> Aeq, ArrayRef<f64> beq, ArrayRef<f64> lb,
                                         ArrayRef<f64> ub, Allocator* salloc) {
    f64 max_viol = 0.0;
    if (!A.empty()) {
        Array<f64> ax(A.rows(), salloc);
        const Error err =
            linalg::gemv(A, linalg::MatrixTranspose::NoTrans, x, 1.0, 0.0, ax.as_mut_ref());
        if (!err.is_ok()) return Limits<f64>::infinity();
        for (usize i = 0; i < A.rows(); ++i) {
            if (b[i] == -Limits<f64>::infinity()) return Limits<f64>::infinity();
            if (is_finite(b[i])) {
                max_viol = max(max_viol, ax[i] - b[i]);
            }
        }
    }
    if (!Aeq.empty()) {
        Array<f64> ax(Aeq.rows(), salloc);
        const Error err =
            linalg::gemv(Aeq, linalg::MatrixTranspose::NoTrans, x, 1.0, 0.0, ax.as_mut_ref());
        if (!err.is_ok()) return Limits<f64>::infinity();
        for (usize i = 0; i < Aeq.rows(); ++i) {
            max_viol = max(max_viol, keel::abs(ax[i] - beq[i]));
        }
    }
    const usize n = x.size();
    if (!lb.empty()) {
        for (usize j = 0; j < n; ++j) {
            if (lb[j] == Limits<f64>::infinity()) return Limits<f64>::infinity();
            if (is_finite(lb[j])) {
                max_viol = max(max_viol, lb[j] - x[j]);
            }
        }
    }
    if (!ub.empty()) {
        for (usize j = 0; j < n; ++j) {
            if (ub[j] == -Limits<f64>::infinity()) return Limits<f64>::infinity();
            if (is_finite(ub[j])) {
                max_viol = max(max_viol, x[j] - ub[j]);
            }
        }
    }
    return max_viol;
}

[[nodiscard]] Error eval_central_grad(VectorFn fn, ArrayRef<f64> x, MutArrayRef<f64> g,
                                      MutArrayRef<f64> xp, MutArrayRef<f64> xm, usize& fcount) {
    const usize n = x.size();
    const f64 c = keel::cbrt(Limits<f64>::kEpsilon);
    for (usize i = 0; i < n; ++i) {
        xp[i] = x[i];
        xm[i] = x[i];
    }
    for (usize i = 0; i < n; ++i) {
        const f64 h = c * keel::max(keel::abs(x[i]), 1.0);
        xp[i] = x[i] + h;
        xm[i] = x[i] - h;
        const f64 fp = fn(ArrayRef<f64>(xp.data(), n));
        const f64 fm = fn(ArrayRef<f64>(xm.data(), n));
        fcount += 2;
        xp[i] = x[i];
        xm[i] = x[i];
        if (!is_finite(fp) || !is_finite(fm)) return ErrorCode::InvalidArgument;
        g[i] = (fp - fm) / (2.0 * h);
    }
    return Error::ok();
}

[[nodiscard]] Error eval_nonlcon_jac(NonlconFn nonlcon, ArrayRef<f64> x, Array<f64>& cv,
                                      Array<f64>& ev, Array<f64>& Jc, Array<f64>& Jceq,
                                      MutArrayRef<f64> xp, MutArrayRef<f64> xm, Array<f64>& cp,
                                      Array<f64>& ep, Array<f64>& cm, Array<f64>& em) {
    const usize n = x.size();
    cv.clear();
    ev.clear();
    if (!nonlcon(x, cv, ev)) return ErrorCode::Cancelled;
    if (!all_finite(cv.as_ref()) || !all_finite(ev.as_ref())) return ErrorCode::InvalidArgument;

    const usize mc = cv.size();
    const usize me = ev.size();
    Jc.resize(mc * n);
    Jceq.resize(me * n);
    if (mc == 0 && me == 0) return Error::ok();

    const f64 d = keel::cbrt(Limits<f64>::kEpsilon);
    for (usize i = 0; i < n; ++i) {
        xp[i] = x[i];
        xm[i] = x[i];
    }
    for (usize i = 0; i < n; ++i) {
        const f64 h = d * keel::max(keel::abs(x[i]), 1.0);
        xp[i] = x[i] + h;
        xm[i] = x[i] - h;
        cp.clear();
        ep.clear();
        cm.clear();
        em.clear();
        if (!nonlcon(ArrayRef<f64>(xp.data(), n), cp, ep)) return ErrorCode::Cancelled;
        if (!nonlcon(ArrayRef<f64>(xm.data(), n), cm, em)) return ErrorCode::Cancelled;
        xp[i] = x[i];
        xm[i] = x[i];
        if (cp.size() != mc || cm.size() != mc || ep.size() != me || em.size() != me ||
            !all_finite(cp.as_ref()) || !all_finite(cm.as_ref()) || !all_finite(ep.as_ref()) ||
            !all_finite(em.as_ref())) {
            return ErrorCode::InvalidArgument;
        }
        const f64 inv_2h = 0.5 / h;
        for (usize r = 0; r < mc; ++r) Jc[r + i * mc] = (cp[r] - cm[r]) * inv_2h;
        for (usize r = 0; r < me; ++r) Jceq[r + i * me] = (ep[r] - em[r]) * inv_2h;
    }
    return Error::ok();
}

[[nodiscard]] Error eval_sqp_grad(VectorFn fn, GradFn custom_grad, ArrayRef<f64> x, MutArrayRef<f64> g,
                                    MutArrayRef<f64> xp, MutArrayRef<f64> xm, usize& fcount) {
    if (!custom_grad.empty()) {
        if (!custom_grad(x, g)) return ErrorCode::Cancelled;
        if (!all_finite(g)) return ErrorCode::InvalidArgument;
        return Error::ok();
    }
    return eval_central_grad(fn, x, g, xp, xm, fcount);
}

[[nodiscard]] Error eval_sqp_nonlcon(NonlconFn nonlcon, NonlconJacFn nonlcon_jac, ArrayRef<f64> x,
                                       Array<f64>& cv, Array<f64>& ev, Array<f64>& Jc,
                                       Array<f64>& Jceq, MutArrayRef<f64> xp, MutArrayRef<f64> xm,
                                       Array<f64>& cp, Array<f64>& ep, Array<f64>& cm,
                                       Array<f64>& em) {
    const usize n = x.size();
    cv.clear();
    ev.clear();
    if (!nonlcon_jac.empty()) {
        Jc.clear();
        Jceq.clear();
        if (!nonlcon_jac(x, cv, ev, Jc, Jceq)) return ErrorCode::Cancelled;
        const usize mc = cv.size();
        const usize me = ev.size();
        if (!all_finite(cv.as_ref()) || !all_finite(ev.as_ref()) ||
            Jc.size() != mc * n || Jceq.size() != me * n ||
            !all_finite(Jc.as_ref()) || !all_finite(Jceq.as_ref())) {
            return ErrorCode::InvalidArgument;
        }
        return Error::ok();
    }
    return eval_nonlcon_jac(nonlcon, x, cv, ev, Jc, Jceq, xp, xm, cp, ep, cm, em);
}

[[nodiscard]] Multipliers make_qp_multipliers(usize m_ineq, usize m_eq, usize n, Allocator* alloc) {
    Multipliers lam(alloc);
    lam.ineqlin.assign(m_ineq, 0.0);
    lam.eqlin.assign(m_eq, 0.0);
    lam.lower.assign(n, 0.0);
    lam.upper.assign(n, 0.0);
    return lam;
}

} // namespace

Result<VectorResult> quadprog(MatRef<f64> H, ArrayRef<f64> f, MatRef<f64> A, ArrayRef<f64> b,
                              MatRef<f64> Aeq, ArrayRef<f64> beq, ArrayRef<f64> lb,
                              ArrayRef<f64> ub, const QpOptions& opts, Allocator* alloc) {
    if (H.empty() || H.rows() != H.cols() || f.size() != H.rows() || !(opts.tol > 0.0) ||
        !is_finite(opts.tol) || opts.max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = H.rows();

    if (A.empty() != b.empty() || (!A.empty() && (A.cols() != n || A.rows() != b.size()))) {
        return ErrorCode::InvalidArgument;
    }
    if (Aeq.empty() != beq.empty() ||
        (!Aeq.empty() && (Aeq.cols() != n || Aeq.rows() != beq.size()))) {
        return ErrorCode::InvalidArgument;
    }
    if (!lb.empty() && lb.size() != n) return ErrorCode::InvalidArgument;
    if (!ub.empty() && ub.size() != n) return ErrorCode::InvalidArgument;

    if (!all_finite(H.flat()) || !all_finite(f) ||
        (!A.empty() && (!all_finite(A.flat()) || has_nan(b))) ||
        (!Aeq.empty() && (!all_finite(Aeq.flat()) || !all_finite(beq))) ||
        (!lb.empty() && has_nan(lb)) || (!ub.empty() && has_nan(ub))) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> H_sym(n * n, salloc);
    for (usize j = 0; j < n; ++j) {
        for (usize i = j; i < n; ++i) {
            const f64 v = 0.5 * (H.at(i, j) + H.at(j, i));
            H_sym[i + j * n] = v;
            H_sym[j + i * n] = v;
        }
    }

    bool early_infeasible = false;
    usize m_ineq_active = 0;
    for (usize i = 0; i < b.size(); ++i) {
        if (b[i] == -Limits<f64>::infinity()) early_infeasible = true;
        if (is_finite(b[i])) ++m_ineq_active;
    }
    const usize m_eq = Aeq.rows();

    usize m_bounds = 0;
    for (usize j = 0; j < n; ++j) {
        const bool has_lb = !lb.empty() && (lb[j] > -Limits<f64>::infinity());
        const bool has_ub = !ub.empty() && (ub[j] < Limits<f64>::infinity());
        if (!lb.empty() && lb[j] == Limits<f64>::infinity()) early_infeasible = true;
        if (!ub.empty() && ub[j] == -Limits<f64>::infinity()) early_infeasible = true;
        if (has_lb && has_ub && lb[j] > ub[j]) early_infeasible = true;
        if (has_lb || has_ub) ++m_bounds;
    }

    if (early_infeasible) {
        Array<f64> x_inf(n, 0.0, alloc);
        VectorResult out(keel::move(x_inf), 0.0, 0, 0, -2);
        out.lambda = make_qp_multipliers(A.rows(), m_eq, n, alloc);
        return out;
    }

    const usize mA = m_ineq_active + m_eq + m_bounds;
    Array<f64> x(n, 0.0, alloc);

    auto compute_fval = [&](ArrayRef<f64> xv) -> Result<f64> {
        Array<f64> hx(n, salloc);
        KEEL_TRY(linalg::gemv(MatRef<f64>(H_sym.as_ref(), n, n), linalg::MatrixTranspose::NoTrans,
                              xv, 1.0, 0.0, hx.as_mut_ref()));
        KEEL_TRY_ASSIGN(const f64 q, linalg::dot(xv, hx.as_ref()));
        KEEL_TRY_ASSIGN(const f64 lin, linalg::dot(f, xv));
        return 0.5 * q + lin;
    };

    if (mA == 0) {
        Array<f64> neg_f(n, salloc);
        for (usize i = 0; i < n; ++i) neg_f[i] = -f[i];
        const Error err = linalg::solve(MatRef<f64>(H_sym.as_ref(), n, n), neg_f.as_ref(),
                                        x.as_mut_ref(), salloc);
        if (!err.is_ok() || !all_finite(x.as_ref())) return ErrorCode::Singular;
        KEEL_TRY_ASSIGN(const f64 fval, compute_fval(x.as_ref()));
        VectorResult out(keel::move(x), fval, 1, 0, 1);
        out.lambda = make_qp_multipliers(A.rows(), m_eq, n, alloc);
        return out;
    }

    Array<f64> A_all(mA * n, 0.0, salloc);
    Array<f64> l(mA, salloc);
    Array<f64> u(mA, salloc);
    Array<usize> ineq_row_map(m_ineq_active, salloc);
    Array<usize> bound_var_map(m_bounds, salloc);

    usize row = 0;
    usize ineq_k = 0;
    for (usize i = 0; i < b.size(); ++i) {
        if (!is_finite(b[i])) continue;
        for (usize j = 0; j < n; ++j) A_all[row + j * mA] = A.at(i, j);
        l[row] = -Limits<f64>::infinity();
        u[row] = b[i];
        ineq_row_map[ineq_k++] = i;
        ++row;
    }
    for (usize i = 0; i < m_eq; ++i) {
        for (usize j = 0; j < n; ++j) A_all[row + j * mA] = Aeq.at(i, j);
        l[row] = beq[i];
        u[row] = beq[i];
        ++row;
    }
    usize bnd_k = 0;
    for (usize j = 0; j < n; ++j) {
        const bool has_lb = !lb.empty() && is_finite(lb[j]);
        const bool has_ub = !ub.empty() && is_finite(ub[j]);
        if (!has_lb && !has_ub) continue;
        A_all[row + j * mA] = 1.0;
        l[row] = has_lb ? lb[j] : -Limits<f64>::infinity();
        u[row] = has_ub ? ub[j] : Limits<f64>::infinity();
        bound_var_map[bnd_k++] = j;
        ++row;
    }

    constexpr f64 kRho = 0.1;
    constexpr f64 kSig = 1e-6;
    const f64 inv_rho = 1.0 / kRho;

    Array<f64> K(n * n, salloc);
    const MatRef<f64> A_ref(A_all.as_ref(), mA, n);
    KEEL_TRY(linalg::gemm(A_ref, linalg::MatrixTranspose::Trans, A_ref,
                          linalg::MatrixTranspose::NoTrans, kRho, 0.0,
                          MutMatRef<f64>(K.as_mut_ref(), n, n)));
    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) {
            K[i + j * n] += H_sym[i + j * n];
        }
        K[j + j * n] += kSig;
    }

    Array<i32> piv(n, salloc);
    bool use_chol =
        linalg::cholesky_factor(linalg::MatrixUplo::Lower, MutMatRef<f64>(K.as_mut_ref(), n, n))
            .is_ok();
    if (!use_chol) {
        KEEL_TRY(linalg::gemm(A_ref, linalg::MatrixTranspose::Trans, A_ref,
                              linalg::MatrixTranspose::NoTrans, kRho, 0.0,
                              MutMatRef<f64>(K.as_mut_ref(), n, n)));
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                K[i + j * n] += H_sym[i + j * n];
            }
            K[j + j * n] += kSig;
        }
        KEEL_TRY(linalg::lu_factor(MutMatRef<f64>(K.as_mut_ref(), n, n), piv.as_mut_ref()));
    }

    Array<f64> z(mA, 0.0, salloc);
    Array<f64> y(mA, 0.0, salloc);
    Array<f64> rhs(n, salloc);
    Array<f64> z_tmp(mA, salloc);
    Array<f64> Ax(mA, salloc);
    Array<f64> w(mA, salloc);
    Array<f64> dual_r(n, salloc);

    bool converged = false;
    i32 iterations = 0;
    for (i32 it = 1; it <= opts.max_iter; ++it) {
        for (usize i = 0; i < mA; ++i) z_tmp[i] = z[i] - y[i] * inv_rho;
        KEEL_TRY(linalg::gemv(A_ref, linalg::MatrixTranspose::Trans, z_tmp.as_ref(), kRho, 0.0,
                              rhs.as_mut_ref()));
        for (usize i = 0; i < n; ++i) rhs[i] = -f[i] + rhs[i] + kSig * x[i];

        if (use_chol) {
            KEEL_TRY(linalg::cholesky_solve(MatRef<f64>(K.as_ref(), n, n),
                                            linalg::MatrixUplo::Lower, rhs.as_mut_ref()));
        } else {
            KEEL_TRY(linalg::lu_solve(MatRef<f64>(K.as_ref(), n, n), piv.as_ref(),
                                      rhs.as_mut_ref()));
        }
        for (usize i = 0; i < n; ++i) x[i] = rhs[i];

        KEEL_TRY(linalg::gemv(A_ref, linalg::MatrixTranspose::NoTrans, x.as_ref(), 1.0, 0.0,
                              Ax.as_mut_ref()));

        f64 pr = 0.0;
        for (usize i = 0; i < mA; ++i) {
            const f64 wi = Ax[i] + y[i] * inv_rho;
            w[i] = wi;
            f64 zi = wi;
            if (is_finite(l[i]) && zi < l[i]) zi = l[i];
            if (is_finite(u[i]) && zi > u[i]) zi = u[i];
            z[i] = zi;
            const f64 rzi = Ax[i] - zi;
            y[i] += kRho * rzi;
            pr = max(pr, keel::abs(rzi));
        }

        KEEL_TRY(linalg::gemv(MatRef<f64>(H_sym.as_ref(), n, n), linalg::MatrixTranspose::NoTrans,
                              x.as_ref(), 1.0, 0.0, dual_r.as_mut_ref()));
        KEEL_TRY(linalg::gemv(A_ref, linalg::MatrixTranspose::Trans, y.as_ref(), 1.0, 1.0,
                              dual_r.as_mut_ref()));
        for (usize i = 0; i < n; ++i) dual_r[i] += f[i];
        const f64 dr = linalg::amax(dual_r.as_ref());

        iterations = it;
        if (pr < opts.tol && dr < opts.tol) {
            converged = true;
            break;
        }
    }

    // Active-set KKT polish.
    Array<usize> act_idx(salloc);
    act_idx.reserve(mA);
    for (usize i = 0; i < mA; ++i) {
        const bool at_l = is_finite(l[i]) && (w[i] <= l[i] + 1e-7);
        const bool at_u = is_finite(u[i]) && (w[i] >= u[i] - 1e-7);
        if (at_l || at_u) act_idx.push_back(i);
    }

    bool polished_feasible = false;
    const usize k_act = act_idx.size();
    const usize kkt_dim = n + k_act;
    Array<f64> K_kkt(kkt_dim * kkt_dim, 0.0, salloc);
    Array<f64> rhs_kkt(kkt_dim, 0.0, salloc);
    Array<f64> sol_kkt(kkt_dim, salloc);

    for (usize j = 0; j < n; ++j) {
        for (usize i = 0; i < n; ++i) K_kkt[i + j * kkt_dim] = H_sym[i + j * n];
        rhs_kkt[j] = -f[j];
    }
    constexpr f64 kDelta = 1e-12;
    for (usize c_idx = 0; c_idx < k_act; ++c_idx) {
        const usize r = act_idx[c_idx];
        const f64 bval = (is_finite(u[r]) && w[r] >= u[r] - 1e-7) ? u[r] : l[r];
        rhs_kkt[n + c_idx] = bval;
        for (usize j = 0; j < n; ++j) {
            const f64 a_rj = A_all[r + j * mA];
            K_kkt[(n + c_idx) + j * kkt_dim] = a_rj;
            K_kkt[j + (n + c_idx) * kkt_dim] = a_rj;
        }
        K_kkt[(n + c_idx) + (n + c_idx) * kkt_dim] = -kDelta;
    }

    if (linalg::solve(MatRef<f64>(K_kkt.as_ref(), kkt_dim, kkt_dim), rhs_kkt.as_ref(),
                      sol_kkt.as_mut_ref(), salloc)
            .is_ok()) {
        const ArrayRef<f64> xp(sol_kkt.data(), n);
        if (all_finite(xp)) {
            const f64 p_feas = compute_feas_violation(xp, A, b, Aeq, beq, lb, ub, salloc);
            if (p_feas < 1e-7) {
                for (usize i = 0; i < n; ++i) x[i] = xp[i];
                polished_feasible = true;
            }
        }
    }

    const f64 final_feas = compute_feas_violation(x.as_ref(), A, b, Aeq, beq, lb, ub, salloc);
    i32 exitflag = 0;
    if (!is_finite(final_feas) || final_feas > 1e-4) {
        exitflag = -2;
    } else if (converged || polished_feasible) {
        exitflag = 1;
    }

    Array<f64> lam_row(mA, 0.0, salloc);
    if (polished_feasible) {
        for (usize c_idx = 0; c_idx < k_act; ++c_idx) {
            lam_row[act_idx[c_idx]] = sol_kkt[n + c_idx];
        }
    } else {
        for (usize r = 0; r < mA; ++r) {
            const bool is_eq = (r >= m_ineq_active && r < m_ineq_active + m_eq);
            if (is_eq) {
                lam_row[r] = y[r];
            } else {
                const bool act_l = is_finite(l[r]) && (Ax[r] <= l[r] + 1e-5);
                const bool act_u = is_finite(u[r]) && (Ax[r] >= u[r] - 1e-5);
                if (act_u && y[r] > 0.0) lam_row[r] = y[r];
                else if (act_l && y[r] < 0.0) lam_row[r] = y[r];
            }
        }
    }

    Multipliers lam = make_qp_multipliers(A.rows(), m_eq, n, alloc);
    for (usize k = 0; k < m_ineq_active; ++k) {
        lam.ineqlin[ineq_row_map[k]] = max(0.0, lam_row[k]);
    }
    for (usize i = 0; i < m_eq; ++i) {
        lam.eqlin[i] = lam_row[m_ineq_active + i];
    }
    for (usize k = 0; k < m_bounds; ++k) {
        const usize r = m_ineq_active + m_eq + k;
        const usize j = bound_var_map[k];
        const f64 lr = lam_row[r];
        if (lr >= 0.0 && is_finite(u[r])) {
            lam.upper[j] = lr;
        } else if (lr <= 0.0 && is_finite(l[r])) {
            lam.lower[j] = -lr;
        }
    }

    KEEL_TRY_ASSIGN(const f64 fval, compute_fval(x.as_ref()));
    VectorResult out(keel::move(x), fval, iterations, 0, exitflag);
    out.lambda = keel::move(lam);
    return out;
}

Result<ResidualResult> lsqlin(MatRef<f64> C, ArrayRef<f64> d, MatRef<f64> A, ArrayRef<f64> b,
                              MatRef<f64> Aeq, ArrayRef<f64> beq, ArrayRef<f64> lb,
                              ArrayRef<f64> ub, const QpOptions& opts, Allocator* alloc) {
    if (C.empty() || C.rows() != d.size() || !all_finite(C.flat()) || !all_finite(d)) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = C.rows();
    const usize n = C.cols();
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> H(n * n, 0.0, salloc);
    Array<f64> f(n, 0.0, salloc);
    KEEL_TRY(linalg::gemm(C, linalg::MatrixTranspose::Trans, C, linalg::MatrixTranspose::NoTrans,
                          1.0, 0.0, MutMatRef<f64>(H.as_mut_ref(), n, n)));
    KEEL_TRY(linalg::gemv(C, linalg::MatrixTranspose::Trans, d, -1.0, 0.0, f.as_mut_ref()));

    KEEL_TRY_ASSIGN(VectorResult qp,
                    quadprog(MatRef<f64>(H.as_ref(), n, n), f.as_ref(), A, b, Aeq, beq, lb, ub,
                             opts, alloc));

    Array<f64> residual(m, alloc);
    KEEL_TRY(linalg::gemv(C, linalg::MatrixTranspose::NoTrans, qp.x.as_ref(), 1.0, 0.0,
                          residual.as_mut_ref()));
    for (usize i = 0; i < m; ++i) residual[i] -= d[i];
    KEEL_TRY_ASSIGN(const f64 resnorm, linalg::dot(residual.as_ref(), residual.as_ref()));

    ResidualResult out(keel::move(qp.x), keel::move(residual), resnorm, as<usize>(qp.iterations),
                       0, qp.exitflag);
    out.lambda = keel::move(qp.lambda);
    return out;
}

Result<VectorResult> linprog(ArrayRef<f64> f, MatRef<f64> A, ArrayRef<f64> b, MatRef<f64> Aeq,
                             ArrayRef<f64> beq, ArrayRef<f64> lb, ArrayRef<f64> ub,
                             const LpOptions& opts, Allocator* alloc) {
    if (f.empty() || !all_finite(f) || !(opts.tol > 0.0) || !is_finite(opts.tol) ||
        !(opts.reg > 0.0) || !is_finite(opts.reg) || opts.max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = f.size();
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> H(n * n, 0.0, salloc);
    for (usize i = 0; i < n; ++i) H[i + i * n] = opts.reg;

    KEEL_TRY_ASSIGN(VectorResult qp,
                    quadprog(MatRef<f64>(H.as_ref(), n, n), f, A, b, Aeq, beq, lb, ub,
                             QpOptions{opts.tol, opts.max_iter}, alloc));

    KEEL_TRY_ASSIGN(const f64 fval, linalg::dot(f, qp.x.as_ref()));
    qp.fval = fval;

    if (qp.exitflag == -2) {
        return qp;
    }

    const f64 xnorm = linalg::nrm2(qp.x.as_ref());
    if (xnorm > 1e8) {
        qp.exitflag = -3;
        return qp;
    }

    // Detect unboundedness along the primal drift ray when ADMM hits max_iter.
    if (qp.exitflag == 0 && xnorm > 0.0) {
        Array<f64> d(n, salloc);
        const f64 inv_nrm = 1.0 / xnorm;
        for (usize j = 0; j < n; ++j) d[j] = qp.x[j] * inv_nrm;
        KEEL_TRY_ASSIGN(const f64 dir_slope, linalg::dot(f, d.as_ref()));
        if (dir_slope < -1e-9) {
            bool ray_ok = true;
            if (!A.empty()) {
                Array<f64> ad(A.rows(), salloc);
                KEEL_TRY(linalg::gemv(A, linalg::MatrixTranspose::NoTrans, d.as_ref(), 1.0, 0.0,
                                      ad.as_mut_ref()));
                for (usize i = 0; i < A.rows(); ++i) {
                    if (is_finite(b[i]) && ad[i] > 1e-9) ray_ok = false;
                }
            }
            if (ray_ok && !Aeq.empty()) {
                Array<f64> ad(Aeq.rows(), salloc);
                KEEL_TRY(linalg::gemv(Aeq, linalg::MatrixTranspose::NoTrans, d.as_ref(), 1.0, 0.0,
                                      ad.as_mut_ref()));
                for (usize i = 0; i < Aeq.rows(); ++i) {
                    if (keel::abs(ad[i]) > 1e-9) ray_ok = false;
                }
            }
            if (ray_ok && !lb.empty()) {
                for (usize j = 0; j < n; ++j) {
                    if (is_finite(lb[j]) && d[j] < -1e-9) ray_ok = false;
                }
            }
            if (ray_ok && !ub.empty()) {
                for (usize j = 0; j < n; ++j) {
                    if (is_finite(ub[j]) && d[j] > 1e-9) ray_ok = false;
                }
            }
            if (ray_ok) qp.exitflag = -3;
        }
    }

    return qp;
}

Result<VectorResult> sqp(VectorFn fn, ArrayRef<f64> x0, MatRef<f64> A, ArrayRef<f64> b,
                         MatRef<f64> Aeq, ArrayRef<f64> beq, ArrayRef<f64> lb, ArrayRef<f64> ub,
                         NonlconFn nonlcon, const SqpOptions& opts, Allocator* alloc) {
    if (fn.empty() || x0.empty() || !all_finite(x0) || !(opts.step_tol > 0.0) ||
        !is_finite(opts.step_tol) || !(opts.merit_penalty >= 0.0) ||
        !is_finite(opts.merit_penalty) || opts.max_iter <= 0 || opts.max_ls_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x0.size();

    if (A.empty() != b.empty() || (!A.empty() && (A.cols() != n || A.rows() != b.size()))) {
        return ErrorCode::InvalidArgument;
    }
    if (Aeq.empty() != beq.empty() ||
        (!Aeq.empty() && (Aeq.cols() != n || Aeq.rows() != beq.size()))) {
        return ErrorCode::InvalidArgument;
    }
    if (!lb.empty() && lb.size() != n) return ErrorCode::InvalidArgument;
    if (!ub.empty() && ub.size() != n) return ErrorCode::InvalidArgument;
    if ((!A.empty() && (!all_finite(A.flat()) || has_nan(b))) ||
        (!Aeq.empty() && (!all_finite(Aeq.flat()) || !all_finite(beq))) ||
        (!lb.empty() && has_nan(lb)) || (!ub.empty() && has_nan(ub))) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> x(Array<f64>::from(x0, alloc));
    Array<f64> xn(n, salloc);
    Array<f64> B(n * n, 0.0, salloc);
    for (usize i = 0; i < n; ++i) B[i + i * n] = 1.0;

    Array<f64> g(n, salloc);
    Array<f64> gn(n, salloc);
    Array<f64> s(n, salloc);
    Array<f64> y(n, salloc);
    Array<f64> Bs(n, salloc);
    Array<f64> xp(n, salloc);
    Array<f64> xm(n, salloc);

    const bool has_nl = !nonlcon.empty() || !opts.nonlcon_jac.empty();
    const usize m_lin_ineq = A.rows();
    const usize m_lin_eq = Aeq.rows();

    usize fcount = 0;
    f64 fx = fn(x.as_ref());
    ++fcount;
    if (!is_finite(fx)) return ErrorCode::InvalidArgument;
    KEEL_TRY(eval_sqp_grad(fn, opts.grad, x.as_ref(), g.as_mut_ref(), xp.as_mut_ref(),
                           xm.as_mut_ref(), fcount));

    Array<f64> cv(salloc);
    Array<f64> ev(salloc);
    Array<f64> Jc(salloc);
    Array<f64> Jceq(salloc);
    Array<f64> cv_n(salloc);
    Array<f64> ev_n(salloc);
    Array<f64> Jc_n(salloc);
    Array<f64> Jceq_n(salloc);
    Array<f64> cp(salloc);
    Array<f64> ep(salloc);
    Array<f64> cm(salloc);
    Array<f64> em(salloc);
    Array<f64> cv_ls(salloc);
    Array<f64> ev_ls(salloc);
    Array<f64> gl_old(n, salloc);
    Array<f64> gl_new(n, salloc);

    if (has_nl) {
        KEEL_TRY(eval_sqp_nonlcon(nonlcon, opts.nonlcon_jac, x.as_ref(), cv, ev, Jc, Jceq,
                                  xp.as_mut_ref(), xm.as_mut_ref(), cp, ep, cm, em));
    }

    const usize mc0 = cv.size();
    const usize me0 = ev.size();
    Multipliers last_lam(alloc);
    last_lam.ineqlin.assign(m_lin_ineq, 0.0);
    last_lam.eqlin.assign(m_lin_eq, 0.0);
    last_lam.ineqnonlin.assign(mc0, 0.0);
    last_lam.eqnonlin.assign(me0, 0.0);
    last_lam.lower.assign(n, 0.0);
    last_lam.upper.assign(n, 0.0);

    Array<f64> ax_lin(m_lin_ineq, salloc);
    Array<f64> aeqx_lin(m_lin_eq, salloc);
    Array<f64> Ad(salloc);
    Array<f64> bd(salloc);
    Array<f64> Aed(salloc);
    Array<f64> bed(salloc);
    Array<f64> lbd(lb.empty() ? 0 : n, salloc);
    Array<f64> ubd(ub.empty() ? 0 : n, salloc);

    auto calc_merit = [&](f64 f_val, ArrayRef<f64> c_val, ArrayRef<f64> eq_val, f64 rho) -> f64 {
        f64 phi = f_val;
        if (has_nl) {
            f64 viol = 0.0;
            for (usize i = 0; i < c_val.size(); ++i) {
                if (c_val[i] > 0.0) viol += c_val[i];
            }
            for (usize i = 0; i < eq_val.size(); ++i) {
                viol += keel::abs(eq_val[i]);
            }
            phi += rho * viol;
        }
        return phi;
    };

    auto eval_nl_only = [&](ArrayRef<f64> xv, Array<f64>& c_out, Array<f64>& e_out) -> bool {
        if (!nonlcon.empty()) return nonlcon(xv, c_out, e_out);
        Array<f64> j1(salloc);
        Array<f64> j2(salloc);
        return opts.nonlcon_jac(xv, c_out, e_out, j1, j2);
    };

    auto store_lam = [&](const Multipliers& qp_lam, usize mc_cur, usize me_cur) {
        for (usize i = 0; i < m_lin_ineq && i < qp_lam.ineqlin.size(); ++i) {
            last_lam.ineqlin[i] = qp_lam.ineqlin[i];
        }
        if (last_lam.ineqnonlin.size() != mc_cur) last_lam.ineqnonlin.assign(mc_cur, 0.0);
        for (usize i = 0; i < mc_cur && (m_lin_ineq + i) < qp_lam.ineqlin.size(); ++i) {
            last_lam.ineqnonlin[i] = qp_lam.ineqlin[m_lin_ineq + i];
        }
        for (usize i = 0; i < m_lin_eq && i < qp_lam.eqlin.size(); ++i) {
            last_lam.eqlin[i] = qp_lam.eqlin[i];
        }
        if (last_lam.eqnonlin.size() != me_cur) last_lam.eqnonlin.assign(me_cur, 0.0);
        for (usize i = 0; i < me_cur && (m_lin_eq + i) < qp_lam.eqlin.size(); ++i) {
            last_lam.eqnonlin[i] = qp_lam.eqlin[m_lin_eq + i];
        }
        for (usize j = 0; j < n && j < qp_lam.lower.size(); ++j) {
            last_lam.lower[j] = qp_lam.lower[j];
        }
        for (usize j = 0; j < n && j < qp_lam.upper.size(); ++j) {
            last_lam.upper[j] = qp_lam.upper[j];
        }
    };

    auto check_feas = [&](ArrayRef<f64> xv, ArrayRef<f64> cvv, ArrayRef<f64> evv) -> f64 {
        f64 viol = compute_feas_violation(xv, A, b, Aeq, beq, lb, ub, salloc);
        for (usize i = 0; i < cvv.size(); ++i) viol = max(viol, cvv[i]);
        for (usize i = 0; i < evv.size(); ++i) viol = max(viol, keel::abs(evv[i]));
        return viol;
    };

    i32 iterations = 0;
    i32 exitflag = 1;
    f64 merit_rho = max(10.0, opts.merit_penalty * 0.2);

    for (i32 iter = 1; iter <= opts.max_iter; ++iter) {
        const usize mc = cv.size();
        const usize me = ev.size();
        const usize m_ineq = m_lin_ineq + mc;
        const usize m_eq = m_lin_eq + me;

        Ad.resize(m_ineq * n);
        bd.resize(m_ineq);
        if (m_lin_ineq > 0) {
            KEEL_TRY(linalg::gemv(A, linalg::MatrixTranspose::NoTrans, x.as_ref(), 1.0, 0.0,
                                  ax_lin.as_mut_ref()));
            for (usize i = 0; i < m_lin_ineq; ++i) {
                bd[i] = is_finite(b[i]) ? (b[i] - ax_lin[i]) : b[i];
                for (usize j = 0; j < n; ++j) Ad[i + j * m_ineq] = A.at(i, j);
            }
        }
        for (usize i = 0; i < mc; ++i) {
            bd[m_lin_ineq + i] = -cv[i];
            for (usize j = 0; j < n; ++j) Ad[(m_lin_ineq + i) + j * m_ineq] = Jc[i + j * mc];
        }

        Aed.resize(m_eq * n);
        bed.resize(m_eq);
        if (m_lin_eq > 0) {
            KEEL_TRY(linalg::gemv(Aeq, linalg::MatrixTranspose::NoTrans, x.as_ref(), 1.0, 0.0,
                                  aeqx_lin.as_mut_ref()));
            for (usize i = 0; i < m_lin_eq; ++i) {
                bed[i] = beq[i] - aeqx_lin[i];
                for (usize j = 0; j < n; ++j) Aed[i + j * m_eq] = Aeq.at(i, j);
            }
        }
        for (usize i = 0; i < me; ++i) {
            bed[m_lin_eq + i] = -ev[i];
            for (usize j = 0; j < n; ++j) Aed[(m_lin_eq + i) + j * m_eq] = Jceq[i + j * me];
        }

        if (!lb.empty()) {
            for (usize j = 0; j < n; ++j) {
                lbd[j] = is_finite(lb[j]) ? (lb[j] - x[j]) : lb[j];
            }
        }
        if (!ub.empty()) {
            for (usize j = 0; j < n; ++j) {
                ubd[j] = is_finite(ub[j]) ? (ub[j] - x[j]) : ub[j];
            }
        }

        const MatRef<f64> Ad_ref = (m_ineq > 0) ? MatRef<f64>(Ad.as_ref(), m_ineq, n) : MatRef<f64>{};
        const ArrayRef<f64> bd_ref = (m_ineq > 0) ? bd.as_ref() : ArrayRef<f64>{};
        const MatRef<f64> Aed_ref = (m_eq > 0) ? MatRef<f64>(Aed.as_ref(), m_eq, n) : MatRef<f64>{};
        const ArrayRef<f64> bed_ref = (m_eq > 0) ? bed.as_ref() : ArrayRef<f64>{};

        KEEL_TRY_ASSIGN(const VectorResult qp_step,
                        quadprog(MatRef<f64>(B.as_ref(), n, n), g.as_ref(), Ad_ref, bd_ref,
                                 Aed_ref, bed_ref, lbd.as_ref(), ubd.as_ref(),
                                 QpOptions{1e-12, 6000}, salloc));

        if (qp_step.exitflag == -2) {
            exitflag = -2;
            break;
        }
        store_lam(qp_step.lambda, mc, me);

        f64 max_lam = 0.0;
        for (f64 lv : last_lam.ineqnonlin) max_lam = max(max_lam, keel::abs(lv));
        for (f64 lv : last_lam.eqnonlin) max_lam = max(max_lam, keel::abs(lv));
        merit_rho = max(max(10.0, opts.merit_penalty * 0.1), 2.0 * max_lam + 5.0);

        const f64 nd = linalg::nrm2(qp_step.x.as_ref());
        if (nd < opts.step_tol) {
            const f64 viol = check_feas(x.as_ref(), cv.as_ref(), ev.as_ref());
            exitflag = (viol <= opts.con_tol) ? 1 : 0;
            break;
        }

        const f64 m0 = calc_merit(fx, cv.as_ref(), ev.as_ref(), merit_rho);
        f64 alpha = 1.0;
        f64 fn_val = fx;
        bool ls_ok = false;
        for (i32 ls = 0; ls < opts.max_ls_iter; ++ls) {
            for (usize i = 0; i < n; ++i) xn[i] = x[i] + alpha * qp_step.x[i];
            fn_val = fn(xn.as_ref());
            ++fcount;
            if (is_finite(fn_val)) {
                if (has_nl) {
                    cv_ls.clear();
                    ev_ls.clear();
                    if (!eval_nl_only(xn.as_ref(), cv_ls, ev_ls)) return ErrorCode::Cancelled;
                    if (all_finite(cv_ls.as_ref()) && all_finite(ev_ls.as_ref())) {
                        const f64 m_new = calc_merit(fn_val, cv_ls.as_ref(), ev_ls.as_ref(), merit_rho);
                        if (m_new < m0) {
                            ls_ok = true;
                            break;
                        }
                        if (ls == 0) {
                            // Second-order correction step to avoid Maratos rejection on curved constraints.
                            for (usize i = 0; i < mc; ++i) bd[m_lin_ineq + i] = -cv_ls[i] + (Jc.empty() ? 0.0 : 0.0);
                            Array<f64> soc_bd(m_ineq, salloc);
                            Array<f64> soc_bed(m_eq, salloc);
                            for (usize i = 0; i < m_lin_ineq; ++i) soc_bd[i] = bd[i];
                            for (usize i = 0; i < mc; ++i) {
                                f64 jcd = 0.0;
                                for (usize j = 0; j < n; ++j) jcd += Jc[i + j * mc] * qp_step.x[j];
                                soc_bd[m_lin_ineq + i] = -(cv_ls[i] - jcd);
                            }
                            for (usize i = 0; i < m_lin_eq; ++i) soc_bed[i] = bed[i];
                            for (usize i = 0; i < me; ++i) {
                                f64 jced = 0.0;
                                for (usize j = 0; j < n; ++j) jced += Jceq[i + j * me] * qp_step.x[j];
                                soc_bed[m_lin_eq + i] = -(ev_ls[i] - jced);
                            }
                            const ArrayRef<f64> sbd_ref = (m_ineq > 0) ? soc_bd.as_ref() : ArrayRef<f64>{};
                            const ArrayRef<f64> sbed_ref = (m_eq > 0) ? soc_bed.as_ref() : ArrayRef<f64>{};
                            const auto soc_qp = quadprog(MatRef<f64>(B.as_ref(), n, n), g.as_ref(),
                                                         Ad_ref, sbd_ref, Aed_ref, sbed_ref,
                                                         lbd.as_ref(), ubd.as_ref(), QpOptions{1e-12, 6000}, salloc);
                            if (soc_qp.is_ok() && soc_qp->exitflag >= 0) {
                                Array<f64> x_soc(n, salloc);
                                for (usize i = 0; i < n; ++i) x_soc[i] = x[i] + soc_qp->x[i];
                                const f64 f_soc = fn(x_soc.as_ref());
                                ++fcount;
                                cv_ls.clear();
                                ev_ls.clear();
                                if (is_finite(f_soc) && eval_nl_only(x_soc.as_ref(), cv_ls, ev_ls) &&
                                    all_finite(cv_ls.as_ref()) && all_finite(ev_ls.as_ref())) {
                                    const f64 m_soc = calc_merit(f_soc, cv_ls.as_ref(), ev_ls.as_ref(), merit_rho);
                                    if (m_soc < m0) {
                                        for (usize i = 0; i < n; ++i) xn[i] = x_soc[i];
                                        fn_val = f_soc;
                                        ls_ok = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                } else if (fn_val < m0) {
                    ls_ok = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!ls_ok) {
            const f64 viol = check_feas(x.as_ref(), cv.as_ref(), ev.as_ref());
            exitflag = (viol <= opts.con_tol) ? 1 : 0;
            break;
        }

        iterations = iter;
        KEEL_TRY(eval_sqp_grad(fn, opts.grad, xn.as_ref(), gn.as_mut_ref(), xp.as_mut_ref(),
                               xm.as_mut_ref(), fcount));
        if (has_nl) {
            KEEL_TRY(eval_sqp_nonlcon(nonlcon, opts.nonlcon_jac, xn.as_ref(), cv_n, ev_n, Jc_n,
                                      Jceq_n, xp.as_mut_ref(), xm.as_mut_ref(), cp, ep, cm, em));
        } else {
            cv_n.clear();
            ev_n.clear();
            Jc_n.clear();
            Jceq_n.clear();
        }

        for (usize j = 0; j < n; ++j) {
            f64 gL0 = g[j];
            f64 gL1 = gn[j];
            for (usize i = 0; i < mc; ++i) {
                gL0 += Jc[i + j * mc] * last_lam.ineqnonlin[i];
            }
            for (usize i = 0; i < me; ++i) {
                gL0 += Jceq[i + j * me] * last_lam.eqnonlin[i];
            }
            for (usize i = 0; i < cv_n.size() && i < last_lam.ineqnonlin.size(); ++i) {
                gL1 += Jc_n[i + j * cv_n.size()] * last_lam.ineqnonlin[i];
            }
            for (usize i = 0; i < ev_n.size() && i < last_lam.eqnonlin.size(); ++i) {
                gL1 += Jceq_n[i + j * ev_n.size()] * last_lam.eqnonlin[i];
            }
            gl_old[j] = gL0;
            gl_new[j] = gL1;
            s[j] = xn[j] - x[j];
            y[j] = gL1 - gL0;
        }

        KEEL_TRY(linalg::gemv(MatRef<f64>(B.as_ref(), n, n), linalg::MatrixTranspose::NoTrans,
                              s.as_ref(), 1.0, 0.0, Bs.as_mut_ref()));
        KEEL_TRY_ASSIGN(const f64 sBs, linalg::dot(s.as_ref(), Bs.as_ref()));
        KEEL_TRY_ASSIGN(f64 sy, linalg::dot(s.as_ref(), y.as_ref()));

        if (sBs > 1e-12) {
            if (sy < 0.2 * sBs) {
                const f64 denom = sBs - sy;
                const f64 theta = (denom > 1e-16) ? (0.8 * sBs / denom) : 1.0;
                for (usize i = 0; i < n; ++i) y[i] = theta * y[i] + (1.0 - theta) * Bs[i];
                KEEL_TRY_ASSIGN(sy, linalg::dot(s.as_ref(), y.as_ref()));
            }
            if (sy > 1e-12) {
                const f64 inv_sBs = 1.0 / sBs;
                const f64 inv_sy = 1.0 / sy;
                for (usize j = 0; j < n; ++j) {
                    for (usize i = j; i < n; ++i) {
                        const f64 upd =
                            B[i + j * n] - Bs[i] * Bs[j] * inv_sBs + y[i] * y[j] * inv_sy;
                        B[i + j * n] = upd;
                        B[j + i * n] = upd;
                    }
                }
            }
        }

        for (usize i = 0; i < n; ++i) {
            x[i] = xn[i];
            g[i] = gn[i];
        }
        fx = fn_val;
        cv = keel::move(cv_n);
        ev = keel::move(ev_n);
        Jc = keel::move(Jc_n);
        Jceq = keel::move(Jceq_n);

        const f64 step_norm = linalg::nrm2(s.as_ref());
        if (step_norm < keel::min(opts.step_tol, 1e-10)) {
            const f64 viol = check_feas(x.as_ref(), cv.as_ref(), ev.as_ref());
            exitflag = (viol <= opts.con_tol) ? 1 : 0;
            break;
        }
        if (iter == opts.max_iter) {
            const f64 viol = check_feas(x.as_ref(), cv.as_ref(), ev.as_ref());
            exitflag = (viol <= opts.con_tol) ? 1 : 0;
        }
    }

    VectorResult out(keel::move(x), fx, iterations, fcount, exitflag);
    out.grad = Array<f64>::from(g.as_ref(), alloc);
    out.hessian = Array<f64>::from(B.as_ref(), alloc);
    out.lambda = keel::move(last_lam);
    return out;
}

} // namespace stem::optim
