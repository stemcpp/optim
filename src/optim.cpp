#include "stem/optim.h"

#include "keel/arena.h"
#include "keel/linalg.h"

using namespace keel;

namespace stem::optim {

namespace {

[[nodiscard]] bool opposite_signs(f64 u, f64 v) noexcept {
    if (!is_finite(u) || !is_finite(v)) return false;
    return (u > 0.0) != (v > 0.0);
}

[[nodiscard]] bool better_val(f64 a, f64 b) noexcept {
    if (is_nan(a)) return false;
    if (is_nan(b)) return true;
    return a < b;
}

[[nodiscard]] bool all_finite(ArrayRef<f64> v) noexcept {
    for (usize i = 0; i < v.size(); ++i) {
        if (!is_finite(v[i])) return false;
    }
    return true;
}

[[nodiscard]] Result<ScalarResult> brent_root_core(ScalarFn fn, f64 a, f64 b, f64 fa, f64 fb,
                                                   f64 tol, i32 max_iter, usize fcount) {
    if (!is_finite(fa) || !is_finite(fb)) return ErrorCode::InvalidArgument;
    if (fa == 0.0) return ScalarResult{a, fa, 0, fcount, 1};
    if (fb == 0.0) return ScalarResult{b, fb, 0, fcount, 1};
    if ((fa < 0.0) == (fb < 0.0)) return ErrorCode::InvalidArgument;

    f64 c = a;
    f64 fc = fa;
    f64 d = b - a;
    f64 e = d;

    for (i32 it = 1; it <= max_iter; ++it) {
        if ((fb > 0.0) == (fc > 0.0)) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if (keel::abs(fc) < keel::abs(fb)) {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        const f64 tol1 = 2.0 * tol * keel::max(keel::abs(b), 1.0);
        const f64 xm = 0.5 * (c - b);
        if (keel::abs(xm) <= tol1 || fb == 0.0) {
            return ScalarResult{b, fb, it, fcount, 1};
        }

        if (keel::abs(e) >= tol1 && keel::abs(fa) > keel::abs(fb)) {
            const f64 s = fb / fa;
            f64 p = 0.0;
            f64 q = 0.0;
            if (a == c) {
                p = 2.0 * xm * s;
                q = 1.0 - s;
            } else {
                const f64 r = fb / fc;
                const f64 sa = fa / fc;
                p = s * (2.0 * xm * sa * (sa - r) - (b - a) * (r - 1.0));
                q = (sa - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if (p > 0.0) {
                q = -q;
            } else {
                p = -p;
            }
            const f64 min1 = 3.0 * xm * q - keel::abs(tol1 * q);
            const f64 min2 = keel::abs(0.5 * e * q);
            if (2.0 * p < min1 && p < min2) {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }

        a = b;
        fa = fb;
        if (keel::abs(d) > tol1) {
            b += d;
        } else if (b > c) {
            b -= tol1;
        } else {
            b += tol1;
        }
        fb = fn(b);
        ++fcount;
        if (!is_finite(fb)) return ErrorCode::InvalidArgument;
    }
    return ErrorCode::NotConverged;
}

[[nodiscard]] Result<OptimStats> nelder_mead_core(VectorFn fn, ArrayRef<f64> x0, f64 tol_x,
                                                  f64 tol_fun, i32 max_iter, i32 max_fun_evals,
                                                  bool fail_on_max_iter, MutArrayRef<f64> out_x,
                                                  Allocator* scratch_alloc) {
    if (fn.empty() || x0.empty() || out_x.size() < x0.size() || !(tol_x > 0.0) ||
        !is_finite(tol_x) || !(tol_fun > 0.0) || !is_finite(tol_fun) || max_iter < 0 ||
        max_fun_evals < 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x0.size();
    if (!all_finite(x0)) return ErrorCode::InvalidArgument;

    const i32 default_budget =
        (n > as<usize>(Limits<i32>::kMax / 200)) ? Limits<i32>::kMax : (200 * as<i32>(n));
    const i32 eff_max_iter = (max_iter == 0) ? default_budget : max_iter;
    const i32 eff_max_evals = (max_fun_evals == 0) ? default_budget : max_fun_evals;

    constexpr f64 kAlpha = 1.0; // reflection
    constexpr f64 kGamma = 2.0; // expansion
    constexpr f64 kRho = 0.5;   // contraction
    constexpr f64 kSigma = 0.5; // shrink

    ArenaTemp scratch = get_scratch(scratch_alloc);
    Allocator* salloc = scratch.allocator();

    usize fcount = 0;
    auto eval_at = [&](const f64* ptr) -> f64 {
        ++fcount;
        return fn(ArrayRef<f64>(ptr, n));
    };

    Array<f64> sx((n + 1) * n, salloc);
    Array<f64> fv(n + 1, salloc);

    for (usize j = 0; j < n; ++j) sx[j] = x0[j];
    fv[0] = eval_at(sx.data());
    for (usize i = 1; i <= n; ++i) {
        for (usize j = 0; j < n; ++j) sx[i * n + j] = x0[j];
        const f64 xi = x0[i - 1];
        sx[i * n + (i - 1)] = (xi != 0.0) ? (1.05 * xi) : 0.00025;
        fv[i] = eval_at(sx.data() + i * n);
    }

    Array<usize> ord(n + 1, salloc);
    Array<f64> new_sx((n + 1) * n, salloc);
    Array<f64> new_fv(n + 1, salloc);
    Array<f64> centroid(n, salloc);
    Array<f64> xr(n, salloc);
    Array<f64> xe(n, salloc);
    Array<f64> xc(n, salloc);

    auto sort_simplex = [&]() {
        for (usize i = 0; i <= n; ++i) ord[i] = i;
        for (usize i = 1; i <= n; ++i) {
            const usize key = ord[i];
            const f64 key_val = fv[key];
            usize j = i;
            while (j > 0 && better_val(key_val, fv[ord[j - 1]])) {
                ord[j] = ord[j - 1];
                --j;
            }
            ord[j] = key;
        }
        for (usize i = 0; i <= n; ++i) {
            const f64* src = sx.data() + ord[i] * n;
            f64* dst = new_sx.data() + i * n;
            for (usize j = 0; j < n; ++j) dst[j] = src[j];
            new_fv[i] = fv[ord[i]];
        }
        swap(sx, new_sx);
        swap(fv, new_fv);
    };

    i32 it = 0;
    for (i32 k = 1; k <= eff_max_iter; ++k) {
        sort_simplex();
        if (!is_finite(fv[0])) return ErrorCode::InvalidArgument;

        const f64 fspread = is_finite(fv[n]) ? (fv[n] - fv[0]) : Limits<f64>::infinity();
        f64 xspread = 0.0;
        for (usize i = 1; i <= n; ++i) {
            for (usize j = 0; j < n; ++j) {
                xspread = max(xspread, keel::abs(sx[i * n + j] - sx[j]));
            }
        }
        if (fspread <= tol_fun && xspread <= tol_x) {
            for (usize j = 0; j < n; ++j) out_x[j] = sx[j];
            return OptimStats{fv[0], it, fcount, 1};
        }
        if (eff_max_evals > 0 && fcount >= as<usize>(eff_max_evals)) {
            break;
        }

        it = k;

        for (usize j = 0; j < n; ++j) centroid[j] = 0.0;
        for (usize i = 0; i < n; ++i) {
            for (usize j = 0; j < n; ++j) centroid[j] += sx[i * n + j];
        }
        const f64 inv_n = 1.0 / as<f64>(n);
        for (usize j = 0; j < n; ++j) centroid[j] *= inv_n;

        for (usize j = 0; j < n; ++j) {
            xr[j] = centroid[j] + kAlpha * (centroid[j] - sx[n * n + j]);
        }
        const f64 fxr = eval_at(xr.data());

        if (better_val(fxr, fv[0])) {
            for (usize j = 0; j < n; ++j) xe[j] = centroid[j] + kGamma * (xr[j] - centroid[j]);
            const f64 fxe = eval_at(xe.data());
            if (better_val(fxe, fxr)) {
                for (usize j = 0; j < n; ++j) sx[n * n + j] = xe[j];
                fv[n] = fxe;
            } else {
                for (usize j = 0; j < n; ++j) sx[n * n + j] = xr[j];
                fv[n] = fxr;
            }
        } else if (better_val(fxr, fv[n - 1])) {
            for (usize j = 0; j < n; ++j) sx[n * n + j] = xr[j];
            fv[n] = fxr;
        } else {
            const bool outside = better_val(fxr, fv[n]);
            const f64* base = outside ? xr.data() : (sx.data() + n * n);
            for (usize j = 0; j < n; ++j) xc[j] = centroid[j] + kRho * (base[j] - centroid[j]);
            const f64 fxc = eval_at(xc.data());
            const bool accept_contract = outside
                ? (!is_nan(fxc) && (is_nan(fxr) || fxc <= fxr))
                : better_val(fxc, fv[n]);
            if (accept_contract) {
                for (usize j = 0; j < n; ++j) sx[n * n + j] = xc[j];
                fv[n] = fxc;
            } else {
                for (usize i = 1; i <= n; ++i) {
                    for (usize j = 0; j < n; ++j) {
                        sx[i * n + j] = sx[j] + kSigma * (sx[i * n + j] - sx[j]);
                    }
                    fv[i] = eval_at(sx.data() + i * n);
                }
            }
        }
    }

    if (fail_on_max_iter) return ErrorCode::NotConverged;

    sort_simplex();
    if (!is_finite(fv[0])) return ErrorCode::InvalidArgument;
    for (usize j = 0; j < n; ++j) out_x[j] = sx[j];
    return OptimStats{fv[0], it, fcount, 0};
}

[[nodiscard]] Error eval_bfgs_grad(VectorFn fn, GradFn custom_grad, ArrayRef<f64> x,
                                   MutArrayRef<f64> g, MutArrayRef<f64> xp, MutArrayRef<f64> xm,
                                   usize& fcount) {
    const usize n = x.size();
    if (!custom_grad.empty()) {
        if (!custom_grad(x, g)) return ErrorCode::Cancelled;
        if (!all_finite(ArrayRef<f64>(g.data(), n))) return ErrorCode::InvalidArgument;
        return Error::ok();
    }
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

} // namespace

Result<BracketResult> find_bracket(ScalarFn fn, f64 x0, i32 max_expansions) {
    if (fn.empty() || !is_finite(x0) || max_expansions <= 0) return ErrorCode::InvalidArgument;

    f64 dx = (x0 == 0.0) ? 0.02 : (x0 / 50.0);
    f64 a = x0;
    f64 b = x0;
    f64 fa = fn(a);
    usize fcount = 1;
    if (!is_finite(fa)) return ErrorCode::InvalidArgument;
    if (fa == 0.0) return BracketResult{a, a, fa, fa, fcount};
    f64 fb = fa;

    const f64 twosqrt = keel::sqrt(2.0);
    for (i32 i = 0; i < max_expansions; ++i) {
        dx *= twosqrt;
        if (!is_finite(dx)) break;
        a = x0 - dx;
        if (!is_finite(a)) break;
        fa = fn(a);
        ++fcount;
        if (!is_finite(fa)) return ErrorCode::InvalidArgument;
        if (fa == 0.0) return BracketResult{a, a, fa, fa, fcount};
        if (opposite_signs(fa, fb)) {
            if (a > b) {
                swap(a, b);
                swap(fa, fb);
            }
            return BracketResult{a, b, fa, fb, fcount};
        }

        b = x0 + dx;
        if (!is_finite(b)) break;
        fb = fn(b);
        ++fcount;
        if (!is_finite(fb)) return ErrorCode::InvalidArgument;
        if (fb == 0.0) return BracketResult{b, b, fb, fb, fcount};
        if (opposite_signs(fa, fb)) {
            if (a > b) {
                swap(a, b);
                swap(fa, fb);
            }
            return BracketResult{a, b, fa, fb, fcount};
        }
    }
    return ErrorCode::NotConverged;
}

Result<ScalarResult> brent_root(ScalarFn fn, f64 a, f64 b, f64 tol, i32 max_iter) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || !(tol > 0.0) || !is_finite(tol) ||
        max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const f64 fa = fn(a);
    const f64 fb = fn(b);
    return brent_root_core(fn, a, b, fa, fb, tol, max_iter, 2);
}

Result<ScalarResult> fzero(ScalarFn fn, f64 x0, f64 tol, i32 max_iter) {
    if (fn.empty() || !is_finite(x0) || !(tol > 0.0) || !is_finite(tol) || max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    KEEL_TRY_ASSIGN(BracketResult br, find_bracket(fn, x0));
    if (br.a == br.b) return ScalarResult{br.a, br.fa, 0, br.func_count, 1};
    f64 lo = br.a;
    f64 hi = br.b;
    f64 flo = br.fa;
    f64 fhi = br.fb;
    if (lo > hi) {
        swap(lo, hi);
        swap(flo, fhi);
    }
    return brent_root_core(fn, lo, hi, flo, fhi, tol, max_iter, br.func_count);
}

Result<ScalarResult> brent_min(ScalarFn fn, f64 a, f64 b, f64 tol, i32 max_iter) {
    if (fn.empty() || !is_finite(a) || !is_finite(b) || a >= b || !(tol > 0.0) || !is_finite(tol) ||
        max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    const f64 gold = 0.5 * (3.0 - keel::sqrt(5.0));
    constexpr f64 kSqrtEps = 1.4901161193847656e-8;

    f64 x = a + gold * (b - a);
    f64 w = x;
    f64 v = x;
    f64 fx = fn(x);
    usize fcount = 1;
    if (!is_finite(fx)) return ErrorCode::InvalidArgument;
    f64 fw = fx;
    f64 fv = fx;
    f64 d = 0.0;
    f64 e = 0.0;

    for (i32 it = 0; it < max_iter; ++it) {
        const f64 m = a + 0.5 * (b - a);
        const f64 t1 = kSqrtEps * keel::abs(x) + tol / 3.0;
        const f64 t2 = 2.0 * t1;
        if (keel::abs(x - m) <= (t2 - 0.5 * (b - a))) {
            return ScalarResult{x, fx, it, fcount, 1};
        }

        bool use_gold = true;
        if (keel::abs(e) > t1) {
            const f64 r1 = (x - w) * (fx - fv);
            f64 q = (x - v) * (fx - fw);
            f64 p = (x - v) * q - (x - w) * r1;
            q = 2.0 * (q - r1);
            if (q > 0.0) p = -p;
            q = keel::abs(q);
            const f64 etemp = e;
            e = d;
            if (keel::abs(p) < keel::abs(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x)) {
                d = p / q;
                const f64 u = x + d;
                if ((u - a) < t2 || (b - u) < t2) d = (m >= x ? t1 : -t1);
                use_gold = false;
            }
        }
        if (use_gold) {
            e = (x >= m ? (a - x) : (b - x));
            d = gold * e;
        }
        const f64 u = (keel::abs(d) >= t1) ? (x + d) : (x + (d >= 0.0 ? t1 : -t1));
        const f64 fu = fn(u);
        ++fcount;
        if (!is_finite(fu)) return ErrorCode::InvalidArgument;

        if (fu <= fx) {
            if (u >= x) {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if (u < x) {
                a = u;
            } else {
                b = u;
            }
            if (fu <= fw || w == x) {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if (fu <= fv || v == x || v == w) {
                v = u;
                fv = fu;
            }
        }
    }
    return ErrorCode::NotConverged;
}

Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0, MutArrayRef<f64> out_x,
                                    Allocator* scratch_alloc) {
    return nelder_mead_into(fn, x0, 1e-4, 500, out_x, scratch_alloc);
}

Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0, f64 tol, i32 max_iter,
                                    MutArrayRef<f64> out_x, Allocator* scratch_alloc) {
    if (max_iter <= 0) return ErrorCode::InvalidArgument;
    return nelder_mead_core(fn, x0, tol, tol, max_iter, Limits<i32>::kMax, true, out_x,
                            scratch_alloc);
}

Result<OptimStats> nelder_mead_into(VectorFn fn, ArrayRef<f64> x0, const NelderMeadOptions& opts,
                                    MutArrayRef<f64> out_x, Allocator* scratch_alloc) {
    return nelder_mead_core(fn, x0, opts.tol_x, opts.tol_fun, opts.max_iter, opts.max_fun_evals,
                            false, out_x, scratch_alloc);
}

Result<VectorResult> nelder_mead(VectorFn fn, ArrayRef<f64> x0, f64 tol, i32 max_iter,
                                 Allocator* alloc) {
    if (fn.empty() || x0.empty() || !(tol > 0.0) || !is_finite(tol) || max_iter <= 0) {
        return ErrorCode::InvalidArgument;
    }
    Array<f64> out_x(x0.size(), alloc);
    KEEL_TRY_ASSIGN(const OptimStats st,
                    nelder_mead_into(fn, x0, tol, max_iter, MutArrayRef<f64>(out_x), alloc));
    return VectorResult(keel::move(out_x), st.fval, st.iterations, st.func_count, st.exitflag);
}

Result<VectorResult> nelder_mead(VectorFn fn, ArrayRef<f64> x0, const NelderMeadOptions& opts,
                                 Allocator* alloc) {
    if (fn.empty() || x0.empty()) return ErrorCode::InvalidArgument;
    Array<f64> out_x(x0.size(), alloc);
    KEEL_TRY_ASSIGN(const OptimStats st,
                    nelder_mead_into(fn, x0, opts, MutArrayRef<f64>(out_x), alloc));
    return VectorResult(keel::move(out_x), st.fval, st.iterations, st.func_count, st.exitflag);
}

Result<VectorResult> bfgs(VectorFn fn, ArrayRef<f64> x0, const BfgsOptions& opts, Allocator* alloc) {
    if (fn.empty() || x0.empty() || !(opts.grad_tol > 0.0) || !is_finite(opts.grad_tol) ||
        !(opts.step_tol > 0.0) || !is_finite(opts.step_tol) || opts.max_iter <= 0 ||
        opts.max_fun_evals < 0 || !all_finite(x0)) {
        return ErrorCode::InvalidArgument;
    }

    const usize n = x0.size();
    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> x(Array<f64>::from(x0, alloc));
    Array<f64> xn(n, salloc);
    Array<f64> g(n, salloc);
    Array<f64> gn(n, salloc);
    Array<f64> p(n, salloc);
    Array<f64> s(n, salloc);
    Array<f64> y(n, salloc);
    Array<f64> Hy(n, salloc);
    Array<f64> xp(n, salloc);
    Array<f64> xm(n, salloc);
    Array<f64> H(n * n, 0.0, salloc);
    Array<f64> B(n * n, 0.0, salloc);
    Array<f64> Bs(n, salloc);
    for (usize i = 0; i < n; ++i) {
        H[i + i * n] = 1.0;
        B[i + i * n] = 1.0;
    }

    usize fcount = 0;
    f64 fx = fn(x.as_ref());
    ++fcount;
    if (!is_finite(fx)) return ErrorCode::InvalidArgument;

    KEEL_TRY(eval_bfgs_grad(fn, opts.grad, x.as_ref(), g.as_mut_ref(), xp.as_mut_ref(),
                            xm.as_mut_ref(), fcount));

    i32 iterations = 0;
    i32 exitflag = 0;

    auto set_identity = [&]() {
        for (usize j = 0; j < n; ++j) {
            for (usize i = 0; i < n; ++i) {
                H[i + j * n] = (i == j) ? 1.0 : 0.0;
                B[i + j * n] = (i == j) ? 1.0 : 0.0;
            }
        }
    };

    for (i32 iter = 1; iter <= opts.max_iter; ++iter) {
        if (linalg::amax(g.as_ref()) < opts.grad_tol) {
            exitflag = 1;
            break;
        }
        if (opts.max_fun_evals > 0 && fcount >= as<usize>(opts.max_fun_evals)) {
            exitflag = 0;
            break;
        }

        KEEL_TRY(linalg::gemv(MatRef<f64>(H.as_ref(), n, n), linalg::MatrixTranspose::NoTrans,
                              g.as_ref(), -1.0, 0.0, p.as_mut_ref()));
        KEEL_TRY_ASSIGN(f64 slope, linalg::dot(g.as_ref(), p.as_ref()));
        if (!(slope < 0.0) || !is_finite(slope)) {
            for (usize i = 0; i < n; ++i) p[i] = -g[i];
            KEEL_TRY_ASSIGN(slope, linalg::dot(g.as_ref(), p.as_ref()));
            set_identity();
        }

        f64 alpha = 1.0;
        bool ok = false;
        f64 fn_val = fx;
        for (i32 ls = 0; ls < 60; ++ls) {
            for (usize i = 0; i < n; ++i) xn[i] = x[i] + alpha * p[i];
            fn_val = fn(xn.as_ref());
            ++fcount;
            if (is_finite(fn_val) && fn_val <= fx + 1e-4 * alpha * slope) {
                ok = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!ok) {
            exitflag = (linalg::amax(g.as_ref()) <= 1e-4 * (1.0 + keel::abs(fx))) ? 1 : 0;
            break;
        }

        iterations = iter;
        for (usize i = 0; i < n; ++i) s[i] = alpha * p[i];

        KEEL_TRY(eval_bfgs_grad(fn, opts.grad, xn.as_ref(), gn.as_mut_ref(), xp.as_mut_ref(),
                                xm.as_mut_ref(), fcount));
        for (usize i = 0; i < n; ++i) y[i] = gn[i] - g[i];
        KEEL_TRY_ASSIGN(const f64 sy, linalg::dot(s.as_ref(), y.as_ref()));
        if (sy > 1e-12) {
            const f64 rho = 1.0 / sy;
            KEEL_TRY(linalg::gemv(MatRef<f64>(H.as_ref(), n, n), linalg::MatrixTranspose::NoTrans,
                                  y.as_ref(), 1.0, 0.0, Hy.as_mut_ref()));
            KEEL_TRY_ASSIGN(const f64 yHy, linalg::dot(y.as_ref(), Hy.as_ref()));
            const f64 coeff = rho * (1.0 + rho * yHy);
            for (usize j = 0; j < n; ++j) {
                for (usize i = j; i < n; ++i) {
                    const f64 upd =
                        H[i + j * n] - rho * (s[i] * Hy[j] + Hy[i] * s[j]) + coeff * s[i] * s[j];
                    H[i + j * n] = upd;
                    H[j + i * n] = upd;
                }
            }
            KEEL_TRY(linalg::gemv(MatRef<f64>(B.as_ref(), n, n), linalg::MatrixTranspose::NoTrans,
                                  s.as_ref(), 1.0, 0.0, Bs.as_mut_ref()));
            KEEL_TRY_ASSIGN(const f64 sBs, linalg::dot(s.as_ref(), Bs.as_ref()));
            if (sBs > 1e-12) {
                const f64 inv_sBs = 1.0 / sBs;
                for (usize j = 0; j < n; ++j) {
                    for (usize i = j; i < n; ++i) {
                        const f64 upd_b =
                            B[i + j * n] - Bs[i] * Bs[j] * inv_sBs + y[i] * y[j] * rho;
                        B[i + j * n] = upd_b;
                        B[j + i * n] = upd_b;
                    }
                }
            }
        }

        for (usize i = 0; i < n; ++i) {
            x[i] = xn[i];
            g[i] = gn[i];
        }
        fx = fn_val;

        if (linalg::nrm2(s.as_ref()) < opts.step_tol * (1.0 + linalg::nrm2(x.as_ref()))) {
            exitflag = 1;
            break;
        }
        if (iter == opts.max_iter) {
            exitflag = (linalg::amax(g.as_ref()) < opts.grad_tol) ? 1 : 0;
        }
    }

    VectorResult out(keel::move(x), fx, iterations, fcount, exitflag);
    out.grad = Array<f64>::from(g.as_ref(), alloc);
    out.hessian = Array<f64>::from(B.as_ref(), alloc);
    return out;
}

Result<ResidualResult> levenberg_marquardt_impl(ResidualFn fn, ArrayRef<f64> x0,
                                                ArrayRef<f64> lb, ArrayRef<f64> ub,
                                                bool has_bounds, const LmOptions& opts,
                                                Allocator* alloc) {
    if ((fn.empty() && opts.jac_fn.empty()) || x0.empty() || !(opts.res_tol >= 0.0) ||
        !is_finite(opts.res_tol) || !(opts.grad_tol >= 0.0) || !is_finite(opts.grad_tol) ||
        !(opts.step_tol >= 0.0) || !is_finite(opts.step_tol) || !(opts.lambda0 > 0.0) ||
        !is_finite(opts.lambda0) || opts.max_iter <= 0 || opts.max_tries <= 0 ||
        !all_finite(x0)) {
        return ErrorCode::InvalidArgument;
    }

    const usize n = x0.size();
    if (!lb.empty() && lb.size() != n) return ErrorCode::InvalidArgument;
    if (!ub.empty() && ub.size() != n) return ErrorCode::InvalidArgument;
    for (usize j = 0; j < n; ++j) {
        if (!lb.empty() && is_nan(lb[j])) return ErrorCode::InvalidArgument;
        if (!ub.empty() && is_nan(ub[j])) return ErrorCode::InvalidArgument;
        if (!lb.empty() && !ub.empty() && lb[j] > ub[j]) return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = get_scratch(alloc);
    Allocator* salloc = scratch.allocator();

    Array<f64> x(Array<f64>::from(x0, alloc));
    if (has_bounds) {
        for (usize j = 0; j < n; ++j) {
            if (!lb.empty() && is_finite(lb[j]) && x[j] < lb[j]) x[j] = lb[j];
            if (!ub.empty() && is_finite(ub[j]) && x[j] > ub[j]) x[j] = ub[j];
        }
    }

    Array<f64> F(alloc);
    Array<f64> J(n, salloc);
    usize fcount = 0;

    auto eval_f = [&](ArrayRef<f64> xv, Array<f64>& f_out) -> bool {
        if (!fn.empty()) return fn(xv, f_out);
        Array<f64> j_tmp(salloc);
        return opts.jac_fn(xv, f_out, j_tmp);
    };

    if (!eval_f(x.as_ref(), F)) return ErrorCode::Cancelled;
    ++fcount;
    const usize m = F.size();
    if (m == 0 || !all_finite(F.as_ref())) return ErrorCode::InvalidArgument;

    f64 nrm = linalg::nrm2(F.as_ref());
    f64 nrm2 = nrm * nrm;
    f64 lambda = opts.lambda0;
    const f64 hstep = opts.central_diff ? keel::cbrt(Limits<f64>::kEpsilon)
                                        : keel::sqrt(Limits<f64>::kEpsilon);

    J.resize(m * n);
    Array<f64> A(n * n, salloc);
    Array<f64> H(n * n, salloc);
    Array<f64> g(n, salloc);
    Array<f64> neg_g(n, salloc);
    Array<f64> neg_F(m, salloc);
    Array<f64> dx(n, salloc);
    Array<f64> xp(n, salloc);
    Array<f64> xm(n, salloc);
    Array<f64> xn(n, salloc);
    Array<f64> lbd(lb.empty() ? 0 : n, salloc);
    Array<f64> ubd(ub.empty() ? 0 : n, salloc);
    Array<f64> Fp(salloc);
    Array<f64> Fm(salloc);
    Array<f64> Fn(salloc);
    Fp.reserve(m);
    if (opts.central_diff) Fm.reserve(m);
    Fn.reserve(m);

    bool jac_current = false;
    auto eval_jac = [&]() -> Error {
        if (!opts.jac_fn.empty()) {
            Array<f64> f_cur(salloc);
            if (!opts.jac_fn(x.as_ref(), f_cur, J)) return ErrorCode::Cancelled;
            if (J.size() != m * n || !all_finite(J.as_ref())) return ErrorCode::InvalidArgument;
            jac_current = true;
            return Error::ok();
        }
        for (usize j = 0; j < n; ++j) {
            xp[j] = x[j];
            if (opts.central_diff) xm[j] = x[j];
        }
        for (usize j = 0; j < n; ++j) {
            const f64 h = hstep * keel::max(keel::abs(x[j]), 1.0);
            xp[j] = x[j] + h;
            Fp.clear();
            if (!eval_f(xp.as_ref(), Fp)) return ErrorCode::Cancelled;
            ++fcount;
            xp[j] = x[j];
            if (Fp.size() != m || !all_finite(Fp.as_ref())) return ErrorCode::InvalidArgument;

            f64* col = J.data() + j * m;
            if (opts.central_diff) {
                xm[j] = x[j] - h;
                Fm.clear();
                if (!eval_f(xm.as_ref(), Fm)) return ErrorCode::Cancelled;
                ++fcount;
                xm[j] = x[j];
                if (Fm.size() != m || !all_finite(Fm.as_ref())) return ErrorCode::InvalidArgument;
                const f64 inv_2h = 0.5 / h;
                for (usize i = 0; i < m; ++i) col[i] = (Fp[i] - Fm[i]) * inv_2h;
            } else {
                const f64 inv_h = 1.0 / h;
                for (usize i = 0; i < m; ++i) col[i] = (Fp[i] - F[i]) * inv_h;
            }
        }
        jac_current = true;
        return Error::ok();
    };

    usize iterations = 0;
    i32 exitflag = 1;

    for (usize iter = 1; iter <= as<usize>(opts.max_iter); ++iter) {
        if (opts.func_tol >= 0.0 && 0.5 * nrm2 <= opts.func_tol) {
            exitflag = 1;
            break;
        }
        if (!opts.central_diff && nrm < opts.res_tol) {
            exitflag = 1;
            break;
        }
        if (opts.central_diff && opts.res_tol > 0.0 && nrm < opts.res_tol) {
            exitflag = 1;
            break;
        }

        KEEL_TRY(eval_jac());

        KEEL_TRY(linalg::gemm(MatRef<f64>(J.as_ref(), m, n), linalg::MatrixTranspose::Trans,
                              MatRef<f64>(J.as_ref(), m, n), linalg::MatrixTranspose::NoTrans, 1.0,
                              0.0, MutMatRef<f64>(A.as_mut_ref(), n, n)));
        KEEL_TRY(linalg::gemv(MatRef<f64>(J.as_ref(), m, n), linalg::MatrixTranspose::Trans,
                              F.as_ref(), 1.0, 0.0, g.as_mut_ref()));

        if (opts.central_diff && !has_bounds &&
            linalg::amax(g.as_ref()) <= opts.grad_tol * (1.0 + nrm)) {
            exitflag = 1;
            break;
        }

        for (usize j = 0; j < n; ++j) neg_g[j] = -g[j];
        if (has_bounds) {
            for (usize j = 0; j < lbd.size(); ++j) {
                lbd[j] = is_finite(lb[j]) ? (lb[j] - x[j]) : lb[j];
            }
            for (usize j = 0; j < ubd.size(); ++j) {
                ubd[j] = is_finite(ub[j]) ? (ub[j] - x[j]) : ub[j];
            }
        }

        bool accepted = false;
        for (i32 tries = 0; tries < opts.max_tries; ++tries) {
            bool step_ok = false;
            if (!has_bounds && opts.pure_newton_first && tries == 0 && m == n) {
                for (usize i = 0; i < m; ++i) neg_F[i] = -F[i];
                if (linalg::solve(MatRef<f64>(J.as_ref(), m, n), neg_F.as_ref(), dx.as_mut_ref(),
                                  salloc)
                        .is_ok() &&
                    all_finite(dx.as_ref())) {
                    step_ok = true;
                }
            }
            if (!step_ok) {
                for (usize idx = 0; idx < n * n; ++idx) H[idx] = A[idx];
                for (usize j = 0; j < n; ++j) {
                    H[j + j * n] += lambda * keel::max(A[j + j * n], 1e-12);
                }
                if (has_bounds) {
                    const auto qp = quadprog(MatRef<f64>(H.as_ref(), n, n), g.as_ref(), {}, {}, {},
                                             {}, lbd.as_ref(), ubd.as_ref(), QpOptions{}, salloc);
                    if (!qp.is_ok() || qp->exitflag == -2 || !all_finite(qp->x.as_ref())) {
                        lambda *= 10.0;
                        continue;
                    }
                    for (usize j = 0; j < n; ++j) dx[j] = qp->x[j];
                } else {
                    const Error solve_err = linalg::solve(MatRef<f64>(H.as_ref(), n, n),
                                                          neg_g.as_ref(), dx.as_mut_ref(), salloc);
                    if (!solve_err.is_ok() || !all_finite(dx.as_ref())) {
                        lambda *= 10.0;
                        continue;
                    }
                }
            }

            for (usize j = 0; j < n; ++j) {
                f64 xnj = x[j] + dx[j];
                if (!lb.empty() && is_finite(lb[j]) && xnj < lb[j]) xnj = lb[j];
                if (!ub.empty() && is_finite(ub[j]) && xnj > ub[j]) xnj = ub[j];
                xn[j] = xnj;
                dx[j] = xnj - x[j];
            }
            Fn.clear();
            if (!eval_f(xn.as_ref(), Fn)) return ErrorCode::Cancelled;
            ++fcount;
            if (Fn.size() != m) return ErrorCode::InvalidArgument;

            if (!all_finite(Fn.as_ref())) {
                lambda *= opts.central_diff ? 5.0 : 3.0;
                continue;
            }

            const f64 nn = linalg::nrm2(Fn.as_ref());
            const f64 nn2 = nn * nn;
            if (is_finite(nn2) && nn < nrm) {
                for (usize j = 0; j < n; ++j) x[j] = xn[j];
                for (usize i = 0; i < m; ++i) F[i] = Fn[i];
                nrm = nn;
                nrm2 = nn2;
                lambda = opts.central_diff ? keel::max(lambda * 0.3, 1e-15)
                                           : keel::max(lambda * 0.4, 1e-14);
                jac_current = false;
                accepted = true;
                break;
            }
            lambda *= opts.central_diff ? 5.0 : 3.0;
        }

        iterations = iter;
        if (!accepted) {
            if (has_bounds) {
                exitflag = 1;
            } else if (opts.central_diff) {
                exitflag = (linalg::amax(g.as_ref()) <= 1e-6 * (1.0 + nrm)) ? 1 : 0;
            } else {
                exitflag = (nrm < 1e-6) ? 1 : 0;
            }
            break;
        }

        if (linalg::nrm2(dx.as_ref()) < opts.step_tol * (1.0 + linalg::nrm2(x.as_ref()))) {
            exitflag = (!opts.central_diff && !has_bounds && nrm >= 1e-6) ? 0 : 1;
            break;
        }

        if (iter == as<usize>(opts.max_iter)) {
            if (has_bounds) {
                exitflag = 1;
            } else if (opts.central_diff) {
                exitflag = (linalg::amax(g.as_ref()) <= opts.grad_tol * (1.0 + nrm)) ? 1 : 0;
            } else {
                exitflag = (nrm < 1e-6) ? 1 : 0;
            }
        }
    }

    if (!jac_current) {
        KEEL_TRY(eval_jac());
    }

    ResidualResult out(keel::move(x), keel::move(F), nrm2, iterations, fcount, exitflag);
    out.jacobian = Array<f64>::from(J.as_ref(), alloc);
    out.lambda = Multipliers(alloc);
    out.lambda.lower.assign(n, 0.0);
    out.lambda.upper.assign(n, 0.0);
    if (has_bounds) {
        KEEL_TRY(linalg::gemm(MatRef<f64>(out.jacobian.as_ref(), m, n),
                              linalg::MatrixTranspose::Trans,
                              MatRef<f64>(out.jacobian.as_ref(), m, n),
                              linalg::MatrixTranspose::NoTrans, 1.0, 0.0,
                              MutMatRef<f64>(A.as_mut_ref(), n, n)));
        KEEL_TRY(linalg::gemv(MatRef<f64>(out.jacobian.as_ref(), m, n),
                              linalg::MatrixTranspose::Trans, out.residual.as_ref(), 1.0, 0.0,
                              g.as_mut_ref()));
        for (usize j = 0; j < n; ++j) A[j + j * n] += 1e-12;
        for (usize j = 0; j < lbd.size(); ++j) {
            lbd[j] = is_finite(lb[j]) ? (lb[j] - out.x[j]) : lb[j];
        }
        for (usize j = 0; j < ubd.size(); ++j) {
            ubd[j] = is_finite(ub[j]) ? (ub[j] - out.x[j]) : ub[j];
        }
        const auto qp = quadprog(MatRef<f64>(A.as_ref(), n, n), g.as_ref(), {}, {}, {}, {},
                                 lbd.as_ref(), ubd.as_ref(), QpOptions{}, alloc);
        if (qp.is_ok()) {
            out.lambda.lower = Array<f64>::from(qp->lambda.lower.as_ref(), alloc);
            out.lambda.upper = Array<f64>::from(qp->lambda.upper.as_ref(), alloc);
        }
    }
    return out;
}

Result<ResidualResult> levenberg_marquardt(ResidualFn fn, ArrayRef<f64> x0, const LmOptions& opts,
                                           Allocator* alloc) {
    return levenberg_marquardt_impl(fn, x0, {}, {}, false, opts, alloc);
}

Result<ResidualResult> levenberg_marquardt(ResidualFn fn, ArrayRef<f64> x0, ArrayRef<f64> lb,
                                           ArrayRef<f64> ub, const LmOptions& opts,
                                           Allocator* alloc) {
    return levenberg_marquardt_impl(fn, x0, lb, ub, !lb.empty() || !ub.empty(), opts, alloc);
}

} // namespace stem::optim
