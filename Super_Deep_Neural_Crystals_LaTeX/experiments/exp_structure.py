#!/usr/bin/env python3
"""
exp_structure.py -- numerical experiments, part A (structure) for "Super Deep Neural Crystals".

Runs A1..A7 with fixed seeds, rewrites results_structure.json and SUMMARY_structure.md after EACH experiment.
Usage:  python3 exp_structure.py            (all)
        python3 exp_structure.py A1 A6      (a subset; the other entries of the json are kept)
"""
import json
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')           # small matrices: one BLAS thread is faster and gives stable timings

import numpy as np
from scipy.optimize import brentq
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crystal_core as cc          # noqa: E402
from summary_structure import write_summary   # noqa: E402

RES_PATH = os.path.join(HERE, 'results_structure.json')
SUM_PATH = os.path.join(HERE, 'SUMMARY_structure.md')
RESULTS = {}
RELU_A = 0.7                       # slope of ReLU_alpha used in A1 / A5


def _json(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save():
    with open(RES_PATH, 'w') as f:
        json.dump(RESULTS, f, indent=1, default=_json)
    write_summary(json.loads(json.dumps(RESULTS, default=_json)), SUM_PATH)


def qstats(v):
    v = np.asarray(v, float)
    return dict(min=float(v.min()), q05=float(np.quantile(v, .05)), median=float(np.median(v)),
                mean=float(v.mean()), q95=float(np.quantile(v, .95)), max=float(v.max()))


def build(arch, N, d, act, bias):
    if arch == 'level0':
        return cc.level0(N, d, act, 'concat', bias)
    if arch == 'level1':
        return cc.level1(N, d, act, bias)
    if arch == 'level2':
        return cc.level2(N, d, act, 2, 2, bias)
    if arch == 'interlink2':
        return cc.interlink2(N, d, act, bias)
    return cc.level0(N, d, act, arch, bias)          # 'sum' | 'mean' | 'attn'


def neumann_sweeps(A, B, Y, tol=1e-10, cap=200000):
    """number of sweeps of Y <- A Y + B from Y = 0 until max|Y_k - Y| <= tol."""
    Yk, k = np.zeros_like(B), 0
    while np.max(np.abs(Yk - Y)) > tol and k < cap:
        Yk = A @ Yk + B
        k += 1
        if not np.all(np.isfinite(Yk)):
            return -1
    return k


# =============================================================================== A1
def a1_scale(C, S, th0, target=0.5):
    """common weight scale such that the MEASURED ||A||_inf at the equilibrium is about `target`
       (geometric scan of the path-gain bound in steps of 12 %; the last value with ||A||_inf <= target)."""
    def probe(g, x0):
        th = cc.scale_to_gain(C, th0, g)
        x, it, ok = S.solve_fpi(th, x0=x0, tol=1e-12, maxit=3000)
        nA = float(np.linalg.norm(S.jac(x, th, wb=False)[1], np.inf)) if ok else np.inf
        return th, x, nA
    g = 0.5
    th, x, nA = probe(g, None)
    if nA > target:                                   # (attention only) go down
        for _ in range(60):
            g /= 1.12
            th, x, nA = probe(g, None)
            if nA <= target:
                return th, nA
        return None, None
    for _ in range(80):                               # go up while the measured norm stays below the target
        th2, x2, nA2 = probe(g * 1.12, x)
        if nA2 > target:
            break
        g, th, x, nA = g * 1.12, th2, x2, nA2
    return th, nA


def a1_case(arch, N, d, actname, case, seed0, h=1e-5, robust_zero=False):
    """one instance; ReLU: redraw until the equilibrium is a generic point (no pre-activation exactly 0 and no
       finite-difference perturbation changes the activity pattern).  robust_zero=True instead returns the first
       instance that HAS exactly-zero pre-activations (dead inputs) but whose pattern is stable."""
    act = cc.TANH if actname == 'tanh' else cc.relu_alpha(RELU_A)
    redraw = dict(exact_zero=0, small_margin=0, kink_crossed=0, no_scale=0, nonconv=0)
    for attempt in range(3000):
        rng = np.random.default_rng([1, seed0, attempt])
        C = build(arch, N, d, act, case == 'bias')
        th0 = C.ps.init(rng, bias_std=0.5)
        if case == 'clamp':
            k = int(rng.integers(1, N - 1))                       # 1..N-2 observed nodes (>= 2 free)
            O = sorted(rng.choice(N, size=k, replace=False).tolist())
            z = rng.normal(size=k * d)
            S = cc.System(C, O, np.tanh(z) if actname == 'tanh' else np.abs(z))
        else:
            S = cc.System(C)
        if actname != 'tanh':                                     # cheap pre-check at the nominal scale
            th = cc.scale_to_gain(C, th0, 0.5)
            x, it, ok = S.solve_fpi(th, tol=1e-12, maxit=3000)
            if ok and bool(np.any(C.preacts(S.embed(x), th) == 0)) != robust_zero:
                redraw['exact_zero'] += 1
                continue
        th, nA = a1_scale(C, S, th0)
        if th is None or not (0.3 <= nA <= 0.5):
            redraw['no_scale'] += 1
            continue
        x, it, ok = S.solve_fpi(th, tol=1e-13, maxit=20000)
        if not ok:
            redraw['nonconv'] += 1
            continue
        pre = C.preacts(S.embed(x), th)
        n_zero = int(np.sum(pre == 0))
        if actname != 'tanh' and (n_zero > 0) != robust_zero:
            redraw['exact_zero'] += 1
            continue
        if actname != 'tanh' and float(np.min(np.abs(pre[pre != 0]))) < 1e-4:     # a unit (almost) on its kink
            redraw['small_margin'] += 1
            continue
        A, B, Y = cc.output_derivative(S, th, x)
        pat = pre > 0
        cb = (lambda X, TH: int(np.sum(np.any((C.preacts(S.embed(X), TH) > 0) != pat, axis=-1)))) if actname != 'tanh' else None
        Yfd, info = cc.fd_equilibrium(S, th, x, h=h, callback=cb)
        if info['callback_sum'] > 0:                              # some perturbation crossed a kink: not generic at step h
            redraw['kink_crossed'] += 1
            continue
        break
    else:
        raise RuntimeError('no generic instance found')
    err = np.abs(Y - Yfd)
    scale = float(np.abs(Yfd).max())
    mask = np.abs(Yfd) > 1e-3 * scale
    I = np.eye(S.n)
    g = rng.normal(size=S.n)
    grad_adj = B.T @ np.linalg.solve((I - A).T, g)                # CLAIM 3: one transposed solve
    Af, Bf = cc.fd_jac_F(S, th, x)
    # the same instance with the path-gain BOUND normalised to 0.5 (what "kappa = 0.5" would mean via CLAIM 2)
    thb = cc.scale_to_gain(C, th0, 0.5)
    xb, _, okb = S.solve_fpi(thb, tol=1e-13, maxit=20000)
    Ab = S.jac(xb, thb, wb=False)[1]
    at_bound = dict(normA_inf=float(np.linalg.norm(Ab, np.inf)), rhoA=cc.rho(Ab), maxabs_x=float(np.max(np.abs(xb))), fpi_ok=bool(okb))
    # structural nilpotency: smallest k such that the zero pattern of A has no path of length k (None: there is a cycle)
    nilp, pat_A, Q = None, (A != 0).astype(float), np.eye(S.n)
    for kk in range(1, S.n + 1):
        Q = ((Q @ pat_A) > 0).astype(float)
        if not Q.any():
            nilp = kk
            break
    return dict(arch=arch, N=N, d=d, act=act.name, case=case, P=int(th.size), n_free=int(S.n), nilpotency_index=nilp, at_bound_0p5=at_bound,
                observed=S.O, fpi_iters=it, gain_bound=float(C.gain(th)),
                normA_inf=float(np.linalg.norm(A, np.inf)), rhoA=cc.rho(A),
                maxabs_Y=float(np.abs(Y).max()), max_abs_err=float(err.max()),
                rel_err=float(err.max() / scale) if scale > 0 else 0.0,
                rel_err_entrywise=float((err[mask] / np.abs(Yfd)[mask]).max()) if mask.any() else 0.0,
                resid_affine=float(np.abs(Y - (A @ Y + B)).max()),
                err_if_A_ignored=float(np.abs(B - Yfd).max()),      # negative control: Y := B
                err_if_first_order=float(np.abs(B + A @ B - Yfd).max()),   # Y := (I + A) B
                sweeps_1e10=neumann_sweeps(A, B, Y),
                adjoint_err_vs_fd=float(np.abs(grad_adj - Yfd.T @ g).max()),
                adjoint_err_vs_Y=float(np.abs(grad_adj - Y.T @ g).max()),
                errA_vs_fdF=float(np.abs(A - Af).max()), errB_vs_fdF=float(np.abs(B - Bf).max()),
                fd_resolve_max_it=info['max_it'], fd_last_increment=info['last_increment'],
                relu_margin=float(np.min(np.abs(pre[pre != 0]))) if actname != 'tanh' else None,
                n_exact_zero_preacts=n_zero if actname != 'tanh' else None,
                active_fraction=float(np.mean(x > 0)) if actname != 'tanh' else None,
                redraws=redraw, attempt=attempt)


def run_A1():
    rows, t0 = [], time.time()
    idx = 0
    for d in (4, 8):
        for arch in ('level0', 'level1', 'level2', 'interlink2', 'sum', 'mean', 'attn'):
            for actname in ('tanh', 'relu'):
                for case in ('clamp', 'bias'):
                    r = a1_case(arch, 5, d, actname, case, idx)
                    idx += 1
                    rows.append(r)
                    print('A1 %-10s d=%d %-9s %-5s P=%4d n=%2d it=%3d bound=%6.2f |A|=%.3f rho=%.3f maxY=%.2e abs=%.1e rel=%.1e redraw=%s'
                          % (arch, d, r['act'], case, r['P'], r['n_free'], r['fpi_iters'], r['gain_bound'], r['normA_inf'], r['rhoA'],
                             r['maxabs_Y'], r['max_abs_err'], r['rel_err'], list(r['redraws'].values())), flush=True)
    agg = lambda key, sel=lambda r: True: max(r[key] for r in rows if sel(r))
    RESULTS['A1'] = dict(rows=rows, target_normA=0.5, h=1e-5, relu_alpha=RELU_A,
                         worst_abs_err=agg('max_abs_err'), worst_rel_err=agg('rel_err'),
                         worst_rel_err_entrywise=agg('rel_err_entrywise'),
                         worst_abs_err_tanh=agg('max_abs_err', lambda r: r['act'] == 'tanh'),
                         worst_abs_err_relu=agg('max_abs_err', lambda r: r['act'] != 'tanh'),
                         worst_rel_err_relu=agg('rel_err', lambda r: r['act'] != 'tanh'),
                         worst_adjoint_err_vs_fd=agg('adjoint_err_vs_fd'), worst_resid_affine=agg('resid_affine'),
                         min_err_if_A_ignored=min(r['err_if_A_ignored'] for r in rows),
                         min_err_if_first_order=min(r['err_if_first_order'] for r in rows),
                         min_err_if_first_order_not_nilpotent2=min(r['err_if_first_order'] for r in rows
                                                                   if r['nilpotency_index'] is None or r['nilpotency_index'] > 2),
                         n_nilpotent=sum(1 for r in rows if r['nilpotency_index'] is not None),
                         nilpotent_cases=[[r['arch'], r['d'], r['act'], r['case'], r['nilpotency_index'], r['err_if_first_order']]
                                          for r in rows if r['nilpotency_index'] is not None],
                         worst_errA=agg('errA_vs_fdF'), worst_errB=agg('errB_vs_fdF'),
                         min_normA_inf=min(r['normA_inf'] for r in rows), max_normA_inf=agg('normA_inf'), max_rhoA=agg('rhoA'),
                         max_gain_bound=agg('gain_bound'), max_sweeps=agg('sweeps_1e10'),
                         total_redraws={k: sum(r['redraws'][k] for r in rows) for k in rows[0]['redraws']},
                         seconds=time.time() - t0)
    save()
    # side experiment: ReLU equilibria that are NOT generic in the literal sense (some pre-activations are exactly 0
    # because their whole input is dead) -- the formula must still hold as long as the pattern is stable
    rz = []
    for j, (arch, d) in enumerate((('level0', 4), ('level1', 4), ('level2', 4), ('interlink2', 4), ('level2', 8))):
        r = a1_case(arch, 5, d, 'relu', 'clamp', 500 + j, robust_zero=True)
        rz.append(r)
        print('A1 robust-zero %-10s d=%d P=%4d n=%2d exact zeros=%d |A|=%.3f abs=%.1e rel=%.1e'
              % (arch, d, r['P'], r['n_free'], r['n_exact_zero_preacts'], r['normA_inf'], r['max_abs_err'], r['rel_err']), flush=True)
    RESULTS['A1']['robust_zero_rows'] = rz
    RESULTS['A1']['robust_zero_worst_abs_err'] = max(r['max_abs_err'] for r in rz)
    RESULTS['A1']['seconds'] = time.time() - t0


# =============================================================================== A2
def a2_config(name, C, th0, S, kappas):
    """continue the equilibrium in the weight scale c and stop where ||A||_inf (at the equilibrium) = kappa."""
    sc = lambda c: C.ps.scaled(th0, c)

    def eq(c, x0):
        x, k, ok = S.solve_newton(sc(c), x0, tol=1e-13)
        assert ok, 'Newton failed in continuation'
        return x

    def nA(c, x):
        return float(np.linalg.norm(S.jac(x, sc(c), wb=False)[1], np.inf))

    c = 0.05 / C.gain(th0)
    x, _, ok = S.solve_fpi(sc(c))
    rows = []
    for kappa in kappas:
        try:
            while True:
                c2 = c * 1.02
                x2 = eq(c2, x)
                if nA(c2, x2) >= kappa:
                    break
                c, x = c2, x2
                assert c < 1e6
        except AssertionError:                        # branch lost (fold) or target never reached: stop here
            print('A2 %s: target %.2f not reached' % (name, kappa))
            break
        lo, xlo, hi = c, x, c2
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            xm = eq(mid, xlo)
            if nA(mid, xm) < kappa:
                lo, xlo = mid, xm
            else:
                hi = mid
        th = sc(hi)
        xs = eq(hi, xlo)
        A, B, Y = cc.output_derivative(S, th, xs)
        r = cc.rho(A)
        xf, itf, okf = S.solve_fpi(th, tol=1e-10)
        # error history of the sweep
        Yk, errs = np.zeros_like(B), []
        Ypart, term = np.zeros_like(B), B.copy()          # partial Neumann sums  sum_{j<k} A^j B
        neumann_gap = 0.0
        while True:
            e = float(np.max(np.abs(Yk - Y)))
            errs.append(e)
            if e <= 1e-10 or len(errs) > 200000:
                break
            Yk = A @ Yk + B
            if len(errs) <= 30:
                Ypart = Ypart + term
                term = A @ term
                neumann_gap = max(neumann_gap, float(np.max(np.abs(Yk - Ypart))))
        k = len(errs) - 1
        tail = (errs[-1] / errs[max(0, k - 20)]) ** (1.0 / min(20, k)) if k > 0 else float('nan')
        Yr, k_rand = np.random.default_rng([2, 7]).normal(size=B.shape), 0          # the same sweep from a random start
        while np.max(np.abs(Yr - Y)) > 1e-10 and k_rand < 200000:
            Yr = A @ Yr + B
            k_rand += 1
        rows.append(dict(config=name, kappa_target=kappa, scale_c=hi, gain_bound=float(C.gain(th)),
                         normA_inf=float(np.linalg.norm(A, np.inf)), normA_2=float(np.linalg.norm(A, 2)), rhoA=r,
                         maxabs_Y=float(np.abs(Y).max()), sweeps=k, sweeps_random_start=k_rand,
                         pred_log=float(np.log(1e-10) / np.log(r)),
                         pred_log_with_Y=float(np.log(1e-10 / np.abs(Y).max()) / np.log(r)),
                         pred_norm=float(np.log(1e-10 / np.abs(Y).max()) / np.log(np.linalg.norm(A, np.inf))),
                         observed_rate=float(tail), neumann_partial_sum_gap=neumann_gap,
                         forward_fpi_iters_1e10=itf, forward_fpi_ok=bool(okf),
                         forward_fpi_same_point=float(np.max(np.abs(xf - xs)))))
        print('A2 %-22s kappa=%.2f bound=%.3f rho=%.4f sweeps=%d pred=%.1f pred(Y)=%.1f rate=%.4f fwd=%d'
              % (name, kappa, rows[-1]['gain_bound'], r, k, rows[-1]['pred_log'], rows[-1]['pred_log_with_Y'], tail, itf),
              flush=True)
        c, x = lo, xlo
    return rows


def a2_unstable():
    """an equilibrium with rho(A) > 1 and 1 not in spec(A): sweep diverges, formula still exact."""
    found = False
    for seed in range(400):
        for gain in (4.0, 6.0, 9.0):
            rng = np.random.default_rng([2, seed])
            C = cc.level0(5, 4, cc.TANH)
            th = cc.scale_to_gain(C, C.ps.init(rng), gain)
            O = [int(rng.integers(5))]
            dO = 0.05 * np.tanh(rng.normal(size=4))
            S = cc.System(C, O, dO)
            x, kN, ok = S.solve_newton(th, np.zeros(S.n), tol=1e-13)  # start: clamped data, free nodes at 0
            if not ok:
                continue
            A, B, Y = cc.output_derivative(S, th, x)
            ev = np.linalg.eigvals(A)
            if 1.2 < np.max(np.abs(ev)) < 4 and np.min(np.abs(1 - ev)) > 0.1:
                found = True
                break
        if found:
            break
    assert found, 'no unstable equilibrium found'
    r = float(np.max(np.abs(ev)))
    order = np.argsort(-np.abs(ev))
    # (a) the sweep on the derivative equations
    Yk, norms = np.zeros_like(B), {}
    for k in range(1, 401):
        Yk = A @ Yk + B
        if k in (1, 5, 10, 20, 50, 100, 200, 300, 400):
            norms[k] = float(np.max(np.abs(Yk)))
    growth = (norms[400] / norms[300]) ** (1 / 100.0)
    # (b) forward FPI from a 1e-10 perturbation of x*, and from the Newton start
    xp = x + 1e-10 * rng.normal(size=S.n)
    dist = {}
    xk = xp.copy()
    for k in range(1, 5001):
        xn = S.F(xk, th)
        inc = float(np.max(np.abs(xn - xk)))
        xk = xn
        if k in (10, 20, 50, 100, 200, 500, 1000, 5000):
            dist[k] = float(np.max(np.abs(xk - x)))
    x0f, it0, ok0 = S.solve_fpi(th, tol=1e-12, maxit=5000)
    # (c) direct solve against finite differences with Newton re-solves on the same branch
    Yfd, info = cc.fd_equilibrium(S, th, x, h=1e-6, method='newton', tol=1e-14)
    err = float(np.max(np.abs(Y - Yfd)))
    out = dict(seed=seed, gain_bound=float(C.gain(th)), observed=O, newton_iters=kN, maxabs_xstar=float(np.max(np.abs(x))),
               residual=float(np.max(np.abs(x - S.F(x, th)))), rhoA=r,
               top_eigs=[[float(ev[i].real), float(ev[i].imag)] for i in order[:4]],
               dist_1_to_spectrum=float(np.min(np.abs(1 - ev))), cond_I_minus_A=float(np.linalg.cond(np.eye(S.n) - A)),
               maxabs_Y_direct=float(np.abs(Y).max()), sweep_maxabs=norms, sweep_growth_per_sweep=float(growth),
               fpi_dist_from_xstar=dist, fpi_final_increment=inc,
               fpi_final_dist=float(np.max(np.abs(xk - x))),
               fpi_from_zero_converged=bool(ok0), fpi_from_zero_iters=it0,
               fpi_from_zero_dist_to_xstar=float(np.max(np.abs(x0f - x))),
               fd_newton_max_abs_err=err, fd_newton_rel_err=err / float(np.abs(Yfd).max()),
               fd_newton_max_it=info['max_it'])
    print('A2 unstable: seed %d rho=%.3f dist1=%.3f sweep growth %.4f, |Y_400|=%.2e, FD(Newton) err %.1e (rel %.1e)'
          % (seed, r, out['dist_1_to_spectrum'], growth, norms[400], err, out['fd_newton_rel_err']), flush=True)
    return out


def run_A2():
    t0 = time.time()
    kappas = (0.3, 0.6, 0.9, 0.99)
    rows = []
    rng = np.random.default_rng([2, 100])
    C = cc.level0(5, 4, cc.TANH)
    th0 = C.ps.init(rng)
    S = cc.System(C, [1, 3], np.tanh(rng.normal(size=8)))
    rows += a2_config('tanh N=5 d=4 clamp{1,3}', C, th0, S, kappas + (1.5, 2.0))
    rng = np.random.default_rng([2, 101])
    C = cc.level0(5, 8, cc.TANH, 'concat', True)
    th0 = C.ps.init(rng, bias_std=0.5)
    rows += a2_config('tanh N=5 d=8 bias', C, th0, cc.System(C), kappas + (1.5, 2.0))
    # nonnegative weights, every row of every M_is with unit l1-norm, positive bias, ReLU_1: all units active,
    # A = c W has all row sums equal to c, hence rho(A) = ||A||_inf exactly (worst case of the bound)
    rng = np.random.default_rng([2, 102])
    C = cc.level0(5, 4, cc.relu_alpha(1.0), 'concat', True)
    th0 = np.abs(C.ps.init(rng, bias_std=0.5))
    for nme in C.ps.names('mat'):
        Mv = C.ps.get(th0, nme)
        Mv /= np.abs(Mv).sum(axis=1, keepdims=True)
    for nme in C.ps.names('bias'):
        C.ps.get(th0, nme)[...] += 0.1
    rows += a2_config('relu nonneg N=5 d=4 bias', C, th0, cc.System(C), kappas)
    RESULTS['A2'] = dict(rows=rows, unstable=a2_unstable(), seconds=time.time() - t0)


# =============================================================================== A3
def relu_fpi_batch(W, c, alpha, X0, T=1500, tol=1e-10):
    """x <- max(0, alpha (W x + c)) from all rows of X0;
       returns (status, iterations, point) with status in 'ok' (all starts reach ONE point), 'multiple'
       (converged, but not to one point), 'diverged' (overflow), 'not_converged' (bounded, no convergence in T)."""
    X = X0
    for k in range(1, T + 1):
        Xn = np.maximum(0.0, alpha * (X @ W.T + c))
        inc = np.max(np.abs(Xn - X))
        scl = 1.0 + np.max(np.abs(Xn))
        X = Xn
        if not np.isfinite(scl) or scl > 1e30:
            return 'diverged', k, None
        if inc <= tol * scl:
            return ('ok' if np.max(np.abs(X - X[0])) <= 1e-6 * scl else 'multiple'), k, X[0]
    return 'not_converged', T, None


def run_A3():
    t0 = time.time()
    out = {}
    # ---- part 1: the bounds of CLAIM 2 at random points of 500 random level-0 crystals
    rng = np.random.default_rng([3, 0])
    rec = {'tanh': [], 'relu': []}
    sv_gap = 0.0
    for t in range(500):
        N = int(rng.choice([3, 5, 8]))
        m = int(rng.choice([1, 2]))
        d = (N - 1) * m
        kind = 'tanh' if t % 2 == 0 else 'relu'
        act = cc.TANH if kind == 'tanh' else cc.relu_alpha(rng.uniform(0.2, 2.0))
        L0 = cc.Level0Dense.random(rng, N, d, act, 'concat', bias_std=1.0)
        L0.M *= np.exp(rng.uniform(np.log(0.1), np.log(3.0)))
        L0 = cc.Level0Dense(N, d, act, 'concat', L0.M, L0.b)
        x = rng.normal(size=N * d) * np.exp(rng.uniform(-2, 1))
        A = L0.system().A(x)
        bi, b2 = L0.bound_inf(), L0.bound_2()
        rec[kind].append((np.linalg.norm(A, np.inf) / bi, np.linalg.norm(A, 2) / b2, cc.rho(A) / bi, cc.rho(A) / b2))
        # structural fact: W is a row permutation of blockdiag(S_1..S_N): singular values coincide
        svW = np.sort(np.linalg.svd(L0.W, compute_uv=False))
        svS = np.sort(np.concatenate([np.linalg.svd(Sm, compute_uv=False) for Sm in L0.source_stacks()]))
        sv_gap = max(sv_gap, float(np.max(np.abs(svW - svS)) / svW[-1]))
    for kind in rec:
        a = np.array(rec[kind])
        out['bounds_' + kind] = dict(n=len(a), max_ratio_inf=float(a[:, 0].max()), mean_ratio_inf=float(a[:, 0].mean()),
                                     median_ratio_inf=float(np.median(a[:, 0])), frac_ratio_inf_equal_1=float(np.mean(a[:, 0] > 1 - 1e-12)),
                                     max_ratio_2=float(a[:, 1].max()), mean_ratio_2=float(a[:, 1].mean()),
                                     mean_rho_over_bound_inf=float(a[:, 2].mean()), max_rho_over_bound_inf=float(a[:, 2].max()),
                                     mean_rho_over_bound_2=float(a[:, 3].mean()), max_rho_over_bound_2=float(a[:, 3].max()))
    out['singular_values_W_vs_stacks_max_rel_gap'] = sv_gap
    # ---- part 1b: the "product along the deepest path" bound for the deeper crystals (expression trees)
    deep = {}
    for arch in ('level1', 'level2', 'interlink2'):
        for kind in ('tanh', 'relu'):
            rat = []
            for t in range(60):
                d = int(rng.choice([4, 8]))
                act = cc.TANH if kind == 'tanh' else cc.relu_alpha(rng.uniform(0.2, 2.0))
                C = build(arch, 5, d, act, True)
                th = C.ps.init(rng, bias_std=1.0) * np.exp(rng.uniform(np.log(0.3), np.log(1.5)))
                x = rng.normal(size=5 * d) * np.exp(rng.uniform(-2, 1))
                A = C.jac(x, th, wb=False)[1]
                rat.append(np.linalg.norm(A, np.inf) / C.gain(th))
            deep[arch + '_' + kind] = dict(n=len(rat), max_ratio_inf=float(np.max(rat)), mean_ratio_inf=float(np.mean(rat)),
                                           median_ratio_inf=float(np.median(rat)), min_ratio_inf=float(np.min(rat)))
    out['bounds_deeper'] = deep
    # ---- part 2: equality in the 2-norm statement when sigma' = L everywhere
    eq = {'linear': 0.0, 'tanh_at_0': 0.0, 'relu_all_active': 0.0}
    eq_inf = dict(eq)
    for t in range(150):
        N = int(rng.choice([3, 5, 8]))
        m = int(rng.choice([1, 2]))
        d = (N - 1) * m
        for kind in eq:
            if kind == 'linear':
                act = cc.linear(rng.uniform(0.2, 2.0))
                L0 = cc.Level0Dense.random(rng, N, d, act, 'concat', bias_std=1.0)
                x = rng.normal(size=N * d)
            elif kind == 'tanh_at_0':
                L0 = cc.Level0Dense.random(rng, N, d, cc.TANH, 'concat')
                x = np.zeros(N * d)
            else:                                   # nonnegative weights, positive state: every unit active
                L0 = cc.Level0Dense.random(rng, N, d, cc.relu_alpha(rng.uniform(0.2, 2.0)), 'concat', nonneg=True)
                x = np.abs(rng.normal(size=N * d)) + 0.1
            A = L0.system().A(x)
            eq[kind] = max(eq[kind], abs(np.linalg.norm(A, 2) / L0.bound_2() - 1))
            eq_inf[kind] = max(eq_inf[kind], abs(np.linalg.norm(A, np.inf) / L0.bound_inf() - 1))
    out['equality_2norm_max_dev'] = eq
    out['equality_infnorm_max_dev'] = eq_inf
    RESULTS['A3'] = dict(out, seconds=time.time() - t0)
    save()
    # ---- part 3: the slope rule alpha* = kappa / max ||M_is||_inf for ReLU_alpha
    rng = np.random.default_rng([3, 1])
    inst = []
    for t in range(200):
        N = int(rng.choice([3, 5, 8]))
        m = int(rng.choice([1, 2]))
        d = (N - 1) * m
        L0 = cc.Level0Dense.random(rng, N, d, cc.relu_alpha(1.0), 'concat')
        k = int(rng.integers(1, N - 1))
        O = sorted(rng.choice(N, size=k, replace=False).tolist())
        U = [s for s in range(N) if s not in O]
        sysm = L0.system(O, np.abs(rng.normal(size=k * d)))
        W, c = sysm.W, sysm.c
        nrm = L0.link_norms()
        a_star = 0.9 / np.nanmax(nrm)
        a_star_free = 0.9 / np.nanmax(nrm[np.ix_(U, U)])          # same rule, links among free nodes only
        X0 = 3.0 * rng.normal(size=(20, W.shape[0]))
        st1, it1, x1 = relu_fpi_batch(W, c, a_star, X0)
        ok1 = st1 == 'ok'
        r_lo, r_hi, r = 1.0, None, 2.0
        while r <= 4096:
            if relu_fpi_batch(W, c, r * a_star, X0)[0] == 'ok':
                r_lo, r = r, 2 * r
            else:
                r_hi = r
                break
        if r_hi is not None:
            for _ in range(12):
                mid = np.sqrt(r_lo * r_hi)
                if relu_fpi_batch(W, c, mid * a_star, X0)[0] == 'ok':
                    r_lo = mid
                else:
                    r_hi = mid
        okc, itc, xc = relu_fpi_batch(W, c, r_lo * a_star, X0, T=20000)
        mode = relu_fpi_batch(W, c, r_hi * a_star, X0, T=20000)[0] if r_hi is not None else 'never'
        rho_c, rho_unit = float('nan'), float('nan')
        if xc is not None:
            act_rows = (W @ xc + c) > 0
            rho_unit = cc.rho(act_rows[:, None] * W)              # rho of the active block for alpha = 1
            rho_c = r_lo * a_star * rho_unit
        inst.append(dict(N=N, d=d, n_obs=k, alpha_star=a_star, conv_at_alpha_star=bool(ok1), iters_at_alpha_star=it1,
                         nonzero_equilibrium=bool(x1 is not None and np.max(x1) > 0),
                         ratio_crit=r_lo, capped=r_hi is None, ratio_crit_free_rule=r_lo * a_star / a_star_free,
                         rhoA_at_crit=rho_c, rho_active_block_alpha1=rho_unit, loss_mode=mode))
    fin = [i for i in inst if not i['capped']]
    out['alpha_rule'] = dict(
        n=len(inst), kappa=0.9, n_conv_unique_at_alpha_star=int(sum(i['conv_at_alpha_star'] for i in inst)),
        n_nonzero_equilibrium=int(sum(i['nonzero_equilibrium'] for i in inst)),
        max_iters_at_alpha_star=int(max(i['iters_at_alpha_star'] for i in inst)),
        n_capped_never_lost=int(sum(i['capped'] for i in inst)), cap=4096,
        ratio_crit=qstats([i['ratio_crit'] for i in fin]),
        ratio_crit_free_rule=qstats([i['ratio_crit_free_rule'] for i in fin]),
        kappa_bound_at_crit=qstats([0.9 * i['ratio_crit'] for i in fin]),
        rhoA_at_crit=qstats([i['rhoA_at_crit'] for i in fin if np.isfinite(i['rhoA_at_crit'])]),
        n_crit_with_rhoA_above_0p95=int(sum(i['rhoA_at_crit'] >= 0.95 for i in fin)),
        n_crit_with_rhoA_below_0p5=int(sum(i['rhoA_at_crit'] < 0.5 for i in fin)), n_finite=len(fin),
        loss_modes={m: int(sum(i['loss_mode'] == m for i in inst)) for m in ('diverged', 'not_converged', 'multiple', 'never')},
        loss_modes_when_rhoA_below_0p5={m: int(sum(i['loss_mode'] == m for i in fin if i['rhoA_at_crit'] < 0.5)) for m in ('diverged', 'not_converged', 'multiple')},
        max_rho_active_block_among_capped=float(max([i['rho_active_block_alpha1'] for i in inst if i['capped']] or [0.0])),
        n_free_nodes_of_capped=sorted(set(i['N'] - i['n_obs'] for i in inst if i['capped'])),
        ratio_crit_by_N={str(N): qstats([i['ratio_crit'] for i in fin if i['N'] == N]) for N in (3, 5, 8)},
        instances=inst)
    RESULTS['A3'] = dict(out, seconds=time.time() - t0)
    a = out['alpha_rule']
    print('A3 bounds: tanh max ratio_inf %.4f mean %.3f | relu max %.6f mean %.3f | 2-norm equality dev %s'
          % (out['bounds_tanh']['max_ratio_inf'], out['bounds_tanh']['mean_ratio_inf'], out['bounds_relu']['max_ratio_inf'],
             out['bounds_relu']['mean_ratio_inf'], {k: '%.1e' % v for k, v in eq.items()}))
    print('A3 alpha rule: unique convergence %d/%d; ratio alpha_crit/alpha* median %.2f range [%.2f, %.2f], capped %d; rho(A) at crit median %.3f'
          % (a['n_conv_unique_at_alpha_star'], a['n'], a['ratio_crit']['median'], a['ratio_crit']['min'], a['ratio_crit']['max'],
             a['n_capped_never_lost'], a['rhoA_at_crit']['median']), flush=True)


# =============================================================================== A4
def rqi_notes(A, mu0=200.0, steps=5):
    """the notes' Rayleigh-quotient iteration: b <- (A - mu I)^{-1} b / ||.||,  mu <- b^T A b / b^T b."""
    n = A.shape[0]
    b, mu, mus = np.ones(n), mu0, []
    for _ in range(steps):
        try:
            with np.errstate(all='ignore'):
                y = np.linalg.solve(A - mu * np.eye(n), b)
            nrm = np.linalg.norm(y)
            if np.isfinite(nrm) and nrm > 0:
                b = y / nrm
                mu = float(b @ A @ b)
        except np.linalg.LinAlgError:
            pass                                    # exactly singular: mu is an eigenvalue already
        mus.append(mu)
    return mus


def run_A4():
    t0 = time.time()
    rng = np.random.default_rng([4, 0])
    rec = []
    for t in range(300):
        N = int(rng.choice([3, 5, 8]))
        m = int(rng.choice([1, 2]))
        d = (N - 1) * m
        L0 = cc.Level0Dense.random(rng, N, d, cc.TANH, 'concat', bias_std=0.5)
        L0 = cc.Level0Dense(N, d, cc.TANH, 'concat', L0.M * (0.9 / L0.bound_inf()), L0.b)
        sysm = L0.system()
        x, it, ok = sysm.solve_fpi(tol=1e-13)
        A = sysm.A(x)
        n = N * d
        ev = np.linalg.eigvals(A)
        lam = ev[np.argmax(np.abs(ev))]
        r = float(abs(lam))
        is_complex = bool(abs(lam.imag) > 1e-9 * r)
        ones = np.ones(n)
        rq1 = float(ones @ A @ ones / n)
        mus = rqi_notes(A, 200.0, 5)
        mus30 = rqi_notes(A, 200.0, 30)
        # power iteration from ones: Gelfand estimate, growth ratio, the notes' Rayleigh quotient of A^k 1
        b = ones / np.sqrt(n)
        logn = 0.0
        for k in range(50):
            b = A @ b
            nb = np.linalg.norm(b)
            logn += np.log(nb)
            b /= nb
        gelfand = float(np.exp(logn / 50))
        growth = float(np.linalg.norm(A @ b))
        prq = float(b @ A @ b)
        rec.append(dict(n=n, rho=r, dominant_complex=is_complex, rq_ones=rq1, mu1=mus[0], mu5=mus[4], mu30=mus30[-1],
                        mu1_minus_rq_ones=mus[0] - rq1, normA2=float(np.linalg.norm(A, 2)),
                        mu5_within_1pct_of_lam_max=bool(abs(mus[4] - lam) <= 0.01 * r),
                        mu5_modulus_within_1pct=bool(abs(abs(mus[4]) - r) <= 0.01 * r),
                        mu5_is_an_eigenvalue=bool(np.min(np.abs(ev - mus[4])) <= 1e-6 * r),
                        mu30_within_1pct_of_lam_max=bool(abs(mus30[-1] - lam) <= 0.01 * r),
                        mu30_is_an_eigenvalue=bool(np.min(np.abs(ev - mus30[-1])) <= 1e-6 * r),
                        mu5_over_rho=abs(mus[4]) / r, gelfand_over_rho=gelfand / r, growth_over_rho=growth / r,
                        power_rq_over_rho=prq / r, real_eig_exists=bool(np.any(np.abs(ev.imag) <= 1e-9 * r))))
    f = lambda key, sub=None: float(np.mean([q[key] for q in (sub or rec)]))
    real_dom = [q for q in rec if not q['dominant_complex']]
    cplx_dom = [q for q in rec if q['dominant_complex']]
    RESULTS['A4'] = dict(
        n=len(rec), kappa_bound=0.9,
        frac_dominant_complex=f('dominant_complex'),
        frac_rqi5_within_1pct=f('mu5_within_1pct_of_lam_max'),
        frac_rqi5_within_1pct_given_real_dominant=f('mu5_within_1pct_of_lam_max', real_dom),
        frac_rqi5_modulus_within_1pct=f('mu5_modulus_within_1pct'),
        frac_rqi5_is_some_eigenvalue=f('mu5_is_an_eigenvalue'),
        frac_rqi30_within_1pct=f('mu30_within_1pct_of_lam_max'),
        frac_rqi30_is_some_eigenvalue=f('mu30_is_an_eigenvalue'),
        mu5_over_rho=qstats([q['mu5_over_rho'] for q in rec]),
        abs_mu1_minus_rq_ones=qstats([abs(q['mu1_minus_rq_ones']) for q in rec]),
        abs_mu1_minus_rq_ones_over_normA2sq_div_mu0=qstats([abs(q['mu1_minus_rq_ones']) / (q['normA2'] ** 2 / 200.0) for q in rec]),
        abs_rq_ones_over_rho=qstats([abs(q['rq_ones']) / q['rho'] for q in rec]),
        gelfand_over_rho=qstats([q['gelfand_over_rho'] for q in rec]),
        gelfand_over_rho_real_dominant=qstats([q['gelfand_over_rho'] for q in real_dom]),
        gelfand_over_rho_complex_dominant=qstats([q['gelfand_over_rho'] for q in cplx_dom]),
        growth_ratio_over_rho=qstats([q['growth_over_rho'] for q in rec]),
        power_rq_over_rho=qstats([q['power_rq_over_rho'] for q in rec]),
        power_rq_over_rho_real_dominant=qstats([q['power_rq_over_rho'] for q in real_dom]),
        abs_power_rq_over_rho=qstats([abs(q['power_rq_over_rho']) for q in rec]),
        frac_abs_power_rq_within_1pct=float(np.mean([abs(abs(q['power_rq_over_rho']) - 1) <= 0.01 for q in rec])),
        frac_no_real_eigenvalue=float(np.mean([not q['real_eig_exists'] for q in rec])),
        frac_gelfand_within_1pct=float(np.mean([abs(q['gelfand_over_rho'] - 1) <= 0.01 for q in rec])),
        frac_gelfand_within_5pct=float(np.mean([abs(q['gelfand_over_rho'] - 1) <= 0.05 for q in rec])),
        frac_power_rq_within_1pct=float(np.mean([abs(q['power_rq_over_rho'] - 1) <= 0.01 for q in rec])),
        examples=rec[:8], seconds=time.time() - t0)
    a = RESULTS['A4']
    print('A4: dominant complex %.2f; RQI(5) within 1%% of lam_max: %.3f (given real dominant %.3f); RQI lands on some eigenvalue %.2f; '
          '|mu1-RQ(1)| median %.1e max %.1e; gelfand/rho median %.3f [%.3f, %.3f]'
          % (a['frac_dominant_complex'], a['frac_rqi5_within_1pct'], a['frac_rqi5_within_1pct_given_real_dominant'],
             a['frac_rqi5_is_some_eigenvalue'], a['abs_mu1_minus_rq_ones']['median'], a['abs_mu1_minus_rq_ones']['max'],
             a['gelfand_over_rho']['median'], a['gelfand_over_rho']['min'], a['gelfand_over_rho']['max']), flush=True)


# =============================================================================== A5
def run_A5():
    t0 = time.time()
    rows = []
    idx = 0
    for arch in ('level0', 'level1', 'level2', 'interlink2'):
        for actname in ('tanh', 'relu'):
            rng = np.random.default_rng([5, idx])
            idx += 1
            act = cc.TANH if actname == 'tanh' else cc.relu_alpha(RELU_A)
            C = build(arch, 5, 4, act, False)
            th = cc.scale_to_gain(C, C.ps.init(rng), 0.9)
            S = cc.System(C)
            x0 = np.zeros(S.n)
            v, A, B = S.jac(x0, th)
            Y = np.linalg.solve(np.eye(S.n) - A, B)
            # x*(theta') for 20 strongly perturbed parameter vectors (still contracting): stays 0
            dev = 0.0
            for _ in range(20):
                thp = cc.scale_to_gain(C, th + 0.3 * rng.normal(size=th.size), 0.9)
                xp, _, _ = S.solve_fpi(thp, x0=rng.normal(size=S.n), tol=1e-13)
                dev = max(dev, float(np.max(np.abs(xp))))
            # uniqueness under contraction: 50 random starts (batched)
            X, nit = cc.fpi_batch(lambda X: S.F(X, th), 3.0 * rng.normal(size=(50, S.n)), tol=1e-13)
            fin, its, allc = float(np.max(np.abs(X))), int(nit.max()), bool(np.all(nit > 0))
            # contrast WITHOUT contraction: weights rescaled such that the linearisation at 0 has spectral radius 1.5
            # (tanh: A(0) itself; ReLU: x = 0 is a kink, use the all-units-active Jacobian alpha^depth * prod(M))
            Clin = build(arch, 5, 4, cc.linear(act.L), False)
            rho_lin = cc.rho(cc.System(Clin).jac(x0, th, wb=False)[1])
            th3 = cc.scale_to_gain(C, th, 0.9 * 1.5 / rho_lin)
            X3, nit3 = cc.fpi_batch(lambda X: S.F(X, th3), rng.normal(size=(100, S.n)), tol=1e-11, maxit=3000)
            big = ~np.isfinite(X3).all(axis=1) | (np.abs(np.nan_to_num(X3)).max(axis=1) > 1e50)
            conv = (nit3 > 0) & ~big
            zero = conv & (np.abs(np.nan_to_num(X3)).max(axis=1) < 1e-6)
            periods = {}
            if (~conv & ~big).any():
                Xc, hist = X3[~conv & ~big], []
                for _ in range(17):
                    hist.append(Xc)
                    Xc = S.F(Xc, th3)
                for row in range(hist[0].shape[0]):
                    per = next((q for q in range(1, 17) if np.max(np.abs(hist[q][row] - hist[0][row])) < 1e-8), 0)
                    periods[str(per)] = periods.get(str(per), 0) + 1
            ev3 = np.linalg.eigvals(cc.System(Clin).jac(x0, th3, wb=False)[1])
            dom3 = ev3[np.argmax(np.abs(ev3))]
            pts = []
            for xs in X3[conv & ~zero]:
                if not any(np.max(np.abs(xs - q)) < 1e-6 for q in pts):
                    pts.append(xs)
            rows.append(dict(arch=arch, act=act.name, F0_maxabs=float(np.max(np.abs(S.F(x0, th)))),
                             B0_maxabs=float(np.max(np.abs(B))), A0_norm_inf=float(np.linalg.norm(A, np.inf)),
                             rhoA0=cc.rho(A), Y0_maxabs=float(np.max(np.abs(Y))),
                             xstar_maxabs_over_20_perturbed_thetas=dev,
                             final_maxabs_from_50_starts=fin, max_iters_from_50_starts=its, all_50_converged=allc,
                             nc_gain_bound=float(C.gain(th3)), nc_rho_linearised_at_0=cc.rho(cc.System(Clin).jac(x0, th3, wb=False)[1]),
                             nc_n_to_zero=int(zero.sum()), nc_n_to_nonzero=int((conv & ~zero).sum()), nc_distinct_nonzero=len(pts),
                             nc_n_diverged=int(big.sum()), nc_n_not_converged=int((~conv & ~big).sum()),
                             nc_periods_of_nonconverged=periods, nc_dominant_eig=[float(dom3.real), float(dom3.imag)]))
            print('A5 %-10s %-9s F(0)=%.0e B(0)=%.0e Y=%.0e |A0|=%.2f; 50 starts -> max|x|=%.1e (<=%d its); rho_lin(0)=1.5: to 0: %d, nonzero: %d (%d distinct), diverged: %d, no conv: %d'
                  % (arch, act.name, rows[-1]['F0_maxabs'], rows[-1]['B0_maxabs'], rows[-1]['Y0_maxabs'], rows[-1]['A0_norm_inf'],
                     fin, its, zero.sum(), (conv & ~zero).sum(), len(pts), big.sum(), (~conv & ~big).sum()), flush=True)
    # ---- Jacobian of the derivative map
    jac = []
    for label, N, d, clampO in (('N=5 d=4 tanh clamp{0,2}', 5, 4, [0, 2]), ('N=3 d=2 tanh clamp{1}', 3, 2, [1]),
                                ('N=3 d=2 tanh nothing clamped (x*=0)', 3, 2, [])):
        rng = np.random.default_rng([5, 100 + N + len(clampO)])
        C = cc.level0(N, d, cc.TANH)
        th = cc.scale_to_gain(C, C.ps.init(rng), 0.8)
        S = cc.System(C, clampO, np.tanh(rng.normal(size=len(clampO) * d)))
        x, _, _ = S.solve_fpi(th, tol=1e-14)
        A, B, Y = cc.output_derivative(S, th, x)
        n, P = S.n, th.size
        h = 1e-6
        res = dict(label=label, n=n, P=P, rhoA=cc.rho(A), maxabs_Ystar=float(np.abs(Y).max()))
        IA = np.kron(np.eye(P), A)                                   # column-major vec: vec(A Y) = (I (x) A) vec(Y)
        Phi = lambda yv: (A @ yv.reshape((n, P), order='F') + B).reshape(-1, order='F')
        for tag, Y0 in (('Ystar', Y), ('random', rng.normal(size=(n, P))), ('zero', np.zeros((n, P)))):
            y0 = Y0.reshape(-1, order='F')
            J = np.empty((n * P, n * P))
            for j in range(n * P):
                e = np.zeros(n * P)
                e[j] = h
                J[:, j] = (Phi(y0 + e) - Phi(y0 - e)) / (2 * h)
            res['fd_dPhi_dY_minus_IkronA_at_' + tag] = float(np.max(np.abs(J - IA)))
            # x-derivative of the derivative map (this is where sigma'' lives): C(Y) = d/dx [A(x) Y] + d/dx B(x)
            CA, CB = np.empty((n * P, n)), np.empty((n * P, n))
            for k in range(n):
                e = np.zeros(n)
                e[k] = h
                _, Ap, Bp = S.jac(x + e, th)
                _, Am, Bm = S.jac(x - e, th)
                CA[:, k] = ((Ap - Am) @ Y0 / (2 * h)).reshape(-1, order='F')
                CB[:, k] = ((Bp - Bm) / (2 * h)).reshape(-1, order='F')
            res['sigma2_block_dAY_dx_maxabs_at_' + tag] = float(np.max(np.abs(CA)))
            res['dB_dx_maxabs'] = float(np.max(np.abs(CB)))
            if n * P + n <= 400:
                # joint map (x, Y) -> (F(x), A(x) Y + B(x)): block lower-triangular Jacobian
                Jj = np.block([[A, np.zeros((n, n * P))], [CA + CB, J]])
                res['joint_rho_at_' + tag] = cc.rho(Jj)
        jac.append(res)
        print('A5 jac %-36s |dPhi/dY - I(x)A|: Y*=%.1e rand=%.1e zero=%.1e ; sigma\'\' block: Y*=%.2e rand=%.2e zero=%.1e ; rho(A)=%.4f joint rho(Y*)=%s'
              % (label, res['fd_dPhi_dY_minus_IkronA_at_Ystar'], res['fd_dPhi_dY_minus_IkronA_at_random'],
                 res['fd_dPhi_dY_minus_IkronA_at_zero'], res['sigma2_block_dAY_dx_maxabs_at_Ystar'],
                 res['sigma2_block_dAY_dx_maxabs_at_random'], res['sigma2_block_dAY_dx_maxabs_at_zero'], res['rhoA'],
                 ('%.4f' % res['joint_rho_at_Ystar']) if 'joint_rho_at_Ystar' in res else 'n/a'), flush=True)
    RESULTS['A5'] = dict(rows=rows, derivative_map_jacobian=jac, seconds=time.time() - t0)


# =============================================================================== A6
def run_A6():
    t0 = time.time()
    c = 0.1
    g = lambda x, m: x - np.tanh(m * x + c)
    sp_ = lambda x, m: 1.0 - np.tanh(m * x + c) ** 2            # sigma'(m x + c)

    def newton(m, x):
        for _ in range(200):
            step = g(x, m) / (1.0 - m * sp_(x, m))
            x -= step
            if abs(step) < 1e-15:
                break
        return x

    dxdm = lambda x, m: sp_(x, m) * x / (1.0 - m * sp_(x, m))
    # ---- upper branch, continued from m = 0.5 upward
    table_m = [0.5, 0.8, 1.0, 1.2, 1.3, 1.5, 2.0, 3.0, 5.0]
    upper, x = [], 0.0
    grid = np.round(np.arange(0.5, 5.0 + 1e-9, 0.001), 6)
    min_den, min_at = np.inf, None
    for m in grid:
        x = newton(m, x)
        den = 1.0 - m * sp_(x, m)
        if den < min_den:
            min_den, min_at = den, m
        if any(abs(m - tm) < 1e-9 for tm in table_m):
            hh = 1e-6
            fd = (newton(m + hh, x) - newton(m - hh, x)) / (2 * hh)
            upper.append(dict(m=float(m), x=float(x), one_minus_m_sigp=float(den), dxdm=float(dxdm(x, m)), dxdm_fd=float(fd)))
    # ---- fold of the lower branch:  x = tanh(m x + c)  and  m sigma' = 1
    fold_eq = lambda m: m * np.sqrt(1 - 1 / m) - np.arctanh(np.sqrt(1 - 1 / m)) - c
    m_f = brentq(fold_eq, 1.0 + 1e-12, 5.0, xtol=1e-15, rtol=1e-15)
    x_f = -np.sqrt(1 - 1 / m_f)
    fold = dict(m_fold=float(m_f), x_fold=float(x_f), residual=float(g(x_f, m_f)), one_minus_m_sigp=float(1 - m_f * sp_(x_f, m_f)),
                predicted_const=float(1 / (2 * m_f)))

    def branches(m):
        """all equilibria for given m (bracketing by the critical points of g)."""
        if m <= 1:
            return [brentq(g, -1, 1, args=(m,), xtol=1e-15, rtol=1e-15)]
        q = np.arccosh(np.sqrt(m))
        xa, xb = (-q - c) / m, (q - c) / m                       # local max / min of g
        roots = []
        for lo, hi in ((-1.0, xa), (xa, xb), (xb, 1.0)):
            if g(lo, m) * g(hi, m) < 0:
                roots.append(brentq(g, lo, hi, args=(m,), xtol=1e-16, rtol=1e-15))
        return roots

    lower, middle = [], []
    for delta in (1.0, 0.3, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        m = m_f + delta
        r = branches(m)
        assert len(r) == 3, (m, r)
        hh = delta * 1e-3
        for tag, i, store in (('lower', 0, lower), ('middle', 1, middle)):
            fd = (branches(m + hh)[i] - branches(m - hh)[i]) / (2 * hh)
            store.append(dict(delta=delta, m=float(m), x=float(r[i]), one_minus_m_sigp=float(1 - m * sp_(r[i], m)),
                              dxdm=float(dxdm(r[i], m)), dxdm_fd=float(fd), dxdm_times_sqrt_delta=float(dxdm(r[i], m) * np.sqrt(delta))))
    # ---- number of equilibria versus m (independent count by sign changes on a fine grid)
    xs = np.linspace(-1, 1, 400001)
    count = []
    for m in (0.5, 1.0, 1.2, m_f - 1e-2, m_f - 1e-4, m_f + 1e-4, m_f + 1e-2, 1.5, 2.0, 3.0, 5.0):
        gv = g(xs, m)
        n_sign = int(np.sum(np.sign(gv[:-1]) * np.sign(gv[1:]) < 0))
        r = branches(m)
        count.append(dict(m=float(m), n_equilibria_grid=n_sign, n_equilibria_bracket=len(r), equilibria=[float(v) for v in r],
                          stable=[bool(abs(m * sp_(v, m)) < 1) for v in r]))
    RESULTS['A6'] = dict(c=c, upper_branch=upper, upper_min_one_minus_m_sigp=float(min_den), upper_min_at_m=float(min_at),
                         fold=fold, lower_branch=lower, middle_branch=middle, count=count, seconds=time.time() - t0)
    print('A6: fold at m=%.10f x=%.10f (1-m sigma\'=%.1e); upper branch min(1-m sigma\')=%.4f at m=%.3f; lower: dx/dm*sqrt(delta) -> %.4f (pred %.4f)'
          % (m_f, x_f, fold['one_minus_m_sigp'], min_den, min_at, lower[-3]['dxdm_times_sqrt_delta'], -fold['predicted_const']), flush=True)


# =============================================================================== A7
def _median_time(fn, reps):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return float(np.median(ts))


def a7_row(agg, N, d, kappa, seed, nonneg=False):
    rng = np.random.default_rng([7, seed])
    act = cc.TANH
    L0 = cc.Level0Dense.random(rng, N, d, act, agg, bias_std=0.5, normalise=kappa / act.L, nonneg=nonneg)
    sysm = L0.system()
    x, it, ok = sysm.solve_fpi(tol=1e-10)
    A = sysm.A(x)
    n = N * d
    v = rng.normal(size=n)
    AT = np.ascontiguousarray(A.T)
    Mat = np.eye(n) - AT
    lam = np.linalg.solve(Mat, v)

    def neu(k=60):
        y = v.copy()
        for _ in range(k):
            y = AT @ y + v
        return y

    y60 = neu()
    yk, k_need = v.copy(), 0
    while np.max(np.abs(yk - lam)) > 1e-10 * np.max(np.abs(lam)) and k_need < 100000:
        yk = AT @ yk + v
        k_need += 1
    reps = 30 if n <= 300 else 12
    W_T = np.ascontiguousarray(act.L * L0.W.T)             # worst case over states: all sigma' = L
    lam_w = np.linalg.solve(np.eye(n) - W_T, v)
    yw = v.copy()
    for _ in range(60):
        yw = W_T @ yw + v
    row = dict(neumann60_rel_err_W=float(np.max(np.abs(yw - lam_w)) / np.max(np.abs(lam_w))),agg=agg, N=N, d=d, n=n, nonneg=nonneg, bound_inf=float(L0.bound_inf()),
               normW_inf=float(np.linalg.norm(act.L * L0.W, np.inf)), rhoW=cc.rho(act.L * L0.W),
               normA_inf=float(np.linalg.norm(A, np.inf)), normA_2=float(np.linalg.norm(A, 2)), rhoA=cc.rho(A),
               fwd_iters_1e10=it, fwd_ok=bool(ok),
               t_direct_ms=1e3 * _median_time(lambda: np.linalg.solve(Mat, v), reps),
               t_neumann60_ms=1e3 * _median_time(neu, reps),
               neumann60_rel_err=float(np.max(np.abs(y60 - lam)) / np.max(np.abs(lam))),
               neumann_sweeps_to_1e10=k_need, nnz_fraction=float(np.mean(L0.W != 0)))
    if agg == 'concat':
        ATs = sp.csr_matrix(AT)

        def neu_sparse():
            y = v.copy()
            for _ in range(60):
                y = ATs @ y + v
            return y
        row['t_neumann60_sparse_ms'] = 1e3 * _median_time(neu_sparse, reps)
    return row


def run_A7():
    t0 = time.time()
    rows = []
    for nonneg in (False, True):
        for N in (4, 8, 16, 32, 64, 128):
            rows.append(a7_row('mean', N, 8, 0.9, N + 1000 * nonneg, nonneg))
        for N in (3, 5, 9):
            rows.append(a7_row('concat', N, 8, 0.9, 100 + N + 1000 * nonneg, nonneg))
    for r in rows:
        print('A7 %-6s N=%3d n=%4d nonneg=%d bound=%.2f |W|=%.3f rho(W)=%.3f |A|inf=%.3f rho(A)=%.4f fwd=%3d direct=%.3fms neu60=%.3fms%s err60=%.1e (W: %.1e) need=%d'
              % (r['agg'], r['N'], r['n'], r['nonneg'], r['bound_inf'], r['normW_inf'], r['rhoW'], r['normA_inf'], r['rhoA'],
                 r['fwd_iters_1e10'], r['t_direct_ms'], r['t_neumann60_ms'],
                 (' sparse=%.3fms' % r['t_neumann60_sparse_ms']) if 't_neumann60_sparse_ms' in r else '',
                 r['neumann60_rel_err'], r['neumann60_rel_err_W'], r['neumann_sweeps_to_1e10']), flush=True)
    RESULTS['A7'] = dict(rows=rows, kappa=0.9, d=8, seconds=time.time() - t0)


def run_A0():
    """self-check: the two implementations (expression trees / closed-form level 0) agree, and the hand-coded
       Jacobians of every architecture agree with finite differences of F at a random (non-equilibrium) point."""
    t0 = time.time()
    rng = np.random.default_rng([0, 0])
    dense = {}
    for agg in ('concat', 'sum', 'mean'):
        C = cc.level0(5, 8, cc.TANH, agg, True)
        th = C.ps.init(rng)
        x = rng.normal(size=40)
        v, A, _ = C.jac(x, th, wb=False)
        L0 = cc.level0_tree_to_dense(C, th).system()
        dense[agg] = dict(F=float(np.abs(L0.F(x) - v).max()), A=float(np.abs(L0.A(x) - A).max()))
    fd = {}
    for arch in ('level0', 'level1', 'level2', 'interlink2', 'sum', 'mean', 'attn'):
        C = build(arch, 5, 4, cc.TANH, True)
        th = cc.scale_to_gain(C, C.ps.init(rng), 1.0)
        S = cc.System(C, [1, 3], rng.normal(size=8))
        x = rng.normal(size=S.n)
        v, A, B = S.jac(x, th)
        Af, Bf = cc.fd_jac_F(S, th, x)
        fd[arch] = dict(A=float(np.abs(A - Af).max()), B=float(np.abs(B - Bf).max()))
    RESULTS['A0'] = dict(tree_vs_dense=dense, jac_vs_fd=fd,
                         worst_tree_vs_dense=max(max(v.values()) for v in dense.values()),
                         worst_jac_vs_fd=max(max(v.values()) for v in fd.values()), seconds=time.time() - t0)
    print('A0 self-check: tree vs closed form %.1e; hand-coded A, B vs FD of F %.1e'
          % (RESULTS['A0']['worst_tree_vs_dense'], RESULTS['A0']['worst_jac_vs_fd']), flush=True)


# =============================================================================== main
if __name__ == '__main__':
    todo = [a for a in sys.argv[1:]] or ['A0', 'A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7']
    if sys.argv[1:] and os.path.exists(RES_PATH):
        RESULTS.update(json.load(open(RES_PATH)))
    T0 = time.time()
    RESULTS.setdefault('meta', {}).update(numpy=np.__version__, command='python3 exp_structure.py', note='fixed seeds; timings vary')
    for name in todo:
        t = time.time()
        globals()['run_' + name]()
        if len(todo) == 8:
            RESULTS['meta']['total_seconds'] = time.time() - T0
        save()
        print('== %s done in %.1f s' % (name, time.time() - t), flush=True)
    print('total %.1f s' % (time.time() - T0))
