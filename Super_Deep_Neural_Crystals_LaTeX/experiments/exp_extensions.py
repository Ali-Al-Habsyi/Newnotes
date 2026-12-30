#!/usr/bin/env python3
"""Checks for the notebook pages 21 to 39: the staircase system, crystals as one neural network, the ring,
recurrent crystals, the linear crystal under a normal distribution, and the agent that switches between crystals.

C1  The staircase system of p.21,
        x_A = sigma(M_A1 (c_B || [sigma] M_A2 (c_C || [sigma] M_A3 (c_D || [sigma] M_A4 c_E)))),
    c_K = sigma(M_KA1 sigma(M_KA2 x_K)), for every data-node, without and with the inner sigma, and a crystal in
    which one data-node has the staircase and the others the diagram of the first level: (I - A)^{-1} b against
    central differences of the solution, and the blocks of A written out by hand against the Jacobian of the tree.
C2  Which sources can interact: mixed second differences of the argument of the outer activation.
C3  The first level as one neural network, x = sigma(M_1 sigma(M_2 J x)): equality with the crystal, the share of
    the entries of the two weight matrices that is not zero, the zero diagonal blocks of A.
C4  The circular crystal: gains above 1 on single links with a product below 1; det(I - A) and rho(A) against the
    product of the Jacobians around the ring; one observed data-node.
C5  A recurrent crystal x_t = tanh(W x_t + R x_{t-1} + c): Fixed-point iteration over all times at once against
    the bound of the weighted norm; the gradient by the backward recursion against the linear system over all
    times and against central differences.
C6  The linear crystal of the regressions of every data-node on all the others, under a normal distribution:
    its solution for every split against the conditional expectation; Fixed-point iteration as Jacobi iteration.
C7  The agent of p.26 on a line of K crystals with reward L_s - L_s': value iteration against the closed form,
    the discount factor at which the agent crosses a barrier, switches that fail with a probability, and
    Q-learning with noisy losses.

Usage:  python3 exp_extensions.py      (writes results_extensions.json next to this file; about a minute)
"""
import itertools, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crystal_core as cc

RES = {}


# ----------------------------------------------------------------------------- C1, C2: the staircase
def chain(ps, k, s, depth, dims, width, act):
    """c_k = sigma(M_ks1 sigma(M_ks2 ... sigma(M_ks,depth x_k)))"""
    u = cc.Leaf(k, dims)
    for n in range(depth, 0, -1):
        u = cc.Act(act, cc._affine(ps, 'M[%d>%d,%d]' % (k, s, n), width, u, n == 1))
    return u


def staircase_tree(ps, s, N, d, dims, act, inner_sigma, depth, w, v, outer=True):
    others = [k for k in range(N) if k != s]
    cs = [chain(ps, k, s, depth, dims, w, act) for k in others]
    u = cc.Affine(ps, ps.new('M[%d,%d]' % (s, N - 1), (v, cs[-1].dim)), cs[-1])
    if inner_sigma:
        u = cc.Act(act, u)
    for i in range(N - 2, 0, -1):
        arg = cc.Concat([cs[i - 1], u])
        u = cc._affine(ps, 'M[%d,%d]' % (s, i), d if i == 1 else v, arg, i == 1)
        if (i == 1 and outer) or (i > 1 and inner_sigma):
            u = cc.Act(act, u)
    return u


def fan_tree(ps, s, N, d, dims, act, w, outer=True):
    """first level: x_s = sigma(M_s sigma(||_k M_ks x_k))"""
    e = cc.Concat([cc.Affine(ps, ps.new('F[%d>%d]' % (k, s), (w, d)), cc.Leaf(k, dims)) for k in range(N) if k != s])
    u = cc._affine(ps, 'F[%d]' % s, d, cc.Act(act, e), True)
    return cc.Act(act, u) if outer else u


def build(kind, N=5, d=4, depth=2, w=3, v=4, outer=True):
    ps, dims, act = cc.ParamSpace(), [d] * N, cc.TANH
    Fs = []
    for s in range(N):
        if kind == 'staircase without inner sigma':
            Fs.append(staircase_tree(ps, s, N, d, dims, act, False, depth, w, v, outer))
        elif kind == 'staircase with inner sigma':
            Fs.append(staircase_tree(ps, s, N, d, dims, act, True, depth, w, v, outer))
        elif kind == 'staircase at one data-node, first level at the others':
            Fs.append(staircase_tree(ps, s, N, d, dims, act, True, depth, w, v, outer) if s == 0
                      else fan_tree(ps, s, N, d, dims, act, w, outer))
        elif kind == 'first level':
            Fs.append(fan_tree(ps, s, N, d, dims, act, w, outer))
    return cc.Crystal(Fs, dims, ps, act, dict(arch=kind))


def manual_row(C, th, x, inner, depth):
    """the blocks A_{0k} of the staircase of data-node 0, written out as in the text"""
    ps, act, d = C.ps, C.act, C.dims[0]
    others = [1, 2, 3, 4]
    c, G = {}, {}
    for k in others:
        u, J = x[k * d:(k + 1) * d], np.eye(d)
        for n in range(depth, 0, -1):
            M = ps.get(th, 'M[%d>0,%d]' % (k, n))
            z = M @ u + (ps.get(th, 'b:M[%d>0,1]' % k) if n == 1 else 0.0)
            J, u = (act.df(z)[:, None] * M) @ J, act.f(z)
        c[k], G[k] = u, J
    M4 = ps.get(th, 'M[0,4]')
    z = M4 @ c[4]
    v = act.f(z) if inner else z
    blocks = {4: ((act.df(z)[:, None] * M4) if inner else M4) @ G[4]}
    for i in (3, 2, 1):
        k = others[i - 1]
        M = ps.get(th, 'M[0,%d]' % i)
        Mc, Mv = M[:, :c[k].size], M[:, c[k].size:]
        z = Mc @ c[k] + Mv @ v + (ps.get(th, 'b:M[0,1]') if i == 1 else 0.0)
        D = act.df(z) if (i == 1 or inner) else np.ones_like(z)
        blocks = dict([(kk, (D[:, None] * Mv) @ blocks[kk]) for kk in blocks] + [(k, (D[:, None] * Mc) @ G[k])])
        v = act.f(z) if (i == 1 or inner) else z
    return v, blocks


def c1_staircase():
    rows = []
    for kind in ('staircase without inner sigma', 'staircase with inner sigma',
                 'staircase at one data-node, first level at the others'):
        for seed, kappa in ((0, 0.8), (1, 0.95), (2, 1.6)):
            rng = np.random.default_rng(100 + seed)
            C = build(kind)
            th = cc.scale_to_gain(C, C.ps.init(rng), kappa)
            S = cc.System(C)
            if kappa < 1:
                x, it, ok = S.solve_fpi(th, rng.normal(size=S.n))
            else:                                  # no contraction: Newton from the point that the iteration reaches
                x0, _, _ = S.solve_fpi(th, 0.1 * rng.normal(size=S.n), maxit=2000)
                x, it, ok = S.solve_newton(th, x0)
            A, B, Y = cc.output_derivative(S, th, x)
            Yfd, _ = cc.fd_equilibrium(S, th, x, h=1e-5, method='fpi' if kappa < 1 else 'newton')
            row = dict(kind=kind, seed=seed, gain=kappa, P=int(th.size), solved=bool(ok), rhoA=cc.rho(A),
                       resid_solution=float(np.max(np.abs(S.F(x, th) - x))),
                       err_fd=float(np.max(np.abs(Y - Yfd))),
                       resid_affine=float(np.max(np.abs(Y - A @ Y - B))),
                       maxabs_Y=float(np.max(np.abs(Y))), maxabs_x=float(np.max(np.abs(x))))
            if kind.startswith('staircase w'):
                val, blocks = manual_row(C, th, x, 'with inner' in kind, 2)
                d = C.dims[0]
                err = max(float(np.max(np.abs(blocks[k] - A[:d, k * d:(k + 1) * d]))) for k in blocks)
                row['err_blocks'] = max(err, float(np.max(np.abs(A[:d, :d]))), float(np.max(np.abs(val - x[:d]))))
            rows.append(row)
    RES['C1'] = dict(rows=rows, worst_err_fd=max(r['err_fd'] for r in rows),
                     worst_resid_affine=max(r['resid_affine'] for r in rows),
                     worst_err_blocks=max(r.get('err_blocks', 0.0) for r in rows),
                     all_solved=all(r['solved'] for r in rows),
                     max_rhoA=max(r['rhoA'] for r in rows), min_maxabs_Y=min(r['maxabs_Y'] for r in rows), n=len(rows))


def mixed_difference(f, d, k, l, rng, reps=200):
    """largest |f(x+a+b) - f(x+a) - f(x+b) + f(x)| over random x and random steps a in node k, b in node l"""
    worst = 0.0
    for _ in range(reps):
        x = rng.uniform(-1, 1, size=5 * d)
        a, b = np.zeros(5 * d), np.zeros(5 * d)
        a[k * d:(k + 1) * d] = rng.uniform(-1, 1, size=d)
        b[l * d:(l + 1) * d] = rng.uniform(-1, 1, size=d)
        worst = max(worst, float(np.max(np.abs(f(x + a + b) - f(x + a) - f(x + b) + f(x)))))
    return worst


def c2_interactions():
    d, out = 4, {}
    for kind in ('first level', 'staircase without inner sigma', 'staircase with inner sigma'):
        rng = np.random.default_rng(7)
        C = build(kind, outer=False)                       # the argument of the outer activation of every tree
        th = C.ps.init(rng)
        f = lambda x: C.Fs[0].val(x, th)
        out[kind] = {'%d-%d' % (k, l): mixed_difference(f, d, k, l, rng) for k, l in itertools.combinations(range(1, 5), 2)}
    # the activation sigma_{alpha,beta}: block i of the argument becomes sigma(alpha z_i + beta mean_j z_j)
    rng = np.random.default_rng(8)
    Ms = [rng.normal(size=(3, d)) for _ in range(4)]
    Mtop = rng.normal(size=(d, 12))
    for name, (al, be) in (('beta = 0', (1.0, 0.0)), ('beta = 0.5', (1.0, 0.5)), ('alpha = 0', (0.0, 1.0))):
        def f(x, al=al, be=be):
            z = np.stack([Ms[k - 1] @ x[k * d:(k + 1) * d] for k in range(1, 5)])
            return Mtop @ np.tanh(al * z + be * z.mean(0)).reshape(-1)
        out['sigma_alpha_beta, ' + name] = {'%d-%d' % (k, l): mixed_difference(f, d, k, l, rng)
                                            for k, l in itertools.combinations(range(1, 5), 2)}
    # a second matrix and activation after the concatenation (second level with N_A = 2)
    M2 = rng.normal(size=(6, 12))
    Mtop2 = rng.normal(size=(d, 6))
    f = lambda x: Mtop2 @ np.tanh(M2 @ np.concatenate([np.tanh(Ms[k - 1] @ x[k * d:(k + 1) * d]) for k in range(1, 5)]))
    out['two matrices after the concatenation'] = {'%d-%d' % (k, l): mixed_difference(f, d, k, l, rng)
                                                   for k, l in itertools.combinations(range(1, 5), 2)}
    st = out['staircase with inner sigma']
    RES['C2'] = dict(table=out,
                     additive_max=max(max(out['first level'].values()), max(out['staircase without inner sigma'].values()),
                                      max(out['sigma_alpha_beta, beta = 0'].values()),
                                      max(st[p] for p in ('1-2', '1-3', '1-4'))),
                     staircase_inner_min=min(st[p] for p in ('2-3', '2-4', '3-4')),
                     beta_min=min(out['sigma_alpha_beta, beta = 0.5'].values()),
                     alpha0_min=min(out['sigma_alpha_beta, alpha = 0'].values()),
                     deep_min=min(out['two matrices after the concatenation'].values()))


# ----------------------------------------------------------------------------- C3: one neural network
def c3_one_network():
    N, d = 5, 8
    rng = np.random.default_rng(3)
    C = cc.level1(N, d, cc.TANH)
    m = C.meta['m']
    th = C.ps.init(rng)
    h = (N - 1) * m                                          # entries of the concatenation at one data-node
    M1 = np.zeros((N * d, N * h))
    M2 = np.zeros((N * h, N * (N - 1) * d))
    J = np.zeros((N * (N - 1) * d, N * d))
    for s in range(N):
        M1[s * d:(s + 1) * d, s * h:(s + 1) * h] = C.ps.get(th, 'M[%d]' % s)
        for j, k in enumerate([i for i in range(N) if i != s]):
            r0, c0 = s * h + j * m, (s * (N - 1) + j) * d
            M2[r0:r0 + m, c0:c0 + d] = C.ps.get(th, 'M[%d>%d]' % (k, s))
            J[c0:c0 + d, k * d:(k + 1) * d] = np.eye(d)
    X = rng.normal(size=(200, N * d))
    net = np.tanh(np.tanh(X @ (M2 @ J).T) @ M1.T)
    diff = float(np.max(np.abs(net - C.F(X, th))))
    W2 = M2 @ J
    nz = int(np.count_nonzero(M1) + np.count_nonzero(W2))
    x = rng.normal(size=N * d)
    _, A, _ = C.jac(x, th, wb=False)
    diag_blocks = max(float(np.max(np.abs(A[s * d:(s + 1) * d, s * d:(s + 1) * d]))) for s in range(N))
    RES['C3'] = dict(N=N, d=d, rows_per_branch=m, max_abs_diff=diff, parameters=int(th.size), nonzero=nz,
                     dense=int(M1.size + W2.size), share=nz / (M1.size + W2.size),
                     J_block_rows=N * (N - 1), J_block_cols=N, J_shape=list(J.shape),
                     J_ones_per_row_min=int(J.sum(1).min()), J_ones_per_row_max=int(J.sum(1).max()),
                     max_abs_diagonal_block_of_A=diag_blocks)


# ----------------------------------------------------------------------------- C4: the ring
def c4_ring():
    n, d = 6, 3
    gains = [2.5, 0.5, 0.5, 2.0, 0.4, 0.5]
    rng = np.random.default_rng(11)
    Ms = []
    for g in gains:                                          # x_k = tanh(M_k1 tanh(M_k2 x_{k-1})), gain g = |M_k1| |M_k2|
        a = np.sqrt(g) * np.eye(d)[rng.permutation(d)] * rng.choice([-1.0, 1.0], size=(d, 1))
        b = np.sqrt(g) * np.eye(d)[rng.permutation(d)] * rng.choice([-1.0, 1.0], size=(d, 1))
        Ms.append((a, b))                                    # |a|_inf |b|_inf = g, and the bound is attained near zero

    def f(k, u):
        return np.tanh(Ms[k][0] @ np.tanh(Ms[k][1] @ u))

    def jac(k, u):
        z2 = Ms[k][1] @ u
        z1 = Ms[k][0] @ np.tanh(z2)
        return ((1 - np.tanh(z1) ** 2)[:, None] * Ms[k][0]) @ ((1 - np.tanh(z2) ** 2)[:, None] * Ms[k][1])

    def F(x):                                                # x has the rows x_0 .. x_{n-1};  x_k = f_k(x_{k-1})
        return np.stack([f(k, x[k - 1]) for k in range(n)])

    sols, sweeps_all = [], []
    for start in range(20):
        x = rng.normal(size=(n, d)) * 3
        for it in range(1, 5000):
            xn = F(x)
            inc = float(np.max(np.abs(xn - x)))
            x = xn
            if inc < 1e-13:
                break
        sols.append(x.copy())
        sweeps_all.append(it)
    spread = max(float(np.max(np.abs(s - sols[0]))) for s in sols)
    x = sols[0]
    Gs = [jac(k, x[k - 1]) for k in range(n)]                # G_k = d f_k / d x_{k-1}
    A = np.zeros((n * d, n * d))
    for k in range(n):
        A[k * d:(k + 1) * d, ((k - 1) % n) * d:((k - 1) % n + 1) * d] = Gs[k]
    loop = np.eye(d)
    for k in range(n):
        loop = Gs[k] @ loop                                  # G_{n-1} ... G_0
    # a ring away from the trivial solution: constant vectors in the model equations
    cs = [0.05 * rng.normal(size=d) for _ in range(n)]
    f2 = lambda k, u: np.tanh(Ms[k][0] @ np.tanh(Ms[k][1] @ u) + cs[k])
    F2 = lambda x: np.stack([f2(k, x[k - 1]) for k in range(n)])
    ends, its = [], []
    for start in range(20):
        x = rng.normal(size=(n, d)) * 3
        x0 = x.copy()
        errs = []
        for it in range(1, 5000):
            xn = F2(x)
            inc = float(np.max(np.abs(xn - x)))
            x = xn
            if inc < 1e-13:
                break
        ends.append(x.copy())
        its.append(it)
    spread2 = max(float(np.max(np.abs(s - ends[0]))) for s in ends)
    xs = ends[0]

    def jac2(k, u):
        z2 = Ms[k][1] @ u
        z1 = Ms[k][0] @ np.tanh(z2) + cs[k]
        return ((1 - np.tanh(z1) ** 2)[:, None] * Ms[k][0]) @ ((1 - np.tanh(z2) ** 2)[:, None] * Ms[k][1])

    Gs = [jac2(k, xs[k - 1]) for k in range(n)]
    A = np.zeros((n * d, n * d))
    for k in range(n):
        A[k * d:(k + 1) * d, ((k - 1) % n) * d:((k - 1) % n + 1) * d] = Gs[k]
    loop = np.eye(d)
    for k in range(n):
        loop = Gs[k] @ loop
    # contraction of n sweeps: error after every n sweeps against the product of the gains
    q = float(np.prod(gains))
    x = rng.normal(size=(n, d)) * 3
    e0 = float(np.max(np.abs(x - xs)))
    worst_ratio = 0.0
    e_prev = e0
    for block in range(6):
        for _ in range(n):
            x = F2(x)
        e = float(np.max(np.abs(x - xs)))
        if e_prev > 1e-9:
            worst_ratio = max(worst_ratio, e / e_prev)
        e_prev = e
    # one observed data-node: the remaining system is solved exactly by n - 1 sweeps
    obs = 2
    dobs = rng.uniform(-1, 1, size=d)
    x = rng.normal(size=(n, d))
    x[obs] = dobs
    hist = []
    for sweep in range(n + 2):
        xn = F2(x)
        xn[obs] = dobs
        hist.append(float(np.max(np.abs(xn - x))))
        x = xn
    exact = dobs.copy()
    chain_err = 0.0
    for j in range(1, n):
        k = (obs + j) % n
        exact = f2(k, exact)
        chain_err = max(chain_err, float(np.max(np.abs(exact - x[k]))))
    RES['C4'] = dict(n=n, d=d, gains=gains, max_gain=max(gains), product_of_gains=q,
                     starts=20, sweeps_max=int(max(its)), spread_of_limits=max(spread, spread2),
                     rhoA=cc.rho(A), rho_loop=cc.rho(loop), rhoA_pow_n=cc.rho(A) ** n,
                     largest_norm_of_a_link=max(float(np.max(np.abs(G).sum(1))) for G in Gs),
                     det_I_minus_A=float(np.linalg.det(np.eye(n * d) - A)),
                     det_I_minus_loop=float(np.linalg.det(np.eye(d) - loop)),
                     worst_ratio_over_n_sweeps=worst_ratio,
                     observed_increments=hist, observed_sweeps_needed=int(next(i for i, v in enumerate(hist) if v == 0.0)),
                     observed_chain_err=chain_err)


# ----------------------------------------------------------------------------- C5: a recurrent crystal
def c5_recurrent():
    N, d, T = 3, 3, 6
    n = N * d
    kappa, lam, kprime = 0.6, 3.0, 0.8
    rng = np.random.default_rng(21)
    W = rng.normal(size=(n, n))
    for s in range(N):
        W[s * d:(s + 1) * d, s * d:(s + 1) * d] = 0.0        # a data-node does not read itself at the same time
    W *= kappa / np.max(np.abs(W).sum(1))
    R = rng.normal(size=(n, n))
    R *= lam / np.max(np.abs(R).sum(1))
    c = rng.normal(size=n)
    x0 = rng.uniform(-1, 1, size=n)
    target = rng.uniform(-1, 1, size=(T, n))

    def solve(W, R):
        xs, prev = [], x0
        for t in range(T):
            x = np.zeros(n)
            for _ in range(2000):
                xn = np.tanh(W @ x + R @ prev + c)
                done = np.max(np.abs(xn - x)) < 1e-15
                x = xn
                if done:
                    break
            xs.append(x)
            prev = x
        return np.array(xs)

    xs = solve(W, R)
    loss = lambda W, R: float(np.sum((solve(W, R) - target) ** 2))
    # Fixed-point iteration over all times at once, against the bound of the weighted norm
    eps = min(1.0, (kprime - kappa) / lam)
    X = rng.uniform(-1, 1, size=(T, n))
    e0 = float(np.max(np.abs(X - xs)))
    worst, worst_plain, sweeps = 0.0, 0.0, None
    for k in range(1, 400):
        prev = np.vstack([x0[None], X[:-1]])
        X = np.tanh(X @ W.T + prev @ R.T + c)
        e = float(np.max(np.abs(X - xs)))
        if e > 1e-11:
            worst = max(worst, e / (eps ** (1 - T) * kprime ** k * e0))
            worst_plain = max(worst_plain, e / (kprime ** k * e0))
        if e < 1e-13 and sweeps is None:
            sweeps = k
    # the gradient: backward recursion, the linear system over all times, central differences
    D = 1 - xs ** 2
    g = 2 * (xs - target)
    lams, nxt = [None] * T, np.zeros(n)
    for t in range(T - 1, -1, -1):
        rhs = g[t] + (D[t + 1][:, None] * R).T @ nxt if t < T - 1 else g[t]
        lams[t] = np.linalg.solve(np.eye(n) - (D[t][:, None] * W).T, rhs)
        nxt = lams[t]
    gW = sum(np.outer(D[t] * lams[t], xs[t]) for t in range(T))
    gR = sum(np.outer(D[t] * lams[t], xs[t - 1] if t else x0) for t in range(T))
    A = np.zeros((T * n, T * n))
    for t in range(T):
        A[t * n:(t + 1) * n, t * n:(t + 1) * n] = D[t][:, None] * W
        if t:
            A[t * n:(t + 1) * n, (t - 1) * n:t * n] = D[t][:, None] * R
    lam_all = np.linalg.solve(np.eye(T * n) - A.T, g.reshape(-1)).reshape(T, n)
    gW2 = sum(np.outer(D[t] * lam_all[t], xs[t]) for t in range(T))
    gR2 = sum(np.outer(D[t] * lam_all[t], xs[t - 1] if t else x0) for t in range(T))
    h, fd_err = 1e-6, 0.0
    for (M, gM, which) in ((W, gW, 'W'), (R, gR, 'R')):
        for _ in range(40):
            i, j = rng.integers(n), rng.integers(n)
            if which == 'W' and i // d == j // d:
                continue
            Mp, Mm = M.copy(), M.copy()
            Mp[i, j] += h
            Mm[i, j] -= h
            fd = (loss(Mp, R) - loss(Mm, R)) / (2 * h) if which == 'W' else (loss(W, Mp) - loss(W, Mm)) / (2 * h)
            fd_err = max(fd_err, abs(fd - gM[i, j]) / max(1.0, abs(fd)))
    RES['C5'] = dict(N=N, d=d, T=T, gain_within_a_time=kappa, gain_between_times=lam, total_gain=kappa + lam,
                     kappa_prime=kprime, epsilon=eps, bound_factor=eps ** (1 - T),
                     worst_ratio_to_bound=worst, worst_ratio_without_the_factor=worst_plain, sweeps_to_1e13=sweeps, rhoA=cc.rho(A),
                     adjoint_vs_full_system=float(max(np.max(np.abs(gW - gW2)), np.max(np.abs(gR - gR2)))),
                     adjoint_vs_differences_rel=fd_err)


# ----------------------------------------------------------------------------- C6: the linear crystal
def c6_linear_normal():
    N, d = 5, 2
    n = N * d
    rng = np.random.default_rng(31)
    out = {}
    L = rng.normal(size=(n, n))
    cases = {'random covariance': L @ L.T / n + 0.3 * np.eye(n)}
    r = -0.22
    cases['equal correlations of -0.22, one entry per data-node'] = (1 - r) * np.eye(N) + r * np.ones((N, N))
    for name, Sig in cases.items():
        dd = Sig.shape[0] // N
        mu = rng.normal(size=N * dd)
        Th = np.linalg.inv(Sig)
        Dinv = np.zeros_like(Th)
        for s in range(N):
            sl = slice(s * dd, (s + 1) * dd)
            Dinv[sl, sl] = np.linalg.inv(Th[sl, sl])
        B = np.eye(N * dd) - Dinv @ Th                       # the regressions of every data-node on all the others
        c = Dinv @ Th @ mu
        worst, rho_max, jac_div = 0.0, 0.0, 0
        for u in range(1, N):
            for U in itertools.combinations(range(N), u):
                O = [s for s in range(N) if s not in U]
                iU = np.concatenate([np.arange(s * dd, (s + 1) * dd) for s in U])
                iO = np.concatenate([np.arange(s * dd, (s + 1) * dd) for s in O])
                dO = rng.normal(size=iO.size)
                xU = np.linalg.solve(np.eye(iU.size) - B[np.ix_(iU, iU)], B[np.ix_(iU, iO)] @ dO + c[iU])
                cond = mu[iU] + Sig[np.ix_(iU, iO)] @ np.linalg.solve(Sig[np.ix_(iO, iO)], dO - mu[iO])
                worst = max(worst, float(np.max(np.abs(xU - cond))))
                rr = cc.rho(B[np.ix_(iU, iU)])
                rho_max = max(rho_max, rr)
                jac_div += rr >= 1
        out[name] = dict(max_abs_diff_to_conditional_expectation=worst, rho_B=cc.rho(B),
                         max_rho_B_UU=rho_max, splits_without_convergence=int(jac_div), splits=2 ** N - 2)
    # the mean of the squared residuals of the fitted regressions, by sampling, for the first case
    Sig = cases['random covariance']
    X = rng.multivariate_normal(np.zeros(n), Sig, size=200000)
    Th = np.linalg.inv(Sig)
    worst = 0.0
    for s in range(N):
        sl = np.arange(s * d, (s + 1) * d)
        rest = np.setdiff1d(np.arange(n), sl)
        coef, *_ = np.linalg.lstsq(X[:, rest], X[:, sl], rcond=None)
        worst = max(worst, float(np.max(np.abs(coef.T + np.linalg.solve(Th[np.ix_(sl, sl)], Th[np.ix_(sl, rest)])))))
    out['least_squares_vs_formula'] = worst
    out['samples'] = 200000
    # a crystal of conditional expectations that is not linear:  x_1 standard normal,  x_2 = x_1^2
    z = rng.normal(size=2000000)
    out['square_example'] = dict(mse_fixed_point=float(np.mean((z ** 2 - 0.0) ** 2)),
                                 mse_conditional_expectation=float(np.mean((z ** 2 - 1.0) ** 2)))
    RES['C6'] = out


# ----------------------------------------------------------------------------- C7: the agent on a line of crystals
def value_iteration(Lv, gamma, slip=0.0, tol=1e-13):
    """states 0..K-1; actions -1, 0, +1; reward L_s - L_s'; a switch fails with probability slip (the agent stays)"""
    K = len(Lv)
    V = np.zeros(K)
    for _ in range(200000):
        Q = np.full((K, 3), -np.inf)
        for s in range(K):
            for a, mv in enumerate((-1, 0, 1)):
                t = s + mv
                if 0 <= t < K:
                    Q[s, a] = (1 - slip) * (Lv[s] - Lv[t] + gamma * V[t]) + slip * gamma * V[s] if mv else gamma * V[s]
        Vn = Q.max(1)
        if np.max(np.abs(Vn - V)) < tol:
            break
        V = Vn
    return Vn, Q


def closed_form(Lv, gamma):
    """V(i) = L_i - min_j c(i, j);  c(i, i) = L_i,  c(i, j) = (1-gamma) sum_{t=1}^{m-1} gamma^(t-1) L_path + gamma^(m-1) L_j"""
    K = len(Lv)
    V, target = np.zeros(K), np.zeros(K, dtype=int)
    for i in range(K):
        best, arg = Lv[i], i
        for j in range(K):
            if j == i:
                continue
            m, step = abs(j - i), (1 if j > i else -1)
            cost = (1 - gamma) * sum(gamma ** (t - 1) * Lv[i + step * t] for t in range(1, m)) + gamma ** (m - 1) * Lv[j]
            if cost < best - 1e-15:
                best, arg = cost, j
        V[i], target[i] = Lv[i] - best, arg
    return V, target


def follow(Q, s):
    path = [s]
    for _ in range(50):
        mv = (-1, 0, 1)[int(np.argmax(Q[path[-1]]))]
        if mv == 0:
            break
        path.append(path[-1] + mv)
    return path


def c7_agent():
    Lv = np.array([0.9, 0.6, 0.7, 0.8, 0.5, 0.3, 0.4])
    K, start = len(Lv), 1
    err, targets = 0.0, {}
    for gamma in (0.0, 0.3, 0.5, 0.6, 0.65, 0.8, 0.9, 0.99):
        V, Q = value_iteration(Lv, gamma)
        Vc, tg = closed_form(Lv, gamma)
        err = max(err, float(np.max(np.abs(V - Vc))))
        path = follow(Q, start)
        assert path[-1] == tg[start], (gamma, path, tg)
        targets[str(gamma)] = dict(end=int(path[-1]) + 1, switches=len(path) - 1)

    def crosses(gamma, slip=0.0):
        _, Q = value_iteration(Lv, gamma, slip)
        return follow(Q, start)[-1] != start

    def critical(slip):
        lo, hi = 0.0, 0.999
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if crosses(mid, slip) else (mid, hi)
        return hi

    crit = {str(p): critical(p) for p in (0.0, 0.2, 0.5)}
    # the same number from the closed form: the smallest gamma with min_j c(start, j) < L_start
    lo, hi = 0.0, 0.999
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if closed_form(Lv, mid)[1][start] != start else (mid, hi)
    # the return of a path that goes to and fro: it telescopes
    rng = np.random.default_rng(41)
    tele = 0.0
    for _ in range(200):
        s, total, s0 = start, 0.0, start
        for _ in range(60):
            t = min(K - 1, max(0, s + rng.integers(-1, 2)))
            total += Lv[s] - Lv[t]
            s = t
        tele = max(tele, abs(total - (Lv[s0] - Lv[s])))
    # Q-learning with losses that are measured with noise
    gamma, runs, steps, sd = 0.9, 20, 200000, 0.05
    _, Qstar = value_iteration(Lv, gamma)
    pol_star = Qstar.argmax(1)
    agree, qerr = 0, 0.0
    for run in range(runs):
        r = np.random.default_rng(500 + run)
        Qh = np.zeros((K, 3))
        Qh[0, 0] = Qh[K - 1, 2] = -1e9
        cnt = np.zeros((K, 3))
        s = int(r.integers(K))
        starts = r.integers(K, size=steps)
        noise = r.normal(size=steps) * sd * np.sqrt(2.0)     # the difference of two measured losses
        unif = r.random(size=steps)
        acts = r.integers(0, 3, size=steps)
        for t in range(steps):
            a = int(acts[t]) if unif[t] < 0.3 else int(np.argmax(Qh[s]))
            s2 = s + a - 1
            if not 0 <= s2 < K:
                s = s if t % 25 else int(starts[t])
                continue
            rew = Lv[s] - Lv[s2] + noise[t]
            cnt[s, a] += 1
            Qh[s, a] += (rew + gamma * Qh[s2].max() - Qh[s, a]) / cnt[s, a] ** 0.7
            s = s2 if t % 25 else int(starts[t])            # a new start every 25 steps
        ok = bool(np.all(Qh.argmax(1) == pol_star))
        agree += ok
        mask = Qstar > -1e8
        qerr = max(qerr, float(np.max(np.abs(Qh[mask] - Qstar[mask]))))
    RES['C7'] = dict(losses=Lv.tolist(), K=K, start=start + 1, max_abs_err_closed_form=err, targets=targets,
                     critical_gamma=crit, critical_gamma_closed_form=hi, telescoping_max_err=tele,
                     qlearning=dict(gamma=gamma, runs=runs, steps=steps, noise_sd=sd, runs_with_optimal_policy=int(agree),
                                    max_abs_err_Q=qerr))


if __name__ == '__main__':
    for name, fn in (('C1', c1_staircase), ('C2', c2_interactions), ('C3', c3_one_network), ('C4', c4_ring),
                     ('C5', c5_recurrent), ('C6', c6_linear_normal), ('C7', c7_agent)):
        fn()
        print(name, json.dumps(RES[name])[:900])
    with open(os.path.join(HERE, 'results_extensions.json'), 'w') as fh:
        json.dump(RES, fh, indent=1)
