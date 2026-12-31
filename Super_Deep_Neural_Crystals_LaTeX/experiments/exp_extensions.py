#!/usr/bin/env python3
"""Checks for the notebook pages 21 to 39: the staircase system, crystals as one neural network, the ring,
recurrent crystals, the linear crystal under a normal distribution, and the agent that switches between crystals.

C1  The staircase system of p.21,
        x_A = sigma(M_A1 (c_B || [sigma] M_A2 (c_C || [sigma] M_A3 (c_D || [sigma] M_A4 c_E)))),
    c_K = sigma(M_KA1 sigma(M_KA2 x_K)), for every data-node, without and with the inner sigma, and a crystal in
    which one data-node has the staircase and the others the diagram of the first level: (I - A)^{-1} b against
    central differences of the solution, and the blocks of A and the columns of b that are written out by hand
    against the Jacobian of the tree. Two crystals of every kind are contractions; the third is scaled until
    Fixed-point iteration fails, and its solution is found by the method of Newton.
C2  Which sources can interact: mixed second differences of the argument of the outer activation.
C3  The first level as one neural network, x = sigma(M_1 sigma(M_2 J x)): equality with the crystal, the share of
    the entries of the two weight matrices that is not zero, the zero diagonal blocks of A.
C4  The circular crystal: gains above 1 on single links with a product below 1; det(I - A) and rho(A) against the
    product of the Jacobians around the ring; the contraction in the norm with weights; one observed data-node.
C5  A recurrent crystal x_t = tanh(W x_t + R x_{t-1} + c): Fixed-point iteration over all times at once against
    the bound of the weighted norm, from one initial point and from 401 further ones; the gradient by the backward
    recursion against the linear system over all times and against central differences; prediction k times ahead
    against the rate q^k.
C6  The linear crystal of the regressions of every data-node on all the others, under a normal distribution:
    its solution for every split against the conditional expectation; Fixed-point iteration as Jacobi iteration,
    run for every split; the example of the square; a local minimum of the loss of the splits that is not the
    crystal of the regressions.
C7  The agent of p.26 on a line of K crystals with reward L_s - L_s': value iteration against the closed form,
    the discount factor at which the agent crosses a barrier, switches that fail with a probability, and
    Q-learning with noisy losses.
C8  A convolutional crystal: the norm of a convolution against the sum of the absolute values of its kernel, and
    (I - A)^{-1} b dphi/dw against central differences of the solution with respect to the kernels.
C9  The activation sigma_{alpha,beta}: the matrix Gamma, its norm, and the matrices that commute with all
    permutations of the parts. Universal approximation: the smallest error of an additive tree against
    sigma(x_B x_C) at the four corners, and a tree with addition, with and without a vector of thresholds.

Usage:  python3 exp_extensions.py      (writes results_extensions.json next to this file; about half a minute)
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
    """the blocks A_{0k} of the staircase of data-node 0, and the columns of b for the entries of the first matrix
    of the chain from data-node 2 (M_CA1 in the text), written out as in the text"""
    ps, act, d = C.ps, C.act, C.dims[0]
    others = [1, 2, 3, 4]
    c, G, first = {}, {}, {}
    for k in others:
        u, J = x[k * d:(k + 1) * d], np.eye(d)
        for n in range(depth, 0, -1):
            M = ps.get(th, 'M[%d>0,%d]' % (k, n))
            z = M @ u + (ps.get(th, 'b:M[%d>0,1]' % k) if n == 1 else 0.0)
            if n == 1:
                first[k] = (act.df(z), u)                    # sigma' of the first matrix, and the vector that it meets
            J, u = (act.df(z)[:, None] * M) @ J, act.f(z)
        c[k], G[k] = u, J
    M4 = ps.get(th, 'M[0,4]')
    z = M4 @ c[4]
    v = act.f(z) if inner else z
    blocks = {4: ((act.df(z)[:, None] * M4) if inner else M4) @ G[4]}
    steps = {}
    for i in (3, 2, 1):
        k = others[i - 1]
        M = ps.get(th, 'M[0,%d]' % i)
        Mc, Mv = M[:, :c[k].size], M[:, c[k].size:]
        z = Mc @ c[k] + Mv @ v + (ps.get(th, 'b:M[0,1]') if i == 1 else 0.0)
        D = act.df(z) if (i == 1 or inner) else np.ones_like(z)
        steps[i] = (D, Mc, Mv)
        blocks = dict([(kk, (D[:, None] * Mv) @ blocks[kk]) for kk in blocks] + [(k, (D[:, None] * Mc) @ G[k])])
        v = act.f(z) if (i == 1 or inner) else z
    # the column of b for the entry (i, j) of M_CA1:  D_1 M_A1^v D_2 M_A2^c sigma'(.) e_i e_j^T sigma(M_CA2 ... x_C)
    (D1, _, Mv1), (D2, Mc2, _) = steps[1], steps[2]
    s1, u1 = first[2]
    bcol = np.einsum('ai,i,j->aij', (D1[:, None] * Mv1) @ (D2[:, None] * Mc2), s1, u1).reshape(d, -1)
    return v, blocks, bcol


def c1_staircase():
    rows = []
    # the third crystal of every kind: small parameter vectors and a bound of the gain at which the system is no
    # contraction at its solution, so that Fixed-point iteration does not find it
    big = {'staircase without inner sigma': 1024.0, 'staircase with inner sigma': 1024.0,
           'staircase at one data-node, first level at the others': 256.0}
    for kind in ('staircase without inner sigma', 'staircase with inner sigma',
                 'staircase at one data-node, first level at the others'):
        for seed, kappa, bias_std in ((0, 0.8, 0.5), (1, 0.95, 0.5), (2, big[kind], 0.02)):
            rng = np.random.default_rng(100 + seed)
            C = build(kind)
            th = cc.scale_to_gain(C, C.ps.init(rng, bias_std=bias_std), kappa)
            S = cc.System(C)
            if kappa < 1:
                x, it, ok = S.solve_fpi(th, rng.normal(size=S.n))
                fpi_ok, newton_steps = bool(ok), 0
            else:                                  # Fixed-point iteration first, then Newton from the point that it reaches
                x0, _, fpi_ok = S.solve_fpi(th, 0.1 * rng.normal(size=S.n), maxit=3000)
                x, newton_steps, ok = S.solve_newton(th, x0)
            A, B, Y = cc.output_derivative(S, th, x)
            Yfd, _ = cc.fd_equilibrium(S, th, x, h=1e-5, method='fpi' if kappa < 1 else 'newton')
            row = dict(kind=kind, seed=seed, gain=kappa, bias_std=bias_std, P=int(th.size), solved=bool(ok),
                       fpi_converged=bool(fpi_ok), newton_steps=int(newton_steps), rhoA=cc.rho(A),
                       normA=float(np.max(np.abs(A).sum(1))),
                       resid_solution=float(np.max(np.abs(S.F(x, th) - x))),
                       err_fd=float(np.max(np.abs(Y - Yfd))),
                       err_if_A_ignored=float(np.max(np.abs(B - Yfd))),
                       resid_affine=float(np.max(np.abs(Y - A @ Y - B))),
                       maxabs_Y=float(np.max(np.abs(Y))), maxabs_x=float(np.max(np.abs(x))))
            # data-node 0 has the staircase in all three kinds
            val, blocks, bcol = manual_row(C, th, x, kind != 'staircase without inner sigma', 2)
            d = C.dims[0]
            err = max(float(np.max(np.abs(blocks[k] - A[:d, k * d:(k + 1) * d]))) for k in blocks)
            row['err_blocks'] = max(err, float(np.max(np.abs(A[:d, :d]))), float(np.max(np.abs(val - x[:d]))))
            row['err_b_columns'] = float(np.max(np.abs(bcol - B[:d, C.ps.sl('M[2>0,1]')])))
            rows.append(row)
    small = [r for r in rows if r['gain'] < 1]
    large = [r for r in rows if r['gain'] > 1]
    RES['C1'] = dict(rows=rows, worst_err_fd=max(r['err_fd'] for r in rows),
                     worst_resid_affine=max(r['resid_affine'] for r in rows),
                     worst_err_blocks=max(r['err_blocks'] for r in rows),
                     worst_err_b_columns=max(r['err_b_columns'] for r in rows),
                     all_solved=all(r['solved'] for r in rows),
                     contractions=len(small), max_rhoA_of_the_contractions=max(r['rhoA'] for r in small),
                     all_contractions_by_fpi=all(r['fpi_converged'] for r in small),
                     others=len(large), min_rhoA_of_the_others=min(r['rhoA'] for r in large),
                     max_rhoA_of_the_others=max(r['rhoA'] for r in large),
                     fpi_converged_for_the_others=int(sum(r['fpi_converged'] for r in large)),
                     max_newton_steps=max(r['newton_steps'] for r in large),
                     min_err_if_A_ignored=min(r['err_if_A_ignored'] for r in rows),
                     min_maxabs_Y=min(r['maxabs_Y'] for r in rows), n=len(rows))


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
    # contraction of n sweeps: error after every n sweeps against the product of the gains, in the norm ||.||_inf
    # and in the norm max_k ||x_k||_inf / zeta_k with the weights zeta_k = zeta_{k-1} gamma_k q^(-1/n), zeta_0 = 1,
    # in which every single sweep contracts with the factor q^(1/n)
    q = float(np.prod(gains))
    kap = q ** (1.0 / n)
    zeta = np.ones(n)
    for k in range(1, n):
        zeta[k] = zeta[k - 1] * gains[k] / kap
    closing = gains[0] * zeta[n - 1] / (kap * zeta[0])       # = 1: the weights close around the ring
    wnorm = lambda v: float(np.max(np.max(np.abs(v), axis=1) / zeta))
    x = rng.normal(size=(n, d)) * 3
    e0 = float(np.max(np.abs(x - xs)))
    worst_ratio, worst_ratio_w, worst_step_w = 0.0, 0.0, 0.0
    e_prev, w_prev = e0, wnorm(x - xs)
    for block in range(6):
        w_block = w_prev
        for _ in range(n):
            x = F2(x)
            w = wnorm(x - xs)
            if w_prev > 1e-9:
                worst_step_w = max(worst_step_w, w / w_prev)
            w_prev = w
        e = float(np.max(np.abs(x - xs)))
        if e_prev > 1e-9:
            worst_ratio = max(worst_ratio, e / e_prev)
        if w_block > 1e-9:
            worst_ratio_w = max(worst_ratio_w, w_prev / w_block)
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
                     largest_norm_of_a_matrix=max(float(np.max(np.abs(M).sum(1))) for pair in Ms for M in pair),
                     largest_norm_of_the_derivative_of_a_link=max(float(np.max(np.abs(G).sum(1))) for G in Gs),
                     norm_of_A=float(np.max(np.abs(A).sum(1))),
                     kappa_of_the_weights=kap, weights=zeta.tolist(), weights_close=closing,
                     worst_ratio_of_one_sweep_weighted=worst_step_w, worst_ratio_over_n_sweeps_weighted=worst_ratio_w,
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
    # Fixed-point iteration over all times at once, against the bound of the weighted norm; the weights are those
    # of the stages, epsilon^(-t), with epsilon = min(1, (kappa' - kappa) / chi) and chi = kappa + lambda, the gain
    # of a tree with respect to all of its variables
    eps = min(1.0, (kprime - kappa) / (kappa + lam))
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
    # Fixed-point iteration over all times from further initial points, drawn by a generator of their own: uniform
    # in the cube, close to the solution, and close to it along the signs of the row of A with the largest sum of
    # absolute values, for which the first step increases the error by the factor ||A||_inf
    rng2 = np.random.default_rng(22)
    normA = float(np.max(np.abs(A).sum(1)))
    row = int(np.argmax(np.abs(A).sum(1)))
    starts = [rng2.uniform(-1, 1, size=(T, n)) for _ in range(200)]
    starts += [xs + 1e-3 * rng2.choice([-1.0, 1.0], size=(T, n)) for _ in range(200)]
    starts += [xs + 1e-6 * np.where(A[row] >= 0, 1.0, -1.0).reshape(T, n)]
    further_bound, further_plain = 0.0, 0.0
    for Xi in starts:
        e0i = float(np.max(np.abs(Xi - xs)))
        for k in range(1, 400):
            prev = np.vstack([x0[None], Xi[:-1]])
            Xi = np.tanh(Xi @ W.T + prev @ R.T + c)
            e = float(np.max(np.abs(Xi - xs)))
            if e < 1e-11:
                break
            further_bound = max(further_bound, e / (eps ** (1 - T) * kprime ** k * e0i))
            further_plain = max(further_plain, e / (kprime ** k * e0i))
    # prediction k times ahead: with the gain lam2 from one time to the next the map Phi from x_{t-1} to the solution
    # x_t has the Lipschitz constant q = lam2 / (1 - kappa)
    lam2 = 0.3
    R2 = R * (lam2 / lam)
    qq = lam2 / (1 - kappa)

    def Phi(z):
        x = np.zeros(n)
        for _ in range(5000):
            xn = np.tanh(W @ x + R2 @ z + c)
            done = np.max(np.abs(xn - x)) < 1e-15
            x = xn
            if done:
                break
        return x

    xinf = rng.uniform(-1, 1, size=n)
    for _ in range(400):
        xinf = Phi(xinf)
    ahead_worst, ahead_step, ahead_pair = 0.0, 0.0, 0.0
    for start in range(20):
        z, z2 = rng.uniform(-1, 1, size=n), rng.uniform(-1, 1, size=n)
        e_start = e_prev = float(np.max(np.abs(z - xinf)))
        for k in range(1, 41):
            zn, z2n = Phi(z), Phi(z2)
            if np.max(np.abs(z - z2)) > 1e-9:                 # two present states: their predictions approach each other
                ahead_pair = max(ahead_pair, float(np.max(np.abs(zn - z2n)) / np.max(np.abs(z - z2))))
            z, z2 = zn, z2n
            e = float(np.max(np.abs(z - xinf)))
            if e_prev > 1e-9:
                ahead_step = max(ahead_step, e / e_prev)
                ahead_worst = max(ahead_worst, e / (qq ** k * e_start))
            e_prev = e
    RES['C5'] = dict(N=N, d=d, T=T, gain_within_a_time=kappa, gain_between_times=lam, total_gain=kappa + lam,
                     ahead=dict(gain_between_times=lam2, q=qq, resid_of_the_limit=float(np.max(np.abs(Phi(xinf) - xinf))),
                                worst_ratio_to_q_power_k=ahead_worst, worst_ratio_of_one_step=ahead_step,
                                worst_ratio_of_two_states=ahead_pair, starts=20),
                     kappa_prime=kprime, epsilon=eps, bound_factor=eps ** (1 - T),
                     worst_ratio_to_bound=worst, worst_ratio_without_the_factor=worst_plain, sweeps_to_1e13=sweeps, rhoA=cc.rho(A),
                     norm_of_A=normA, further_starts=len(starts), worst_ratio_to_bound_further=further_bound,
                     worst_ratio_without_the_factor_further=further_plain,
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
        ran = dict(converged=0, diverged=0, undecided=0, agree_with_rho=0)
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
                # Fixed-point iteration of the split itself, from zero
                xi, state = np.zeros(iU.size), 'undecided'
                e_first = max(1.0, float(np.max(np.abs(xi - xU))))
                for _ in range(100000):
                    xi = B[np.ix_(iU, iU)] @ xi + B[np.ix_(iU, iO)] @ dO + c[iU]
                    e = float(np.max(np.abs(xi - xU)))
                    if e < 1e-10 * e_first:
                        state = 'converged'
                        break
                    if e > 1e8 * e_first:
                        state = 'diverged'
                        break
                ran[state] += 1
                ran['agree_with_rho'] += (state == 'converged' and rr < 1) or (state == 'diverged' and rr >= 1)
        out[name] = dict(max_abs_diff_to_conditional_expectation=worst, rho_B=cc.rho(B),
                         max_rho_B_UU=rho_max, splits_without_convergence=int(jac_div), splits=2 ** N - 2,
                         iteration=dict((k, int(v)) for k, v in ran.items()))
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
    # a crystal of conditional expectations that is not linear: d_1 standard normal, d_2 = d_1^2, and a third
    # data-node that is independent of both. E[d_1 | d_2, d_3] = 0 and E[d_2 | d_1, d_3] = d_1^2, so that the crystal
    # is x_1 = 0, x_2 = x_1^2; with the third data-node observed its Fixed-point iteration ends at (0, 0)
    x1, x2 = 0.7, -0.3
    for _ in range(3):
        x1, x2 = 0.0, x1 ** 2
    z = rng.normal(size=2000000)
    out['square_example'] = dict(fixed_point=[x1, x2], conditional_expectation=[0.0, 1.0], sample=int(z.size),
                                 sample_mean_of_d2=float(np.mean(z ** 2)),
                                 mse_fixed_point=float(np.mean((z ** 2 - x2) ** 2)),
                                 mse_conditional_expectation=float(np.mean((z ** 2 - 1.0) ** 2)))
    out['local_minimum'] = c6_local_minimum()
    RES['C6'] = out


def c6_local_minimum():
    """Three data-nodes with one entry each, mean zero, all six splits with equal probabilities. The loss of the
    splits, as a function of the six coefficients of a linear crystal x_s = sum_k B_sk x_k, has the crystal of the
    regressions as its global minimum and has other local minima; one of them is found by the method of Newton."""
    Sig = np.array([[1.0, 0.2314, 0.3653], [0.2314, 1.0, 0.7769], [0.3653, 0.7769, 1.0]])
    N = 3
    mask = ~np.eye(N, dtype=bool)
    splits = [list(U) for u in range(1, N) for U in itertools.combinations(range(N), u)]

    def Q(v):
        B = np.zeros((N, N))
        B[mask] = v
        tot = 0.0
        for U in splits:
            O = [i for i in range(N) if i not in U]
            P = np.linalg.solve(np.eye(len(U)) - B[np.ix_(U, U)], B[np.ix_(U, O)])
            tot += np.trace(P @ Sig[np.ix_(O, O)] @ P.T - 2 * P @ Sig[np.ix_(O, U)] + Sig[np.ix_(U, U)])
        return tot / len(splits)

    def grad(v, h=1e-6):
        g = np.zeros_like(v)
        for i in range(v.size):
            e = np.zeros_like(v)
            e[i] = h
            g[i] = (Q(v + e) - Q(v - e)) / (2 * h)
        return g

    def hess(v, h=1e-4):
        H = np.zeros((v.size, v.size))
        for i in range(v.size):
            e = np.zeros_like(v)
            e[i] = h
            H[:, i] = (grad(v + e) - grad(v - e)) / (2 * h)
        return (H + H.T) / 2

    Th = np.linalg.inv(Sig)
    Breg = np.eye(N) - np.diag(1 / np.diag(Th)) @ Th
    v = np.array([[0.0, 1.85, 1.831], [2.087, 0.0, 2.014], [2.173, 2.12, 0.0]])[mask]
    for it in range(1, 60):
        step = np.linalg.solve(hess(v), grad(v))
        v = v - step
        if np.max(np.abs(step)) < 1e-10:
            break
    B = np.zeros((N, N))
    B[mask] = v
    ev = np.linalg.eigvalsh(hess(v))
    evr = np.linalg.eigvalsh(hess(Breg[mask]))
    return dict(covariance=Sig.tolist(), splits=len(splits), newton_steps=it, B=B.tolist(),
                Q=float(Q(v)), norm_of_the_gradient=float(np.linalg.norm(grad(v))),
                smallest_eigenvalue_of_the_hessian=float(ev.min()), largest_eigenvalue_of_the_hessian=float(ev.max()),
                smallest_entry=float(np.min(np.abs(v))), rho_B=cc.rho(B),
                min_rho_B_UU_two_free=min(cc.rho(B[np.ix_(U, U)]) for U in splits if len(U) == 2),
                Q_of_the_regressions=float(Q(Breg[mask])),
                norm_of_the_gradient_at_the_regressions=float(np.linalg.norm(grad(Breg[mask]))),
                smallest_eigenvalue_of_the_hessian_at_the_regressions=float(evr.min()),
                largest_entry_of_the_regressions=float(np.max(np.abs(Breg))))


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
        # two measured losses at every step, each with a uniform noise of the standard deviation sd (bounded)
        noise = (r.random(size=steps) - r.random(size=steps)) * 2 * np.sqrt(3.0) * sd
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
            Qh[s, a] += (rew + gamma * Qh[s2].max() - Qh[s, a]) / (1.0 + cnt[s, a]) ** 0.7     # steps below 1
            s = s2 if t % 25 else int(starts[t])            # a new start every 25 steps
        ok = bool(np.all(Qh.argmax(1) == pol_star))
        agree += ok
        mask = Qstar > -1e8
        qerr = max(qerr, float(np.max(np.abs(Qh[mask] - Qstar[mask]))))
    RES['C7'] = dict(losses=Lv.tolist(), K=K, start=start + 1, max_abs_err_closed_form=err, targets=targets,
                     critical_gamma=crit, critical_gamma_closed_form=hi, telescoping_max_err=tele,
                     qlearning=dict(gamma=gamma, runs=runs, steps=steps, noise_sd=sd, noise='uniform',
                                    runs_with_optimal_policy=int(agree), max_abs_err_Q=qerr))


# ----------------------------------------------------------------------------- C8: a convolutional crystal
def c8_convolution():
    """two data-nodes, each an array with 2 channels and 7 positions; x_1 = tanh(M(w_1) x_2 + c_1),
    x_2 = tanh(M(w_2) x_1 + c_2), where M(w) is the convolution with the kernel w over the shifts -1, 0, 1"""
    rng = np.random.default_rng(61)
    ch, npos, shifts, kappa = 2, 7, (-1, 0, 1), 0.8
    m = ch * npos

    def fill(w):
        """the convolution as a matrix, and for every entry of the kernel the entries of the matrix that it fills"""
        M, where = np.zeros((m, m)), {}
        for o in range(ch):
            for c in range(ch):
                for ri, r in enumerate(shifts):
                    where[(o, c, ri)] = [(o * npos + q, c * npos + q + r) for q in range(npos) if 0 <= q + r < npos]
                    for (a, b) in where[(o, c, ri)]:
                        M[a, b] = w[o, c, ri]
        return M, where

    ws, norm_ratio = [], 0.0
    for _ in range(2):
        w = rng.normal(size=(ch, ch, len(shifts)))
        w *= kappa / np.max(np.abs(w).sum(axis=(1, 2)))       # the sum of |w_{o,.,.}| is at most kappa for every o
        ws.append(w)
        M, _ = fill(w)
        norm_ratio = max(norm_ratio, float(np.max(np.abs(M).sum(1)) / np.max(np.abs(w).sum(axis=(1, 2)))))
    cs = [0.5 * rng.normal(size=m) for _ in range(2)]

    def solve(ws):
        M1, M2 = fill(ws[0])[0], fill(ws[1])[0]
        x1, x2 = np.zeros(m), np.zeros(m)
        for it in range(1, 5000):
            n1, n2 = np.tanh(M1 @ x2 + cs[0]), np.tanh(M2 @ x1 + cs[1])
            inc = max(float(np.max(np.abs(n1 - x1))), float(np.max(np.abs(n2 - x2))))
            x1, x2 = n1, n2
            if inc < 1e-15:
                break
        return np.concatenate([x1, x2]), it

    x, sweeps = solve(ws)
    x1, x2 = x[:m], x[m:]
    (M1, where), M2 = fill(ws[0]), fill(ws[1])[0]
    D1, D2 = 1 - x1 ** 2, 1 - x2 ** 2
    A = np.zeros((2 * m, 2 * m))
    A[:m, m:] = D1[:, None] * M1
    A[m:, :m] = D2[:, None] * M2
    keys = sorted(where)
    # b for the entries of the matrices, and b dphi/dw for the entries of the kernels: the sum of the columns of b
    # for the entries that a kernel entry fills
    bk = np.zeros((2 * m, 2 * len(keys)))
    for node, (D, other) in enumerate(((D1, x2), (D2, x1))):
        for j, key in enumerate(keys):
            for (a, b) in where[key]:
                bk[node * m + a, node * len(keys) + j] += D[a] * other[b]       # the column of b for the entry (a, b)
    Y = np.linalg.solve(np.eye(2 * m) - A, bk)
    h, err = 1e-6, 0.0
    for node in range(2):
        for j, key in enumerate(keys):
            wp = [w.copy() for w in ws]
            wm = [w.copy() for w in ws]
            wp[node][key] += h
            wm[node][key] -= h
            fd = (solve(wp)[0] - solve(wm)[0]) / (2 * h)
            err = max(err, float(np.max(np.abs(fd - Y[:, node * len(keys) + j]))))
    RES['C8'] = dict(channels=ch, positions=npos, shifts=len(shifts), kappa=kappa, sweeps=int(sweeps),
                     entries_of_the_kernels=int(2 * len(keys)), entries_of_the_matrices=int(2 * m * m),
                     entries_of_the_matrices_that_are_filled=int(2 * sum(len(v) for v in where.values())),
                     norm_over_kernel_sum=norm_ratio, norm_of_A=float(np.max(np.abs(A).sum(1))), rhoA=cc.rho(A),
                     err_fd=err, maxabs_Y=float(np.max(np.abs(Y))),
                     err_if_A_ignored=float(np.max(np.abs(bk - Y))))


# ----------------------------------------------------------------------------- C9: sigma_{alpha,beta}, universality
def c9_degree_and_universality():
    rng = np.random.default_rng(71)
    out = {}
    # the matrix Gamma_{alpha,beta}, its norm, and the matrices of coefficients that commute with all permutations
    worst_id, worst_norm, worst_bound, dims = 0.0, 0.0, -np.inf, {}
    for nparts in (2, 3, 4, 5):
        hh = 3
        for _ in range(50):
            al, be = rng.normal(), rng.normal()
            Gam = al * np.eye(nparts * hh) + be / nparts * np.kron(np.ones((nparts, nparts)), np.eye(hh))
            z = rng.normal(size=(nparts, hh))
            direct = np.tanh(al * z + be * z.mean(0)).reshape(-1)
            worst_id = max(worst_id, float(np.max(np.abs(np.tanh(Gam @ z.reshape(-1)) - direct))))
            formula = abs(al + be / nparts) + (nparts - 1) * abs(be) / nparts
            worst_norm = max(worst_norm, abs(float(np.max(np.abs(Gam).sum(1))) - formula))
            worst_bound = max(worst_bound, formula - (abs(al) + abs(be)))
        # C with P C = C P for the transposition of the first two parts and for the cycle through all parts,
        # which generate all permutations: the dimension of the space of solutions
        Pt, Pc = np.eye(nparts), np.roll(np.eye(nparts), 1, axis=0)
        Pt[[0, 1]] = Pt[[1, 0]]
        rows = []
        for P in (Pt, Pc):
            for i in range(nparts):
                for j in range(nparts):
                    E = np.zeros((nparts, nparts))
                    E[i, j] = 1.0
                    rows.append((P @ E - E @ P).reshape(-1))
        sv = np.linalg.svd(np.array(rows).T, compute_uv=False)        # columns: the images of the unit matrices
        dims[str(nparts)] = int(nparts * nparts - np.sum(sv > 1e-10))
    out['gamma'] = dict(max_abs_diff_to_definition=worst_id, max_abs_diff_of_the_norm=worst_norm,
                        norm_minus_bound_max=float(worst_bound), dimension_of_the_commuting_matrices=dims)
    # part (b): the smallest e for which sigma(g_B + g_C) is within e of sigma(x_B x_C) at the four corners. A
    # function u = g_B + g_C takes there any four values with u(1,1) + u(-1,-1) = u(1,-1) + u(-1,1), and no others.
    corner = {}
    logistic = lambda t: 1.0 / (1.0 + np.exp(-t))
    for name, s, sinv, lo, hi in (('tanh', np.tanh, np.arctanh, -1.0, 1.0),
                                  ('logistic', logistic, lambda y: np.log(y / (1.0 - y)), 0.0, 1.0)):
        tg = [s(1.0), s(-1.0), s(-1.0), s(1.0)]                 # the corners (1,1), (1,-1), (-1,1), (-1,-1)

        def feasible(e):
            with np.errstate(divide='ignore'):
                I = [(sinv(max(t - e, lo)), sinv(min(t + e, hi))) for t in tg]
            a = (I[0][0] + I[3][0], I[0][1] + I[3][1])
            b = (I[1][0] + I[2][0], I[1][1] + I[2][1])
            return bool(a[0] <= b[1] and b[0] <= a[1])

        e_lo, e_hi = 0.0, float(s(1.0) - s(-1.0))
        for _ in range(80):
            mid = 0.5 * (e_lo + e_hi)
            e_lo, e_hi = (e_lo, mid) if feasible(mid) else (mid, e_hi)
        corner[name] = dict(smallest_error=e_hi, bound=float(0.5 * (s(1.0) - s(-1.0))))
    out['corners'] = corner
    # part (c): the first level with addition, sigma(M_s sigma(M_Bs x_B + M_Cs x_C + c_s)), for the function
    # tanh(x_B x_C) on the square. The inner matrices and the thresholds are drawn at random, the outer matrix is
    # fitted by least squares to the argument x_B x_C of the outer activation. Without thresholds the tree is odd.
    g = np.linspace(-1, 1, 41)
    XB, XC = np.meshgrid(g, g)
    X = np.stack([XB.ravel(), XC.ravel()], 1)
    target = X[:, 0] * X[:, 1]
    fits = {}
    Wall, thall = 2.0 * rng.normal(size=(160, 2)), rng.uniform(-2, 2, size=160)
    for H in (10, 40, 160):
        with_c = np.tanh(X @ Wall[:H].T + thall[:H])
        without = np.tanh(X @ Wall[:H].T)
        a1, *_ = np.linalg.lstsq(with_c, target, rcond=None)
        a0, *_ = np.linalg.lstsq(without, target, rcond=None)
        fits[str(H)] = dict(sup_error_with_thresholds=float(np.max(np.abs(np.tanh(with_c @ a1) - np.tanh(target)))),
                            sup_error_without_thresholds=float(np.max(np.abs(np.tanh(without @ a0) - np.tanh(target)))))
    # an odd tree u, u(-x) = -u(x), misses tanh(x_B x_C) by tanh(1) at (1,1) or at (-1,-1), whatever it is
    oddness = 0.0
    for _ in range(200):
        a0 = rng.normal(size=160)
        xx = rng.uniform(-1, 1, size=2)
        oddness = max(oddness, abs(float(np.tanh(np.tanh(Wall @ xx) @ a0) + np.tanh(np.tanh(Wall @ -xx) @ a0))))
    out['addition_with_thresholds'] = dict(fits=fits, grid=int(X.shape[0]), tanh_1=float(np.tanh(1.0)),
                                           max_abs_of_tree_at_x_plus_tree_at_minus_x=oddness)
    RES['C9'] = out


if __name__ == '__main__':
    for name, fn in (('C1', c1_staircase), ('C2', c2_interactions), ('C3', c3_one_network), ('C4', c4_ring),
                     ('C5', c5_recurrent), ('C6', c6_linear_normal), ('C7', c7_agent), ('C8', c8_convolution),
                     ('C9', c9_degree_and_universality)):
        fn()
        print(name, json.dumps(RES[name])[:900])
    with open(os.path.join(HERE, 'results_extensions.json'), 'w') as fh:
        json.dump(RES, fh, indent=1)
