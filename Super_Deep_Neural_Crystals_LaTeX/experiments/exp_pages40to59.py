#!/usr/bin/env python3
"""E1 to E9, for the notebook pages 40 to 59.

E1  The counts of page 42:  n1(p) = (sum_k C(p-1, k))^p = 2^(p(p-1))  and  n2(d, p) = (d sum_k C(p-1, k))^p,
    against enumeration for small p and d, and their values for d = p = 5.
E2  Alike networks (Proposition "Alike networks"): the omitted-variable formula, the one parameter vector that
    serves two networks with the shares pi and 1 - pi, and the two excess losses, against direct minimization
    for random covariance matrices; and the bound eps/(1 - kappa) for two configurations of a crystal that is a
    contraction, which differ in one interlink.
E3  Transcrystallization and prediction in the long term: the three examples with Phi_1(x) = x/2 and
    Phi_2(x) = x/2 + 1/2; the tracking bound of part (a) and the forgetting of part (b) for random
    contractions under a random sequence of configurations.
E4  The four machines: the condition of the Tetrahedron and the condition of the diagram of page 57 against the
    spectral radius of the matrix of the gains; three stable machines in a ring that grow together; the cascade
    (III) -> (II) -> (I); and four machines that are not linear, with gains above 1 on their links, whose
    construction-cycles converge to one state.
E5  Self-reinforcing improvement on a model's own data: a normal distribution that is fitted, in every cycle,
    to N draws from the fit of the cycle before.
E6  Parallel and asynchronous computing: Fixed-point iteration of a crystal with outdated values of the other
    data-nodes, and a linear crystal over three data-nodes with one entry each that contracts in the Euclidean
    norm and grows under delays of one step.
E7  Shared parameters and thresholds (pages 45 to 48): (I - A)^{-1} b, with the b of page 46 for a matrix
    that is shared by two interlinks and with the b of a threshold, against finite differences.
E8  Aggregators: an attention over two branches is not a sum of functions of the branches, and an attention
    whose scores depend on the positions alone tends to a convolution.
E9  Interdependent zones: the blocks of (I - A)^{-1} that vanish against the paths of the interlink-diagram.

Usage:  python3 exp_pages40to59.py      (writes results_pages40to59.json next to this file; about 20 seconds)
"""
import itertools, json, math, os
from math import comb
import numpy as np
from scipy.special import digamma

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}


def rho(M):
    return float(max(abs(np.linalg.eigvals(M))))


def ninf(M):
    return float(np.abs(M).sum(axis=1).max())


# ---------------------------------------------------------------------------------------------------- E1
def n1(p):
    return sum(comb(p - 1, k) for k in range(p)) ** p


def n2(d, p):
    return (d * sum(comb(p - 1, k) for k in range(p))) ** p


def brute(p, d):
    """All cases, built one by one as objects: for every variable the set of the other variables that affect it
    and one of d depths.  Returns the number of different cases and the number of different diagrams of
    interlinks among them (a diagram is the matrix that has a 1 where the variable j affects the variable i)."""
    per_variable = []
    for i in range(p):
        others = [j for j in range(p) if j != i]
        choices = []
        for r in range(p):
            for affecting in itertools.combinations(others, r):
                for depth in range(1, d + 1):
                    choices.append((frozenset(affecting), depth))
        per_variable.append(choices)
    cases = set()
    diagrams = set()
    for case in itertools.product(*per_variable):
        cases.add(case)
        diagrams.add(tuple(tuple(1 if j in case[i][0] else 0 for j in range(p)) for i in range(p)))
    assert all(diagram[i][i] == 0 for diagram in diagrams for i in range(p))
    return len(cases), len(diagrams)


e1 = {"brute": []}
for p, d in ((2, 1), (3, 1), (3, 2), (4, 1), (2, 3)):
    b, diagrams = brute(p, d)
    assert b == n2(d, p) and diagrams == n1(p) == 2 ** (p * (p - 1)) and n2(1, p) == n1(p)
    e1["brute"].append({"p": p, "d": d, "count": b, "diagrams": diagrams})
e1["n1_5"] = n1(5)
e1["n2_5_5"] = n2(5, 5)
e1["base"] = 5 * sum(comb(4, k) for k in range(5))
e1["notebook_125_to_5"] = 125 ** 5
e1["ratio"] = 125 ** 5 / n2(5, 5)
e1["with_splits"] = n1(5) * (2 ** 5 - 2)
e1["log2_with_splits"] = math.log2(n1(5) * (2 ** 5 - 2))
# the different neural networks of five data-nodes (the count of the theorem on the count), by enumeration:
# a set of free data-nodes that is neither empty nor everything, and for each of them a set of interlinks into it
networks = sum(comb(5, u) * 2 ** (u * 4) for u in range(1, 5))
assert networks == (1 + 2 ** 4) ** 5 - 1 - 2 ** 20
e1["networks"] = networks
e1["log2_networks"] = math.log2(networks)
R["E1"] = e1

# ---------------------------------------------------------------------------------------------------- E2
rng = np.random.default_rng(4059)
worst = {"a_beta": 0.0, "a_loss": 0.0, "b_beta": 0.0, "b_excess": 0.0}
trials = 300
for _ in range(trials):
    dims = [1, 1, 2, 1, 2]                                  # s, k, and three further data-nodes
    m = sum(dims)
    G = rng.normal(size=(m, m))
    Sig = G @ G.T + 0.1 * np.eye(m)
    s, k, rest = [0], [1], list(range(2, m))
    P = k + rest
    bP = np.linalg.solve(Sig[np.ix_(P, P)], Sig[np.ix_(P, s)]).ravel()      # first entry: the interlink k
    bQ = np.linalg.solve(Sig[np.ix_(rest, rest)], Sig[np.ix_(rest, s)]).ravel()
    tau = np.linalg.solve(Sig[np.ix_(rest, rest)], Sig[np.ix_(rest, k)]).ravel()
    skk = Sig[1, 1]
    v = skk - Sig[np.ix_(k, rest)].ravel() @ tau
    R2 = 1 - v / skk

    def LP(beta):
        return float(Sig[0, 0] - 2 * beta @ Sig[np.ix_(P, s)].ravel() + beta @ Sig[np.ix_(P, P)] @ beta)

    def LQ(beta_rest):
        return float(Sig[0, 0] - 2 * beta_rest @ Sig[np.ix_(rest, s)].ravel() + beta_rest @ Sig[np.ix_(rest, rest)] @ beta_rest)

    worst["a_beta"] = max(worst["a_beta"], float(np.abs(bQ - (bP[1:] + bP[0] * tau)).max()))
    worst["a_loss"] = max(worst["a_loss"], abs(LQ(bQ) - LP(bP) - bP[0] ** 2 * v))
    for pi in (0.1, 0.5, 0.9):
        H = pi * Sig[np.ix_(P, P)].copy()
        H[1:, 1:] += (1 - pi) * Sig[np.ix_(rest, rest)]
        rhs = pi * Sig[np.ix_(P, s)].ravel()
        rhs[1:] += (1 - pi) * Sig[np.ix_(rest, s)].ravel()
        beta = np.linalg.solve(H, rhs)                       # the minimum of pi L_P + (1 - pi) L_P'
        bk = bP[0] * (1 - R2) / (1 - pi * R2)
        closed = np.concatenate([[bk], bQ - pi * bk * tau])
        worst["b_beta"] = max(worst["b_beta"], float(np.abs(beta - closed).max()))
        exP = bP[0] ** 2 * skk * R2 * (1 - R2) * (1 - pi) ** 2 / (1 - pi * R2) ** 2
        exQ = bP[0] ** 2 * skk * R2 * (1 - R2) ** 2 * pi ** 2 / (1 - pi * R2) ** 2
        worst["b_excess"] = max(worst["b_excess"], abs(LP(beta) - LP(bP) - exP), abs(LQ(beta[1:]) - LQ(bQ) - exQ))
# (c): the data-node of the interlink is not correlated with the others
G = rng.normal(size=(5, 5))
Sig = G @ G.T + 0.1 * np.eye(5)
Sig[1, 2:] = 0.0
Sig[2:, 1] = 0.0
P, rest = [1, 2, 3, 4], [2, 3, 4]
bP = np.linalg.solve(Sig[np.ix_(P, P)], Sig[P, 0])
bQ = np.linalg.solve(Sig[np.ix_(rest, rest)], Sig[rest, 0])
e2 = {"trials": trials, **worst, "c_difference_of_shared": float(np.abs(bP[1:] - bQ).max()), "c_beta_k": float(bP[0])}


def level_one(N, d, h, kappa, rng, thresholds=True):
    """x_S = tanh(M_S [tanh(M_KS x_K + b_KS)]_K), scaled so that the gain of every tree is kappa"""
    MS = [rng.normal(size=(d, (N - 1) * h)) for _ in range(N)]
    MKS = {(K, S): rng.normal(size=(h, d)) for S in range(N) for K in range(N) if K != S}
    bKS = {key: (0.3 * rng.normal(size=h) if thresholds else np.zeros(h)) for key in MKS}
    for S in range(N):
        MS[S] *= math.sqrt(kappa) / ninf(MS[S])
        for K in range(N):
            if K != S:
                MKS[(K, S)] *= math.sqrt(kappa) / ninf(MKS[(K, S)])
    return MS, MKS, bKS


def rhs_level_one(x, MS, MKS, bKS, N, absent=()):
    out = []
    for S in range(N):
        parts = []
        for K in range(N):
            if K == S:
                continue
            u = np.tanh(MKS[(K, S)] @ x[K] + bKS[(K, S)])
            parts.append(np.zeros_like(u) if (K, S) in absent else u)
        out.append(np.tanh(MS[S] @ np.concatenate(parts)))
    return out


def solve_split(MS, MKS, bKS, N, dO, absent=(), sweeps=600):
    """data-node 0 is observed, the others are free"""
    x = [dO] + [np.zeros_like(dO) for _ in range(N - 1)]
    for _ in range(sweeps):
        new = rhs_level_one(x, MS, MKS, bKS, N, absent)
        x = [dO] + new[1:]
    return x


rng = np.random.default_rng(4060)
ratios = []
N, d, h, kappa = 5, 2, 3, 0.9
for _ in range(200):
    MS, MKS, bKS = level_one(N, d, h, kappa, rng)
    dO = np.tanh(rng.normal(size=d))
    S = int(rng.integers(1, N))
    K = int(rng.choice([j for j in range(N) if j != S]))
    x = solve_split(MS, MKS, bKS, N, dO)
    x2 = solve_split(MS, MKS, bKS, N, dO, absent={(K, S)})
    pos = [j for j in range(N) if j != S].index(K)
    block = MS[S][:, pos * h:(pos + 1) * h]
    eps = ninf(block)                                        # the branch lies between -1 and 1
    diff = max(float(np.abs(a - b).max()) for a, b in zip(x, x2))
    ratios.append(diff / (eps / (1 - kappa)))
e2["d_trials"] = len(ratios)
e2["d_max_ratio"] = max(ratios)
e2["d_mean_ratio"] = float(np.mean(ratios))
assert e2["d_max_ratio"] <= 1.0
R["E2"] = e2

# ---------------------------------------------------------------------------------------------------- E3
def phi(c, x):
    return 0.5 * x if c == 1 else 0.5 * x + 0.5


starts = np.linspace(-1.0, 2.0, 1201)
ends = []
for x0 in starts:
    x = x0
    for _ in range(80):
        x = phi(1 if x < 0.5 else 2, x)
    ends.append(x)
ends = np.array(ends)
assert np.all((np.abs(ends) < 1e-12) | (np.abs(ends - 1) < 1e-12))
assert np.all((np.abs(ends) < 1e-12) == (starts < 0.5))
cyc = []
for x0 in starts:
    x = x0
    for _ in range(200):
        x = phi(1 if x >= 0.5 else 2, x)
    y = phi(1 if x >= 0.5 else 2, x)
    cyc.append(max(min(abs(x - 1 / 3), abs(x - 2 / 3)), abs(x + y - 1.0)))
rng = np.random.default_rng(4061)
n = 400000
x = np.full(n, 5.0)
for _ in range(80):
    x = np.where(rng.random(n) < 0.5, 0.5 * x, 0.5 * x + 0.5)
xs = np.sort(x)
ks = float(np.max(np.abs(xs - (np.arange(n) + 0.5) / n)))
e3 = {"starts": len(starts), "to_zero": int((np.abs(ends) < 1e-12).sum()), "to_one": int((np.abs(ends - 1) < 1e-12).sum()),
      "cycle_max_deviation": float(max(cyc)), "random_n": n, "random_mean": float(x.mean()), "random_var": float(x.var()),
      "random_ks": ks}
# the bounds of (a) and (b) for random contractions
q, dim, ncfg, T = 0.8, 4, 6, 300
worst_a, worst_b = 0.0, 0.0
for trial in range(50):
    Ws = []
    for c in range(ncfg):
        W = rng.normal(size=(dim, dim))
        Ws.append((W * q / ninf(W), rng.normal(size=dim)))

    def Phi(c, z):
        return np.tanh(Ws[c][0] @ z + Ws[c][1])
    fixed = []
    for c in range(ncfg):
        z = np.zeros(dim)
        for _ in range(400):
            z = Phi(c, z)
        fixed.append(z)
    seq = rng.integers(0, ncfg, size=T + 1)
    x0, x0b = 3 * rng.normal(size=dim), 3 * rng.normal(size=dim)
    z, zb = x0.copy(), x0b.copy()
    e0 = float(np.abs(x0 - fixed[seq[1]]).max())
    acc = 0.0
    for t in range(1, T + 1):
        z, zb = Phi(seq[t], z), Phi(seq[t], zb)
        if t >= 2:
            acc = q * (acc + float(np.abs(fixed[seq[t]] - fixed[seq[t - 1]]).max()))
        lhs = float(np.abs(z - fixed[seq[t]]).max())
        bound = q ** t * e0 + acc
        worst_a = max(worst_a, lhs / bound)
        if t <= 60:
            worst_b = max(worst_b, float(np.abs(z - zb).max()) / (q ** t * float(np.abs(x0 - x0b).max())))
assert worst_a <= 1 + 1e-9 and worst_b <= 1 + 1e-9
e3["bound_a_max_ratio"] = worst_a
e3["bound_b_max_ratio"] = worst_b
e3["bound_trials"] = 50
R["E3"] = e3

# ---------------------------------------------------------------------------------------------------- E4
rng = np.random.default_rng(4062)
trials = 20000
mis_tetra = mis_diag = near = 0
for _ in range(trials):
    a = rng.uniform(0, 1.2, size=4)
    g = rng.uniform(0, 1.5, size=(4, 4))
    H = np.diag(a)
    H[0, 2], H[1, 0], H[2, 1] = g[0, 2], g[1, 0], g[2, 1]                    # 3 -> 1, 1 -> 2, 2 -> 3
    H[3, 0], H[3, 1], H[3, 2] = g[3, 0], g[3, 1], g[3, 2]                    # 1, 2, 3 -> 4
    r = rho(H)
    cond = bool(np.all(a < 1) and g[0, 2] * g[1, 0] * g[2, 1] < (1 - a[0]) * (1 - a[1]) * (1 - a[2]))
    if abs(r - 1) < 1e-9:
        near += 1
    elif (r < 1) != cond:
        mis_tetra += 1
    H = np.diag(a)
    H[0, 2] = g[0, 2]                                                        # LEM_1 reads AGI
    H[1, 0], H[1, 2] = g[1, 0], g[1, 2]                                      # LOOM reads E_1 and AGI
    H[2, 1] = g[2, 1]                                                        # LAGIM reads OO
    H[3, 0], H[3, 2] = g[3, 0], g[3, 2]                                      # LEM_2 reads E_1 and AGI
    r = rho(H)
    if np.all(a < 1):
        hat = lambda i, j: H[i, j] / (1 - a[i])
        cond = bool(hat(1, 2) * hat(2, 1) + hat(0, 2) * hat(1, 0) * hat(2, 1) < 1)
    else:
        cond = False
    if abs(r - 1) < 1e-9:
        near += 1
    elif (r < 1) != cond:
        mis_diag += 1
e4 = {"trials": trials, "mismatches_tetrahedron": mis_tetra, "mismatches_diagram": mis_diag, "near_one": near}
assert mis_tetra == 0 and mis_diag == 0
# three stable machines in a ring
ring = []
for gg in (0.4, 0.6):
    H = 0.5 * np.eye(3)
    H[0, 2] = H[1, 0] = H[2, 1] = gg
    s = np.ones(3)
    for _ in range(200):
        s_old, s = s, H @ s
    ring.append({"g": gg, "rho": rho(H), "growth_per_cycle": float(s[0] / s_old[0])})
e4["ring"] = ring
# the cascade (III) -> (II) -> (I)
a1, a2, a3, g23, g12 = 0.7, 0.5, 1.2, 0.3, 0.4
s1, s2, s3 = 1.0, 1.0, 1.0
for _ in range(300):
    s1, s2, s3 = a1 * s1 + g12 * s2, a2 * s2 + g23 * s3, a3 * s3
assert min(s1, s2, s3) > 1e20          # all three states have grown, from the start (1, 1, 1)
e4["cascade"] = {"a1": a1, "a2": a2, "a3": a3, "g23": g23, "g12": g12, "ratio_2_to_3": s2 / s3, "limit_2_to_3": g23 / (a3 - a2),
                 "ratio_1_to_2": s1 / s2, "limit_1_to_2": g12 / (a3 - a1), "cycles": 300, "states_after": [s1, s2, s3]}
# four machines that are not linear, in the Tetrahedron, with gains above 1 on links
H = np.array([[0.3, 0.0, 0.3, 0.0], [2.0, 0.3, 0.0, 0.0], [0.0, 0.5, 0.3, 0.0], [3.0, 3.0, 3.0, 0.5]])
dim = 3
W = {}
for i in range(4):
    for j in range(4):
        if H[i, j] > 0:
            M = rng.normal(size=(dim, dim))
            W[(i, j)] = M * H[i, j] / ninf(M)
cvec = [rng.normal(size=dim) for _ in range(4)]


def cycle(state):
    return [np.tanh(sum(W[(i, j)] @ state[j] for j in range(4) if (i, j) in W) + cvec[i]) for i in range(4)]


finals = []
for _ in range(50):
    st = [3 * rng.normal(size=dim) for _ in range(4)]
    for _ in range(600):
        st = cycle(st)
    finals.append(np.concatenate(st))
finals = np.array(finals)
e4["nonlinear"] = {"rho": rho(H), "largest_row_sum": ninf(H), "largest_link_gain": 3.0, "starts": 50,
                   "spread_of_final_states": float(np.abs(finals - finals[0]).max())}
assert e4["nonlinear"]["rho"] < 1 < e4["nonlinear"]["largest_row_sum"] and e4["nonlinear"]["spread_of_final_states"] < 1e-9
R["E4"] = e4

# ---------------------------------------------------------------------------------------------------- E5
rng = np.random.default_rng(4063)
e5 = []
for N, cycles, chains in ((10, 200, 4000), (100, 200, 2000)):
    m = np.zeros(chains)
    v = np.ones(chains)
    logs = []
    for _ in range(cycles):
        draws = m[:, None] + np.sqrt(v)[:, None] * rng.normal(size=(chains, N))
        m_new, v_new = draws.mean(axis=1), draws.var(axis=1, ddof=1)
        logs.append(np.log(v_new / v))
        m, v = m_new, v_new
    logs = np.array(logs)
    nu = N - 1
    e5.append({"N": N, "cycles": cycles, "chains": chains, "mean_log_step": float(logs.mean()),
               "theory_log_step": float(digamma(nu / 2) - math.log(nu / 2)), "minus_one_over_N_minus_1": -1.0 / nu,
               "median_final_variance": float(np.median(v)), "share_below_1e-6": float((v < 1e-6).mean()),
               "share_below_start": float((v < 1).mean()), "sd_of_final_mean": float(m.std())})
R["E5"] = e5

# ---------------------------------------------------------------------------------------------------- E6
rng = np.random.default_rng(4064)
N, d, h, kappa = 5, 3, 4, 0.9
MS, MKS, bKS = level_one(N, d, h, kappa, rng)
x = [np.zeros(d) for _ in range(N)]
sweeps_needed = None
xstar = None
for it in range(1, 2001):
    new = rhs_level_one(x, MS, MKS, bKS, N)
    step = max(float(np.abs(a - b).max()) for a, b in zip(x, new))
    x = new
    if step < 1e-15 and xstar is None:
        xstar = [z.copy() for z in x]
        break
assert xstar is not None
x = [2 * rng.normal(size=d) for _ in range(N)]
x_start = [z.copy() for z in x]
e0 = max(float(np.abs(a - b).max()) for a, b in zip(x, xstar))
for it in range(1, 2001):
    x = rhs_level_one(x, MS, MKS, bKS, N)
    if max(float(np.abs(a - b).max()) for a, b in zip(x, xstar)) < 1e-10:
        sweeps_needed = it
        break
D, p_update, ticks = 20, 0.5, 6000
hist = [[z.copy() for z in x_start]]
ticks_needed = None
updates = 0
for t in range(1, ticks + 1):
    cur = [z.copy() for z in hist[-1]]
    for S in range(N):
        if rng.random() < p_update:
            view = []
            for K in range(N):
                delay = int(rng.integers(0, D + 1))
                view.append(hist[max(0, len(hist) - 1 - delay)][K])
            cur[S] = rhs_level_one(view, MS, MKS, bKS, N)[S]
            updates += 1
    hist.append(cur)
    if len(hist) > D + 2:
        hist.pop(0)
    err = max(float(np.abs(a - b).max()) for a, b in zip(cur, xstar))
    if err < 1e-10 and ticks_needed is None:
        ticks_needed = t
        updates_needed = updates
e6 = {"N": N, "kappa": kappa, "sweeps_to_1e-10": sweeps_needed, "largest_delay": D, "share_updated_per_tick": p_update,
      "ticks_to_1e-10": ticks_needed, "updates_per_data_node_to_1e-10": updates_needed / N, "final_error": err,
      "initial_error": e0}
assert ticks_needed is not None and err < 1e-10
# a contraction in the Euclidean norm that grows under delays: three data-nodes with one entry each, none of
# which reads itself.  Every data-node is computed in every step; the value of each other data-node may be one
# step old, and the older or the newer one is taken, whichever makes the new value larger in absolute value.
cc = 0.55
A = cc * np.array([[0.0, 1.0, -1.0], [-1.0, 0.0, 1.0], [1.0, -1.0, 0.0]])
assert np.all(np.diag(A) == 0)
Dd = 1
start3 = np.array([1.0, 0.3, -0.5])
hist2 = [start3.copy()]
for t in range(400):
    new = np.zeros(3)
    for i in range(3):
        srcs = [j for j in range(3) if j != i]
        best = None
        for delays in itertools.product(range(0, min(Dd, len(hist2) - 1) + 1), repeat=2):
            val = sum(A[i, j] * hist2[-1 - dl][j] for j, dl in zip(srcs, delays))
            if best is None or abs(val) > abs(best):
                best = val
        new[i] = best
    hist2.append(new)
hh = np.abs(np.array(hist2)).max(axis=1)
z = start3.copy()
for _ in range(400):
    z = A @ z
e6["euclid"] = {"c": cc, "norm_2": float(np.linalg.norm(A, 2)), "rho": rho(A), "rho_abs": rho(np.abs(A)), "largest_delay": Dd,
                "steps": 400, "growth_per_tick": float((hh[-1] / hh[-201]) ** (1 / 200)),
                "without_delays_after_400": float(np.abs(z).max())}
assert e6["euclid"]["growth_per_tick"] > 1 and e6["euclid"]["norm_2"] < 1 < e6["euclid"]["rho_abs"]
R["E6"] = e6

# ---------------------------------------------------------------------------------------------------- E7
rng = np.random.default_rng(4065)
N, d, h, kappa = 5, 2, 3, 0.8
MS, MKS, bKS = level_one(N, d, h, kappa, rng)
A_, B_, C_, D_, E_ = 0, 1, 2, 3, 4
MKS[(C_, A_)] = MKS[(B_, A_)].copy()                        # M_BA = M_CA, as on page 45
dE = np.tanh(rng.normal(size=d))
free = [A_, B_, C_, D_]


def solve_e(MS, MKS, bKS):
    x = [np.zeros(d) for _ in range(N)]
    x[E_] = dE
    for _ in range(900):
        new = rhs_level_one(x, MS, MKS, bKS, N)
        new[E_] = dE
        x = new
    return x


x = solve_e(MS, MKS, bKS)
# the matrix A of the free data-nodes, and the pieces of b
AUU = np.zeros((len(free) * d, len(free) * d))
inner, outer = {}, {}
for S in free:
    others = [K for K in range(N) if K != S]
    pre = [MKS[(K, S)] @ x[K] + bKS[(K, S)] for K in others]
    cat = np.concatenate([np.tanh(u) for u in pre])
    outer[S] = 1 - np.tanh(MS[S] @ cat) ** 2
    for pos, K in enumerate(others):
        inner[(K, S)] = 1 - np.tanh(pre[pos]) ** 2
        if K in free:
            blk = (outer[S][:, None] * MS[S][:, pos * h:(pos + 1) * h]) @ (inner[(K, S)][:, None] * MKS[(K, S)])
            AUU[free.index(S) * d:(free.index(S) + 1) * d, free.index(K) * d:(free.index(K) + 1) * d] = blk
othersA = [K for K in range(N) if K != A_]


def b_vector(K, i, j=None):
    """derivative of the right-hand side of x_A with respect to the entry (i, j) of M_KA, or the entry i of b_KA"""
    pos = othersA.index(K)
    e = np.zeros(h)
    e[i] = 1.0
    inner_vec = inner[(K, A_)] * e * (x[K][j] if j is not None else 1.0)
    b = np.zeros(len(free) * d)
    b[0:d] = outer[A_] * (MS[A_][:, pos * h:(pos + 1) * h] @ inner_vec)
    return b


def fd(apply, delta=1e-6):
    out = []
    for sign in (+1, -1):
        MK2 = {key: val.copy() for key, val in MKS.items()}
        b2 = {key: val.copy() for key, val in bKS.items()}
        apply(MK2, b2, sign * delta)
        xx = solve_e(MS, MK2, b2)
        out.append(np.concatenate([xx[S] for S in free]))
    return (out[0] - out[1]) / (2 * delta)


inv = np.linalg.inv(np.eye(len(free) * d) - AUU)
err_shared = err_single = err_thr = 0.0
size_shared = 0.0
for i in range(h):
    for j in range(d):
        y = inv @ (b_vector(B_, i, j) + b_vector(C_, i, j))          # the shared entry: the sum of the two b

        def both(MK2, b2, dl, i=i, j=j):
            MK2[(B_, A_)][i, j] += dl
            MK2[(C_, A_)][i, j] += dl
        num = fd(both)
        err_shared = max(err_shared, float(np.abs(y - num).max()))
        size_shared = max(size_shared, float(np.abs(num).max()))
        y1 = inv @ b_vector(B_, i, j)                                # the entry of M_BA alone, for comparison

        def one(MK2, b2, dl, i=i, j=j):
            MK2[(B_, A_)][i, j] += dl
        err_single = max(err_single, float(np.abs(y1 - fd(one)).max()))
    yt = inv @ b_vector(B_, i)

    def thr(MK2, b2, dl, i=i):
        b2[(B_, A_)][i] += dl
    err_thr = max(err_thr, float(np.abs(yt - fd(thr)).max()))
e7 = {"N": N, "kappa": kappa, "rho_AUU": rho(AUU), "entries": h * d, "err_shared": err_shared, "err_single": err_single,
      "err_threshold": err_thr, "largest_derivative": size_shared}
assert max(err_shared, err_single, err_thr) < 1e-7
R["E7"] = e7

# ---------------------------------------------------------------------------------------------------- E8
def logistic(u):
    return 1.0 / (1.0 + math.exp(-u))


def att2(x1, x2, beta):
    w = logistic(beta * (x1 - x2))
    return w * x1 + (1 - w) * x2


defect = []
for beta in (0.0, 0.5, 1.0, 4.0):
    dd = att2(1, 1, beta) + att2(-1, -1, beta) - att2(1, -1, beta) - att2(-1, 1, beta)
    assert abs(dd - (2 - 4 * logistic(2 * beta))) < 1e-12
    defect.append({"beta": beta, "defect": dd})
grid = np.linspace(-1, 1, 201)
to_max = max(abs(att2(a, b, 200.0) - max(a, b)) for a in grid for b in grid)
to_mean = max(abs(att2(a, b, 0.0) - 0.5 * (a + b)) for a in grid for b in grid)
rng = np.random.default_rng(4066)
Ppos, cin, cout, shifts = 12, 2, 3, (-1, 0, 1)
Wr = {r: rng.normal(size=(cout, cin)) for r in shifts}
xin = rng.normal(size=(Ppos, cin))
conv_err = []
for alpha in (1.0, 2.0, 4.0, 8.0, 16.0):
    worst_c = 0.0
    for p in range(1, Ppos - 1):
        conv = sum(Wr[r] @ xin[p + r] for r in shifts)
        att = np.zeros(cout)
        for r in shifts:
            sc = np.array([-alpha * (qq - p - r) ** 2 for qq in range(Ppos)])
            w = np.exp(sc - sc.max())
            w /= w.sum()
            att += Wr[r] @ (w[:, None] * xin).sum(axis=0)
        worst_c = max(worst_c, float(np.abs(att - conv).max()))
    conv_err.append({"alpha": alpha, "max_error": worst_c})
R["E8"] = {"defect": defect, "beta_200_distance_to_max": to_max, "beta_0_distance_to_mean": to_mean, "conv": conv_err}

# ---------------------------------------------------------------------------------------------------- E9
rng = np.random.default_rng(4067)
trials, Nn = 2000, 8
wrong_zero = wrong_nonzero = 0
zones_hist = {}
for _ in range(trials):
    adj = (rng.random((Nn, Nn)) < 0.2) & ~np.eye(Nn, dtype=bool)          # adj[s, k]: an interlink from k into s
    Amat = np.where(adj, rng.normal(size=(Nn, Nn)), 0.0)
    if abs(np.linalg.det(np.eye(Nn) - Amat)) < 1e-6:
        continue
    reach = np.eye(Nn, dtype=bool) | adj
    for _ in range(Nn):
        reach = reach | ((reach.astype(int) @ reach.astype(int)) > 0)      # reach[s, k]: a path from k to s
    inv = np.linalg.inv(np.eye(Nn) - Amat)
    wrong_zero += int(np.sum((np.abs(inv) > 1e-10) & ~reach))               # not zero although there is no path
    wrong_nonzero += int(np.sum((np.abs(inv) <= 1e-10) & reach))            # zero although there is a path
    both = reach & reach.T
    zones = {tuple(np.flatnonzero(both[i])) for i in range(Nn)}
    big = sum(1 for zz in zones if len(zz) > 1)
    zones_hist[big] = zones_hist.get(big, 0) + 1
R["E9"] = {"trials": trials, "N": Nn, "not_zero_without_path": wrong_zero, "zero_with_path": wrong_nonzero,
           "number_of_zones_with_a_cycle": {str(kk): vv for kk, vv in sorted(zones_hist.items())}}
assert wrong_zero == 0

json.dump(R, open(os.path.join(HERE, "results_pages40to59.json"), "w"), indent=1)
for key in sorted(R):
    print(key, json.dumps(R[key])[:600])
