#!/usr/bin/env python3
"""exp_learning.py -- numerical experiments, part B (learning) for "Super Deep Neural Crystals".

Self-contained (numpy only).  Run:   python3 exp_learning.py                 (full run, 4 worker processes, about 4.5 min)
                                     python3 exp_learning.py --quick         (smoke test, reduced sizes; overwrites the outputs)
                                     python3 exp_learning.py --summary-only  (rebuild the summary from the JSON)
Writes results_learning.json and SUMMARY_learning.md next to this file.

MODEL (level-1 crystal, tanh, mean aggregation).  Nodes s = 0..N-1, x_s in R^d, state x in R^{Nd}.
    a_s = (1/n_s) sum_{i -> s active} M_{is} x_i + b_s          n_s = number of active incoming links (N-1 on the
    h_s = tanh(a_s)                                              complete graph); n_s = 0 -> a_s = b_s
    u_s = M_s h_s
    x_s = tanh(u_s)   (continuous node)      x_s = softmax(u_s)   (token node: state = class probabilities)
In flat form F(x) = sig_out(Mo tanh(Weff x + b)),  Weff = S o W  (S = block normalisation/adjacency mask),
W has zero diagonal blocks (blocks M_{is}), Mo is block diagonal (blocks M_s).
Loss of a sample with free node set U:  sum_{s in U, continuous} 0.5 ||x_s - d_s||^2  +  [token in U] (-log x_tok[k]).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, json, math, time, itertools
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(HERE, "results_learning.json")
OUT_MD = os.path.join(HERE, "SUMMARY_learning.md")
QUICK = "--quick" in sys.argv
NPROC = 4

CFG = dict(
    N=5, d=8, dz=3, n_train=4000, n_test=1000, noise=0.05, temp=0.5, data_seed=20261229, C_scale=0.6, c_scale=0.3,
    batch=32, kappa=0.9, tau=0.15, eta0=0.5, t0=1000.0, rec=200, n_eval=2000, tol=1e-10, cap=500,
    T_B1=12000, seeds=[0, 1, 2],
    T_sweep=4000, rec_sweep=400, sweep_kappas=[0.9, 2.0, 4.0, 8.0, None], sweep_seeds=[0, 1, 2], kappa_relaxed=2.0,
    T_B2=4000, B2=[["(a) B1 settings, rescaling off", 0.15, 0.5], ["(b) larger init and step", 0.6, 2.0], ["(c) B1 init, 10x smaller step", 0.15, 0.05]],
    T_B3b=6000, n_cfg_eval=200, pool_size=8,
    T_B3c=12000, B3c=[[0.01, 0.1], [0.01, 1.0], [0.05, 0.1]],
    T_B4=3000, polish_steps=300, polish_eta=0.3,
)
if QUICK:
    CFG.update(polish_steps=20, T_B1=1000, T_sweep=600, rec_sweep=200, T_B2=600, T_B3b=600, T_B3c=1000, T_B4=400, n_cfg_eval=20)
RULES = ("exact", "literal", "tf")
TINY = 1e-300
np.seterr(all="ignore")


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def softmax(u):
    e = np.exp(u - u.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def make_data(cfg):
    rng = np.random.default_rng(cfg["data_seed"])
    N, d, dz = cfg["N"], cfg["d"], cfg["dz"]
    n = cfg["n_train"] + cfg["n_test"]
    z = rng.standard_normal((n, dz))
    C = cfg["C_scale"] * rng.standard_normal((N - 1, d, dz))
    c = cfg["c_scale"] * rng.standard_normal((N - 1, d))
    G = rng.standard_normal((d, dz))
    X = np.zeros((n, N, d))
    for s in range(N - 1):
        X[:, s] = np.tanh(z @ C[s].T + c[s]) + cfg["noise"] * rng.standard_normal((n, d))
    P = softmax(z @ G.T / cfg["temp"])
    k = np.minimum((P.cumsum(1) < rng.random(n)[:, None]).sum(1), d - 1)
    X[:, N - 1] = np.eye(d)[k]
    rng6 = np.random.default_rng(cfg["data_seed"] + 1)          # separate stream: the sixth modality (B4)
    C6 = cfg["C_scale"] * rng6.standard_normal((d, dz))
    X6 = np.tanh(z @ C6.T) + cfg["noise"] * rng6.standard_normal((n, d))
    m = cfg["n_train"]
    return dict(Xtr=X[:m].reshape(m, -1).copy(), Xte=X[m:].reshape(n - m, -1).copy(), ktr=k[:m], kte=k[m:],
                Ptr=P[:m], Pte=P[m:], X6tr=X6[:m].copy(), X6te=X6[m:].copy())


def data_refs(D, cfg):
    N, d = cfg["N"], cfg["d"]
    Xtr = D["Xtr"].reshape(-1, N, d); Xte = D["Xte"].reshape(-1, N, d)
    ktr, kte = D["ktr"], D["kte"]
    mu = Xtr.mean(0)
    freq = np.bincount(ktr, minlength=d) / len(ktr)
    cm = np.stack([Xtr[ktr == c, :N - 1].mean(0) if (ktr == c).any() else mu[:N - 1] for c in range(d)])
    lin = []
    for s in range(N - 1):
        oth = [i for i in range(N) if i != s]
        A = np.concatenate([Xtr[:, oth].reshape(len(Xtr), -1), np.ones((len(Xtr), 1))], 1)
        At = np.concatenate([Xte[:, oth].reshape(len(Xte), -1), np.ones((len(Xte), 1))], 1)
        coef = np.linalg.lstsq(A, Xtr[:, s], rcond=None)[0]
        lin.append(float(((At @ coef - Xte[:, s]) ** 2).mean()))
    A = np.concatenate([D["Xtr"], np.ones((len(Xtr), 1))], 1); At = np.concatenate([D["Xte"], np.ones((len(Xte), 1))], 1)
    coef6 = np.linalg.lstsq(A, D["X6tr"], rcond=None)[0]
    return dict(
        mse_mean_predictor=float(((Xte[:, :N - 1] - mu[:N - 1]) ** 2).mean()),
        mse_class_conditional_mean=float(((Xte[:, :N - 1] - cm[kte]) ** 2).mean()),
        mse_noise_floor=cfg["noise"] ** 2,
        mse_linear_lstsq_k1=float(np.mean(lin)), mse_linear_lstsq_k1_per_node=lin,
        acc_majority=float((kte == freq.argmax()).mean()),
        acc_bayes_given_z=float((D["Pte"].argmax(1) == kte).mean()),
        ce_bayes_given_z=float(-np.log(D["Pte"][np.arange(len(kte)), kte]).mean()),
        ce_marginal=float(-np.log(freq[kte]).mean()),
        class_freq_train=freq.tolist(),
        node6_mse_mean_predictor=float(((D["X6te"] - D["X6tr"].mean(0)) ** 2).mean()),
        node6_mse_linear_lstsq_from_old=float(((At @ coef6 - D["X6te"]) ** 2).mean()),
    )


# ------------------------------------------------------------------------------------------------
# the crystal
# ------------------------------------------------------------------------------------------------
class Crystal:
    def __init__(self, N, d, tok):
        self.N, self.d, self.tok, self.D = N, d, tok, N * d
        self.L = np.ones(N)                      # max-norm Lipschitz constant of the outer nonlinearity
        self.tsl = None
        if tok is not None:
            self.L[tok] = 0.5                    # softmax: Jacobian diag(p) - p p^T has abs. row sums 2 p_i (1 - p_i) <= 1/2
            self.tsl = slice(tok * d, (tok + 1) * d)
        blk = np.kron(np.eye(N), np.ones((d, d)))
        self.maskMo, self.maskW = blk, 1.0 - blk
        self.adj_full = np.ones((N, N)) - np.eye(N)
        self.x0 = np.zeros(self.D)
        if tok is not None:
            self.x0[self.tsl] = 1.0 / d
        self.subsets = np.array([m for m in itertools.product([False, True], repeat=N) if 0 < sum(m) < N])  # True = observed
        self.cont = np.ones(N, bool)
        if tok is not None:
            self.cont[tok] = False

    def S(self, adj=None):
        adj = self.adj_full if adj is None else adj          # adj[s, i] = 1 iff link i -> s is active
        n = adj.sum(1, keepdims=True)
        return np.kron(np.where(n > 0, adj / np.maximum(n, 1.0), 0.0), np.ones((self.d, self.d)))

    def init(self, rng, tau):
        W = tau * rng.standard_normal((self.D, self.D)) * self.maskW
        Mo = tau * rng.standard_normal((self.D, self.D)) * self.maskMo
        return [W, Mo, np.zeros(self.D)]

    def F(self, x, Wt, Mot, b):
        h = np.tanh(x @ Wt + b)
        u = h @ Mot
        out = np.tanh(u)
        if self.tok is not None:
            ut = u[:, self.tsl]
            e = np.exp(ut - ut.max(1, keepdims=True))
            out[:, self.tsl] = e / e.sum(1, keepdims=True)
        return out, h

    def solve(self, data, obsD, Wt, Mot, b, tol=1e-10, cap=500):
        """fixed-point iteration x <- (data on observed coordinates, F(x) on free ones).  A sample is converged when
        its sup-norm update is < tol; converged samples are frozen (every 16 sweeps) and the rest iterated up to `cap`
        sweeps.  Returns the state, F(state), the hidden layer and per-sample sweep counts / last update sizes."""
        n = data.shape[0]
        freeF = (~obsD).astype(float)
        base = np.where(obsD, data, 0.0)
        x = base + freeF * self.x0
        its, errs = np.full(n, cap), np.full(n, np.inf)
        act = np.arange(n)
        xa, ba, fa, ia, e = x, base, freeF, its.copy(), errs
        it = 0
        for it in range(1, cap + 1):
            out, h = self.F(xa, Wt, Mot, b)
            xn = ba + fa * out
            e = np.abs(xn - xa).max(1)
            xa = xn
            done = e < tol
            ia[done & (ia == cap)] = it
            if done.all():
                break
            if it % 16 == 0 and 4 * done.sum() >= len(done):
                x[act], errs[act], its[act] = xa, e, ia
                keep = ~done
                act, xa, ba, fa, ia = act[keep], xa[keep], ba[keep], fa[keep], ia[keep]
        x[act], errs[act], its[act] = xa, e, ia
        out, h = self.F(x, Wt, Mot, b)
        return x, out, h, dict(it=it, err=float(errs.max()), its=its, errs=errs)

    def more_sweeps(self, x, data, obsD, Wt, Mot, b, tol, sweeps):
        """the fixed-point iteration of `solve`, continued from the states x for at most `sweeps` further sweeps; a
        sample stops when its sup-norm update is < tol.  Returns the states and the last update sizes."""
        freeF = (~obsD).astype(float)
        base = np.where(obsD, data, 0.0)
        x, errs = x.copy(), np.full(x.shape[0], np.inf)
        act = np.arange(x.shape[0])
        for _ in range(sweeps):
            out, _h = self.F(x[act], Wt, Mot, b)
            xn = base[act] + freeF[act] * out
            errs[act] = np.abs(xn - x[act]).max(1)
            x[act] = xn
            act = act[errs[act] >= tol]
            if act.size == 0:
                break
        return x, errs

    def loss_du(self, out, data, freeD, freeN):
        """per-sample loss on the free nodes and its cotangent du = D_out^T dl/dx at the pre-activation u
        (continuous: (x - d)(1 - x^2); token: p - onehot), already restricted to the free coordinates."""
        diff = out - data
        du = diff * (1.0 - out * out)
        sq = 0.5 * diff * diff
        if self.tok is not None:
            t = self.tsl
            p, oh = out[:, t], data[:, t]
            ce = -np.log(np.maximum((p * oh).sum(1), TINY))
            du[:, t] = p - oh
            sq[:, t] = 0.0
            per = (sq * freeD).sum(1) + ce * freeN[:, self.tok]
        else:
            per = (sq * freeD).sum(1)
        return per, du * freeD

    def _Dout_rows(self, M, out):
        R = M * (1.0 - out * out)[:, :, None]
        if self.tok is not None:
            t = self.tsl
            p, Mt = out[:, t], M[:, t, :]
            R[:, t, :] = p[:, :, None] * (Mt - np.einsum("bi,bij->bj", p, Mt)[:, None, :])
        return R

    def _K(self, h, Weff, Mo):
        return (Mo[None, :, :] * (1.0 - h * h)[:, None, :]) @ Weff

    def jac(self, out, h, Weff, Mo):
        """per-sample Jacobian A = dF/dx = D_out Mo D_in Weff, shape (B, D, D)."""
        return self._Dout_rows(self._K(h, Weff, Mo), out)

    def adjoint_iter(self, du, out, h, freeD, Weff, Mo, tol=1e-10, cap=3000):
        """nu = P (du + D_out K^T nu), K = Mo D_in Weff, P = projector on the free coordinates.  With nu = D_out lambda
        this is the adjoint equation lambda = P (dl/dx + A^T lambda) of CLAIM 3, written at the pre-activation u so that
        the token residual -e_k/p_k never appears explicitly."""
        din = 1.0 - h * h
        dout = 1.0 - out * out
        t = self.tsl
        p = out[:, t] if t is not None else None
        nu = du.copy()
        it = 0
        for it in range(1, cap + 1):
            v = ((nu @ Mo) * din) @ Weff
            w = dout * v
            if t is not None:
                vt = v[:, t]
                w[:, t] = p * (vt - (p * vt).sum(1, keepdims=True))
            nn = du + freeD * w
            err = np.abs(nn - nu).max()
            nu = nn
            if err < tol * (1.0 + np.abs(nu).max()):
                break
        return nu, it

    def adjoint_direct(self, du, out, h, freeD, Weff, Mo):
        KT = np.swapaxes(self._K(h, Weff, Mo), 1, 2)
        T = self._Dout_rows(KT, out) * freeD[:, :, None]
        return np.linalg.solve(np.eye(self.D)[None] - T, du[:, :, None])[:, :, 0]

    def assemble(self, nu, x, h, S, Mo):
        """B^T lambda = (dF/dtheta)^T lambda, averaged over the batch."""
        B = x.shape[0]
        gMo = (nu.T @ h) * self.maskMo / B
        da = (nu @ Mo) * (1.0 - h * h)
        return [(da.T @ x) * S / B, gMo, da.sum(0) / B]

    def exact_grad(self, theta, S, data, obsN, direct=False, tol=1e-10, cap=500, found_only=False, more=0):
        """rule (i): masked equilibrium + adjoint gradient of the mean loss on the free nodes.  Where the fixed-point
        iteration has not found the solution of an observation within `cap` sweeps, the state is its last iterate, and
        what the adjoint system gives there is the gradient only as far as that iterate is close to a solution.  With
        more > cap such an observation is iterated further, up to `more` sweeps in all (info["errs_cap"] keeps the
        update sizes after `cap` sweeps; info["it"] and info["its"] count the first `cap` sweeps only).  With
        found_only the observations whose solution is not found are left out of the direction: their part of the
        sum over the batch is zero."""
        W, Mo, b = theta
        Weff = W * S
        obsD = np.repeat(obsN, self.d, axis=1)
        Wt, Mot = np.ascontiguousarray(Weff.T), np.ascontiguousarray(Mo.T)
        x, out, h, info = self.solve(data, obsD, Wt, Mot, b, tol, cap)
        if more > cap:
            info["errs_cap"] = info["errs"]
            j = np.flatnonzero(info["errs"] >= tol)
            if j.size:
                info["errs"] = info["errs"].copy()
                x[j], info["errs"][j] = self.more_sweeps(x[j], data[j], obsD[j], Wt, Mot, b, tol, more - cap)
                out, h = self.F(x, Wt, Mot, b)
                info["err"] = float(info["errs"].max())
        freeD = (~obsD).astype(float)
        per, du = self.loss_du(out, data, freeD, (~obsN).astype(float))
        if found_only:
            du = du * (info["errs"] < tol)[:, None]
        if direct:
            nu = self.adjoint_direct(du, out, h, freeD, Weff, Mo)
        else:
            nu, info["adj_it"] = self.adjoint_iter(du, out, h, freeD, Weff, Mo)
        return per, self.assemble(nu, x, h, S, Mo), info

    def data_grads(self, theta, S, data, literal=True, direct=False):
        """rules (iii) and (ii): everything evaluated at the data.  g_tf = B^T r;  g_lit = B^T (I - A^T)^{-1} r."""
        W, Mo, b = theta
        Weff = W * S
        out, h = self.F(data, Weff.T, Mo.T, b)
        ones = np.ones_like(data)
        per, du = self.loss_du(out, data, ones, np.ones((data.shape[0], self.N)))
        g_tf = self.assemble(du, data, h, S, Mo)
        g_lit = None
        if literal:
            nu = self.adjoint_direct(du, out, h, ones, Weff, Mo) if direct else self.adjoint_iter(du, out, h, ones, Weff, Mo)[0]
            g_lit = self.assemble(nu, data, h, S, Mo)
        return per, g_tf, g_lit


def flat(th):
    return np.concatenate([th[0].ravel(), th[1].ravel(), th[2].ravel()])


def unflat(cr, v):
    D = cr.D
    return [v[:D * D].reshape(D, D).copy(), v[D * D:2 * D * D].reshape(D, D).copy(), v[2 * D * D:].copy()]


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def row_norms(cr, W, Mo):
    N, d = cr.N, cr.d
    wr = np.abs(W.reshape(N, d, N, d)).sum(3)      # (N, d, N): L1 norm of row r of the block M_{is} (target s, source i)
    ar = np.abs(Mo).sum(1).reshape(N, d)           # (N, d):    L1 norm of row r of M_s
    return ar, wr


def node_bound(cr, W, Mo):
    """CLAIM-2 bound per node: L_s ||M_s||_inf max_i ||M_{is}||_inf  (>= ||A||_inf row block s, any mask, any configuration)."""
    ar, wr = row_norms(cr, W, Mo)
    return cr.L * ar.max(1) * wr.max(axis=(1, 2))


def project(cr, W, Mo, kappa):
    """Projection-like row rescaling (in place).  For every node s with bound beta_s = L_s a_s w_s > kappa
    (a_s = ||M_s||_inf, w_s = max_i ||M_{is}||_inf): t = sqrt(kappa / beta_s); every row of M_s whose L1 norm exceeds
    t a_s is rescaled to L1 norm t a_s; every row of every incoming block M_{is} whose L1 norm exceeds t w_s is rescaled
    to t w_s.  Rows below the caps and nodes with beta_s <= kappa are untouched; afterwards beta_s = kappa exactly."""
    if kappa is None:
        return 0
    N, d = cr.N, cr.d
    ar, wr = row_norms(cr, W, Mo)
    a, w = ar.max(1), wr.max(axis=(1, 2))
    beta = cr.L * a * w
    viol = beta > kappa
    if viol.any():
        t = np.where(viol, np.sqrt(kappa / np.maximum(beta, TINY)), 1.0)
        ca = np.where(viol, t * a, np.inf)
        cw = np.where(viol, t * w, np.inf)
        Mo *= np.minimum(1.0, ca[:, None] / np.maximum(ar, TINY)).reshape(-1, 1)
        W4 = W.reshape(N, d, N, d)
        W4 *= np.minimum(1.0, cw[:, None, None] / np.maximum(wr, TINY))[:, :, :, None]
    return int(viol.sum())


def infer(cr, theta, S, X, obsN, cap=500, tol=1e-10):
    W, Mo, b = theta
    Weff = W * S
    obsD = np.repeat(obsN, cr.d, axis=1)
    x, out, h, info = cr.solve(X, obsD, np.ascontiguousarray(Weff.T), np.ascontiguousarray(Mo.T), b, tol, cap)
    return out, info


def group_sums(cr, out, X, obsN):
    """sums over a batch: squared error on free continuous nodes (+ number of coordinates), token hits / count / CE,
    criterion (rule (i) loss)."""
    n, d = X.shape[0], cr.d
    free = ~obsN
    sq = ((out - X) ** 2).reshape(n, cr.N, d).sum(2)
    fc = free & cr.cont[None, :]
    se, nc = float(sq[fc].sum()), int(fc.sum()) * d
    hit = nt = 0
    ce = 0.0
    if cr.tok is not None:
        ft = free[:, cr.tok]
        p, oh = out[:, cr.tsl], X[:, cr.tsl]
        hit = int(((p.argmax(1) == oh.argmax(1)) & ft).sum())
        nt = int(ft.sum())
        ce = float((-np.log(np.maximum((p * oh).sum(1), TINY)) * ft).sum())
    return se, nc, hit, nt, ce, 0.5 * se + ce, n


def metrics(cr, out, X, obsN):
    se, nc, hit, nt, ce, crit, n = group_sums(cr, out, X, obsN)
    return dict(mse=se / nc if nc else float("nan"), acc=hit / nt if nt else float("nan"),
                ce=ce / nt if nt else float("nan"), crit=crit / n)


def final_eval(cr, theta, S, Xte, cap=500):
    """masked inference on the whole test set for ALL non-empty proper observation sets, grouped by k = #missing nodes."""
    n = Xte.shape[0]
    acc = {k: [0.0, 0, 0, 0, 0.0, 0.0, 0] for k in range(1, cr.N)}
    nonconv = 0
    for m in cr.subsets:
        obsN = np.tile(m, (n, 1))
        out, info = infer(cr, theta, S, Xte, obsN, cap=cap)
        nonconv += int(info["err"] >= 1e-10)
        a = acc[int((~m).sum())]
        for j, v in enumerate(group_sums(cr, out, Xte, obsN)):
            a[j] += v
    res = dict(mse=[], acc=[], ce=[], nonconverged_masks=nonconv)
    for k in range(1, cr.N):
        se, nc, hit, nt, ce, crit, nn = acc[k]
        res["mse"].append(se / nc if nc else float("nan"))
        res["acc"].append(hit / nt if nt else float("nan"))
        res["ce"].append(ce / nt if nt else float("nan"))
    res["crit"] = sum(a[5] for a in acc.values()) / sum(a[6] for a in acc.values())
    return res


def rho_stats(cr, theta, S, X, obsN, cap=500):
    W, Mo, b = theta
    Weff = W * S
    obsD = np.repeat(obsN, cr.d, axis=1)
    x, out, h, info = cr.solve(X, obsD, np.ascontiguousarray(Weff.T), np.ascontiguousarray(Mo.T), b, cap=cap)
    f = (~obsD).astype(float)
    AUU = cr.jac(out, h, Weff, Mo) * f[:, :, None] * f[:, None, :]
    rho = np.abs(np.linalg.eigvals(AUU)).max(1)
    outd, hd = cr.F(X, Weff.T, Mo.T, b)
    Ad = cr.jac(outd, hd, Weff, Mo)
    rhod = np.abs(np.linalg.eigvals(Ad)).max(1)
    return dict(rho_mean=float(rho.mean()), rho_max=float(rho.max()), rho_frac_ge1=float((rho >= 1).mean()),
                Ainf_max=float(np.abs(AUU).sum(2).max()), rho_data_mean=float(rhod.mean()), rho_data_max=float(rhod.max()),
                Ainf_data_max=float(np.abs(Ad).sum(2).max()))


def make_eval(cr, D, cfg):
    rng = np.random.default_rng(cfg["data_seed"] + 7)
    idx = rng.choice(cfg["n_train"], cfg["n_eval"], replace=False)
    ev = dict(X=D["Xtr"][idx], obsN=cr.subsets[rng.integers(0, len(cr.subsets), cfg["n_eval"])])
    nte, obs4 = cfg["n_test"], []
    for k in range(1, cr.N):
        o = np.ones((nte, cr.N), bool)
        for r in range(nte):
            o[r, rng.choice(cr.N, k, replace=False)] = False
        obs4.append(o)
    ev["obs4"] = np.concatenate(obs4)
    ev["Xte4"] = np.tile(D["Xte"], (cr.N - 1, 1))
    ev["obs_mix"] = cr.subsets[rng.integers(0, len(cr.subsets), nte)]
    return ev


DATA = make_data(CFG)
CR5 = Crystal(CFG["N"], CFG["d"], tok=CFG["N"] - 1)
EVAL = make_eval(CR5, DATA, CFG)


# ------------------------------------------------------------------------------------------------
# gradient checks
# ------------------------------------------------------------------------------------------------
def gradient_checks():
    cr = CR5
    rng = np.random.default_rng(99)
    res = {}
    theta = cr.init(rng, 0.25)
    theta[2] = 0.3 * rng.standard_normal(cr.D)
    act = np.concatenate([cr.maskW.ravel() > 0, cr.maskMo.ravel() > 0, np.ones(cr.D, bool)])
    idx_act = np.flatnonzero(act)
    data = DATA["Xtr"][:6]
    obsN = cr.subsets[[3, 9, 14, 20, 26, 29]]
    for name, adj in (("complete graph", None), ("random configuration", (rng.random((cr.N, cr.N)) < 0.5) * cr.adj_full)):
        S = cr.S(adj)

        def loss(v):
            W, Mo, b = unflat(cr, v)
            Weff = W * S
            obsD = np.repeat(obsN, cr.d, axis=1)
            x, out, h, info = cr.solve(data, obsD, Weff.T.copy(), Mo.T.copy(), b, tol=1e-14, cap=5000)
            per, _ = cr.loss_du(out, data, (~obsD).astype(float), (~obsN).astype(float))
            return per.mean()
        per, g, info = cr.exact_grad(theta, S, data, obsN, tol=1e-14, cap=5000)
        per2, g2, _ = cr.exact_grad(theta, S, data, obsN, tol=1e-14, cap=5000, direct=True)
        gv, v0 = flat(g), flat(theta)
        coords = rng.choice(idx_act, 200, replace=False)
        eps = 1e-6
        fd = np.zeros(len(coords))
        for j, c in enumerate(coords):
            e = np.zeros_like(v0); e[c] = eps
            fd[j] = (loss(v0 + e) - loss(v0 - e)) / (2 * eps)
        dirs = []
        for _ in range(5):
            u = np.zeros_like(v0); u[idx_act] = rng.standard_normal(len(idx_act)); u /= np.linalg.norm(u)
            dfd = (loss(v0 + 1e-5 * u) - loss(v0 - 1e-5 * u)) / 2e-5
            dirs.append(abs(dfd - gv @ u) / abs(gv @ u))
        res[name] = dict(n_coordinates=200, max_abs_err=float(np.abs(fd - gv[coords]).max()),
                         rel_err=float(np.linalg.norm(fd - gv[coords]) / np.linalg.norm(gv[coords])),
                         max_rel_err_5_random_directions=float(max(dirs)), forward_sweeps=info["it"], adjoint_sweeps=info["adj_it"],
                         iterative_vs_direct_adjoint_rel_diff=float(np.linalg.norm(gv - flat(g2)) / np.linalg.norm(gv)),
                         grad_norm=float(np.linalg.norm(gv)))
    # literal rule against the dense formula B^T (I - A^T)^{-1} r with A, B from finite differences of F (one sample)
    S = cr.S()
    x1 = DATA["Xtr"][7:8]
    v0 = flat(theta)

    def Fv(v, x):
        W, Mo, b = unflat(cr, v)
        return cr.F(x, (W * S).T, Mo.T, b)[0][0]
    eps = 1e-6
    A = np.zeros((cr.D, cr.D)); Bm = np.zeros((cr.D, len(idx_act)))
    for j in range(cr.D):
        e = np.zeros((1, cr.D)); e[0, j] = eps
        A[:, j] = (Fv(v0, x1 + e) - Fv(v0, x1 - e)) / (2 * eps)
    for j, c in enumerate(idx_act):
        e = np.zeros_like(v0); e[c] = eps
        Bm[:, j] = (Fv(v0 + e, x1) - Fv(v0 - e, x1)) / (2 * eps)
    xh = Fv(v0, x1)
    r = xh - x1[0]
    t = cr.tsl
    kk = x1[0, t].argmax()
    r[t] = 0.0; r[t.start + kk] = -1.0 / xh[t.start + kk]                 # d(-log p_k)/dp
    g_dense = Bm.T @ np.linalg.solve(np.eye(cr.D) - A.T, r)
    g0_dense = Bm.T @ r
    per, g_tf, g_lit = cr.data_grads(theta, S, x1)
    res["literal rule vs dense B^T (I-A^T)^{-1} r (A, B by finite differences)"] = dict(
        rel_err_literal=float(np.linalg.norm(flat(g_lit)[idx_act] - g_dense) / np.linalg.norm(g_dense)),
        rel_err_teacher_forced=float(np.linalg.norm(flat(g_tf)[idx_act] - g0_dense) / np.linalg.norm(g0_dense)),
        n_parameters=int(len(idx_act)))
    return res


# ------------------------------------------------------------------------------------------------
# B1
# ------------------------------------------------------------------------------------------------
def diagnostics(cr, theta, ev, kappa, eta_ref=0.01, direct=False):
    S = cr.S()
    o = {}
    Xe, Oe = ev["X"], ev["obsN"]
    nh = Xe.shape[0] // 2
    parts, nonconv, its = [], [], []
    for sl in (slice(0, nh), slice(nh, 2 * nh)):
        per, g, info = cr.exact_grad(theta, S, Xe[sl], Oe[sl], direct=direct)
        its.append(info["its"].mean())
        pt, gt, gl = cr.data_grads(theta, S, Xe[sl], direct=direct)
        parts.append((per.mean(), flat(g), pt.mean(), flat(gt), flat(gl), info["it"]))
        nonconv.append((info["errs"] >= 1e-10).mean())
    o["eval_frac_nonconverged"] = float(np.mean(nonconv))
    o["eval_its_mean"] = float(np.mean(its))
    (l1, e1, t1, f1, q1, i1), (l2, e2, t2, f2, q2, i2) = parts
    gex, gtf, glit = 0.5 * (e1 + e2), 0.5 * (f1 + f2), 0.5 * (q1 + q2)
    o["L_mask"], o["L_tf"] = 0.5 * (l1 + l2), 0.5 * (t1 + t2)
    o["gex_sq"], o["gex_cross"] = gex @ gex, e1 @ e2          # cross: unbiased for ||E g||^2 (two independent halves)
    o["gtf_sq"], o["gtf_cross"] = gtf @ gtf, f1 @ f2
    o["glit_sq"], o["glit_cross"] = glit @ glit, q1 @ q2
    th = flat(theta)
    def gmap(gv):                                              # gradient mapping (theta - Pi(theta - eta g)) / eta
        tp = unflat(cr, th - eta_ref * gv)
        project(cr, tp[0], tp[1], kappa)
        return (th - flat(tp)) / eta_ref
    for nm, gv, ga, gb in (("ex", gex, e1, e2), ("tf", gtf, f1, f2), ("lit", glit, q1, q2)):
        dv = gmap(gv)
        o["G%s_sq" % nm] = dv @ dv
        o["G%s_cross" % nm] = gmap(ga) @ gmap(gb)              # (nearly) unbiased: two independent halves
    o["cos_lit_tf"], o["cos_lit_ex"], o["cos_tf_ex"] = cosine(glit, gtf), cosine(glit, gex), cosine(gtf, gex)
    o["ratio_lit_tf"] = float(np.linalg.norm(glit) / np.linalg.norm(gtf))
    o["fwd_sweeps"] = max(i1, i2)
    beta = node_bound(cr, theta[0], theta[1])
    o["bound_max"] = beta.max()
    o["n_active"] = int((beta > 0.999999 * kappa).sum()) if kappa is not None else 0
    o["theta_norm"] = np.linalg.norm(th)
    o.update(rho_stats(cr, theta, S, Xe[:128], Oe[:128]))
    out, info = infer(cr, theta, S, ev["Xte4"], ev["obs4"])
    nte = ev["Xte4"].shape[0] // (cr.N - 1)
    for k in range(1, cr.N):
        sl = slice((k - 1) * nte, k * nte)
        m = metrics(cr, out[sl], ev["Xte4"][sl], ev["obs4"][sl])
        o["mse_k%d" % k], o["acc_k%d" % k], o["ce_k%d" % k] = m["mse"], m["acc"], m["ce"]
    return {k: float(v) for k, v in o.items()}


def eval_loss(cr, theta, ev, tol=1e-10, cap=500):
    """the loss of the splits on the evaluation observations, one split for each: L_mask of `diagnostics`, alone"""
    W, Mo, b = theta
    Weff = W * cr.S()
    Wt, Mot = np.ascontiguousarray(Weff.T), np.ascontiguousarray(Mo.T)
    Xe, Oe = ev["X"], ev["obsN"]
    nh = Xe.shape[0] // 2
    parts = []
    for sl in (slice(0, nh), slice(nh, 2 * nh)):
        obsD = np.repeat(Oe[sl], cr.d, axis=1)
        x, out, h, info = cr.solve(Xe[sl], obsD, Wt, Mot, b, tol, cap)
        per, du = cr.loss_du(out, Xe[sl], (~obsD).astype(float), (~Oe[sl]).astype(float))
        parts.append(per.mean())
    return float(0.5 * (parts[0] + parts[1]))


def task_train(a):
    """One SGD run.  a = dict(rule, seed, kappa[, eta0, T, tau, rec, found_only, more, jump]).  kappa = None: no rescaling.
    Without a certificate (kappa None or >= 1) the adjoint systems are solved directly instead of iteratively.  If
    a has the key found_only (rule "exact"), the trajectory also keeps the norm of the direction over the steps at
    which every solution of the batch was found, and with found_only = True the observations whose solution was not
    found are left out of the direction.  If a has the key more, an observation whose solution was not found within
    the cap of sweeps is iterated up to `more` sweeps in all, and the trajectory also keeps the share of the
    observations that were not found within the cap (train_nonconv_cap); train_nonconv is then the share that was
    not found within `more` sweeps.  If a has the key jump, then for every step whose direction has a norm above
    a["jump"] the loss on the evaluation observations is computed before and after the step, and the result has
    the list "jumps" of these steps (step, norm, the two losses, whether every solution of the batch was found,
    and whether every one was found within the cap of sweeps).  This changes nothing in the run."""
    cfg, cr, ev = CFG, CR5, EVAL
    rule, seed, kappa = a["rule"], a["seed"], a["kappa"]
    eta0, T, tau, rec = a.get("eta0", cfg["eta0"]), a.get("T", cfg["T_B1"]), a.get("tau", cfg["tau"]), a.get("rec", cfg["rec"])
    direct = kappa is None or kappa >= 1.0
    theta = cr.init(np.random.default_rng([seed, 0]), tau)
    project(cr, theta[0], theta[1], kappa)
    rngb, rngm = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    S, Xtr, B = cr.S(), DATA["Xtr"], cfg["batch"]
    traj, prev = {}, [flat(theta)]
    win = dict(loss=[], sweeps=[], nonconv=[], gnorm=[])
    found_only, more = a.get("found_only", False), a.get("more", 0)
    if "found_only" in a:
        win["gnorm_found"] = []
    if "more" in a:
        win["nonconv_cap"] = []
    jump, jumps = a.get("jump"), []
    t_cpu, status = time.time(), "completed"

    def record(t):
        dg = diagnostics(cr, theta, ev, kappa, direct=direct)
        cur = flat(theta)
        dg["dtheta"] = float(np.linalg.norm(cur - prev[0])); prev[0] = cur; dg["t"] = t
        for k in win:
            dg["train_%s_mean" % k] = float(np.mean(win[k])) if win[k] else float("nan")
            dg["train_%s_max" % k] = float(np.max(win[k])) if win[k] else float("nan")
            win[k] = []
        for k, v in dg.items():
            traj.setdefault(k, []).append(v)
    t = 0
    try:
        for t in range(T):
            if t % rec == 0:
                record(t)
            eta = eta0 / math.sqrt(1.0 + t / cfg["t0"])
            data = Xtr[rngb.integers(0, Xtr.shape[0], B)]
            obsN = cr.subsets[rngm.integers(0, len(cr.subsets), B)]      # drawn for every rule (aligned random streams)
            if rule == "exact":
                per, g, info = cr.exact_grad(theta, S, data, obsN, direct=direct, found_only=found_only, more=more)
                win["sweeps"].append(info["it"]); win["nonconv"].append(float((info["errs"] >= cfg["tol"]).mean()))
                if "nonconv_cap" in win:
                    win["nonconv_cap"].append(float((info.get("errs_cap", info["errs"]) >= cfg["tol"]).mean()))
                if "gnorm_found" in win and info["errs"].max() < cfg["tol"]:
                    win["gnorm_found"].append(float(np.linalg.norm(flat(g))))
            else:
                per, g_tf, g_lit = cr.data_grads(theta, S, data, literal=(rule == "literal"), direct=direct)
                g = g_lit if rule == "literal" else g_tf
            win["loss"].append(float(per.mean())); win["gnorm"].append(float(np.linalg.norm(flat(g))))
            big = jump is not None and win["gnorm"][-1] > jump
            if big:
                before = eval_loss(cr, theta, ev)
            for a_, ga in zip(theta, g):
                a_ -= eta * ga
            project(cr, theta[0], theta[1], kappa)
            if not all(np.isfinite(a_).all() for a_ in theta):
                status = "non-finite parameters at step %d" % t
                break
            if big:
                jumps.append(dict(step=t, norm=win["gnorm"][-1], loss_before=before, loss_after=eval_loss(cr, theta, ev),
                                  found=bool(rule != "exact" or info["errs"].max() < cfg["tol"]),
                                  found_within_cap=bool(rule != "exact" or info.get("errs_cap", info["errs"]).max() < cfg["tol"])))
        if status == "completed":
            record(T)
    except np.linalg.LinAlgError:
        status = "singular linear system at step %d" % t
    fin = final_eval(cr, theta, S, DATA["Xte"]) if status == "completed" else None
    res = dict(rule=rule, seed=seed, kappa=kappa, eta0=eta0, T=T, tau=tau, status=status, traj=traj, final=fin,
               theta=[x.copy() for x in theta], cpu=time.time() - t_cpu)
    if jump is not None:
        res["jumps"] = jumps
    return res


def loglog_slope(t, y, tmin):
    t, y = np.asarray(t, float), np.asarray(y, float)
    m = (t >= tmin) & (y > 0)
    return float(np.polyfit(np.log(t[m]), np.log(y[m]), 1)[0]) if m.sum() >= 3 else float("nan")


def ms(v):
    v = np.asarray(v, float)
    return [float(np.mean(v)), float(np.std(v))]


def summarize_B1(runs):
    out = {}
    for rule in RULES:
        rr = [r for r in runs if r["rule"] == rule]
        tr = [r["traj"] for r in rr]
        t = tr[0]["t"]
        s = dict(n_seeds=len(rr))
        for key in ("L_mask", "L_tf", "gex_sq", "gex_cross", "Gex_sq", "glit_sq", "glit_cross", "Glit_sq", "gtf_sq", "gtf_cross",
                    "Gtf_sq", "cos_lit_tf", "cos_lit_ex", "cos_tf_ex", "ratio_lit_tf", "dtheta", "theta_norm", "n_active",
                    "bound_max", "rho_mean", "rho_max", "Ainf_max", "rho_data_mean", "rho_data_max", "fwd_sweeps"):
            s["final_" + key] = ms([x[key][-1] for x in tr])
        for key in ("L_mask", "L_tf", "gex_sq", "Gex_sq", "glit_sq", "Glit_sq", "gtf_sq", "Gtf_sq", "dtheta"):
            s["first_" + key] = ms([x[key][1 if key == "dtheta" else 0] for x in tr])
        for key in ("cos_lit_tf", "cos_lit_ex", "cos_tf_ex", "ratio_lit_tf"):
            s["traj_mean_" + key] = ms([np.mean(x[key][1:]) for x in tr])
            s["traj_min_" + key] = ms([np.min(x[key][1:]) for x in tr])
        for key in ("gex_sq", "Gex_sq", "glit_sq", "Glit_sq", "gtf_sq", "Gtf_sq", "dtheta"):
            s["slope_" + key] = ms([loglog_slope(x["t"], x[key], 1000 if not QUICK else 200) for x in tr])
        for key in ("Gex_cross", "Glit_cross", "Gtf_cross"):
            s["first_" + key] = ms([x[key][0] for x in tr])
        for key in ("gex_cross", "glit_cross", "gtf_cross", "Gex_cross", "Glit_cross", "Gtf_cross"):     # unbiased estimates
            s["lastquarter_" + key] = ms([np.mean(x[key][-len(t) // 4:]) for x in tr])
        for key in ("gex_sq", "Gex_sq", "glit_sq", "Glit_sq", "gtf_sq", "Gtf_sq"):
            s["lastquarter_" + key] = ms([np.mean(x[key][-len(t) // 4:]) for x in tr])
        for key in ("Gex_cross", "Glit_cross", "Gtf_cross"):     # slope of block means (8 blocks of the records t >= 1000)
            sl = []
            for x in tr:
                tt, yy = np.asarray(x["t"], float), np.asarray(x[key], float)
                m = tt >= (1000 if not QUICK else 200)
                nb = max(1, min(8, int(m.sum())))
                tb = [c.mean() for c in np.array_split(tt[m], nb)]; yb = [c.mean() for c in np.array_split(yy[m], nb)]
                sl.append(loglog_slope(tb, yb, 0))
            s["slope_" + key] = ms(sl)
        for k in range(4):
            s["test_mse_k%d" % (k + 1)] = ms([r["final"]["mse"][k] for r in rr])
            s["test_acc_k%d" % (k + 1)] = ms([r["final"]["acc"][k] for r in rr])
            s["test_ce_k%d" % (k + 1)] = ms([r["final"]["ce"][k] for r in rr])
        s["test_crit"] = ms([r["final"]["crit"] for r in rr])
        s["cpu_seconds"] = ms([r["cpu"] for r in rr])
        out[rule] = s
    return out


def segment_test(cr, th_a, th_b, ev, kappa):
    """masked criterion (evaluation batch) along theta(s) = (1 - s) th_a + s th_b, without any rescaling, and the
    directional derivative at s = 0 from the exact gradient: is there a feasible descent direction at th_a?"""
    S, Xe, Oe = cr.S(), ev["X"], ev["obsN"]
    rows = []
    slope0 = None
    for sf in (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0):
        th = [(1.0 - sf) * a + sf * b for a, b in zip(th_a, th_b)]
        per, g, info = cr.exact_grad(th, S, Xe, Oe)
        if sf == 0.0:
            slope0 = float(flat(g) @ (flat(th_b) - flat(th_a)))
        rows.append(dict(s=sf, L_mask=float(per.mean()), bound_max=float(node_bound(cr, th[0], th[1]).max())))
    return dict(directional_derivative_at_0=slope0, path=rows, feasible=bool(max(r["bound_max"] for r in rows) <= kappa * (1 + 1e-9)),
                distance=float(np.linalg.norm(flat(th_b) - flat(th_a))))


# ------------------------------------------------------------------------------------------------
# B3: transfiguration
# ------------------------------------------------------------------------------------------------
LS5 = np.array([s for s in range(5) for i in range(5) if i != s])
LI5 = np.array([i for s in range(5) for i in range(5) if i != s])
NCONF = 2 ** 20


def int_to_bits(v):
    return ((int(v) >> np.arange(20)) & 1).astype(float)


def adj_from_bits(bits):
    adj = np.zeros((5, 5))
    adj[LS5, LI5] = bits                       # adj[s, i] = 1 iff the directed interlink i -> s is on
    return adj


def exp_B3a():
    rng = np.random.default_rng(31)
    T, reps = 1000, 200
    distinct = [len(np.unique(rng.integers(0, NCONF, T))) for _ in range(reps)]

    def cover(reps):
        ts = np.zeros(reps, int)
        for r in range(reps):
            first = rng.integers(0, 2, 20)
            seen = np.zeros(20, bool)
            t = 1
            while not seen.all():
                t += 1
                seen |= rng.integers(0, 2, 20) != first
            ts[r] = t
        return ts
    c200, c20k = cover(reps), cover(20000)
    cdf = lambda t: (1.0 - 2.0 ** (1 - t)) ** 20 if t >= 1 else 0.0
    exact_mean = sum(1.0 - cdf(t) for t in range(0, 200))
    exact_q95 = next(t for t in range(1, 200) if cdf(t) >= 0.95)
    return dict(T=T, repetitions=reps, n_configurations=NCONF,
                distinct_mean=float(np.mean(distinct)), distinct_std=float(np.std(distinct)), distinct_min=int(np.min(distinct)),
                distinct_expected=NCONF * (1.0 - (1.0 - 1.0 / NCONF) ** T), fraction_of_C_visited=float(np.mean(distinct)) / NCONF,
                cover_mean_200=float(c200.mean()), cover_q95_200=float(np.quantile(c200, 0.95)), cover_max_200=int(c200.max()),
                cover_mean_20000=float(c20k.mean()), cover_q95_20000=float(np.quantile(c20k, 0.95)),
                cover_mean_exact=exact_mean, cover_q95_exact=exact_q95,
                updates_per_interlink_expected=T / 2)


def train_configured(cr, seed, T, cfg_fn, on_step=None, kappa="default", eta0=None):
    """rule (i) with a configuration (set of active interlinks) supplied per step by cfg_fn(t) -> 20 bits."""
    cfg = CFG
    kappa = cfg["kappa"] if kappa == "default" else kappa
    eta0 = cfg["eta0"] if eta0 is None else eta0
    direct = kappa is None or kappa >= 1.0
    theta = cr.init(np.random.default_rng([seed, 0]), cfg["tau"])
    project(cr, theta[0], theta[1], kappa)
    rngb, rngm = np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
    Xtr, B = DATA["Xtr"], cfg["batch"]
    for t in range(T):
        eta = eta0 / math.sqrt(1.0 + t / cfg["t0"])
        bits = cfg_fn(t)
        S = cr.S(adj_from_bits(bits))
        data = Xtr[rngb.integers(0, Xtr.shape[0], B)]
        obsN = cr.subsets[rngm.integers(0, len(cr.subsets), B)]
        per, g, info = cr.exact_grad(theta, S, data, obsN, direct=direct)
        for a, ga in zip(theta, g):
            a -= eta * ga
        project(cr, theta[0], theta[1], kappa)
        if on_step is not None:
            on_step(t, eta, bits, float(per.mean()))
    return theta


def task_B3b_train(arg):
    mode, seed = arg[:2]
    kappa, eta0 = (arg[2], arg[3]) if len(arg) > 2 else ("default", None)
    rngc = np.random.default_rng([seed, 3])
    T = CFG["T_B3b"]
    pool = rngc.integers(0, NCONF, CFG["pool_size"])
    visited = []

    def cfg_fn(t):
        c = int(rngc.integers(0, NCONF)) if mode == "uniform" else (int(pool[rngc.integers(0, len(pool))]) if mode == "pool" else NCONF - 1)
        visited.append(c)
        return int_to_bits(c)
    t0 = time.time()
    theta = train_configured(CR5, seed, T, cfg_fn, kappa=kappa, eta0=eta0)
    return dict(mode=mode, theta=theta, visited=visited, pool=[int(c) for c in pool], cpu=time.time() - t0)


def eval_configs(cr, theta, confs, Xte, obsN):
    res = np.zeros((len(confs), 5))
    for j, c in enumerate(confs):
        bits = int_to_bits(c)
        out, info = infer(cr, theta, cr.S(adj_from_bits(bits)), Xte, obsN)
        m = metrics(cr, out, Xte, obsN)
        res[j] = (m["crit"], m["mse"], m["acc"], bits.sum(), (info["errs"] >= 1e-10).mean())
    return res


def bits_to_int(bits):
    return int((np.asarray(bits).astype(np.int64) << np.arange(20)).sum())


def exp_B3b(trained, kappa, seed=0):
    cr, cfg = CR5, CFG
    rng = np.random.default_rng(77)
    uni, comp, pool = trained["uniform"], trained["complete"], trained["pool"]
    vis_set = set(uni["visited"])
    nE = cfg["n_cfg_eval"]
    vis = [int(c) for c in rng.choice(np.array(sorted(vis_set)), nE, replace=False)]
    forbidden = vis_set | set(pool["pool"])
    unv = []
    for c in vis:                   # never-visited partner with the same number of active links (random permutation of the bits)
        for attempt in range(1000):
            cc = bits_to_int(rng.permutation(int_to_bits(c)))
            if cc not in forbidden and cc not in unv:
                break
        else:
            cc = next(x for x in (int(rng.integers(0, NCONF)) for _ in range(10 ** 6)) if x not in forbidden and x not in unv)
        unv.append(cc)
    Xte, obsN = DATA["Xte"], EVAL["obs_mix"]
    init = cr.init(np.random.default_rng([seed, 0]), cfg["tau"])
    project(cr, init[0], init[1], kappa)
    out = dict(kappa=kappa, T=cfg["T_B3b"], n_distinct_visited=len(vis_set), fraction_visited=len(vis_set) / NCONF, n_eval_configs=nE,
               note="test criterion = mean over the 1000 test samples (fixed random observation masks, same for every configuration) "
                    "of the loss on the free nodes; never-visited configurations are matched to the visited ones in the number of "
                    "active links; DiD = (visited - never visited) of the per-configuration difference to the complete-graph-only model")
    stat = lambda a: dict(mean=float(a.mean()), std=float(a.std(ddof=1)), se=float(a.std(ddof=1) / math.sqrt(len(a))))
    models = (("transfigured (uniform policy)", uni["theta"]), ("complete graph only", comp["theta"]),
              ("pool of %d configurations" % cfg["pool_size"], pool["theta"]), ("untrained (initialisation)", init))
    ev = {name: dict(vis=eval_configs(cr, th, vis, Xte, obsN), unv=eval_configs(cr, th, unv, Xte, obsN),
                     full=eval_configs(cr, th, [NCONF - 1], Xte, obsN)[0], pool=eval_configs(cr, th, pool["pool"], Xte, obsN))
          for name, th in models}
    ctrl = ev["complete graph only"]
    for name, th in models:
        rv, ru, rc, rp = ev[name]["vis"], ev[name]["unv"], ev[name]["full"], ev[name]["pool"]
        e = dict(complete_graph=dict(crit=float(rc[0]), mse=float(rc[1]), acc=float(rc[2])))
        for j, key in enumerate(("crit", "mse", "acc")):
            a, b = rv[:, j], ru[:, j]
            se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            e[key] = dict(visited=stat(a), never_visited=stat(b), diff=float(a.mean() - b.mean()), diff_se=float(se),
                          diff_t=float((a.mean() - b.mean()) / se) if se > 0 else float("nan"))
        allr = np.concatenate([rv, ru])
        e["corr_crit_vs_n_active_links"] = float(np.corrcoef(allr[:, 0], allr[:, 3])[0, 1])
        e["mean_active_links_visited"], e["mean_active_links_never_visited"] = float(rv[:, 3].mean()), float(ru[:, 3].mean())
        e["fraction_nonconverged_samples_mean"], e["fraction_nonconverged_samples_max"] = float(allr[:, 4].mean()), float(allr[:, 4].max())
        if name != "complete graph only":            # difference-in-differences against the control (paired by configuration)
            dv, du = rv[:, 0] - ctrl["vis"][:, 0], ru[:, 0] - ctrl["unv"][:, 0]
            se = math.sqrt(dv.var(ddof=1) / len(dv) + du.var(ddof=1) / len(du))
            e["crit_minus_control"] = dict(visited=stat(dv), never_visited=stat(du), DiD=float(dv.mean() - du.mean()), DiD_se=float(se))
        if name.startswith("pool"):
            e["own_pool"] = {key: stat(rp[:, j]) for j, key in enumerate(("crit", "mse", "acc"))}
            e["own_pool"]["mean_active_links"] = float(rp[:, 3].mean())
            dp, du = rp[:, 0] - ctrl["pool"][:, 0], ru[:, 0] - ctrl["unv"][:, 0]
            se = math.sqrt(dp.var(ddof=1) / len(dp) + du.var(ddof=1) / len(du))
            e["own_pool"]["crit_minus_control"] = dict(own_pool=stat(dp), never_visited=stat(du), DiD=float(dp.mean() - du.mean()), DiD_se=float(se))
        out[name] = e
    return out


def task_B3c(arg):
    lam, ratio, seed = arg
    cr, cfg = CR5, CFG
    T = cfg["T_B3c"]
    rngc = np.random.default_rng([seed, 4])
    phi = np.zeros(20)
    st = dict(baseline=None, loss=[], nact=[])
    traj = dict(t=[], H_bits=[], perplexity=[], log2_perplexity=[], p_mean=[], p_min=[], p_max=[], loss_window=[], active_links_window=[])

    def H_of(p):
        q = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-(q * np.log2(q) + (1 - q) * np.log2(1 - q)).sum())

    def rec(t):
        p = 1.0 / (1.0 + np.exp(-phi))
        H = H_of(p)
        traj["t"].append(t); traj["H_bits"].append(H); traj["perplexity"].append(2.0 ** H); traj["log2_perplexity"].append(H)
        traj["p_mean"].append(float(p.mean())); traj["p_min"].append(float(p.min())); traj["p_max"].append(float(p.max()))
        traj["loss_window"].append(float(np.mean(st["loss"])) if st["loss"] else float("nan"))
        traj["active_links_window"].append(float(np.mean(st["nact"])) if st["nact"] else float("nan"))
        st["loss"], st["nact"] = [], []
    cur = {}

    def cfg_fn(t):
        if t % cfg["rec"] == 0:
            rec(t)
        p = 1.0 / (1.0 + np.exp(-phi))
        c = (rngc.random(20) < p).astype(float)
        cur["p"], cur["c"] = p, c
        return c

    def on_step(t, eta, bits, loss):
        R = -loss - lam * bits.sum()
        if st["baseline"] is None:
            st["baseline"] = R
        phi[:] += ratio * eta * (R - st["baseline"]) * (bits - cur["p"])       # REINFORCE, grad log pi(c) = c - p
        st["baseline"] = 0.95 * st["baseline"] + 0.05 * R
        st["loss"].append(loss); st["nact"].append(bits.sum())
    t0 = time.time()
    theta = train_configured(cr, seed, T, cfg_fn, on_step)
    rec(T)
    p = 1.0 / (1.0 + np.exp(-phi))
    keep = np.full((5, 5), np.nan)
    keep[LS5, LI5] = p
    Xte, obsN = DATA["Xte"], EVAL["obs_mix"]
    rnge = np.random.default_rng([seed, 5])
    samp = [(rnge.random(20) < p).astype(float) for _ in range(50)]
    ev_pol = np.mean([metrics(cr, infer(cr, theta, cr.S(adj_from_bits(c)), Xte, obsN)[0], Xte, obsN)["crit"] for c in samp])
    mapc = (p > 0.5).astype(float)
    ev_map = metrics(cr, infer(cr, theta, cr.S(adj_from_bits(mapc)), Xte, obsN)[0], Xte, obsN)["crit"]
    ev_full = metrics(cr, infer(cr, theta, cr.S(), Xte, obsN)[0], Xte, obsN)["crit"]
    return dict(lam=lam, policy_step_ratio=ratio, seed=seed, traj=traj, final_keep_prob_target_row_source_col=keep.tolist(),
                final_keep_prob_sorted=np.sort(p).tolist(), n_links_p_gt_half=int(mapc.sum()),
                test_crit_policy_mean=float(ev_pol), test_crit_map_config=float(ev_map), test_crit_complete_graph=float(ev_full),
                cpu=time.time() - t0)


# ------------------------------------------------------------------------------------------------
# B4: absorbing inputs / a sixth node
# ------------------------------------------------------------------------------------------------
def pattern_eval(cr, theta, S, X, obs_nodes):
    """observe exactly the nodes in obs_nodes; returns per-node MSE (free continuous nodes), token acc/CE, raw output."""
    n = X.shape[0]
    m = np.zeros(cr.N, bool); m[list(obs_nodes)] = True
    obsN = np.tile(m, (n, 1))
    out, info = infer(cr, theta, S, X, obsN)
    sq = ((out - X) ** 2).reshape(n, cr.N, cr.d).mean((0, 2))
    node_mse = [float(sq[s]) if (cr.cont[s] and not m[s]) else None for s in range(cr.N)]
    acc = ce = None
    if cr.tok is not None and not m[cr.tok]:
        p, oh = out[:, cr.tsl], X[:, cr.tsl]
        acc = float((p.argmax(1) == oh.argmax(1)).mean())
        ce = float(-np.log(np.maximum((p * oh).sum(1), TINY)).mean())
    return dict(node_mse=node_mse, acc=acc, ce=ce, out=out, nonconv=float((info["errs"] >= 1e-10).mean()))


def project_new(cr6, W, Mo, kappa, new=5):
    """B4 projection: only the new node's blocks are rescaled (old blocks are frozen)."""
    N, d = cr6.N, cr6.d
    ar, wr = row_norms(cr6, W, Mo)
    a, w = ar[new].max(), wr[new].max()
    beta = cr6.L[new] * a * w
    rs = slice(new * d, (new + 1) * d)
    if beta > kappa:
        t = math.sqrt(kappa / beta)
        Mo[rs, rs] *= np.minimum(1.0, t * a / np.maximum(ar[new], TINY))[:, None]
        W[rs, :] *= np.repeat(np.minimum(1.0, t * w / np.maximum(wr[new], TINY)), d, axis=1)
    for s in range(N):
        if s != new:
            cap = kappa / (cr6.L[s] * max(ar[s].max(), TINY))           # frozen trunk M_s decides the cap for rows of M_{6s}
            W[s * d:(s + 1) * d, rs] *= np.minimum(1.0, cap / np.maximum(wr[s, :, new], TINY))[:, None]


def exp_B4(a):
    """a = dict(theta5, kappa, eta0, label).  kappa None: the model was trained without rescaling; the new node is then
    trained without rescaling as well (direct adjoint solves)."""
    cr, cfg = CR5, CFG
    theta5, kappa, eta0 = a["theta5"], a["kappa"], a["eta0"]
    direct = kappa is None
    d = cfg["d"]
    Xte, S5 = DATA["Xte"], CR5.S()
    res = dict(label=a["label"], kappa=kappa, eta0=eta0)
    worst = [0.0]
    # ---- part 1: token from continuous nodes; continuous nodes from the token (+ others)
    tokfrom = {}
    for m in range(1, 5):
        accs, ces, per = [], [], {}
        for obs in itertools.combinations(range(4), m):
            pe = pattern_eval(cr, theta5, S5, Xte, obs)
            worst[0] = max(worst[0], pe["nonconv"])
            accs.append(pe["acc"]); ces.append(pe["ce"]); per["+".join(str(o + 1) for o in obs)] = pe["acc"]
        tokfrom[str(m)] = dict(acc_mean=float(np.mean(accs)), acc_min=float(np.min(accs)), acc_max=float(np.max(accs)),
                               ce_mean=float(np.mean(ces)), per_subset_acc=per)
    res["token_from_m_continuous_nodes"] = tokfrom
    contfrom = {}
    for m in range(0, 4):
        with_tok, without = [], []
        for obs in itertools.combinations(range(4), m):
            pe = pattern_eval(cr, theta5, S5, Xte, list(obs) + [4])
            with_tok += [v for v in pe["node_mse"] if v is not None]
            if m > 0:
                pe = pattern_eval(cr, theta5, S5, Xte, list(obs))
                without += [v for v in pe["node_mse"] if v is not None]
        contfrom[str(m)] = dict(mse_token_plus_m_continuous=float(np.mean(with_tok)),
                                mse_m_continuous_without_token=float(np.mean(without)) if without else None)
    res["continuous_from_token_plus_m_continuous"] = contfrom
    res["part1_max_fraction_nonconverged_samples"] = worst[0]
    # ---- part 2: a sixth node
    cr6 = Crystal(6, d, tok=4)
    rng = np.random.default_rng([0, 6])
    D5, D6 = 5 * d, 6 * d
    W6, Mo6, b6 = np.zeros((D6, D6)), np.zeros((D6, D6)), np.zeros(D6)
    W6[:D5, :D5], Mo6[:D5, :D5], b6[:D5] = theta5[0], theta5[1], theta5[2]
    W6[D5:, :D5] = cfg["tau"] * rng.standard_normal((d, D5))            # incoming interlinks M_{i6}; outgoing M_{6s} start at 0
    Mo6[D5:, D5:] = cfg["tau"] * rng.standard_normal((d, d))
    theta6 = [W6, Mo6, b6]
    if kappa is not None:
        project_new(cr6, W6, Mo6, kappa)
    X6tr = np.concatenate([DATA["Xtr"], DATA["X6tr"]], 1); X6te = np.concatenate([Xte, DATA["X6te"]], 1)
    S6 = cr6.S()
    old_out = {tuple(m): infer(cr, theta5, S5, Xte, np.tile(m, (len(Xte), 1)))[0] for m in cr.subsets}
    rngb, rngm = np.random.default_rng([0, 7]), np.random.default_rng([0, 8])
    T, B = cfg["T_B4"], cfg["batch"]
    new = slice(D5, D6)
    t0 = time.time()
    curve = []
    for t in range(T):
        eta = eta0 / math.sqrt(1.0 + t / cfg["t0"])
        data = X6tr[rngb.integers(0, X6tr.shape[0], B)]
        obsN = cr6.subsets[rngm.integers(0, len(cr6.subsets), B)]
        per, g, info = cr6.exact_grad(theta6, S6, data, obsN, direct=direct)
        W6[new, :D5] -= eta * g[0][new, :D5]                            # only the new node's own matrices move
        W6[:D5, new] -= eta * g[0][:D5, new]
        Mo6[new, new] -= eta * g[1][new, new]
        b6[new] -= eta * g[2][new]
        if kappa is not None:
            project_new(cr6, W6, Mo6, kappa)
        curve.append(float(per.mean()))
    res["new_node_training"] = dict(steps=T, cpu=time.time() - t0, loss_first_100=float(np.mean(curve[:100])), loss_last_100=float(np.mean(curve[-100:])),
                                    bound_max_6node=float(node_bound(cr6, W6, Mo6).max()),
                                    n_new_parameters=int(2 * d * D5 + d * d + d), n_frozen_parameters=int(20 * d * d + 5 * d * d + D5))
    frozen_ok = (W6[:D5, :D5].tobytes() == theta5[0].tobytes() and Mo6[:D5, :D5].tobytes() == theta5[1].tobytes()
                 and b6[:D5].tobytes() == theta5[2].tobytes())
    # (a) node 6 absent, structurally: the sub-crystal on the old nodes is instantiated from the extended model's blocks
    th_sub = [W6[:D5, :D5].copy(), Mo6[:D5, :D5].copy(), b6[:D5].copy()]
    bit_ok = all(infer(cr, th_sub, S5, Xte, np.tile(m, (len(Xte), 1)))[0].tobytes() == old_out[tuple(m)].tobytes() for m in cr.subsets)
    # (b) node 6 absent, by switching off its 10 interlinks inside the 48-dimensional system (zero blocks in the matmul)
    adj = cr6.adj_full.copy(); adj[5, :] = 0; adj[:, 5] = 0
    S6off = cr6.S(adj)
    maxdiff, n_exact = 0.0, 0
    for m in cr.subsets:
        o6 = infer(cr6, theta6, S6off, X6te, np.tile(np.append(m, False), (len(Xte), 1)))[0][:, :D5]
        maxdiff = max(maxdiff, float(np.abs(o6 - old_out[tuple(m)]).max()))
        n_exact += int(o6.tobytes() == old_out[tuple(m)].tobytes())
    res["old_predictions_when_node6_absent"] = dict(
        frozen_blocks_bitwise_identical=bool(frozen_ok), subcrystal_outputs_bitwise_identical_all_30_masks=bool(bit_ok),
        zero_padded_48dim_max_abs_diff=maxdiff, zero_padded_48dim_masks_bitwise_identical="%d of %d" % (n_exact, len(cr.subsets)))
    # errors
    pe_all = pattern_eval(cr6, theta6, S6, X6te, [0, 1, 2, 3, 4])
    pe_cont = pattern_eval(cr6, theta6, S6, X6te, [0, 1, 2, 3])
    pe_tok = pattern_eval(cr6, theta6, S6, X6te, [4])
    pe_6 = pattern_eval(cr6, theta6, S6, X6te, [5])
    single = [pattern_eval(cr, theta5, S5, Xte, [j]) for j in range(4)]
    res["node6_from_old"] = dict(mse_from_all_five_old=pe_all["node_mse"][5], mse_from_four_continuous=pe_cont["node_mse"][5],
                                 mse_from_token_only=pe_tok["node_mse"][5],
                                 max_fraction_nonconverged=max(pe_all["nonconv"], pe_cont["nonconv"], pe_tok["nonconv"], pe_6["nonconv"]),
                                 fraction_nonconverged_by_pattern=dict(all_five_old_observed=pe_all["nonconv"], four_continuous_observed=pe_cont["nonconv"],
                                                                       token_only_observed=pe_tok["nonconv"], node6_only_observed=pe_6["nonconv"]))
    res["old_from_node6_alone"] = dict(mse_continuous=float(np.mean(pe_6["node_mse"][:4])), token_acc=pe_6["acc"],
                                       reference_5node_model_from_one_old_continuous_node=dict(
                                           mse_continuous=float(np.mean([v for s in single for v in s["node_mse"] if v is not None])),
                                           token_acc=float(np.mean([s["acc"] for s in single]))))
    # old nodes among themselves: node 6 absent / present but unobserved / present and observed
    tab = {}
    for k in range(1, 5):
        acc = dict(absent=[0.0, 0, 0, 0], free=[0.0, 0, 0, 0], observed=[0.0, 0, 0, 0])
        for m in cr.subsets:
            if int((~m).sum()) != k:
                continue
            n = len(Xte)
            runs = (("absent", cr, theta5, S5, Xte, np.tile(m, (n, 1))),
                    ("free", cr6, theta6, S6, X6te, np.tile(np.append(m, False), (n, 1))),
                    ("observed", cr6, theta6, S6, X6te, np.tile(np.append(m, True), (n, 1))))
            for name, c, th, S, X, obsN in runs:
                out, _ = infer(c, th, S, X, obsN)
                sq = ((out - X) ** 2).reshape(n, c.N, d).sum(2)[:, :5]
                fc = (~obsN[:, :5]) & cr.cont[None, :]
                a = acc[name]
                a[0] += float(sq[fc].sum()); a[1] += int(fc.sum()) * d
                if not m[4]:
                    a[2] += int((out[:, cr.tsl].argmax(1) == X[:, cr.tsl].argmax(1)).sum()); a[3] += n
        tab[str(k)] = {name: dict(mse=a[0] / a[1] if a[1] else None, acc=a[2] / a[3] if a[3] else None) for name, a in acc.items()}
    res["old_nodes_k_missing__node6_absent_vs_free_vs_observed"] = tab
    return res


# ------------------------------------------------------------------------------------------------
# output
# ------------------------------------------------------------------------------------------------
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def save(R):
    tmp = OUT_JSON + ".tmp"
    with open(tmp, "w") as f:
        json.dump(clean(R), f, indent=1)
    os.replace(tmp, OUT_JSON)
    try:
        write_summary(clean(R))
    except Exception as e:                                   # the numbers are in the JSON even if the summary fails
        with open(OUT_MD, "w") as f:
            f.write("summary generation failed: %r\n" % (e,))


def write_summary(R):
    cfg = R["meta"]["config"]
    ref = R.get("data_refs") or {}
    L = []
    A = L.append
    f = lambda x, n=3: "n/a" if x is None else ("%." + str(n) + "f") % x
    g = lambda x, n=3: "n/a" if x is None else ("%." + str(n) + "g") % x
    pm = lambda v, n=3: "%s ± %s" % (f(v[0], n), f(v[1], n))
    avg = lambda xs: (sum(xs) / len(xs)) if xs else None
    sd = lambda xs: (sum((x - avg(xs)) ** 2 for x in xs) / len(xs)) ** 0.5 if xs else None
    RN = {"exact": "(i) exact", "literal": "(ii) literal CROSSDL", "tf": "(iii) teacher-forced"}

    def table(head, rows):
        A("| " + " | ".join(head) + " |")
        A("|" + "|".join(["---"] * len(head)) + "|")
        for r in rows:
            A("| " + " | ".join(str(c) for c in r) + " |")
        A("")
    K = cfg["kappa"]
    A("# Part B (learning): numerical experiments for *Super Deep Neural Crystals*")
    A("")
    A("Script `exp_learning.py` (numpy only, fixed seeds); all numbers in `results_learning.json`.")
    A("")
    A("Reproduce: `python3 exp_learning.py`, in this folder" + ("  (this file is from a `--quick` smoke run!)" if R["meta"]["quick"] else ""))
    if "wall_seconds" in R["meta"]:
        A("")
        A("Wall time of this run: **%.0f s** with %d worker processes (BLAS single-threaded)." % (R["meta"]["wall_seconds"], NPROC))
    A("")
    A("## 0. What exactly is implemented")
    A("")
    A("* **Data.** N = 5, d = 8, z ~ N(0, I_3). Nodes 1-4: x_s = tanh(C_s z + c_s) + 0.05 eps, entries of C_s ~ N(0, %.1f^2), of c_s ~ N(0, %.1f^2). "
      "Node 5 (token): class k ~ softmax(G z / 0.5), G entries ~ N(0, 1), observed as one-hot in R^8. %d training / %d test samples."
      % (cfg["C_scale"], cfg["c_scale"], cfg["n_train"], cfg["n_test"]))
    A("* **Model.** x_s = sig_s(M_s tanh((1/n_s) sum_{i->s} M_{is} x_i + b_s)), M_{is}, M_s in R^{8x8}, n_s = number of active incoming links "
      "(4 on the complete graph; a node without incoming link uses b_s only). sig_s = tanh for continuous nodes. For the token node the state "
      "*is* the read-out, x_5 = softmax(M_5 h_5) (class probabilities); clamped it is the one-hot vector. 1640 parameters.")
    A("* **Loss** of a sample with free set U: sum over free continuous nodes of 0.5 ||x_s - d_s||^2, plus cross-entropy -log x_5[k] if the token is free. "
      "\"MSE\" below is always the mean squared error *per coordinate*; \"criterion\" is this loss averaged over samples and observation patterns.")
    A("* **Contraction step** (after every update; \"projection-like\"). Per node beta_s = L_s ||M_s||_inf max_{i != s} ||M_{is}||_inf "
      "(max absolute row sums; L_s = 1 for tanh, 1/2 for the softmax, whose Jacobian diag(p) - p p^T has absolute row sums 2 p_i (1 - p_i) <= 1/2). "
      "With mean aggregation max_s beta_s bounds ||A||_inf for every observation mask *and every sub-configuration of links* (CLAIM 2, level 1). "
      "If beta_s > kappa: t = sqrt(kappa / beta_s); every row of M_s with l1-norm > t ||M_s||_inf is rescaled to that value, every row of every "
      "incoming M_{is} with l1-norm > t max_i ||M_{is}||_inf is rescaled to that value; all other rows, the biases and nodes with beta_s <= kappa are untouched. "
      "Afterwards beta_s = kappa. This is a retraction (identity on the feasible set), **not** the Euclidean projection.")
    A("* **Solvers.** Equilibrium: x_U <- F_U(x_U, d_O) from x_U = 0 (token: uniform), stop when the sup-norm update is < 1e-10, cap %d sweeps "
      "(converged samples are frozen). Adjoint (CLAIM 3): lambda = P(grad_x l + A^T lambda), solved by the analogous iteration when a certificate "
      "kappa < 1 is enforced, by a direct LU solve otherwise; it is written at the pre-activation so the token residual -e_k/p_k never appears explicitly." % cfg["cap"])
    A("* **Update rules.** (i) EXACT: per sample a uniformly random non-empty proper subset of observed nodes (30 patterns), equilibrium of the free nodes, "
      "loss on the free nodes, adjoint gradient. (ii) LITERAL: x = d everywhere, r = dl/dxhat on all 5 nodes, g = B^T (I - A^T)^{-1} r with the full 40x40 A at the data. "
      "(iii) TEACHER-FORCED: g0 = B^T r. Minibatch %d, eta_t = eta0 / sqrt(1 + t/%d), eta0 = %g, initial weights N(0, %.2f^2), b = 0; the three rules of a seed share "
      "initialisation and minibatch sequence." % (cfg["batch"], cfg["t0"], cfg["eta0"], cfg["tau"]))
    A("")
    if ref:
        A("**Reference numbers on the test set** (what the numbers below should be compared with):")
        A("")
        table(["quantity", "value"], [
            ["MSE of the training-mean predictor (nodes 1-4)", f(ref["mse_mean_predictor"], 4)],
            ["MSE of the class-conditional mean (optimal prediction from the token alone)", f(ref["mse_class_conditional_mean"], 4)],
            ["MSE of linear least squares from the four other nodes (k = 1)", f(ref["mse_linear_lstsq_k1"], 4)],
            ["noise floor 0.05^2", f(ref["mse_noise_floor"], 4)],
            ["token accuracy: majority class / Bayes with z known", "%s / %s" % (f(ref["acc_majority"]), f(ref["acc_bayes_given_z"]))],
            ["token cross-entropy: class marginal / Bayes with z known", "%s / %s" % (f(ref["ce_marginal"]), f(ref["ce_bayes_given_z"]))],
        ])
    if "checks" in R:
        c = R["checks"]
        A("**Gradient checks** (before any training, at a random parameter point with non-zero biases):")
        A("")
        rows = []
        for name in ("complete graph", "random configuration"):
            v = c[name]
            rows.append(["adjoint gradient of rule (i) vs central finite differences, %s (%d random parameters)" % (name, v["n_coordinates"]),
                         "relative error %s; max abs error %s; 5 random directions: max rel. error %s" % (g(v["rel_err"], 2), g(v["max_abs_err"], 2), g(v["max_rel_err_5_random_directions"], 2))])
            rows.append(["iterative vs direct adjoint solve, " + name, "relative difference %s" % g(v["iterative_vs_direct_adjoint_rel_diff"], 2)])
        v = c["literal rule vs dense B^T (I-A^T)^{-1} r (A, B by finite differences)"]
        rows.append(["rule (ii) vs the dense formula B^T (I - A^T)^{-1} r with A (40x40) and B (40x%d) from finite differences of F" % v["n_parameters"], "relative error %s" % g(v["rel_err_literal"], 2)])
        rows.append(["rule (iii) vs dense B^T r", "relative error %s" % g(v["rel_err_teacher_forced"], 2)])
        table(["check", "result"], rows)

    # ------------------------------------------------------------------ B1
    if "B1" in R:
        S = R["B1"]["summary"]
        A("## B1. SGD under full interdependence (kappa = %g enforced, %d steps, 3 seeds)" % (K, cfg["T_B1"]))
        A("")
        A("Final numbers, mean ± std over 3 seeds. Masked / TF loss on the fixed evaluation batch (%d training samples, fixed masks); test numbers are "
          "masked inference on the 1000 test samples for **all** observation patterns with k missing nodes." % cfg["n_eval"])
        A("")
        table(["rule", "masked loss (eval)", "TF loss (eval)", "test criterion", "MSE k=1", "MSE k=2", "MSE k=3", "MSE k=4", "token acc k=1", "k=2", "k=3", "k=4"],
              [[RN[r], pm(S[r]["final_L_mask"]), pm(S[r]["final_L_tf"]), pm(S[r]["test_crit"])] + [pm(S[r]["test_mse_k%d" % k], 4) for k in (1, 2, 3, 4)]
               + [pm(S[r]["test_acc_k%d" % k]) for k in (1, 2, 3, 4)] for r in RULES])
        A("Diagnostics along the trajectories (columns = the model trained by that rule; \"first\" = t = 0, \"last\" = mean over the last quarter of the records; "
          "slopes are least-squares fits of log y against log t for t >= 1000; \"unbiased\" = product of the estimates from two independent halves of the evaluation batch):")
        A("")
        own = {"exact": "ex", "literal": "lit", "tf": "tf"}
        rows = [
            ["exact masked gradient, raw: norm^2 first -> last"] + ["%s -> %s" % (f(S[r]["first_gex_sq"][0]), f(S[r]["lastquarter_gex_sq"][0])) for r in RULES],
            ["  unbiased estimate, last"] + [pm(S[r]["lastquarter_gex_cross"]) for r in RULES],
            ["  slope of log norm^2 vs log t"] + [pm(S[r]["slope_gex_sq"], 2) for r in RULES],
            ["exact masked gradient, gradient mapping: norm^2 first -> last"] + ["%s -> %s" % (f(S[r]["first_Gex_sq"][0]), f(S[r]["lastquarter_Gex_sq"][0], 4)) for r in RULES],
            ["  unbiased estimate, last"] + [pm(S[r]["lastquarter_Gex_cross"], 4) for r in RULES],
            ["  slope (raw estimate / unbiased, block means)"] + ["%s / %s" % (pm(S[r]["slope_Gex_sq"], 2), pm(S[r]["slope_Gex_cross"], 2)) for r in RULES],
            ["the rule's own direction, raw: norm^2 last"] + [f(S[r]["lastquarter_g%s_sq" % own[r]][0]) for r in RULES],
            ["the rule's own direction, gradient mapping: norm^2 first -> last"] + ["%s -> %s" % (f(S[r]["first_G%s_sq" % own[r]][0]), f(S[r]["lastquarter_G%s_sq" % own[r]][0], 4)) for r in RULES],
            ["  slope (raw / unbiased)"] + ["%s / %s" % (pm(S[r]["slope_G%s_sq" % own[r]], 2), pm(S[r]["slope_G%s_cross" % own[r]], 2)) for r in RULES],
            ["parameter movement per 200 steps: first -> last"] + ["%s -> %s" % (f(S[r]["first_dtheta"][0], 2), f(S[r]["final_dtheta"][0], 2)) for r in RULES],
            ["  slope"] + [pm(S[r]["slope_dtheta"], 2) for r in RULES],
            ["cos(g_lit, g_tf): trajectory mean / min"] + ["%s / %s" % (f(S[r]["traj_mean_cos_lit_tf"][0]), f(S[r]["traj_min_cos_lit_tf"][0])) for r in RULES],
            ["cos(g_lit, exact masked gradient): mean"] + [f(S[r]["traj_mean_cos_lit_ex"][0]) for r in RULES],
            ["cos(g_tf, exact masked gradient): mean"] + [f(S[r]["traj_mean_cos_tf_ex"][0]) for r in RULES],
            ["norm ratio g_lit / g_tf: mean"] + [f(S[r]["traj_mean_ratio_lit_tf"][0], 2) for r in RULES],
            ["nodes with active bound (of 5), final"] + [f(S[r]["final_n_active"][0], 0) for r in RULES],
            ["rho(A_UU) on the eval batch: mean / max"] + ["%s / %s" % (f(S[r]["final_rho_mean"][0]), f(S[r]["final_rho_max"][0])) for r in RULES],
            ["max norm of A_UU, max over samples (bound: %g)" % K] + [f(S[r]["final_Ainf_max"][0]) for r in RULES],
            ["rho(A) of the full Jacobian at the data: mean / max"] + ["%s / %s" % (f(S[r]["final_rho_data_mean"][0]), f(S[r]["final_rho_data_max"][0])) for r in RULES],
            ["forward sweeps to 1e-10 (eval batch)"] + [f(S[r]["final_fwd_sweeps"][0], 0) for r in RULES],
        ]
        table(["quantity", RN["exact"], RN["literal"], RN["tf"]], rows)
        e, l, t_ = S["exact"], S["literal"], S["tf"]
        A("**Answers.**")
        A("")
        A("1. *Final models.* Under the certificate the three rules end at practically the same model (test criterion %s / %s / %s). "
          "Rule (i) is **not** better on its own criterion; it is slightly worse than (ii) and (iii) at k = 1, 2 and only ahead in token accuracy at k = 3, 4 "
          "(%s vs %s at k = 4)." % (f(e["test_crit"][0]), f(l["test_crit"][0]), f(t_["test_crit"][0]), f(e["test_acc_k4"][0]), f(t_["test_acc_k4"][0])))
        A("2. *Does the exact-gradient norm decay for (i)?* **Not the raw gradient**: ||grad||^2 goes from %s (t = 0) to %s (last quarter), slope %s; "
          "the unbiased estimate is %s, so this is not a sampling floor. The bound is active at all 5 nodes at every record: the iterate lives on the boundary "
          "of the feasible set and the gradient is balanced by the rescaling. The stationarity measure of the constrained iteration, the gradient mapping "
          "G = (theta - Pi(theta - eta g))/eta (eta = 0.01), **does decay**: ||G||^2 %s -> %s (unbiased %s), slope %s (unbiased %s), i.e. clearly slower than t^(-1/2). G = 0 characterises the fixed points of the rescaled iteration; these are in general not constrained minimisers (investigation below, F3)."
          % (f(e["first_gex_sq"][0]), f(e["lastquarter_gex_sq"][0]), pm(e["slope_gex_sq"], 2), f(e["lastquarter_gex_cross"][0]), f(e["first_Gex_sq"][0]),
             f(e["lastquarter_Gex_sq"][0], 4), f(e["lastquarter_Gex_cross"][0], 4), pm(e["slope_Gex_sq"], 2), pm(e["slope_Gex_cross"], 2)))
        A("3. *Does (ii) converge?* Yes, here. theta settles like for the other rules (movement per 200 steps %s -> %s, slope %s; the step size itself has slope -0.38 on that window). "
          "Its own direction does not go to zero in norm (||g||^2 = %s, again balanced by the rescaling), but its gradient mapping decays %s -> %s (slope %s). "
          "Limit: masked loss %s, TF loss %s, i.e. between (i) and (iii) in TF loss and as good as (iii) in masked loss. "
          "Along all trajectories cos(g, g0) = %s (min %s) and |g|/|g0| = %s: with rho(A) <= %s at the data, (I - A^T)^{-1} is a mild amplification and the "
          "literal rule is teacher forcing with a slightly different metric." % (f(l["first_dtheta"][0], 2), f(l["final_dtheta"][0], 2), pm(l["slope_dtheta"], 2),
            f(l["lastquarter_glit_sq"][0], 2), f(l["first_Glit_sq"][0]), f(l["lastquarter_Glit_sq"][0]), pm(l["slope_Glit_sq"], 2),
            f(l["final_L_mask"][0]), f(l["final_L_tf"][0]), f(l["traj_mean_cos_lit_tf"][0]), f(l["traj_min_cos_lit_tf"][0]), f(l["traj_mean_ratio_lit_tf"][0], 2), f(l["final_rho_data_max"][0], 2)))
        A("4. *The price of the certificate.* All three models are far from what the data allow: MSE at k = 1 is %s (mean predictor %s, linear least squares %s), "
          "token accuracy %s (Bayes %s). The bound is %g while the actual rho(A_UU) is %s on average (max %s): see the kappa sweep and B2."
          % (f(e["test_mse_k1"][0]), f(ref.get("mse_mean_predictor")), f(ref.get("mse_linear_lstsq_k1"), 4), f(e["test_acc_k1"][0]), f(ref.get("acc_bayes_given_z")), K, f(e["final_rho_mean"][0], 2), f(e["final_rho_max"][0], 2)))
        A("")
        if "polish" in R["B1"]:
            P = {q["start"]: q for q in R["B1"]["polish"]}
            sg = R["B1"]["segment_exact_to_tf"]
            A("**Investigation of answer 1** (why is (i) not ahead on its own criterion?). (a) Continuing from each final model (seed 0) with %d *deterministic* full-batch "
              "rule-(i) steps on the evaluation batch (step %g, same rescaling):" % (cfg["polish_steps"], cfg["polish_eta"]))
            A("")
            table(["start", "masked loss (eval) before", "after", "test criterion before", "after", "distance moved"],
                  [[RN[r], f(P[r]["L_mask_eval_start"], 4), f(P[r]["L_mask_eval_end"], 4), f(P[r]["test_crit_start"], 4), f(P[r]["test_crit_end"], 4), f(P[r]["distance_moved"], 2)] for r in RULES])
            if P[RULES[0]].get("probes"):
                A("Is the rescaled step a descent step? D = (Pi(theta - eps g) - theta)/eps with the full-batch gradient g of the masked loss; \"rate\" = (change of that loss)/eps. "
                  "A raw gradient step always has the rate -||g||^2; the rescaled step does not have to go down:")
                A("")
                rows = []
                for r in RULES:
                    for st in sorted(set(q["step"] for q in P[r]["probes"])):
                        qs = sorted([q for q in P[r]["probes"] if q["step"] == st], key=lambda q: q["eps"])
                        rows.append([RN[r], st, f(qs[0]["L_mask"], 4), f(qs[0]["grad_sq"], 3), f(qs[0]["rate_raw_gradient_step"], 3), g(qs[0]["g_dot_D"], 2),
                                     g(qs[0]["rate_rescaled_step"], 2), g(qs[-1]["rate_rescaled_step"], 2), g(qs[0]["D_sq"], 2)])
                e0, e1 = sorted(set(q["eps"] for q in P[RULES[0]]["probes"]))
                table(["start", "step", "masked loss", "norm^2 of g", "rate of the raw gradient step (eps = %g)" % e0, "<g, D> (eps = %g)" % e0,
                       "rate of the rescaled step, eps = %g" % e0, "eps = %g" % e1, "norm^2 of D"], rows)
            A("(b) On the straight segment from the (i)-model to the (iii)-model the masked loss first *rises* (seed 0: %s) and the exact gradient has a positive "
              "directional derivative towards the (iii)-model (%s per seed); the two models are %s apart in parameter norm (||theta|| = %s). "
              "They are different solutions separated by a barrier, not the same point reached with different accuracy."
              % (", ".join("s=%g: %s" % (q["s"], f(q["L_mask"], 3)) for q in sg[0]["path"]), ", ".join(f(q["directional_derivative_at_0"], 2) for q in sg),
                 "-".join([f(min(q["distance"] for q in sg), 1), f(max(q["distance"] for q in sg), 1)]), f(e["final_theta_norm"][0], 1)))
            A("")

    # ------------------------------------------------------------------ kappa sweep
    if "B1_kappa_sweep" in R:
        sw = R["B1_kappa_sweep"]
        A("## B1 (extension). The same three rules for weaker bounds: kappa sweep (%d steps, 3 seeds)" % cfg["T_sweep"])
        A("")
        A("Same protocol, bound kappa in the rescaling step (kappa >= 1 is no certificate any more, \"none\" = no rescaling; adjoint systems then solved directly). "
          "Mean ± std over seeds; \"collapsed\" = seeds whose final test criterion is worse than 2.6 (the kappa = 0.9 level); "
          "\"patterns n.c.\" = observation patterns (of 30) for which at least one test sample did not converge in 500 sweeps (max over seeds).")
        A("")
        rows = []
        for kap in cfg["sweep_kappas"]:
            for r in RULES:
                cs = [c for c in sw if c["kappa"] == kap and c["rule"] == r]
                ok = [c for c in cs if c["test_crit"] is not None]
                crit = [c["test_crit"] for c in ok]
                rows.append(["none" if kap is None else g(kap), RN[r], "%s ± %s" % (f(avg(crit)), f(sd(crit))), "%s ... %s" % (f(min(crit)), f(max(crit))),
                             f(avg([c["test_mse"][0] for c in ok]), 4), f(avg([c["test_mse"][3] for c in ok]), 3), f(avg([c["test_acc"][3] for c in ok])),
                             "%d of %d" % (sum(1 for c in cs if c["test_crit"] is None or c["test_crit"] > 2.6), len(cs)),
                             f(avg([c["rho_max_final"] for c in ok]), 2), f(avg([c["rho_data_mean_final"] for c in ok]), 2),
                             f(avg([c["cos_lit_tf_mean"] for c in ok]), 2), g(max(c["train_gnorm_max"] for c in ok), 2), str(max(c["test_nonconverged_masks"] for c in ok))])
        table(["kappa", "rule", "test criterion", "min ... max", "MSE k=1", "MSE k=4", "token acc k=4", "collapsed", "max rho(A_UU), final", "mean rho(A) at data, final",
               "cos(g_lit, g_tf)", "largest minibatch update norm", "patterns n.c."], rows)
        A("(cos(g_lit, g_tf) is measured on the evaluation batch along the trajectory of the model in that row.)")
        A("")

    # ------------------------------------------------------------------ B2
    if "B2" in R:
        A("## B2. Rule (i) without the rescaling (%d steps, seed 0)" % cfg["T_B2"])
        A("")
        rows = []
        for b in R["B2"]:
            c = b["summary"]
            rows.append([b["name"], "%g / %g" % (c["tau"], c["eta0"]), "%s -> %s" % (f(c["theta_norm_first"], 1), f(c["theta_norm_final"], 1)), g(c["bound_final"], 3),
                         "%s / %s / %s" % (f(c["L_mask_min"], 2), f(c["L_mask_final"], 2), f(c["L_mask_max_second_half"], 2)),
                         "%s (%s)" % (f(c["train_sweeps_mean_overall"], 0), f(c["train_windows_hitting_cap"], 2)), f(100 * c["train_nonconv_mean_overall"], 2) + " %",
                         "%s / %s" % (f(c["rho_max_traj_max"], 2), f(c["rho_frac_ge1_max"])), f(c["test_crit"]), "%s / %s" % (f(c["test_mse"][0], 4), f(c["test_mse"][3], 3)),
                         "%s / %s" % (f(c["test_acc"][0]), f(c["test_acc"][3])), str(c["test_nonconverged_masks"])])
        table(["setting", "init std / eta0", "norm of theta: start -> end", "CLAIM-2 bound at the end", "masked loss (eval): min / final / max in 2nd half",
               "forward sweeps per minibatch: mean (fraction of 200-step windows with a cap hit)", "samples not converged (training)",
               "max rho(A_UU) over records / max fraction of eval samples with rho >= 1", "test criterion", "MSE k=1 / k=4", "token acc k=1 / k=4", "patterns n.c. (of 30)"], rows)
        A("Trajectories (evaluation batch; rho over 128 samples; \"sweeps\" = mean forward sweeps per training minibatch in the preceding 200 steps, cap %d):" % cfg["cap"])
        A("")
        trs = [b["run"]["traj"] for b in R["B2"]]
        idx = list(range(0, len(trs[0]["t"]), 2))
        table(["t"] + [x for b in R["B2"] for x in (b["name"][:3] + " loss", "rho mean / max", "sweeps")],
              [[trs[0]["t"][i]] + [x for tr in trs for x in (f(tr["L_mask"][i], 2), "%s / %s" % (f(tr["rho_mean"][i], 2), f(tr["rho_max"][i], 2)), f(tr["train_sweeps_mean"][i], 0))] for i in idx])
        A("Spectral radius of the free-free block at the masked equilibrium by number k of free nodes (200 test samples each; k = 5: full Jacobian at the data), mean / max:")
        A("")
        models = ([("B1 (i), kappa = %g" % K, R["B1"]["rho_by_k"])] if "B1" in R else []) + [("B2 " + b["name"][:3], b["rho_by_k"]) for b in R["B2"]]
        table(["k"] + [m[0] for m in models] + ["(k-1)/(N-1)"],
              [[k] + ["%s / %s" % (f(m[1][str(k)]["rho_mean"], 2), f(m[1][str(k)]["rho_max"], 2)) for m in models] + [f((k - 1) / 4.0, 2)] for k in range(1, 6)])

    # ------------------------------------------------------------------ B3
    if "B3a" in R:
        a = R["B3a"]
        A("## B3. How many networks are trained under transfiguration?")
        A("")
        A("**(a) Counting.** |C| = 2^20 = %d. T = %d uniform draws, %d repetitions: %s ± %s distinct configurations (min %d); "
          "formula |C|(1 - (1 - 1/|C|)^T) = %s; that is %s %% of |C|. Steps until every interlink has been on at least once and off at least once (each on with probability 1/2): "
          "mean %s, 95 %% quantile %s (200 repetitions; 20000 repetitions: %s / %s; exact from P(tau <= t) = (1 - 2^(1-t))^20: %s / %d). "
          "Every interlink matrix is active in T/2 = %d of the T steps."
          % (a["n_configurations"], a["T"], a["repetitions"], f(a["distinct_mean"], 2), f(a["distinct_std"], 2), a["distinct_min"], f(a["distinct_expected"], 2),
             f(100 * a["fraction_of_C_visited"], 3), f(a["cover_mean_200"], 2), f(a["cover_q95_200"], 0), f(a["cover_mean_20000"], 2), f(a["cover_q95_20000"], 0),
             f(a["cover_mean_exact"], 2), a["cover_q95_exact"], a["updates_per_interlink_expected"]))
        A("")
    if "B3b" in R:
        A("**(b) Weight sharing.** Rule (i), %d steps, a fresh uniformly random configuration at every step. Test criterion (1000 test samples, fixed random observation "
          "masks) on %d visited configurations and on %d never-visited ones with the same numbers of active links (random permutations of the visited bit patterns). "
          "\"DiD\" = (visited - never visited) of the per-configuration difference to the complete-graph-only model: it removes the difficulty of the individual configuration."
          % (cfg["T_B3b"], cfg["n_cfg_eval"], cfg["n_cfg_eval"]))
        A("")
        for reg, b in R["B3b"].items():
            A("*%s, kappa = %g* (%d distinct configurations visited = %s %% of |C|):" % (reg, b["kappa"], b["n_distinct_visited"], f(100 * b["fraction_visited"], 2)))
            A("")
            rows = []
            for name in ("transfigured (uniform policy)", "complete graph only", "pool of %d configurations" % cfg["pool_size"], "untrained (initialisation)"):
                v = b[name]
                d = v.get("crit_minus_control")
                rows.append([name, f(v["complete_graph"]["crit"]), "%s ± %s" % (f(v["crit"]["visited"]["mean"]), f(v["crit"]["visited"]["se"])),
                             "%s ± %s" % (f(v["crit"]["never_visited"]["mean"]), f(v["crit"]["never_visited"]["se"])), "%s ± %s" % (f(v["crit"]["diff"]), f(v["crit"]["diff_se"])),
                             "%s ± %s" % (f(d["DiD"], 4), f(d["DiD_se"], 4)) if d else "(control)", f(100 * v["fraction_nonconverged_samples_max"], 1) + " %"])
            table(["model", "complete graph", "visited (mean ± s.e.)", "never visited", "difference", "DiD vs control", "worst configuration: samples not converged"], rows)
            v = b["pool of %d configurations" % cfg["pool_size"]]["own_pool"]
            A("Pool model on its own %d configurations: %s ± %s; DiD (own pool vs never visited, relative to the control): %s ± %s."
              % (cfg["pool_size"], f(v["crit"]["mean"]), f(v["crit"]["se"]), f(v["crit_minus_control"]["DiD"], 4), f(v["crit_minus_control"]["DiD_se"], 4)))
            A("")
    if "B3c" in R:
        A("**(c) A learning configurator.** Bernoulli policy over the 20 links, logits updated by REINFORCE with reward -(minibatch loss) - lambda (number of active links), "
          "baseline = exponential moving average (0.95), policy step = ratio x eta_t; rule (i) for the weights, kappa = %g, %d steps. H in bits; 2^H = effective number of networks." % (K, cfg["T_B3c"]))
        A("")
        runs = R["B3c"]
        idx = list(range(0, len(runs[0]["traj"]["t"]), 6))
        table(["t"] + ["lambda = %g, ratio = %g: H / 2^H / mean active links" % (c["lam"], c["policy_step_ratio"]) for c in runs],
              [[runs[0]["traj"]["t"][i]] + ["%s / %s / %s" % (f(c["traj"]["H_bits"][i], 2), g(c["traj"]["perplexity"][i], 3), f(c["traj"]["active_links_window"][i], 1)) for c in runs] for i in idx])
        for c in runs:
            kp = c["final_keep_prob_target_row_source_col"]
            cc = [kp[s][i] for s in range(4) for i in range(4) if i != s]
            A("lambda = %g, ratio = %g: final keep-probabilities (row = receiving node, column = sending node; node 5 = token): %s. "
              "Mean keep-probability continuous->continuous %s, token->continuous %s, continuous->token %s; %d links with p > 1/2. "
              "Test criterion: policy average %s, most probable configuration %s, complete graph %s."
              % (c["lam"], c["policy_step_ratio"], "; ".join("[" + " ".join("--" if v is None else f(v, 2) for v in row) + "]" for row in kp),
                 f(avg(cc), 2), f(avg([kp[s][4] for s in range(4)]), 2), f(avg([kp[4][i] for i in range(4)]), 2), c["n_links_p_gt_half"],
                 f(c["test_crit_policy_mean"]), f(c["test_crit_map_config"]), f(c["test_crit_complete_graph"])))
            A("")

    # ------------------------------------------------------------------ B4
    if "B4" in R:
        A("## B4. Absorbing inputs / multimodality")
        A("")
        B = R["B4"]
        A("Two rule-(i) models: " + "; ".join("**%s** = %s" % ("AB"[j], b["label"]) for j, b in enumerate(B)) + ". All numbers on the 1000 test samples, averaged over the subsets of the given size.")
        A("")
        table(["token accuracy inferred from"] + ["model " + "AB"[j] for j in range(len(B))],
              [["%d continuous node%s (the others free)" % (m, "" if m == 1 else "s")] + ["%s (min %s, max %s)" % (f(b["token_from_m_continuous_nodes"][str(m)]["acc_mean"]),
                f(b["token_from_m_continuous_nodes"][str(m)]["acc_min"]), f(b["token_from_m_continuous_nodes"][str(m)]["acc_max"])) for b in B] for m in (1, 2, 3, 4)]
              + [["reference: majority class / Bayes with z known"] + ["%s / %s" % (f(ref.get("acc_majority")), f(ref.get("acc_bayes_given_z")))] * len(B)])
        table(["MSE of the free continuous nodes, observed:"] + [x for j in range(len(B)) for x in ("model %s: with token" % "AB"[j], "without token")],
              [["token + %d continuous" % m if m else "token alone"] + [x for b in B for x in (f(b["continuous_from_token_plus_m_continuous"][str(m)]["mse_token_plus_m_continuous"], 4),
                f(b["continuous_from_token_plus_m_continuous"][str(m)]["mse_m_continuous_without_token"], 4))] for m in (0, 1, 2, 3)]
              + [["reference: class-conditional mean / mean predictor"] + ["%s / %s" % (f(ref.get("mse_class_conditional_mean"), 4), f(ref.get("mse_mean_predictor"), 4)), ""] * len(B)])
        A("**A sixth node** (x_6 = tanh(C_6 z) + noise) is attached to the trained crystal; only its own matrices are trained (incoming M_{i6}, outgoing M_{6s}, trunk M_6, bias b_6: "
          "%d parameters; the %d old ones frozen), rule (i) on the 6-node crystal (62 observation patterns), %d steps. For model A the rescaling acts on the new blocks only "
          "(rows of M_{6s} are capped at kappa / (L_s ||M_s||_inf))." % (B[0]["new_node_training"]["n_new_parameters"], B[0]["new_node_training"]["n_frozen_parameters"], cfg["T_B4"]))
        A("")
        rows = [
            ["training loss, first 100 -> last 100 steps"] + ["%s -> %s" % (f(b["new_node_training"]["loss_first_100"], 2), f(b["new_node_training"]["loss_last_100"], 2)) for b in B],
            ["node 6 from all five old nodes: MSE"] + [f(b["node6_from_old"]["mse_from_all_five_old"], 4) for b in B],
            ["node 6 from the four continuous old nodes: MSE"] + [f(b["node6_from_old"]["mse_from_four_continuous"], 4) for b in B],
            ["node 6 from the token alone: MSE"] + [f(b["node6_from_old"]["mse_from_token_only"], 4) for b in B],
            ["reference for node 6: mean predictor / linear least squares from the old nodes"] + ["%s / %s" % (f(ref.get("node6_mse_mean_predictor"), 4), f(ref.get("node6_mse_linear_lstsq_from_old"), 4))] * len(B),
            ["old nodes from node 6 alone: MSE (nodes 1-4) / token accuracy"] + ["%s / %s" % (f(b["old_from_node6_alone"]["mse_continuous"], 4), f(b["old_from_node6_alone"]["token_acc"])) for b in B],
            ["  same from one *old* continuous node (5-node model)"] + ["%s / %s" % (f(b["old_from_node6_alone"]["reference_5node_model_from_one_old_continuous_node"]["mse_continuous"], 4),
                                                                                    f(b["old_from_node6_alone"]["reference_5node_model_from_one_old_continuous_node"]["token_acc"])) for b in B],
            ["test samples not converged (%), observed: five old / four continuous / token only / node 6 only"]
            + [" / ".join(f(100 * b["node6_from_old"]["fraction_nonconverged_by_pattern"][k], 1) for k in
                          ("all_five_old_observed", "four_continuous_observed", "token_only_observed", "node6_only_observed")) for b in B],
            ["frozen blocks bitwise identical after training"] + [str(b["old_predictions_when_node6_absent"]["frozen_blocks_bitwise_identical"]) for b in B],
            ["node 6 absent (sub-crystal on nodes 1-5): outputs bitwise identical to the old model, all 30 patterns"] + [str(b["old_predictions_when_node6_absent"]["subcrystal_outputs_bitwise_identical_all_30_masks"]) for b in B],
            ["node 6 absent by switching off its 10 links inside the 48-dim system: patterns bitwise identical / max abs difference"]
            + ["%s / %s" % (b["old_predictions_when_node6_absent"]["zero_padded_48dim_masks_bitwise_identical"], g(b["old_predictions_when_node6_absent"]["zero_padded_48dim_max_abs_diff"], 2)) for b in B],
        ]
        table(["sixth node"] + ["model " + "AB"[j] for j in range(len(B))], rows)
        A("Old nodes among themselves, k of the five old nodes missing; node 6 absent / present but unobserved / present and observed (MSE of nodes 1-4, token accuracy):")
        A("")
        table(["k"] + [x for j in range(len(B)) for x in ("model %s: MSE absent / free / observed" % "AB"[j], "token acc absent / free / observed")],
              [[k] + [x for b in B for x in (" / ".join(f(b["old_nodes_k_missing__node6_absent_vs_free_vs_observed"][str(k)][w]["mse"], 4) for w in ("absent", "free", "observed")),
                                             " / ".join(f(b["old_nodes_k_missing__node6_absent_vs_free_vs_observed"][str(k)][w]["acc"]) for w in ("absent", "free", "observed")))] for k in (1, 2, 3, 4)])
    L.extend(FINDINGS(R, f, g, avg) if "B4" in R and "B1" in R and "B2" in R and "B1_kappa_sweep" in R and "B3c" in R else [])
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(L) + "\n")


def FINDINGS(R, f, g, avg):
    cfg, ref = R["meta"]["config"], R["data_refs"]
    K = cfg["kappa"]
    S = R["B1"]["summary"]
    e, l, t_ = S["exact"], S["literal"], S["tf"]
    P = {q["start"]: q for q in R["B1"].get("polish", [])}
    sw = R["B1_kappa_sweep"]
    sel = lambda kap, rule, key: [c[key] for c in sw if c["kappa"] == kap and c["rule"] == rule and c["test_crit"] is not None]
    msd = lambda xs: "%s ± %s" % (f(avg(xs)), f((sum((x - avg(xs)) ** 2 for x in xs) / len(xs)) ** 0.5))
    ca, cb, cc = [b["summary"] for b in R["B2"]]
    rk = R["B2"][2]["rho_by_k"]
    cert, rel = R["B3b"]["certified"], R["B3b"].get("relaxed")
    TR, CO, PO, UN = "transfigured (uniform policy)", "complete graph only", "pool of %d configurations" % cfg["pool_size"], "untrained (initialisation)"
    c3 = R["B3c"]
    BA, BB = R["B4"][0], R["B4"][1]
    bp = BB["node6_from_old"]["fraction_nonconverged_by_pattern"]
    med = lambda xs: sorted(x for x in xs if x is not None)[len([x for x in xs if x is not None]) // 2]
    b1r = next((q for q in R["B1"]["runs"] if q.get("rule") == "exact" and q.get("seed") == 0), R["B1"]["runs"][0])
    lr = sel(4.0, "literal", "rho_data_max_traj_max") + sel(8.0, "literal", "rho_data_max_traj_max") + sel(None, "literal", "rho_data_max_traj_max")
    kp = c3[0]["final_keep_prob_target_row_source_col"]
    cont_cont = avg([kp[s][i] for s in range(4) for i in range(4) if i != s])
    tok_cont = avg([kp[s][4] for s in range(4)])
    tfk = lambda b, m: b["token_from_m_continuous_nodes"][str(m)]["acc_mean"]
    cft = lambda b, m, w: b["continuous_from_token_plus_m_continuous"][str(m)]["mse_token_plus_m_continuous" if w else "mse_m_continuous_without_token"]
    six = lambda b, k, w: b["old_nodes_k_missing__node6_absent_vs_free_vs_observed"][str(k)][w]["mse"]
    L = []
    A = L.append
    A("## Findings, including everything unexpected or negative")
    A("")
    A("**F1. B1 as specified (kappa = %g): everything converges, and the three rules are practically the same algorithm.** Forward and adjoint iterations need about %s sweeps "
      "(rho(A_UU) <= %s). Test criterion %s (i), %s (ii), %s (iii). cos(g_lit, g_tf) = %s along the trajectories: with rho(A) <= %s at the data the factor (I - A^T)^{-1} "
      "is a mild amplification (norm ratio %s). The literal rule converges (theta settles, its gradient mapping decays) to essentially the teacher-forced solution."
      % (K, f(e["final_fwd_sweeps"][0], 0), f(e["final_rho_max"][0], 2), "%s ± %s" % (f(e["test_crit"][0]), f(e["test_crit"][1])), "%s ± %s" % (f(l["test_crit"][0]), f(l["test_crit"][1])),
         "%s ± %s" % (f(t_["test_crit"][0]), f(t_["test_crit"][1])), f(l["traj_mean_cos_lit_tf"][0], 2), f(e["final_rho_data_max"][0], 2), f(l["traj_mean_ratio_lit_tf"][0], 2)))
    A("")
    A("**F2 (negative). The raw gradient norm of rule (i) does not decay** (%s -> %s, slope %s): the bound is active at all five nodes, so the iterate sits on the boundary of the "
      "certified set. Only the gradient mapping of the rescaled iteration decays, and slowly (log-log slope %s; unbiased estimate %s), not like t^(-1/2)."
      % (f(e["first_gex_sq"][0]), f(e["lastquarter_gex_sq"][0]), f(e["slope_gex_sq"][0], 2), f(e["slope_Gex_sq"][0], 2), f(e["slope_Gex_cross"][0], 2)))
    A("")
    if P:
        pt, pe = P["tf"], P["exact"]
        pr = sorted([q for q in pt.get("probes", []) if q["step"] == pt["steps"] // 3], key=lambda q: q["eps"])
        s = ("**F3 (unexpected). Rule (i) is not ahead on its own criterion, and the cause is the rescaling step, not sampling noise or step size.** "
             "Deterministic full-batch rule-(i) steps with the same rescaling, applied to the (iii)-model, first lower and then *raise* the masked loss on the very batch whose "
             "gradient is used: %s -> %s after 50 steps -> %s after %d steps; test criterion %s -> %s. From the (i)-model itself: %s -> %s -> %s. "
             % (f(pt["L_mask_eval_start"], 4), f(pt["L_mask_eval_every_50"][1], 4), f(pt["L_mask_eval_end"], 4), cfg["polish_steps"], f(pt["test_crit_start"], 4), f(pt["test_crit_end"], 4),
                f(pe["L_mask_eval_start"], 4), f(pe["L_mask_eval_every_50"][1], 4), f(pe["L_mask_eval_end"], 4)))
        if pr:
            s += ("The probe shows why: after %d steps of the continuation from the (iii)-model a raw gradient step changes the loss at the rate %s per unit step (a proper descent step, "
                  "-||g||^2 = %s), whereas the rescaled step D = (Pi(theta - eps g) - theta)/eps has <g, D> = %s%s; the measured rate of change of the loss is %s for eps = %g and %s for eps = %g, "
                  "i.e. it does not depend on the step size. "
                  % (pr[0]["step"], f(pr[0]["rate_raw_gradient_step"], 3), f(-pr[0]["grad_sq"], 3), g(pr[0]["g_dot_D"], 2), " > 0, an ascent direction" if pr[0]["g_dot_D"] > 0 else "",
                     g(pr[0]["rate_rescaled_step"], 2), pr[0]["eps"], g(pr[-1]["rate_rescaled_step"], 2), pr[-1]["eps"]))
        s += ("\"Gradient step, then radial l1-rescaling of rows\" is a retraction, not a projection: at its fixed points the gradient is parallel to each rescaled row, whereas a minimiser "
              "under an l1-norm cap (as in the max-norm bound) needs the gradient parallel to the *sign pattern* of the row. Toy case: row (1, 0) at its cap, gradient -(2, 1). The point is a "
              "constrained minimiser of the linearised loss (no feasible descent direction), but the step gives (1 + 2 eta, eta), the rescaling (1 - eta, eta) to first order, and the loss "
              "changes by +eta. So rule (i) + rescaling is not a descent method for the constrained problem; its limit points (where the gradient mapping of B1 vanishes) are not constrained "
              "minimisers of the masked loss, and nothing favours rule (i) over (ii) and (iii) on that loss. A Euclidean projection onto the l1-balls would be needed for that "
              "(not done: the task prescribes rescaling).")
        A(s)
        A("")
    A("**F4 (negative, the main one). The CLAIM-2 certificate is very expensive on this data.** MSE at k = 1: %s with kappa = %g, %s for rule (i) without rescaling (B2 c), %s for teacher forcing "
      "without rescaling; linear least squares %s, mean predictor %s. Token accuracy at k = 1: %s vs %s (Bayes %s). Test criterion %s vs %s. The bound is loose by a large factor: "
      "at kappa = %g the measured rho(A_UU) is %s on average (max %s, max-norm of A_UU at most %s); for the model of B2 (c) the bound is %s while rho(A_UU) is %s on average (max over the run %s). "
      "One reason is that the bound charges the Lipschitz constant 1 of tanh although the units work at much smaller slopes; the other is structural (F5)."
      % (f(e["test_mse_k1"][0]), K, f(cc["test_mse"][0], 4), f(avg(sel(None, "tf", "test_mse") and [m[0] for m in sel(None, "tf", "test_mse")]), 4), f(ref["mse_linear_lstsq_k1"], 4),
         f(ref["mse_mean_predictor"]), f(e["test_acc_k1"][0]), f(cc["test_acc"][0]), f(ref["acc_bayes_given_z"]), f(e["test_crit"][0]), f(cc["test_crit"]), K, f(e["final_rho_mean"][0], 2),
         f(e["final_rho_max"][0], 2), f(e["final_Ainf_max"][0], 2), f(cc["bound_final"], 1), f(cc["rho_mean_final"], 2), f(cc["rho_max_traj_max"], 2)))
    A("")
    A("**F5 (structural, measured). rho(A_UU) is about rho(A) (k-1)/(N-1), and a well-fitted crystal has rho(A) = 1 at the data.** B2 (c): mean rho(A_UU) = %s for k = 2, 3, 4 free nodes and %s for the "
      "full Jacobian at the data (prediction 0.25, 0.50, 0.75, 1.00); the kappa = %g model shows the same proportionality at a lower level (%s). Reason: if every node is predicted "
      "correctly from the others, F(x) = x on the whole data manifold, so A = dF/dx has the eigenvalue 1 along its tangent directions; with mean aggregation each of the N-1 sources carries "
      "1/(N-1) of that gain. Consequences: (a) no bound ||A|| <= kappa < 1 on the full Jacobian (CLAIM 2 as stated) is compatible with a perfect fit: such a crystal has a single free "
      "equilibrium instead of a manifold of consistent states, and masked inference is pulled towards it; exactly: ||F(d) - d|| >= (1 - kappa) ||d - x*|| for every data point d, x* the free equilibrium (triangle inequality), so the teacher-forced residual cannot vanish; (b) only the clamped problems contract, the more weakly the fewer nodes are observed "
      "(k = N-1: %s on average, up to %s for single samples); (c) (I - A)^{-1} of CLAIM 1 on the full state ceases to exist in that limit, which is what breaks the literal rule (F6)."
      % (", ".join(f(rk[str(k)]["rho_mean"], 2) for k in (2, 3, 4)), f(rk["5"]["rho_mean"], 2), K, ", ".join(f(R["B1"]["rho_by_k"][str(k)]["rho_mean"], 2) for k in (2, 3, 4, 5)),
         f(rk["4"]["rho_mean"], 2), f(rk["4"]["rho_max"], 2)))
    A("")
    A("**F6 (negative). The literal CROSSDL rule works only under the certificate.** kappa = 2: still fine (test criterion %s vs %s for teacher forcing, cos(g, g0) = %s). "
      "kappa = 4, 8 and no rescaling: all %d seeds collapse (test criterion %s, %s, %s; the untrained model has %s), with single minibatch directions of norm up to %s "
      "(teacher forcing: about %s). As the fit improves, rho(A) at the data approaches 1 (largest values recorded along the literal runs: %s ... %s) and (I - A^T)^{-1} r blows up; on the models trained by teacher forcing without rescaling "
      "the literal direction is up to %s times longer than g0 and uncorrelated with it (cos = %s)."
      % (msd(sel(2.0, "literal", "test_crit")), msd(sel(2.0, "tf", "test_crit")), f(avg(sel(2.0, "literal", "cos_lit_tf_mean")), 2), len(cfg["sweep_seeds"]),
         msd(sel(4.0, "literal", "test_crit")), msd(sel(8.0, "literal", "test_crit")), msd(sel(None, "literal", "test_crit")), f(cert[UN]["complete_graph"]["crit"], 2),
         g(max(sel(4.0, "literal", "train_gnorm_max") + sel(8.0, "literal", "train_gnorm_max") + sel(None, "literal", "train_gnorm_max")), 2), f(avg(sel(None, "tf", "train_gnorm_max")), 1), f(min(lr), 2), f(max(lr), 2),
         g(max(sel(None, "tf", "ratio_lit_tf_max")), 2), f(avg(sel(None, "tf", "cos_lit_tf_mean")), 2)))
    A("")
    A("**F7 (B2). Rule (i) without rescaling: it neither blows up to infinity nor is it safe.** (a) With the B1 step it survives but is unstable: the evaluation loss jumps between %s and %s, "
      "the forward iteration needs %s sweeps per minibatch on average and hits the cap of %d in every 200-step window, %s %% of the training samples do not converge; "
      "final test criterion %s here and %s ... %s over the three seeds of the sweep. (b) With larger initial weights and step it blows up within the first 400 steps "
      "(norm of theta %s -> %s, bound %s) into saturated units and then *stalls* there: loss %s (untrained: %s), rho(A_UU) up to %s on single samples, up to %s %% of the evaluation samples "
      "with rho >= 1, %s %% of the training samples not converged; no NaN. (c) With a 10x smaller step it survives and gives the best model of all experiments (test criterion %s, MSE %s / %s "
      "at k = 1 / 4, token accuracy %s ... %s for all k), although the iteration is only marginally contracting (rho up to %s, %s sweeps per minibatch on average, cap hit in %s %% of the windows). "
      "Where rho is close to 1 the factor (I - A_UU)^{-1} is large, and where the forward iteration hits the cap the direction is computed from a state that is no equilibrium "
      "and need not be a gradient; the norm of the minibatch direction reaches %s in (a) and %s in (c), against window means of about %s and %s (%s under the certificate in B1). "
      "In (c) the maximum is at such a step: over the steps at which every solution was found the largest norm is smaller (exp_test.py, D3)."
      % (f(ca["L_mask_min"], 2), f(max(ca["L_mask_traj"][1:]), 2), f(ca["train_sweeps_mean_overall"], 0), cfg["cap"], f(100 * ca["train_nonconv_mean_overall"], 2), f(ca["test_crit"]),
         f(min(sel(None, "exact", "test_crit"))), f(max(sel(None, "exact", "test_crit"))), f(cb["theta_norm_first"], 0), f(cb["theta_norm_final"], 0), g(cb["bound_final"], 2), f(cb["L_mask_final"], 1),
         f(cert[UN]["complete_graph"]["crit"], 1), f(cb["rho_max_traj_max"], 2), f(100 * cb["rho_frac_ge1_max"], 1), f(100 * cb["train_nonconv_mean_overall"], 1), f(cc["test_crit"]),
         f(cc["test_mse"][0], 3), f(cc["test_mse"][3], 3), f(min(cc["test_acc"]), 2), f(max(cc["test_acc"]), 2), f(cc["rho_max_traj_max"], 2), f(cc["train_sweeps_mean_overall"], 0),
         f(100 * cc["train_windows_hitting_cap"], 0), f(ca["train_gnorm_max"], 0), f(cc["train_gnorm_max"], 0), f(med(R["B2"][0]["run"]["traj"]["train_gnorm_mean"]), 1),
         f(med(R["B2"][2]["run"]["traj"]["train_gnorm_mean"]), 1), f(med(b1r["traj"]["train_gnorm_mean"]), 2)))
    A("")
    A("**F8. Teacher forcing without a certificate is the most stable rule and the best for k <= 3, but it is not trained for the equilibrium.** No rescaling: MSE %s at k = 1 (noise floor %s) "
      "but %s at k = 4, where %d-%d of the 30 observation patterns contain samples that do not converge (rule (i), B2 c: %s). A weak, non-certifying bound repairs most of this: "
      "teacher forcing with kappa = 4 reaches %s (MSE at k = 4: %s), the best *stable* result at the B1 step size; rule (i) with kappa = 4 gives %s."
      % (f(avg([m[0] for m in sel(None, "tf", "test_mse")]), 4), f(ref["mse_noise_floor"], 4), f(avg([m[3] for m in sel(None, "tf", "test_mse")]), 2),
         min(sel(None, "tf", "test_nonconverged_masks")), max(sel(None, "tf", "test_nonconverged_masks")), f(cc["test_mse"][3], 3), msd(sel(4.0, "tf", "test_crit")),
         f(avg([m[3] for m in sel(4.0, "tf", "test_mse")]), 3), msd(sel(4.0, "exact", "test_crit"))))
    A("")
    d = cert[TR]["crit_minus_control"]
    s = ("**F9 (B3b). Never-visited sub-crystals are exactly as good as visited ones, but transfiguration is not what trains them.** kappa = %g: visited %s ± %s, never visited %s ± %s; "
         "relative to the control the difference is %s ± %s. So the statement holds in the sense that nothing is specific to the %d instantiated configurations (%s %% of 2^20). "
         "However, the model trained on the complete graph only is practically as good on the same sub-crystals (%s vs %s; paired difference %s ± %s: significant, but 0.2 %%)"
         % (K, f(cert[TR]["crit"]["visited"]["mean"]), f(cert[TR]["crit"]["visited"]["se"]), f(cert[TR]["crit"]["never_visited"]["mean"]), f(cert[TR]["crit"]["never_visited"]["se"]),
            f(d["DiD"], 4), f(d["DiD_se"], 4), cert["n_distinct_visited"], f(100 * cert["fraction_visited"], 2), f(cert[CO]["crit"]["never_visited"]["mean"]),
            f(cert[TR]["crit"]["never_visited"]["mean"]), f(d["never_visited"]["mean"], 4), f(d["never_visited"]["se"], 4)))
    if rel:
        s += (", and at kappa = %g it is equal within noise (%s vs %s) while transfiguration costs %s on the complete graph (%s vs %s)"
              % (rel["kappa"], f(rel[CO]["crit"]["never_visited"]["mean"]), f(rel[TR]["crit"]["never_visited"]["mean"]),
                 f(rel[TR]["complete_graph"]["crit"] - rel[CO]["complete_graph"]["crit"]), f(rel[TR]["complete_graph"]["crit"]), f(rel[CO]["complete_graph"]["crit"])))
    s += (". With mean aggregation a sub-crystal is the complete crystal with fewer terms in each average; it inherits the shared interlinks and needs no training of its own. "
          "Sub-crystals are worse than the complete crystal (%s vs %s), the more so the fewer links are active (correlation %s). The test is able to detect specialisation: a model trained on only "
          "%d configurations is better on its own configurations than on never-visited ones by %s ± %s relative to the control"
          % (f(cert[TR]["crit"]["never_visited"]["mean"], 2), f(cert[TR]["complete_graph"]["crit"], 2), f(cert[TR]["corr_crit_vs_n_active_links"], 2), cfg["pool_size"],
             f(-cert[PO]["own_pool"]["crit_minus_control"]["DiD"], 3), f(cert[PO]["own_pool"]["crit_minus_control"]["DiD_se"], 3)))
    if rel:
        s += (" (kappa = %g: %s ± %s). Outside the certificate sub-crystals lose contraction: at kappa = %g up to %s %% of the test samples do not converge in the worst evaluated configuration "
              "(0 %% at kappa = %g, where one bound covers all 2^20 configurations)"
              % (rel["kappa"], f(-rel[PO]["own_pool"]["crit_minus_control"]["DiD"], 3), f(rel[PO]["own_pool"]["crit_minus_control"]["DiD_se"], 3), rel["kappa"],
                 f(100 * max(rel[m]["fraction_nonconverged_samples_max"] for m in (TR, CO, PO)), 0), K))
    A(s + ".")
    A("")
    A("**F10 (B3c). The learned configurator concentrates slowly, and what it learns first is to silence the token.** With the prescribed 10x slower policy the entropy falls from 20 to %s bits "
      "in %d steps (effective number of networks 1.05e6 -> %s); with equal time scales to %s bits (%s networks). Unexpected: the links *from the token to the continuous nodes* are switched off "
      "(mean keep-probability %s against %s for continuous -> continuous). Under mean aggregation with a per-link norm bound a weakly informative source dilutes the average of the informative "
      "ones. With the same weights the most probable configuration is better than the complete graph (test criterion %s vs %s on the same masks; the model trained on the complete graph for %d steps in B3b: %s). With lambda = %g the mean "
      "number of active links falls to %s and the criterion is slightly worse than on the complete graph (%s vs %s)."
      % (f(c3[0]["traj"]["H_bits"][-1], 1), cfg["T_B3c"], g(c3[0]["traj"]["perplexity"][-1], 2), f(c3[1]["traj"]["H_bits"][-1], 1), f(c3[1]["traj"]["perplexity"][-1], 0), f(tok_cont, 2), f(cont_cont, 2),
         f(c3[0]["test_crit_map_config"]), f(c3[0]["test_crit_complete_graph"]), cfg["T_B3b"], f(cert[CO]["complete_graph"]["crit"]), c3[2]["lam"], f(c3[2]["traj"]["active_links_window"][-1], 1),
         f(c3[2]["test_crit_map_config"]), f(c3[2]["test_crit_complete_graph"])))
    A("")
    A("**F11 (B4). Modalities are absorbed, with three blemishes.** Token accuracy from 1 / 2 / 3 / 4 continuous nodes: model A %s; model B %s (Bayes %s; one continuous node already determines z "
      "almost completely, so B has nothing left to gain). From the token alone the continuous nodes are predicted with MSE %s (A) and %s (B), far from the optimum %s (class-conditional mean; mean "
      "predictor %s). (1) *Unexpected:* adding the token to continuous observations helps in A (%s vs %s with one continuous node) but slightly **hurts** in B (%s vs %s; %s vs %s with two): the "
      "sampled one-hot is a noisy function of z, while the free token node carries the model's own consistent class probabilities, and mean aggregation gives that source the weight 1/4 either way. "
      "(2) The sixth node is learned with %d new parameters and all old ones frozen: node 6 from the old nodes %s (A) / %s (B) against %s for linear least squares and %s for the mean predictor; "
      "old nodes from node 6 alone %s / %s, compared with %s / %s from one old continuous node. The old predictions without node 6 are bit-for-bit unchanged (by construction: the absent node is "
      "not instantiated and the old blocks are never written; it also holds when its links are merely switched off inside the 48-dimensional system). But a *present, unobserved* node 6 makes the "
      "old predictions worse (k = 1: %s -> %s in A, %s -> %s in B): it takes 1/5 of every average and rescales the frozen old messages by 4/5. Observed, it helps when few old nodes are observed "
      "(k = 4: %s -> %s in A, %s -> %s in B). (3) In B the equilibrium is not reached within %d sweeps for %s %% of the test samples when only the token is observed and for %s %% when only node 6 is observed (5 of the 6 nodes free; by F5 rho(A_UU) is then about 0.8 rho(A)), against %s %% with at most two free nodes."
      % (" / ".join(f(tfk(BA, m)) for m in (1, 2, 3, 4)), " / ".join(f(tfk(BB, m)) for m in (1, 2, 3, 4)), f(ref["acc_bayes_given_z"]), f(cft(BA, 0, 1)), f(cft(BB, 0, 1)),
         f(ref["mse_class_conditional_mean"]), f(ref["mse_mean_predictor"]), f(cft(BA, 1, 1)), f(cft(BA, 1, 0)), f(cft(BB, 1, 1), 4), f(cft(BB, 1, 0), 4), f(cft(BB, 2, 1), 4), f(cft(BB, 2, 0), 4),
         BA["new_node_training"]["n_new_parameters"], f(BA["node6_from_old"]["mse_from_all_five_old"]), f(BB["node6_from_old"]["mse_from_all_five_old"], 4), f(ref["node6_mse_linear_lstsq_from_old"], 4),
         f(ref["node6_mse_mean_predictor"]), f(BA["old_from_node6_alone"]["mse_continuous"]), f(BB["old_from_node6_alone"]["mse_continuous"]),
         f(BA["old_from_node6_alone"]["reference_5node_model_from_one_old_continuous_node"]["mse_continuous"]), f(BB["old_from_node6_alone"]["reference_5node_model_from_one_old_continuous_node"]["mse_continuous"]),
         f(six(BA, 1, "absent")), f(six(BA, 1, "free")), f(six(BB, 1, "absent"), 4), f(six(BB, 1, "free"), 4), f(six(BA, 4, "absent")), f(six(BA, 4, "observed")), f(six(BB, 4, "absent")),
         f(six(BB, 4, "observed")), cfg["cap"], f(100 * bp["token_only_observed"], 1), f(100 * bp["node6_only_observed"], 1), f(100 * max(bp["all_five_old_observed"], bp["four_continuous_observed"]), 1)))
    A("")
    A("**Caveats.** One synthetic data set; B2, B3 and B4 use a single seed; the kappa sweep runs %d steps only; the unstable runs (rule (i) for kappa >= 4 at the B1 step) are seed-dependent, "
      "as the min ... max column shows. The token node uses its softmax read-out as state (a modelling decision of this script). \"Not converged\" always means: sup-norm update still >= 1e-10 after %d sweeps."
      % (cfg["T_sweep"], cfg["cap"]))
    return L


def strip(run):
    return {k: v for k, v in run.items() if k not in ("theta", "visited")}


def compact(r):
    """short record of one training run (kappa sweep, B2)"""
    tr = r["traj"]
    last = lambda k: tr[k][-1] if tr.get(k) else None
    half = len(tr["t"]) // 2
    fin = r["final"] or dict(mse=[None] * 4, acc=[None] * 4, ce=[None] * 4, crit=None, nonconverged_masks=None)
    return dict(rule=r["rule"], seed=r["seed"], kappa=r["kappa"], eta0=r["eta0"], tau=r["tau"], T=r["T"], status=r["status"], cpu=r["cpu"],
                L_mask_final=last("L_mask"), L_tf_final=last("L_tf"), L_mask_min=float(np.min(tr["L_mask"])),
                L_mask_max_second_half=float(np.max(tr["L_mask"][half:])), L_mask_traj=tr["L_mask"], t=tr["t"],
                test_mse=fin["mse"], test_acc=fin["acc"], test_ce=fin["ce"], test_crit=fin["crit"],
                test_nonconverged_masks=fin["nonconverged_masks"],
                rho_mean_final=last("rho_mean"), rho_max_final=last("rho_max"), rho_max_traj_max=float(np.max(tr["rho_max"])),
                rho_data_mean_final=last("rho_data_mean"), rho_data_max_final=last("rho_data_max"),
                rho_data_max_traj_max=float(np.max(tr["rho_data_max"])), bound_final=last("bound_max"),
                theta_norm_first=tr["theta_norm"][0], theta_norm_final=last("theta_norm"),
                eval_frac_nonconverged_final=last("eval_frac_nonconverged"), eval_frac_nonconverged_max=float(np.max(tr["eval_frac_nonconverged"])),
                eval_its_mean_final=last("eval_its_mean"), rho_frac_ge1_max=float(np.max(tr["rho_frac_ge1"])),
                cos_lit_tf_mean=float(np.mean(tr["cos_lit_tf"][1:])), cos_lit_tf_min=float(np.min(tr["cos_lit_tf"][1:])),
                cos_lit_ex_mean=float(np.mean(tr["cos_lit_ex"][1:])), cos_tf_ex_mean=float(np.mean(tr["cos_tf_ex"][1:])),
                ratio_lit_tf_max=float(np.max(tr["ratio_lit_tf"])), ratio_lit_tf_final=last("ratio_lit_tf"),
                train_gnorm_max=float(np.nanmax(tr["train_gnorm_max"][1:])), train_sweeps_mean_final=last("train_sweeps_mean"),
                train_sweeps_mean_overall=float(np.nanmean(tr["train_sweeps_mean"][1:])) if r["rule"] == "exact" else None,
                train_windows_hitting_cap=float(np.mean(np.asarray(tr["train_sweeps_max"][1:]) >= CFG["cap"])) if r["rule"] == "exact" else None,
                train_nonconv_mean_overall=float(np.nanmean(tr["train_nonconv_mean"][1:])) if r["rule"] == "exact" else None)


def task_polish(a):
    """investigation for B1: deterministic continuation from a trained model -- full-batch rule-(i) gradient steps on the
    evaluation batch (2000 training samples, fixed masks) with the same row rescaling.  At three steps the rescaled step
    is probed: D = (Pi(theta - eps g) - theta)/eps, first-order rate <g, D> and measured rate of change of the loss."""
    cr, ev = CR5, EVAL
    S = cr.S()
    theta = [x.copy() for x in a["theta"]]
    Lm = lambda th: float(cr.exact_grad(th, S, ev["X"], ev["obsN"])[0].mean())
    L, probes = [], []
    probe_at = {0, a["steps"] // 3, a["steps"]}
    for t in range(a["steps"] + 1):
        per, g, info = cr.exact_grad(theta, S, ev["X"], ev["obsN"])
        L.append(float(per.mean()))
        if t in probe_at:
            gf = flat(g)
            for eps in (a["eta"], 0.01 * a["eta"]):
                th = [x - eps * gx for x, gx in zip(theta, g)]
                raw = (Lm(th) - L[-1]) / eps
                project(cr, th[0], th[1], a["kappa"])
                D = (flat(th) - flat(theta)) / eps
                probes.append(dict(step=t, eps=eps, L_mask=L[-1], grad_sq=float(gf @ gf), rate_raw_gradient_step=raw,
                                   g_dot_D=float(gf @ D), rate_rescaled_step=(Lm(th) - L[-1]) / eps, D_sq=float(D @ D)))
        if t == a["steps"]:
            break
        for x, gx in zip(theta, g):
            x -= a["eta"] * gx
        project(cr, theta[0], theta[1], a["kappa"])
    fin = final_eval(cr, theta, S, DATA["Xte"])
    return dict(start=a["label"], steps=a["steps"], eta=a["eta"], L_mask_eval_start=L[0], L_mask_eval_end=L[-1], L_mask_eval_every_50=L[::50],
                probes=probes, test_crit_start=a["test_crit_start"], test_crit_end=fin["crit"], test_mse_end=fin["mse"], test_acc_end=fin["acc"],
                distance_moved=float(np.linalg.norm(flat(theta) - flat(a["theta"]))))


def rho_by_k(cr, theta, ev, n=200):
    """spectral radius of the free-free Jacobian block at the masked equilibrium, by number k of free nodes"""
    S = cr.S()
    nte = ev["Xte4"].shape[0] // (cr.N - 1)
    res, r = {}, None
    for k in range(1, cr.N):
        sl = slice((k - 1) * nte, (k - 1) * nte + n)
        r = rho_stats(cr, theta, S, ev["Xte4"][sl], ev["obs4"][sl])
        res[str(k)] = dict(rho_mean=r["rho_mean"], rho_max=r["rho_max"], frac_ge1=r["rho_frac_ge1"])
    res[str(cr.N)] = dict(rho_mean=r["rho_data_mean"], rho_max=r["rho_data_max"], note="all nodes free: full Jacobian evaluated at the data")
    return res


def main():
    t_start = time.time()
    R = dict(meta=dict(config=CFG, quick=QUICK, numpy=np.__version__, command="python3 exp_learning.py" + (" --quick" if QUICK else "")))
    R["data_refs"] = data_refs(DATA, CFG)
    R["checks"] = gradient_checks()
    save(R)
    R["B3a"] = exp_B3a()
    save(R)
    print("checks + B3a done %.1fs" % (time.time() - t_start), flush=True)
    pool = mp.get_context("fork").Pool(NPROC)
    sub = pool.apply_async
    K, KR = CFG["kappa"], CFG["kappa_relaxed"]
    modes = ("uniform", "complete", "pool")
    h_b3b = {m: sub(task_B3b_train, ((m, 0),)) for m in modes}
    h_b1 = {(rule, seed): sub(task_train, (dict(rule=rule, seed=seed, kappa=K),)) for seed in CFG["seeds"] for rule in RULES}
    h_b2 = [sub(task_train, (dict(rule="exact", seed=0, kappa=None, tau=tau, eta0=eta0, T=CFG["T_B2"]),)) for name, tau, eta0 in CFG["B2"]]
    h_b3r = {m: sub(task_B3b_train, ((m, 0, KR, CFG["eta0"]),)) for m in modes}
    h_sw = {(kap, rule, seed): sub(task_train, (dict(rule=rule, seed=seed, kappa=kap, T=CFG["T_sweep"], rec=CFG["rec_sweep"]),))
            for seed in CFG["sweep_seeds"] for kap in CFG["sweep_kappas"] for rule in RULES if not (kap is None and rule == "exact" and seed == 0)}
    h_b3c = [sub(task_B3c, ((lam, ratio, 0),)) for lam, ratio in CFG["B3c"]]

    trained = {m: h.get() for m, h in h_b3b.items()}
    R["B3b"] = dict(certified=exp_B3b(trained, K))
    R["B3b"]["certified"]["train_cpu_seconds"] = {m: trained[m]["cpu"] for m in trained}
    save(R)
    print("B3b done %.1fs" % (time.time() - t_start), flush=True)
    r0 = h_b1[("exact", 0)].get()
    h_b4 = [sub(exp_B4, (dict(theta5=r0["theta"], kappa=K, eta0=CFG["eta0"], label="rule (i), kappa = %g (B1, seed 0)" % K),))]
    runs = {(rule, seed): h_b1[(rule, seed)].get() for seed in CFG["seeds"] for rule in RULES}
    h_pol = [sub(task_polish, (dict(theta=runs[(rule, 0)]["theta"], kappa=K, steps=CFG["polish_steps"], eta=CFG["polish_eta"], label=rule,
                                    test_crit_start=runs[(rule, 0)]["final"]["crit"]),)) for rule in RULES]
    R["B1"] = dict(summary=summarize_B1(list(runs.values())),
                   segment_exact_to_tf=[segment_test(CR5, runs[("exact", sd)]["theta"], runs[("tf", sd)]["theta"], EVAL, K) for sd in CFG["seeds"]],
                   rho_by_k=rho_by_k(CR5, r0["theta"], EVAL), runs=[strip(r) for r in runs.values()])
    save(R)
    print("B1 done %.1fs" % (time.time() - t_start), flush=True)
    b2 = [h.get() for h in h_b2]
    h_b4.append(sub(exp_B4, (dict(theta5=b2[2]["theta"], kappa=None, eta0=b2[2]["eta0"],
                                  label="rule (i), no rescaling, eta0 = %g (B2 c)" % b2[2]["eta0"]),)))
    R["B2"] = [dict(name=name, summary=compact(r), rho_by_k=rho_by_k(CR5, r["theta"], EVAL), run=strip(r))
               for (name, tau, eta0), r in zip(CFG["B2"], b2)]
    save(R)
    print("B2 done %.1fs" % (time.time() - t_start), flush=True)
    trained = {m: h.get() for m, h in h_b3r.items()}
    R["B3b"]["relaxed"] = exp_B3b(trained, KR)
    save(R)
    print("B3b (relaxed) done %.1fs" % (time.time() - t_start), flush=True)
    R["B1_kappa_sweep"] = [compact(b2[0]) if (kap is None and rule == "exact" and seed == 0) else compact(h_sw[(kap, rule, seed)].get())
                           for kap in CFG["sweep_kappas"] for rule in RULES for seed in CFG["sweep_seeds"]]
    save(R)
    print("kappa sweep done %.1fs" % (time.time() - t_start), flush=True)
    R["B3c"] = [h.get() for h in h_b3c]
    save(R)
    print("B3c done %.1fs" % (time.time() - t_start), flush=True)
    R["B4"] = [h.get() for h in h_b4]
    save(R)
    R["B1"]["polish"] = [h.get() for h in h_pol]
    pool.close(); pool.join()
    R["meta"]["wall_seconds"] = time.time() - t_start
    save(R)
    print("all done %.1fs" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    if "--summary-only" in sys.argv:                      # rebuild SUMMARY_learning.md from the existing JSON
        write_summary(json.load(open(OUT_JSON)))
    else:
        main()
