"""
crystal_core.py -- small numpy library for "crystal" (omni-observant) fixed-point models

    x_s = E_s(x; theta),  s = 1..N        i.e.   x = F(x; theta),   x = (x_1..x_N) in R^{N d}.

Two layers of code:

1. Expression trees (general architectures).  A node expression E_s is built from
       Leaf(i)            the node variable x_i
       Affine(M, u, b)    M u (+ b)                (M, b are parameter symbols in a ParamSpace)
       AddBias(b, u)      u + b
       Act(sigma, u)      entrywise activation
       Concat(u_1..u_k)   row-concatenation  (+)
       Agg(kind, u_1..)   'sum' / 'mean'
       Attn(q, u_1..)     softmax attention over the incoming messages, scores <q, u_i>/tau
   Every expression implements
       val(x, theta)      value; x, theta may carry leading batch dimensions (used for finite differences)
       jac(x, theta)      (value, A_E, B_E) with A_E = dE/dx, B_E = dE/dtheta: the chain rule written out
                          by hand, node type by node type (no autodiff package is used anywhere)
       gain(theta)        product-along-the-deepest-path bound of the max-norm Lipschitz constant

2. Level0Dense / SigmaAffine: a vectorised closed form of the level-0 crystal  x = sigma(W x + c)
   (W assembled from the M_is), used where speed matters and as an independent check of (1).

theta is one flat vector; every matrix symbol owns a contiguous slice in ROW-major order, so that
d(M u)_r / d M_ab = delta_ra u_b  sits in column  a*k + b  of the slice.
"""
import numpy as np


# ----------------------------------------------------------------------------- activations
class Activation:
    def __init__(self, name, f, df, L):
        self.name, self.f, self.df, self.L = name, f, df, L


def _tanh_df(z):
    t = np.tanh(z)
    return 1.0 - t * t


TANH = Activation('tanh', np.tanh, _tanh_df, 1.0)


def relu_alpha(alpha):
    """ReLU_alpha(z) = max(0, alpha z);  sigma'(0) := 0 by convention."""
    a = float(alpha)
    return Activation('relu_a%g' % a, lambda z: np.maximum(0.0, a * z), lambda z: a * (z > 0), a)


def linear(alpha=1.0):
    a = float(alpha)
    return Activation('lin_a%g' % a, lambda z: a * z, lambda z: a * np.ones_like(z), a)


# ----------------------------------------------------------------------------- parameters
class ParamSpace:
    def __init__(self):
        self.P = 0
        self.sym = {}          # name -> (offset, shape, kind)

    def new(self, name, shape, kind='mat'):
        shape = tuple(int(v) for v in shape)
        if name in self.sym:                       # tied parameter: reuse
            assert self.sym[name][1] == shape, (name, self.sym[name][1], shape)
            return name
        self.sym[name] = (self.P, shape, kind)
        self.P += int(np.prod(shape))
        return name

    def sl(self, name):
        off, shape, _ = self.sym[name]
        return slice(off, off + int(np.prod(shape)))

    def get(self, theta, name):
        off, shape, _ = self.sym[name]
        return theta[..., off:off + int(np.prod(shape))].reshape(theta.shape[:-1] + shape)

    def names(self, kind=None):
        return [n for n, v in self.sym.items() if kind is None or v[2] == kind]

    def init(self, rng, bias_std=0.5, query_std=1.0):
        th = np.zeros(self.P)
        for n, (off, shape, kind) in self.sym.items():
            size = int(np.prod(shape))
            std = {'mat': 1.0, 'bias': bias_std, 'query': query_std}[kind]
            th[off:off + size] = std * rng.normal(size=size)
        return th

    def scaled(self, theta, c, kinds=('mat',)):
        th = theta.copy()
        for n, (off, shape, kind) in self.sym.items():
            if kind in kinds:
                th[off:off + int(np.prod(shape))] *= c
        return th


# ----------------------------------------------------------------------------- expressions
class Leaf:
    def __init__(self, i, dims):
        self.i = i
        self.off = int(np.sum(dims[:i]))
        self.dim = int(dims[i])
        self.D = int(np.sum(dims))

    def val(self, x, th, tape=None):
        return x[..., self.off:self.off + self.dim]

    def jac(self, x, th, wb=True):
        A = np.zeros((self.dim, self.D))
        A[:, self.off:self.off + self.dim] = np.eye(self.dim)
        B = np.zeros((self.dim, th.size)) if wb else None
        return x[self.off:self.off + self.dim].copy(), A, B

    def gain(self, th):
        return 1.0


class Affine:
    """M u (+ b)."""

    def __init__(self, ps, Mname, u, bname=None):
        self.ps, self.Mname, self.u, self.bname = ps, Mname, u, bname
        m, k = ps.sym[Mname][1]
        assert k == u.dim, (Mname, k, u.dim)
        self.dim = m

    def val(self, x, th, tape=None):
        M = self.ps.get(th, self.Mname)
        u = self.u.val(x, th, tape)
        y = np.matmul(M, u[..., None])[..., 0]
        if self.bname is not None:
            y = y + self.ps.get(th, self.bname)
        return y

    def jac(self, x, th, wb=True):
        u, Au, Bu = self.u.jac(x, th, wb)
        M = self.ps.get(th, self.Mname)
        m, k = M.shape
        y = M @ u
        A = M @ Au
        B = None
        if wb:
            B = M @ Bu
            B[:, self.ps.sl(self.Mname)] += np.kron(np.eye(m), u[None, :])   # explicit dM term
        if self.bname is not None:
            y = y + self.ps.get(th, self.bname)
            if wb:
                B[:, self.ps.sl(self.bname)] += np.eye(m)
        return y, A, B

    def gain(self, th):
        return float(np.linalg.norm(self.ps.get(th, self.Mname), np.inf)) * self.u.gain(th)


class AddBias:
    def __init__(self, ps, bname, u):
        self.ps, self.bname, self.u = ps, bname, u
        self.dim = u.dim

    def val(self, x, th, tape=None):
        return self.u.val(x, th, tape) + self.ps.get(th, self.bname)

    def jac(self, x, th, wb=True):
        u, A, B = self.u.jac(x, th, wb)
        if wb:
            B[:, self.ps.sl(self.bname)] += np.eye(self.dim)
        return u + self.ps.get(th, self.bname), A, B

    def gain(self, th):
        return self.u.gain(th)


class Act:
    def __init__(self, act, u):
        self.act, self.u = act, u
        self.dim = u.dim

    def val(self, x, th, tape=None):
        z = self.u.val(x, th, tape)
        if tape is not None:
            tape.append(z)
        return self.act.f(z)

    def jac(self, x, th, wb=True):
        z, A, B = self.u.jac(x, th, wb)
        D = self.act.df(z)
        return self.act.f(z), D[:, None] * A, (D[:, None] * B if wb else None)

    def gain(self, th):
        return self.act.L * self.u.gain(th)


class Concat:
    def __init__(self, us):
        self.us = list(us)
        self.dim = sum(u.dim for u in self.us)

    def val(self, x, th, tape=None):
        return np.concatenate([u.val(x, th, tape) for u in self.us], axis=-1)

    def jac(self, x, th, wb=True):
        vs, As, Bs = zip(*[u.jac(x, th, wb) for u in self.us])
        return np.concatenate(vs), np.vstack(As), (np.vstack(Bs) if wb else None)

    def gain(self, th):
        return max(u.gain(th) for u in self.us)


class Agg:
    """sum / mean of equally sized arguments."""

    def __init__(self, kind, us):
        self.us = list(us)
        self.dim = self.us[0].dim
        assert all(u.dim == self.dim for u in self.us)
        self.w = 1.0 if kind == 'sum' else 1.0 / len(self.us)

    def val(self, x, th, tape=None):
        return self.w * sum(u.val(x, th, tape) for u in self.us)

    def jac(self, x, th, wb=True):
        vs, As, Bs = zip(*[u.jac(x, th, wb) for u in self.us])
        return self.w * sum(vs), self.w * sum(As), (self.w * sum(Bs) if wb else None)

    def gain(self, th):
        return self.w * sum(u.gain(th) for u in self.us)


class Attn:
    """softmax attention over the incoming messages u_i:
           e_i = <q, u_i> / tau,  w = softmax(e),  out = sum_i w_i u_i      (q a parameter vector)."""

    def __init__(self, ps, qname, us, tau=1.0):
        self.ps, self.qname, self.us, self.tau = ps, qname, list(us), float(tau)
        self.dim = self.us[0].dim

    @staticmethod
    def _softmax(e):
        e = e - e.max(axis=-1, keepdims=True)
        w = np.exp(e)
        return w / w.sum(axis=-1, keepdims=True)

    def val(self, x, th, tape=None):
        V = np.stack([u.val(x, th, tape) for u in self.us], axis=-2)        # (..., n, dim)
        q = self.ps.get(th, self.qname)                                    # (..., dim)
        w = self._softmax(np.matmul(V, q[..., None])[..., 0] / self.tau)   # (..., n)
        return np.matmul(w[..., None, :], V)[..., 0, :]

    def jac(self, x, th, wb=True):
        vs, As, Bs = zip(*[u.jac(x, th, wb) for u in self.us])
        q = self.ps.get(th, self.qname)
        V = np.stack(vs)
        w = self._softmax(V @ q / self.tau)
        out = w @ V
        sq = self.ps.sl(self.qname)
        A = np.zeros_like(As[0])
        B = np.zeros_like(Bs[0]) if wb else None
        for i in range(len(vs)):
            # d out = sum_i w_i [ d u_i + (u_i - out) d e_i ],   d e_i = (q^T d u_i + u_i^T d q)/tau
            A += w[i] * (As[i] + np.outer(vs[i] - out, q @ As[i]) / self.tau)
            if wb:
                de = q @ Bs[i]
                de[sq] += vs[i]
                B += w[i] * (Bs[i] + np.outer(vs[i] - out, de) / self.tau)
        return out, A, B

    def gain(self, th):
        # NOT a Lipschitz bound (the weights depend on x): only the frozen-weight part
        return max(u.gain(th) for u in self.us)


# ----------------------------------------------------------------------------- crystals
class Crystal:
    """A family F = (E_s)_s of node expressions:  F : R^D x R^P -> R^D."""

    def __init__(self, Fs, dims, ps, act, meta=None):
        self.Fs, self.dims, self.ps, self.act = Fs, [int(v) for v in dims], ps, act
        self.D = int(np.sum(dims))
        self.N = len(dims)
        self.meta = meta or {}
        for s, E in enumerate(Fs):
            assert E.dim == dims[s], (s, E.dim, dims[s])

    def F(self, x, th, tape=None):
        return np.concatenate([E.val(x, th, tape) for E in self.Fs], axis=-1)

    def jac(self, x, th, wb=True):
        vs, As, Bs = zip(*[E.jac(x, th, wb) for E in self.Fs])
        return np.concatenate(vs), np.vstack(As), (np.vstack(Bs) if wb else None)

    def gain(self, th):
        return max(E.gain(th) for E in self.Fs)

    def preacts(self, x, th):
        tape = []
        self.F(x, th, tape)
        return np.concatenate(tape, axis=-1)

    def node_index(self, nodes):
        offs = np.concatenate([[0], np.cumsum(self.dims)])
        if len(nodes) == 0:
            return np.zeros(0, dtype=int)
        return np.concatenate([np.arange(offs[s], offs[s + 1]) for s in nodes])


def _affine(ps, name, out, u, bias):
    M = ps.new(name, (out, u.dim))
    b = ps.new('b:' + name, (out,), 'bias') if bias else None
    return Affine(ps, M, u, b)


def level0(N, d, act, agg='concat', bias=False, tau=1.0):
    """x_s = sigma( agg_{i != s} M_is x_i (+ b_s) );  agg = concat: M_is in R^{m x d}, (N-1) m = d;
       agg = sum / mean / attn: M_is in R^{d x d}."""
    ps, dims = ParamSpace(), [d] * N
    m = d // (N - 1) if agg == 'concat' else d
    if agg == 'concat':
        assert m * (N - 1) == d, "need (N-1) m = d"
    Fs = []
    for s in range(N):
        parts = [Affine(ps, ps.new('M[%d>%d]' % (i, s), (m, d)), Leaf(i, dims)) for i in range(N) if i != s]
        if agg == 'concat':
            e = Concat(parts)
        elif agg in ('sum', 'mean'):
            e = Agg(agg, parts)
        elif agg == 'attn':
            e = Attn(ps, ps.new('q[%d]' % s, (d,), 'query'), parts, tau)
        else:
            raise ValueError(agg)
        if bias:
            e = AddBias(ps, ps.new('b[%d]' % s, (d,), 'bias'), e)
        Fs.append(Act(act, e))
    return Crystal(Fs, dims, ps, act, dict(arch='level0-' + agg, N=N, d=d, m=m))


def level1(N, d, act, bias=False):
    """x_s = sigma( M_s sigma( (+)_{i != s} M_is x_i ) ),  M_s in R^{d x d}."""
    ps, dims = ParamSpace(), [d] * N
    m = d // (N - 1)
    assert m * (N - 1) == d
    Fs = []
    for s in range(N):
        e = Concat([Affine(ps, ps.new('M[%d>%d]' % (i, s), (m, d)), Leaf(i, dims)) for i in range(N) if i != s])
        if bias:
            e = AddBias(ps, ps.new('b0[%d]' % s, (d,), 'bias'), e)
        Fs.append(Act(act, _affine(ps, 'M[%d]' % s, d, Act(act, e), bias)))
    return Crystal(Fs, dims, ps, act, dict(arch='level1', N=N, d=d, m=m))


def level2(N, d, act, Ns=2, Nis=2, bias=False, hidden=None):
    """x_s = sigma(M_s,1 sigma(M_s,2 .. sigma(M_s,Ns [ (+)_{i != s} sigma(M_is,1 sigma(.. sigma(M_is,Nis x_i)..)) ])..)):
       branches of depth Nis (hidden width `hidden`, output width m), trunk of depth Ns (width d)."""
    ps, dims = ParamSpace(), [d] * N
    m = d // (N - 1)
    assert m * (N - 1) == d
    h = hidden or d
    Fs = []
    for s in range(N):
        parts = []
        for i in range(N):
            if i == s:
                continue
            e = Leaf(i, dims)
            for k in range(Nis, 0, -1):                       # innermost M_is,Nis first
                e = Act(act, _affine(ps, 'M[%d>%d],%d' % (i, s, k), m if k == 1 else h, e, bias))
            parts.append(e)
        e = Concat(parts)
        for k in range(Ns, 0, -1):                            # innermost M_s,Ns first
            e = Act(act, _affine(ps, 'M[%d],%d' % (s, k), d, e, bias))
        Fs.append(e)
    return Crystal(Fs, dims, ps, act, dict(arch='level2', N=N, d=d, m=m, Ns=Ns, Nis=Nis))


def interlink2(N, d, act, bias=False):
    """interlink order 2:  x_s = sigma( (+)_{k != s} M_ks sigma( (+)_{j != k} M_jk x_j ) );
       every branch is the level-0 expression of the neighbouring node (parameters tied)."""
    ps, dims = ParamSpace(), [d] * N
    m = d // (N - 1)
    assert m * (N - 1) == d

    def node0(k, arg):
        e = Concat([Affine(ps, ps.new('M[%d>%d]' % (j, k), (m, d)), arg(j)) for j in range(N) if j != k])
        if bias:
            e = AddBias(ps, ps.new('b[%d]' % k, (d,), 'bias'), e)
        return Act(act, e)

    Fs = [node0(s, lambda k: node0(k, lambda j: Leaf(j, dims))) for s in range(N)]
    return Crystal(Fs, dims, ps, act, dict(arch='interlink2', N=N, d=d, m=m))


def scale_to_gain(C, th, kappa):
    """common factor c on all matrices such that the path-gain bound C.gain equals kappa."""
    g = lambda c: C.gain(C.ps.scaled(th, c))
    g1 = g(1.0)
    depth = np.log(g(2.0) / g1) / np.log(2.0)
    c = (kappa / g1) ** (1.0 / depth)
    if abs(g(c) - kappa) > 1e-9 * kappa:                      # non-uniform depth: bisection in log c
        lo, hi = 1e-12, 1e12
        for _ in range(200):
            c = np.sqrt(lo * hi)
            lo, hi = (c, hi) if g(c) < kappa else (lo, c)
    return C.ps.scaled(th, c)


# ----------------------------------------------------------------------------- equilibrium problems
class System:
    """Clamped equilibrium problem  x_U = F_U(x_U, d_O; theta)  (O = observed nodes, U = free nodes)."""

    def __init__(self, crystal, O=(), dO=None):
        self.c = crystal
        self.O = sorted(int(o) for o in O)
        self.U = [s for s in range(crystal.N) if s not in self.O]
        self.idxO = crystal.node_index(self.O)
        self.idxU = crystal.node_index(self.U)
        self.dO = np.zeros(0) if dO is None else np.asarray(dO, float)
        assert self.dO.size == self.idxO.size
        self.n = self.idxU.size

    def embed(self, xU):
        x = np.empty(xU.shape[:-1] + (self.c.D,))
        x[..., self.idxU] = xU
        x[..., self.idxO] = self.dO
        return x

    def F(self, xU, th):
        return self.c.F(self.embed(xU), th)[..., self.idxU]

    def jac(self, xU, th, wb=True):
        v, A, B = self.c.jac(self.embed(xU), th, wb)
        return v[self.idxU], A[np.ix_(self.idxU, self.idxU)], (B[self.idxU, :] if wb else None)

    def solve_fpi(self, th, x0=None, tol=1e-13, maxit=200000):
        x = np.zeros(self.n) if x0 is None else np.array(x0, float)
        for k in range(1, maxit + 1):
            xn = self.F(x, th)
            inc = np.max(np.abs(xn - x)) if self.n else 0.0
            x = xn
            if not np.isfinite(inc):
                return x, k, False
            if inc <= tol:
                return x, k, True
        return x, maxit, False

    def solve_newton(self, th, x0, tol=1e-13, maxit=100):
        """Newton on G(x) = x - F_U(x) with backtracking on |G|; returns (x, iterations, converged)."""
        x = np.array(x0, float)
        I = np.eye(self.n)
        v, A, _ = self.jac(x, th, wb=False)
        G = x - v
        for k in range(1, maxit + 1):
            if np.max(np.abs(G)) <= tol:
                return x, k - 1, True
            step = np.linalg.solve(I - A, G)
            t = 1.0
            while True:
                xn = x - t * step
                vn, An, _ = self.jac(xn, th, wb=False)
                Gn = xn - vn
                if np.linalg.norm(Gn) < np.linalg.norm(G) or t < 1e-6:
                    break
                t *= 0.5
            if np.max(np.abs(xn - x)) <= 1e-15 * (1 + np.max(np.abs(x))):   # stagnation at rounding level
                return xn, k, bool(np.max(np.abs(Gn)) <= 100 * tol)
            x, A, G = xn, An, Gn
        return x, maxit, bool(np.max(np.abs(G)) <= tol)


def fpi_batch(F, X0, tol=1e-13, maxit=5000):
    """fixed-point iteration from all rows of X0 at once; returns (X, iterations per row or -1 if not converged)."""
    X = np.array(X0, float)
    n_it = np.full(X.shape[0], -1)
    with np.errstate(all='ignore'):
        for k in range(1, maxit + 1):
            Xn = F(X)
            inc = np.max(np.abs(Xn - X), axis=1)
            X = Xn
            n_it[(n_it < 0) & (inc <= tol)] = k
            if np.all((n_it >= 0) | ~np.isfinite(inc)):
                break
    return X, n_it


def output_derivative(S, th, x):
    """A, B at the equilibrium and Y = (I - A)^{-1} B."""
    v, A, B = S.jac(x, th)
    return A, B, np.linalg.solve(np.eye(S.n) - A, B)


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(A)))) if A.size else 0.0


def fd_equilibrium(S, th, xstar, h=1e-5, cols=None, chunk=256, method='fpi', tol=1e-14, maxit=2000, callback=None):
    """central finite differences of theta -> x*(theta), re-solving the equilibrium for every perturbation
       (batched fixed-point iteration started at x*, or Newton re-solves started at x*)."""
    cols = np.arange(th.size) if cols is None else np.asarray(cols)
    Y = np.empty((S.n, cols.size))
    worst_inc, max_it, cb = 0.0, 0, 0
    if method == 'newton':
        for jj, j in enumerate(cols):
            tp, tm = th.copy(), th.copy()
            tp[j] += h
            tm[j] -= h
            xp, kp, okp = S.solve_newton(tp, xstar, tol=tol)
            xm, km, okm = S.solve_newton(tm, xstar, tol=tol)
            max_it = max(max_it, kp, km)
            Y[:, jj] = (xp - xm) / (2 * h)
        return Y, dict(max_it=max_it)
    for c0 in range(0, cols.size, chunk):
        cc_ = cols[c0:c0 + chunk]
        b = cc_.size
        TH = np.repeat(th[None], 2 * b, 0)
        TH[np.arange(b), cc_] += h
        TH[b + np.arange(b), cc_] -= h
        X = np.repeat(xstar[None], 2 * b, 0)
        for k in range(1, maxit + 1):
            Xn = S.F(X, TH)
            inc = np.max(np.abs(Xn - X))
            X = Xn
            if inc <= tol:
                break
        worst_inc, max_it = max(worst_inc, float(inc)), max(max_it, k)
        if callback is not None:
            cb += callback(X, TH)
        Y[:, c0:c0 + b] = ((X[:b] - X[b:]) / (2 * h)).T
    return Y, dict(max_it=max_it, last_increment=worst_inc, callback_sum=cb)


def fd_jac_F(S, th, x, h=1e-6, chunk=512):
    """central finite differences of F_U itself w.r.t. x_U and theta (to check the hand-coded A, B)."""
    n, P = S.n, th.size
    X = np.repeat(x[None], 2 * n, 0)
    X[np.arange(n), np.arange(n)] += h
    X[n + np.arange(n), np.arange(n)] -= h
    FX = S.F(X, th)
    A = ((FX[:n] - FX[n:]) / (2 * h)).T
    B = np.empty((n, P))
    for c0 in range(0, P, chunk):
        cols = np.arange(c0, min(P, c0 + chunk))
        b = cols.size
        TH = np.repeat(th[None], 2 * b, 0)
        TH[np.arange(b), cols] += h
        TH[b + np.arange(b), cols] -= h
        FB = S.F(np.repeat(x[None], 2 * b, 0), TH)
        B[:, cols] = ((FB[:b] - FB[b:]) / (2 * h)).T
    return A, B


# ----------------------------------------------------------------------------- closed-form level 0
class SigmaAffine:
    """x -> sigma(W x + c), vectorised over the rows of X.  A(x) = diag(sigma'(W x + c)) W."""

    def __init__(self, W, c, act):
        self.W, self.c, self.act = W, c, act
        self.n = W.shape[0]

    def F(self, X):
        return self.act.f(X @ self.W.T + self.c)

    def A(self, x):
        return self.act.df(self.W @ x + self.c)[:, None] * self.W

    def solve_fpi(self, x0=None, tol=1e-13, maxit=200000):
        x = np.zeros(self.n) if x0 is None else np.array(x0, float)
        for k in range(1, maxit + 1):
            xn = self.F(x)
            inc = np.max(np.abs(xn - x))
            x = xn
            if not np.isfinite(inc):
                return x, k, False
            if inc <= tol:
                return x, k, True
        return x, maxit, False


class Level0Dense:
    """Level-0 crystal x_s = sigma( agg_{i != s} M_is x_i + b_s ) in closed form.
       M[s, i] = M_is (message i -> s), shape (N, N, m, d); the blocks M[s, s] are ignored."""

    def __init__(self, N, d, act, agg, M, b=None):
        self.N, self.d, self.act, self.agg, self.M = N, d, act, agg, M
        self.m = M.shape[2]
        self.b = np.zeros(N * d) if b is None else b
        W = np.zeros((N * d, N * d))
        w = {'concat': 1.0, 'sum': 1.0, 'mean': 1.0 / (N - 1)}[agg]
        for s in range(N):
            j = 0
            for i in range(N):
                if i == s:
                    continue
                if agg == 'concat':
                    W[s * d + j * self.m:s * d + (j + 1) * self.m, i * d:(i + 1) * d] = M[s, i]
                else:
                    W[s * d:(s + 1) * d, i * d:(i + 1) * d] = w * M[s, i]
                j += 1
        self.W = W

    def link_norms(self):
        """||M_is||_inf for all s, i (NaN on the diagonal)."""
        nrm = np.abs(self.M).sum(axis=3).max(axis=2)
        nrm[np.arange(self.N), np.arange(self.N)] = np.nan
        return nrm

    def bound_inf(self):
        nrm = self.link_norms()
        if self.agg == 'concat':
            return self.act.L * np.nanmax(nrm)
        per_node = np.nansum(nrm, axis=1)
        return self.act.L * float(np.max(per_node)) * (1.0 if self.agg == 'sum' else 1.0 / (self.N - 1))

    def source_stacks(self):
        """S_i = stack_{s != i} M_is  (all rows that read node i), for the concatenation crystal."""
        return [np.vstack([self.M[s, i] for s in range(self.N) if s != i]) for i in range(self.N)]

    def bound_2(self):
        assert self.agg == 'concat'
        return self.act.L * max(np.linalg.norm(S, 2) for S in self.source_stacks())

    def system(self, O=(), dO=None):
        """SigmaAffine for the free coordinates:  x_U = sigma(W_UU x_U + W_UO d_O + b_U)."""
        d, N = self.d, self.N
        O = sorted(O)
        U = [s for s in range(N) if s not in O]
        iU = np.concatenate([np.arange(s * d, (s + 1) * d) for s in U])
        if len(O) == 0:
            return SigmaAffine(self.W, self.b, self.act)
        iO = np.concatenate([np.arange(s * d, (s + 1) * d) for s in O])
        return SigmaAffine(self.W[np.ix_(iU, iU)], self.W[np.ix_(iU, iO)] @ dO + self.b[iU], self.act)

    @staticmethod
    def random(rng, N, d, act, agg='concat', bias_std=0.0, normalise=None, nonneg=False):
        m = d // (N - 1) if agg == 'concat' else d
        M = rng.normal(size=(N, N, m, d))
        if nonneg:
            M = np.abs(M)
        if normalise is not None:                 # every ||M_is||_inf = normalise
            M *= normalise / np.abs(M).sum(axis=3).max(axis=2)[:, :, None, None]
        b = bias_std * rng.normal(size=N * d) if bias_std else None
        return Level0Dense(N, d, act, agg, M, b)


def level0_tree_to_dense(C, th):
    """Level0Dense with the same parameters as an expression-tree level-0 crystal (concat / sum / mean)."""
    N, d, m = C.meta['N'], C.meta['d'], C.meta['m']
    agg = C.meta['arch'].split('-')[1]
    M = np.zeros((N, N, m, d))
    for s in range(N):
        for i in range(N):
            if i != s:
                M[s, i] = C.ps.get(th, 'M[%d>%d]' % (i, s))
    b = None
    if 'b[0]' in C.ps.sym:
        b = np.concatenate([C.ps.get(th, 'b[%d]' % s) for s in range(N)])
    return Level0Dense(N, d, C.act, agg, M, b)
