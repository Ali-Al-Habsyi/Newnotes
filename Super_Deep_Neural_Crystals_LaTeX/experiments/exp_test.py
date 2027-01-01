#!/usr/bin/env python3
"""The test for interdependency of the section "Instrumental variables, and a test".

Two crystals are compared on m observations that were not used for training: the crystal that was trained without
interdependency (every model equation is fitted with all the other data-nodes at their observations) and the crystal
that was trained over the splits. For the i'th observation delta_i is the loss of the first minus the loss of the
second, both solved for the same splits, and the statistic is  sqrt(m) mean(delta) / sd(delta).  A large positive
value says that the crystal which was trained over the splits predicts better: the statistic compares two crystals
as they were trained, and it is approximately standard normal, given the two crystals, if their expected losses are
equal.

D0  Two fixed predictors with the same expected loss: the statistic is approximately standard normal.
D1  Nothing to find: three data-nodes with one entry each under a normal distribution, linear crystals. The first
    crystal consists of the regressions of the training sample; the second is the minimum of the loss of the splits
    on the same sample, with one split or with three different splits drawn for every observation, that the method
    of Newton reaches from the regressions. The two have the same optimum, and what the statistic sees is the error
    of estimation. The expectation of delta, given the two crystals, is computed exactly; it is positive on the
    training samples on which the second crystal happens to be the better one, and the statistic finds these the
    more often the more new observations are compared (500, 5000 and 50000).
D2  Something to find: the example of the square, d_1 standard normal, d_2 = d_1^2, d_3 independent of both, with
    the crystals x_1 = 0, x_2 = a + b x_1^2, x_3 = 0. Fitted one by one, a = 0 and b = 1; fitted over the six splits
    with equal probabilities, a = 3/7 and b = 6/7, and the mean of delta is 1/14.
D3  The crystals of exp_learning.py: for every bound and every seed of the sweep, and for ten seeds without a bound
    with the tenfold smaller step, the crystal that was trained with the direction of ordinary NN-training ("tf")
    against the crystal that was trained with the exact direction over the splits ("exact"), from the same initial
    parameters, with the same observations in the same order and with the same steps. delta_i is the mean over all
    30 splits for the i'th of the 1000 test observations; the statistic with one split drawn for every observation
    is reported as well, and so is the criterion of every crystal on the first 1000 training observations.
    Ordinary NN-training under the bound of its best mean criterion is run for the same ten seeds, and compared
    with training over the splits without a bound with the small step.
    The direction of a step over the splits is computed from the state that Fixed-point iteration ends at. Where
    the iteration has not found the solution within its 500 steps, that state is no solution, and the direction is
    the gradient only as far as the state is close to one. For every run the largest norm of a direction during
    training is kept, for the runs over the splits with the small step and for the runs that are made once more
    also the largest norm over the steps at which every solution was found. The runs with the small step, and the
    runs of the sweep under the bounds 4 and 8 and without a bound, are made once more with the observations whose
    solution was not found left out of the direction ("found only"). The runs with the small step are made a third
    time with the iteration continued, for the observations whose solution was not found within 500 steps, up to
    5000 steps, and with only the observations left out whose solution is not found then either ("more steps").
    Both changes were chosen after the runs of the first ten seeds had been examined; the three kinds of runs over
    the splits and training without interdependency are therefore run with the small step for ten further seeds.
    For the runs over the splits with the small step, and for the runs of the sweep that are made once more, the
    loss on the evaluation observations and the largest norm of a direction since the record before are kept for
    every record of the run. For the runs with more steps, the keys that speak of solutions that were not found
    and of the steps at which every solution was found refer to the 5000 steps; the solutions that were not found
    within the first 500 steps are counted under keys of their own ("within_the_cap"). For these runs the loss on
    the evaluation observations is also computed before and after every step whose direction has a norm above 16,
    which is more than any direction of the runs with the small step, as first computed and with the omission, had
    at a step at which every solution was found
    ("long_directions": the step, the steps of training that followed it, the norm, the two losses, and whether
    every solution of the batch was found, within the 5000 steps and within the first 500).

Usage:  python3 exp_test.py      (writes results_test.json next to this file; about 14 minutes on 4 cores)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import itertools, json, sys
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp_learning as L

RES = {}
Z95 = 1.6448536269514722            # the point that a standard normal variable exceeds with probability 0.05
MORE = 5000                         # D3, "more steps": the steps of Fixed-point iteration for an observation in all
JUMP = 16.0                         # D3, "more steps": the loss is kept before and after a step with a longer direction


def stat(delta):
    return float(np.sqrt(delta.size) * delta.mean() / delta.std(ddof=1))


def summary(zs):
    zs = np.asarray(zs)
    return dict(repetitions=int(zs.size), mean=float(zs.mean()), sd=float(zs.std(ddof=1)), smallest=float(zs.min()),
                largest=float(zs.max()), share_above=float(np.mean(zs > Z95)), share_below=float(np.mean(zs < -Z95)))


# ----------------------------------------------------------------------------- D0: the statistic under its hypothesis
def d0_fixed_predictors():
    """d_2 = 0.6 d_1 + noise; the predictions 0.7 d_1 and 0.5 d_1 of d_2 have the same expected loss."""
    rng = np.random.default_rng(101)
    zs = []
    for _ in range(4000):
        d1 = rng.normal(size=400)
        d2 = 0.6 * d1 + 0.8 * rng.normal(size=400)
        zs.append(stat((d2 - 0.7 * d1) ** 2 - (d2 - 0.5 * d1) ** 2))
    RES['D0'] = dict(m=400, **summary(zs))


# ----------------------------------------------------------------------------- D1: linear crystals, normal data
N3 = 3
MASK = ~np.eye(N3, dtype=bool)
SPLITS = [list(U) for u in range(1, N3) for U in itertools.combinations(range(N3), u)]     # the free data-nodes
COMP = [[i for i in range(N3) if i not in U] for U in SPLITS]
SIG = np.array([[1.0, 0.2314, 0.3653], [0.2314, 1.0, 0.7769], [0.3653, 0.7769, 1.0]])   # as in C6 of exp_extensions.py


def loss_of_the_splits(v, S_list, w):
    """sum_j w_j E_j ||x_U - d_U||^2 for the linear crystal with the coefficients v, where the split j has the
    matrix of second moments S_list[j] and the share w[j] of the observations; and its gradient."""
    B = np.zeros((N3, N3))
    B[MASK] = v
    tot, G = 0.0, np.zeros((N3, N3))
    for U, O, S, wj in zip(SPLITS, COMP, S_list, w):
        Ainv = np.linalg.inv(np.eye(len(U)) - B[np.ix_(U, U)])
        P = Ainv @ B[np.ix_(U, O)]
        tot += wj * np.trace(P @ S[np.ix_(O, O)] @ P.T - 2 * P @ S[np.ix_(O, U)] + S[np.ix_(U, U)])
        T = Ainv.T @ (2 * wj * (P @ S[np.ix_(O, O)] - S[np.ix_(U, O)]))
        G[np.ix_(U, O)] += T
        G[np.ix_(U, U)] += T @ P.T
    return tot, G[MASK]


def minimize_newton(v, S_list, w, h=1e-5):
    """the method of Newton with the gradient above and its central differences; the eigenvalues of the matrix of
    second derivatives are replaced by their absolute values, so that every step goes downhill, and the step is
    halved until the loss does not increase by more than the rounding"""
    q, g = loss_of_the_splits(v, S_list, w)
    for it in range(1, 200):
        H = np.zeros((v.size, v.size))
        for i in range(v.size):
            e = np.zeros(v.size)
            e[i] = h
            H[:, i] = (loss_of_the_splits(v + e, S_list, w)[1] - loss_of_the_splits(v - e, S_list, w)[1]) / (2 * h)
        lam, V = np.linalg.eigh((H + H.T) / 2)
        step = V @ ((V.T @ g) / np.maximum(np.abs(lam), 1e-8))
        t = 1.0
        while True:
            q2, g2 = loss_of_the_splits(v - t * step, S_list, w)
            if (np.isfinite(q2) and q2 <= q + 1e-14 * (1.0 + abs(q))) or t < 1e-12:
                break
            t /= 2
        moved = float(np.max(np.abs(t * step)))
        v, q, g = v - t * step, q2, g2
        if moved < 1e-12 or np.max(np.abs(g)) < 1e-13:
            break
    return v, q, float(np.max(np.abs(g))), it


def losses_linear(B, X, sp):
    out = np.zeros(X.shape[0])
    for j, (U, O) in enumerate(zip(SPLITS, COMP)):
        idx = np.where(sp == j)[0]
        if idx.size:
            P = np.linalg.solve(np.eye(len(U)) - B[np.ix_(U, U)], B[np.ix_(U, O)])
            out[idx] = ((X[idx][:, O] @ P.T - X[idx][:, U]) ** 2).sum(1)
    return out


def d1_linear_normal():
    rng = np.random.default_rng(102)
    Lc = np.linalg.cholesky(SIG)
    out = dict(covariance=SIG.tolist(), splits=len(SPLITS), cases=[])
    # the gradient against central differences, once
    X = rng.normal(size=(300, N3)) @ Lc.T
    sp = rng.integers(len(SPLITS), size=300)
    S_list = [X[sp == j].T @ X[sp == j] / max(1, int((sp == j).sum())) for j in range(len(SPLITS))]
    w = [float((sp == j).mean()) for j in range(len(SPLITS))]
    v0 = 0.3 * rng.normal(size=6)
    g = loss_of_the_splits(v0, S_list, w)[1]
    gfd = np.array([(loss_of_the_splits(v0 + e, S_list, w)[0] - loss_of_the_splits(v0 - e, S_list, w)[0]) / 2e-6
                    for e in 1e-6 * np.eye(6)])
    out['gradient_against_differences'] = float(np.max(np.abs(g - gfd)))
    # every observation with every split: the two crystals are the same one
    S = X.T @ X / X.shape[0]
    Th = np.linalg.inv(S)
    B1 = np.eye(N3) - np.diag(1 / np.diag(Th)) @ Th
    v, q, gn, it = minimize_newton(B1[MASK] + 0.05 * rng.normal(size=6), [S] * len(SPLITS), [1.0 / len(SPLITS)] * len(SPLITS))
    out['all_splits_for_every_observation'] = dict(max_abs_difference_of_the_two_crystals=float(np.max(np.abs(v - B1[MASK]))),
                                                   norm_of_the_gradient=gn, newton_steps=it)
    POP, EVEN = [SIG] * len(SPLITS), [1.0 / len(SPLITS)] * len(SPLITS)
    for n_train, m, k in ((500, 500, 1), (500, 5000, 1), (500, 5000, 3), (500, 50000, 3)):
        zs, dist, gmax, dmean, exact = [], [], 0.0, [], []
        for _ in range(400):
            X = rng.normal(size=(n_train, N3)) @ Lc.T
            S = X.T @ X / n_train
            Th = np.linalg.inv(S)
            B1 = np.eye(N3) - np.diag(1 / np.diag(Th)) @ Th                  # the regressions of the sample
            member = np.zeros((n_train, len(SPLITS)), dtype=bool)            # which splits an observation is used with
            if k == 1:                                                       # one split for every observation
                member[np.arange(n_train), rng.integers(len(SPLITS), size=n_train)] = True
            else:                                                            # k different splits for every observation
                member[np.arange(n_train)[:, None], np.argsort(rng.random((n_train, len(SPLITS))), axis=1)[:, :k]] = True
            assert (member.sum(1) == k).all()
            S_list = [X[member[:, j]].T @ X[member[:, j]] / max(1, int(member[:, j].sum())) for j in range(len(SPLITS))]
            w = [float(member[:, j].sum() / member.sum()) for j in range(len(SPLITS))]
            v, q, gn, it = minimize_newton(B1[MASK].copy(), S_list, w)
            assert gn < 1e-8, gn
            gmax = max(gmax, gn)
            B2 = np.zeros((N3, N3))
            B2[MASK] = v
            # the expectation of delta for these two crystals, exactly: a new observation, its split drawn evenly
            exact.append(loss_of_the_splits(B1[MASK], POP, EVEN)[0] - loss_of_the_splits(v, POP, EVEN)[0])
            Xt = rng.normal(size=(m, N3)) @ Lc.T
            spt = rng.integers(len(SPLITS), size=m)
            delta = losses_linear(B1, Xt, spt) - losses_linear(B2, Xt, spt)
            zs.append(stat(delta))
            dmean.append(float(delta.mean()))
            dist.append(float(np.max(np.abs(B1 - B2))))
        out['cases'].append(dict(n_train=n_train, m=m, splits_for_every_training_observation=k,
                                 mean_of_delta=float(np.mean(dmean)),
                                 mean_distance_of_the_two_crystals=float(np.mean(dist)),
                                 mean_of_the_expectation_of_delta=float(np.mean(exact)),
                                 share_with_a_positive_expectation_of_delta=float(np.mean(np.array(exact) > 0)),
                                 largest_expectation_of_delta=float(np.max(exact)),
                                 largest_norm_of_the_gradient_at_the_minimum=gmax, **summary(zs)))
    RES['D1'] = out


# ----------------------------------------------------------------------------- D2: the example of the square
SPLITS_O = [O for u in range(1, N3) for O in itertools.combinations(range(N3), u)]        # the observed data-nodes


def square_losses(a, b, D, sp):
    """the loss of the crystal x_1 = 0, x_2 = a + b x_1^2, x_3 = 0, solved for the split of every observation"""
    out = np.zeros(D.shape[0])
    for j, O in enumerate(SPLITS_O):
        idx = np.where(sp == j)[0]
        d = D[idx]
        x1 = d[:, 0] if 0 in O else np.zeros(idx.size)
        x2 = d[:, 1] if 1 in O else a + b * x1 ** 2
        x3 = d[:, 2] if 2 in O else np.zeros(idx.size)
        out[idx] = (x1 - d[:, 0]) ** 2 + (x2 - d[:, 1]) ** 2 + (x3 - d[:, 2]) ** 2
    return out


def square_sample(rng, n):
    d1 = rng.normal(size=n)
    return np.stack([d1, d1 ** 2, rng.normal(size=n)], 1), rng.integers(len(SPLITS_O), size=n)


def d2_square():
    rng = np.random.default_rng(103)
    out = dict(population=dict(a=3 / 7, b=6 / 7, mean_of_delta=1 / 14, sd_of_delta=float(np.sqrt(4617 / 14406 + 20 / 2401 - 1 / 196))),
               cases=[])
    for n_train, m in ((2000, 500), (2000, 2000)):
        zs, ab, ab1, dmean, dsd = [], [], [], [], []
        for _ in range(400):
            D, sp = square_sample(rng, n_train)
            ones = np.ones(n_train)
            # one by one: least squares of d_2 on 1 and d_1^2, all other data-nodes at their observations
            c1, *_ = np.linalg.lstsq(np.stack([ones, D[:, 0] ** 2], 1), D[:, 1], rcond=None)
            # over the splits: x_2 is free in three of them; in one of the three x_1 is free as well, and is 0
            free2 = np.array([1 not in SPLITS_O[j] for j in sp])
            obs1 = np.array([0 in SPLITS_O[j] for j in sp])
            reg = np.stack([ones, np.where(obs1, D[:, 0] ** 2, 0.0)], 1)[free2]
            c2, *_ = np.linalg.lstsq(reg, D[free2, 1], rcond=None)
            Dt, spt = square_sample(rng, m)
            delta = square_losses(c1[0], c1[1], Dt, spt) - square_losses(c2[0], c2[1], Dt, spt)
            zs.append(stat(delta))
            ab.append(c2)
            ab1.append(c1)
            dmean.append(float(delta.mean()))
            dsd.append(float(delta.std(ddof=1)))
        ab, ab1 = np.array(ab), np.array(ab1)
        out['cases'].append(dict(n_train=n_train, m=m, mean_a=float(ab[:, 0].mean()), mean_b=float(ab[:, 1].mean()),
                                 one_by_one_max_abs_a=float(np.abs(ab1[:, 0]).max()),
                                 one_by_one_max_abs_b_minus_1=float(np.abs(ab1[:, 1] - 1).max()),
                                 mean_of_delta=float(np.mean(dmean)), mean_sd_of_delta=float(np.mean(dsd)), **summary(zs)))
    RES['D2'] = out


# ----------------------------------------------------------------------------- D3: the crystals of exp_learning.py
def train(a):
    r = L.task_train(a)
    tr = r['traj']
    rec = int(a.get('rec', L.CFG['rec']))                               # the steps between two records
    out = dict(a=a, status=r['status'], crit=(r['final']['crit'] if r['final'] else None), theta=r['theta'],
               largest_direction=float(np.nanmax(tr['train_gnorm_max'])),
               largest_direction_in_the_last_steps=float(tr['train_gnorm_max'][-1]),
               norm_of_the_parameters=float(tr['theta_norm'][-1]), steps_between_records=rec)
    if 'train_gnorm_found_max' in tr:                   # the runs over the splits with the key found_only
        assert a['T'] % rec == 0                                        # the records cover equally many steps
        out.update(largest_direction_where_every_solution_was_found=float(np.nanmax(tr['train_gnorm_found_max'])),
                   share_of_solutions_not_found_in_training=float(np.nanmean(tr['train_nonconv_mean'])),
                   share_of_solutions_not_found_in_the_last_steps=float(tr['train_nonconv_mean'][-1]),
                   last_steps=rec, observations_in_training=int(a['T'] * L.CFG['batch']),
                   # record k is taken before step k * rec; the largest norm is over the steps since the record before
                   records=dict(step=[int(t) for t in tr['t']], loss_on_the_evaluation_observations=tr['L_mask'],
                                largest_direction_since_the_record_before=[None if v != v else v          # none before the first
                                                                           for v in tr['train_gnorm_max']]))
    if 'train_nonconv_cap_mean' in tr:                  # the runs with the key more: not found within the first 500 steps
        out.update(share_of_solutions_not_found_within_the_cap=float(np.nanmean(tr['train_nonconv_cap_mean'])),
                   share_of_solutions_not_found_within_the_cap_in_the_last_steps=float(tr['train_nonconv_cap_mean'][-1]),
                   steps_of_the_iteration_in_all=int(a['more']))
    if 'jumps' in r:                                    # the runs with the key jump: the steps along long directions
        out.update(long_directions=[dict(step=int(j['step']), steps_of_training_that_followed=int(a['T'] - 1 - j['step']),
                                         norm=float(j['norm']), every_solution_found=bool(j['found']),
                                         every_solution_found_within_the_cap=bool(j['found_within_cap']),
                                         loss_on_the_evaluation_observations_before=float(j['loss_before']),
                                         loss_on_the_evaluation_observations_after=float(j['loss_after']))
                                    for j in r['jumps']])
    return out


def losses_per_observation(cr, theta, X, obsN):
    """the loss of every observation under its split, as in group_sums of exp_learning.py, and the last update of the
    Fixed-point iteration of every observation"""
    out, info = L.infer(cr, theta, cr.S(), X, obsN, cap=L.CFG['cap'])
    n, d = X.shape[0], cr.d
    free = ~obsN
    sq = ((out - X) ** 2).reshape(n, cr.N, d).sum(2)
    loss = 0.5 * (sq * (free & cr.cont[None, :])).sum(1)
    p, oh = out[:, cr.tsl], X[:, cr.tsl]
    loss = loss - np.log(np.maximum((p * oh).sum(1), L.TINY)) * free[:, cr.tok]
    return loss, info['errs']


def evaluate(cr, theta, Xte, obs_one):
    n = Xte.shape[0]
    tot, nonconv, worst = np.zeros(n), 0, 0.0
    for msk in cr.subsets:
        loss, errs = losses_per_observation(cr, theta, Xte, np.tile(msk, (n, 1)))
        tot += loss
        nonconv += int((errs >= L.CFG['tol']).sum())
        worst = max(worst, float(errs.max()))
    one, errs = losses_per_observation(cr, theta, Xte, obs_one)
    return dict(all=tot / len(cr.subsets), one=one, share_not_converged=nonconv / (n * len(cr.subsets)), worst_update=worst)


def d3_trained_crystals():
    cfg, cr = L.CFG, L.CR5
    Xte, obs_one = L.DATA['Xte'], L.EVAL['obs_mix']
    Xtr1 = L.DATA['Xtr'][:Xte.shape[0]]                                 # the first training observations
    stored = {(e['kappa'], e['rule'], e['seed']): e['test_crit']
              for e in json.load(open(os.path.join(HERE, 'results_learning.json')))['B1_kappa_sweep']}
    name_c, tau_c, eta_c = cfg['B2'][2]                                 # "(c) B1 init, 10x smaller step"
    small_seeds = list(range(10))                                       # the seeds of the sweep come first
    assert small_seeds[:len(cfg['sweep_seeds'])] == cfg['sweep_seeds']
    new_seeds = list(range(10, 20))                                     # run after the two changes had been chosen
    ms = 'small step, more steps'
    # the bound under which ordinary NN-training has its best criterion in the mean over the seeds of the sweep
    best_tf = min(cfg['sweep_kappas'], key=lambda k: np.mean([stored[(k, 'tf', s)] for s in cfg['sweep_seeds']]))
    assert best_tf is not None
    jobs = []
    for kap in cfg['sweep_kappas']:
        for seed in cfg['sweep_seeds']:
            for rule in ('exact', 'tf'):
                jobs.append(dict(rule=rule, seed=seed, kappa=kap, T=cfg['T_sweep'], rec=cfg['rec_sweep'], group='sweep'))
    for seed in small_seeds:
        small = dict(seed=seed, kappa=None, tau=tau_c, eta0=eta_c, T=cfg['T_B2'])
        jobs.append(dict(rule='exact', found_only=False, group='small step', **small))     # the same run as without the key
        jobs.append(dict(rule='tf', group='small step', **small))
        jobs.append(dict(rule='exact', found_only=True, group='small step, found only', **small))
        jobs.append(dict(rule='exact', found_only=True, more=MORE, jump=JUMP, group=ms, **small))
        if seed not in cfg['sweep_seeds']:                              # further runs under the bound best_tf
            jobs.append(dict(rule='tf', seed=seed, kappa=best_tf, T=cfg['T_sweep'], rec=cfg['rec_sweep'], group='further'))
    for seed in new_seeds:
        small = dict(seed=seed, kappa=None, tau=tau_c, eta0=eta_c, T=cfg['T_B2'])
        jobs.append(dict(rule='exact', found_only=False, group='small step', **small))
        jobs.append(dict(rule='tf', group='small step', **small))
        jobs.append(dict(rule='exact', found_only=True, group='small step, found only', **small))
        jobs.append(dict(rule='exact', found_only=True, more=MORE, jump=JUMP, group=ms, **small))
    loose = [k for k in cfg['sweep_kappas'] if k is None or k >= 4]     # the bounds under which solutions were not found
    for kap in loose:
        for seed in cfg['sweep_seeds']:
            jobs.append(dict(rule='exact', found_only=True, seed=seed, kappa=kap, T=cfg['T_sweep'], rec=cfg['rec_sweep'],
                             group='sweep, found only'))
    with mp.Pool(L.NPROC) as pool:
        runs = pool.map(train, jobs)
    ev = {}
    worst_reproduction = 0.0
    for r in runs:
        a = r['a']
        assert r['status'] == 'completed', (a, r['status'])
        e = evaluate(cr, r['theta'], Xte, obs_one)
        assert abs(e['all'].mean() - r['crit']) < 1e-9, (a, e['all'].mean(), r['crit'])
        if a['group'] == 'sweep':                                       # the runs of the table are reproduced
            worst_reproduction = max(worst_reproduction, abs(r['crit'] - stored[(a['kappa'], a['rule'], a['seed'])]))
        kept = {k: v for k, v in r.items() if k not in ('a', 'status', 'theta')}
        kept['crit_train'] = float(evaluate(cr, r['theta'], Xtr1, obs_one)['all'].mean())
        ev[(a['group'], a['kappa'], a['seed'], a['rule'])] = dict(**kept, **e)
    assert worst_reproduction < 1e-9, worst_reproduction

    def pair(first, second):
        """first: trained without interdependency; second: trained over the splits"""
        d_all, d_one = first['all'] - second['all'], first['one'] - second['one']
        out = dict(crit_without=first['crit'], crit_over_the_splits=second['crit'], mean_of_delta=float(d_all.mean()),
                   sd_of_delta=float(d_all.std(ddof=1)), statistic=stat(d_all), statistic_one_split=stat(d_one),
                   share_not_converged_without=first['share_not_converged'],
                   share_not_converged_over_the_splits=second['share_not_converged'],
                   worst_update_without=first['worst_update'], worst_update_over_the_splits=second['worst_update'],
                   largest_direction_without=first['largest_direction'],
                   largest_direction_over_the_splits=second['largest_direction'],
                   norm_of_the_parameters_without=first['norm_of_the_parameters'],
                   norm_of_the_parameters_over_the_splits=second['norm_of_the_parameters'],
                   crit_train_without=first['crit_train'], crit_train_over_the_splits=second['crit_train'],
                   largest_direction_in_the_last_steps_over_the_splits=second['largest_direction_in_the_last_steps'])
        for k in ('largest_direction_where_every_solution_was_found', 'share_of_solutions_not_found_in_training',
                  'share_of_solutions_not_found_in_the_last_steps', 'last_steps', 'observations_in_training',
                  'share_of_solutions_not_found_within_the_cap', 'share_of_solutions_not_found_within_the_cap_in_the_last_steps',
                  'steps_of_the_iteration_in_all', 'records', 'long_directions'):
            if k in second:
                plain = k in ('last_steps', 'observations_in_training', 'steps_of_the_iteration_in_all')
                out[k + ('' if plain else '_over_the_splits')] = second[k]
        out['steps_between_records'] = second['steps_between_records']
        return out
    pairs = []
    for group, kaps, seeds in (('sweep', cfg['sweep_kappas'], cfg['sweep_seeds']), ('small step', [None], small_seeds)):
        for kap in kaps:
            for seed in seeds:
                pairs.append(dict(group=group, kappa=kap, seed=seed,
                                  **pair(ev[(group, kap, seed, 'tf')], ev[(group, kap, seed, 'exact')])))
    # the best of each kind: ordinary NN-training under the bound best_tf with the step of the sweep, against training
    # over the splits without a bound with the small step
    assert best_tf == min(cfg['sweep_kappas'], key=lambda k: np.mean([ev[('sweep', k, s, 'tf')]['crit'] for s in cfg['sweep_seeds']]))
    under_best = lambda seed: ev[('sweep' if seed in cfg['sweep_seeds'] else 'further', best_tf, seed, 'tf')]
    best = [dict(kappa_without=best_tf, seed=seed, **pair(under_best(seed), ev[('small step', None, seed, 'exact')]))
            for seed in small_seeds]
    # the same comparisons with the observations whose solution was not found left out of the direction of the splits
    fo = 'small step, found only'
    found = dict(bounds_of_the_sweep=loose,
                 small_step=[dict(group=fo, kappa=None, seed=seed,
                                  **pair(ev[('small step', None, seed, 'tf')], ev[(fo, None, seed, 'exact')]))
                             for seed in small_seeds],
                 best_against_best=[dict(kappa_without=best_tf, seed=seed, **pair(under_best(seed), ev[(fo, None, seed, 'exact')]))
                                    for seed in small_seeds],
                 sweep=[dict(group='sweep, found only', kappa=kap, seed=seed,
                             **pair(ev[('sweep', kap, seed, 'tf')], ev[('sweep, found only', kap, seed, 'exact')]))
                        for kap in loose for seed in cfg['sweep_seeds']])
    # the runs with the small step a third time: more steps of the iteration for the observations not found within 500
    small_pairs = lambda group, seeds: [dict(group=group, kappa=None, seed=seed,
                                             **pair(ev[('small step', None, seed, 'tf')], ev[(group, None, seed, 'exact')]))
                                        for seed in seeds]
    more = dict(steps_of_the_iteration_in_all=MORE, long_directions_are_those_above=JUMP,
                small_step=small_pairs(ms, small_seeds),
                best_against_best=[dict(kappa_without=best_tf, seed=seed, **pair(under_best(seed), ev[(ms, None, seed, 'exact')]))
                                   for seed in small_seeds])
    # ten further seeds, run after the two changes had been chosen: the three kinds of runs over the splits
    new = dict(seeds=new_seeds, pairs=small_pairs('small step', new_seeds), found_only=small_pairs(fo, new_seeds),
               more_steps=small_pairs(ms, new_seeds))
    RES['D3'] = dict(m=int(Xte.shape[0]), splits=int(len(cr.subsets)), steps=cfg['T_sweep'], bounds=cfg['sweep_kappas'],
                     seeds=cfg['sweep_seeds'], seeds_of_the_small_step=small_seeds,
                     small_step=dict(name=name_c, tau=tau_c, eta0=eta_c, steps=cfg['T_B2']),
                     eta0_of_the_sweep=cfg['eta0'], reproduction_of_the_sweep=worst_reproduction, pairs=pairs,
                     best_against_best=best, training_observations_of_crit_train=int(Xtr1.shape[0]),
                     solutions_found_only=found, more_steps=more, new_seeds=new,
                     evaluation_observations=int(L.EVAL['X'].shape[0]))


if __name__ == '__main__':
    for name, fn in (('D0', d0_fixed_predictors), ('D1', d1_linear_normal), ('D2', d2_square), ('D3', d3_trained_crystals)):
        fn()
        print(name, json.dumps(RES[name])[:1500], flush=True)
    with open(os.path.join(HERE, 'results_test.json'), 'w') as fh:
        json.dump(RES, fh, indent=1)
