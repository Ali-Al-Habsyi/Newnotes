#!/usr/bin/env python3
"""Counting the neural networks under transcrystallization.

A configuration is a set of directed interlinks (N(N-1) of them, each present or absent) together with a split,
that is a set U of free data-nodes that is neither empty nor everything.  Two configurations give the same
neural network (the same system of model equations of the free data-nodes) exactly if they have the same split
and the same interlinks INTO the free data-nodes.

1. Brute force for N = 3 and N = 4: the numbers of configurations and of different networks against
       |C| = 2^(N(N-1)) (2^N - 2),      |N| = (1 + 2^(N-1))^N - 1 - 2^(N(N-1)).
2. Simulation for N = 5: in T steps with the interlinks and the split drawn evenly, the numbers of different sets of
   interlinks, of different configurations and of different networks, against  sum_w (1 - (1 - pi(w))^T).
3. The effective number of networks exp(entropy) for interlinks that are present with probability q, independently,
   and an evenly drawn split: brute force for N = 3 against  (2^N - 2) (q^-q (1-q)^-(1-q))^(N(N-1)/2).
4. Simulation for N = 5 of the event of part (c) of the theorem: the number of steps until every interlink has
   taken part in a step, that is, has been present in a step in which the data-node at which it arrives was free;
   against the bound  log(N(N-1)/delta) / log(1/(1-p))  with p = 1/4 and delta = 0.01, which is 27 steps.

Usage:  python3 exp_count.py      (writes results_count.json next to this file; a few seconds)
"""
import itertools, json, math, os
from math import comb
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def links(N):
    return [(k, s) for s in range(N) for k in range(N) if k != s]          # (k, s): interlink from k into s


def splits(N):
    return [U for r in range(1, N) for U in itertools.combinations(range(N), r)]


def n_configurations(N):
    return 2 ** (N * (N - 1)) * (2 ** N - 2)


def n_networks(N):
    return (1 + 2 ** (N - 1)) ** N - 1 - 2 ** (N * (N - 1))


def brute_force(N, q=None):
    """enumerate all configurations; return the numbers of configurations and networks, and, if q is given, the
    entropy (in nats) of the network under independent interlinks with probability q and an even split"""
    L, Us = links(N), splits(N)
    nets, prob = set(), {}
    n_conf = 0
    for bits in itertools.product((0, 1), repeat=len(L)):
        p_bits = 1.0 if q is None else float(np.prod([q if b else 1.0 - q for b in bits]))
        for U in Us:
            n_conf += 1
            key = (U, tuple(b for b, (k, s) in zip(bits, L) if s in U))
            nets.add(key)
            if q is not None:
                prob[key] = prob.get(key, 0.0) + p_bits / len(Us)
    H = None if q is None else -sum(p * math.log(p) for p in prob.values() if p > 0)
    return n_conf, len(nets), H


def n_eff_formula(N, q):
    h = -(q * math.log(q) + (1 - q) * math.log(1 - q))
    return (2 ** N - 2) * math.exp(h * N * (N - 1) / 2)


def expected_distinct(N, T):
    """expected numbers of different sets of interlinks, configurations and networks in T even draws"""
    n_sets, n_spl = 2 ** (N * (N - 1)), 2 ** N - 2
    e_sets = n_sets * (1.0 - (1.0 - 1.0 / n_sets) ** T)
    e_conf = n_sets * n_spl * (1.0 - (1.0 - 1.0 / (n_sets * n_spl)) ** T)
    e_nets = 0.0
    for u in range(1, N):
        m = 2 ** (u * (N - 1))                       # sets of interlinks into u free data-nodes
        e_nets += comb(N, u) * m * (1.0 - (1.0 - 1.0 / (n_spl * m)) ** T)
    return e_sets, e_conf, e_nets


def simulate(N, T, reps, seed):
    rng = np.random.default_rng(seed)
    L, Us = links(N), splits(N)
    into = np.array([[1 if s in U else 0 for (k, s) in L] for U in Us])     # which interlinks arrive at a free data-node
    pw = 2 ** np.arange(len(L), dtype=np.int64)
    d_sets, d_conf, d_nets = [], [], []
    for _ in range(reps):
        bits = rng.integers(0, 2, (T, len(L)))
        u = rng.integers(0, len(Us), T)
        sets = bits @ pw
        nets = (bits * into[u]) @ pw
        d_sets.append(len(np.unique(sets)))
        d_conf.append(len(set(zip(sets.tolist(), u.tolist()))))
        d_nets.append(len(set(zip(nets.tolist(), u.tolist()))))
    return [dict(mean=float(np.mean(d)), std=float(np.std(d)), min=int(np.min(d)), max=int(np.max(d))) for d in (d_sets, d_conf, d_nets)]


def cover_time(N, q, reps, seed, max_steps=400):
    """steps until every interlink has been present in a step in which its target data-node was free"""
    rng = np.random.default_rng(seed)
    L, Us = links(N), splits(N)
    into = np.array([[s in U for (k, s) in L] for U in Us])
    done = np.zeros((reps, len(L)), bool)
    t_done = np.zeros(reps, int)
    for t in range(1, max_steps + 1):
        bits = rng.random((reps, len(L))) < q
        u = rng.integers(0, len(Us), reps)
        done |= bits & into[u]
        newly = (t_done == 0) & done.all(1)
        t_done[newly] = t
        if (t_done > 0).all():
            break
    assert (t_done > 0).all()
    return t_done


def main():
    R = dict(brute_force=[], formulas={})
    for N in (3, 4):
        n_conf, n_net, _ = brute_force(N)
        R["brute_force"].append(dict(N=N, configurations=n_conf, configurations_formula=n_configurations(N),
                                     networks=n_net, networks_formula=n_networks(N)))
        assert n_conf == n_configurations(N) and n_net == n_networks(N)
    for N in (3, 4, 5, 6, 8, 10):
        R["formulas"][str(N)] = dict(configurations=n_configurations(N), networks=n_networks(N),
                                     networks_by_sum=sum(comb(N, u) * 2 ** (u * (N - 1)) for u in range(1, N)))
        assert R["formulas"][str(N)]["networks"] == R["formulas"][str(N)]["networks_by_sum"]
    T, reps = 1000, 200
    s_sets, s_conf, s_nets = simulate(5, T, reps, seed=41)
    e_sets, e_conf, e_nets = expected_distinct(5, T)
    R["simulation"] = dict(N=5, T=T, repetitions=reps, sets_of_interlinks=dict(s_sets, expected=e_sets),
                           configurations=dict(s_conf, expected=e_conf), networks=dict(s_nets, expected=e_nets))
    R["n_eff"] = []
    for q in (0.5, 0.9):
        _, _, H = brute_force(3, q)
        R["n_eff"].append(dict(q=q, N3_brute_force=math.exp(H), N3_formula=n_eff_formula(3, q), N5_formula=n_eff_formula(5, q)))
        assert abs(math.exp(H) - n_eff_formula(3, q)) < 1e-9 * n_eff_formula(3, q)
    N, q, delta, p = 5, 0.5, 0.01, 0.25
    bound = math.log(N * (N - 1) / delta) / math.log(1.0 / (1.0 - p))
    ct = cover_time(N, q, 20000, seed=43)
    R["cover_part_c"] = dict(N=N, q=q, p=p, delta=delta, bound_exact=bound, bound_steps=int(math.ceil(bound)), runs=int(len(ct)),
                             mean_steps=float(ct.mean()), q95_steps=int(np.quantile(ct, 0.95)), q99_steps=int(np.quantile(ct, 0.99)),
                             max_steps=int(ct.max()), fraction_within_bound=float((ct <= math.ceil(bound)).mean()))
    assert R["cover_part_c"]["fraction_within_bound"] >= 1.0 - delta
    json.dump(R, open(os.path.join(HERE, "results_count.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
