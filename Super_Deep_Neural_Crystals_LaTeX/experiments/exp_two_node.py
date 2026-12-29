#!/usr/bin/env python3
"""Two data-nodes with one entry each:  x1 = a x2,  x2 = b x1.

Checks Proposition "Observations in the place of all variables":
  (L) literal rule:   g = 2 B^T (I - A^T)^{-1} r  with  x = d  substituted for both variables,
  (S) split rule:     one data-node free, the other held at its observation (exact gradient),
and the same two rules when (a, b) = kappa * w / sqrt(1 + w^2) is forced to be a contraction.

The observations are bounded, as the proposition and the condition (H1) ask: d1 = z1 and
d2 = rho z1 + sqrt(1 - rho^2) z2 with z1, z2 independent and uniform on [-sqrt 3, sqrt 3], so that
E d1^2 = E d2^2 = 1 and E d1 d2 = rho.

The literal rule is run with a constant step.  The split rule is run with the steps
eta_t = eta_0 / (1 + t/100)^(3/4), for which sum eta_t = infinity and sum eta_t^2 < infinity, as the
statement on convergence with probability one asks; its last iterate is reported, together with the
mean and the standard deviation over the last tenth of the steps.

numpy only, fixed seeds.  Writes results_two_node.json next to this file.
"""
import json, os, time
import numpy as np

RHO = 0.5
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_two_node.json")


def sample(rng, n):
    z = rng.uniform(-np.sqrt(3.0), np.sqrt(3.0), (n, 2))        # mean 0, variance 1, bounded
    d1 = z[:, 0]
    d2 = RHO * z[:, 0] + np.sqrt(1.0 - RHO ** 2) * z[:, 1]
    return d1, d2


def g_literal_general(a, b, d1, d2):
    """2 B^T (I - A^T)^{-1} r, computed from the matrices (no closed form used)."""
    out = np.zeros((d1.size, 2))
    A = np.array([[0.0, a], [b, 0.0]])
    Minv = np.linalg.inv(np.eye(2) - A.T)
    for i in range(d1.size):
        B = np.array([[d2[i], 0.0], [0.0, d1[i]]])
        r = np.array([a * d2[i] - d1[i], b * d1[i] - d2[i]])
        out[i] = 2.0 * B.T @ Minv @ r
    return out


def g_literal(a, b, d1, d2):
    """closed form of the same direction (vectorised)"""
    c = 2.0 / (1.0 - a * b)
    ga = c * ((a - b) * d2 ** 2 - (1.0 - b ** 2) * d1 * d2)
    gb = c * ((b - a) * d1 ** 2 - (1.0 - a ** 2) * d1 * d2)
    return ga, gb


def mean_field(a, b, rho=RHO):
    c = 2.0 / (1.0 - a * b)
    return c * ((a - b) - (1.0 - b ** 2) * rho), c * ((b - a) - (1.0 - a ** 2) * rho)


def g_split(a, b, d1, d2, which):
    """exact gradient of the split loss; which = 0: node 1 free, 1: node 2 free"""
    ga = np.where(which == 0, 2.0 * d2 * (a * d2 - d1), 0.0)
    gb = np.where(which == 1, 2.0 * d1 * (b * d1 - d2), 0.0)
    return ga, gb


def main():
    t_start = time.time()
    res = {"rho": RHO}
    rng = np.random.default_rng(20261229)

    # ---- 1. closed form vs matrices, and mean field vs Monte Carlo
    d1, d2 = sample(rng, 200)
    worst = 0.0
    for (a, b) in [(0.2, -0.3), (0.7, 0.1), (-0.5, 0.9), (1.5, 0.2), (0.3, 0.3)]:
        G = g_literal_general(a, b, d1, d2)
        ga, gb = g_literal(a, b, d1, d2)
        worst = max(worst, float(np.max(np.abs(G[:, 0] - ga))), float(np.max(np.abs(G[:, 1] - gb))))
    res["closed_form_vs_matrices_max_abs"] = worst
    d1, d2 = sample(rng, 4_000_000)
    mc = []
    for (a, b) in [(0.2, -0.3), (0.7, 0.1), (-0.5, 0.9), (0.3, 0.3), (0.6, 0.6)]:
        ga, gb = g_literal(a, b, d1, d2)
        ma, mb = mean_field(a, b)
        mc.append({"a": a, "b": b, "mc": [float(ga.mean()), float(gb.mean())], "formula": [ma, mb],
                   "se": [float(ga.std() / np.sqrt(ga.size)), float(gb.std() / np.sqrt(gb.size))]})
    res["mean_field_mc"] = mc
    res["mean_field_mc_max_dev_in_se"] = max(
        max(abs(m["mc"][k] - m["formula"][k]) / m["se"][k] for k in (0, 1)) for m in mc)

    # ---- 2. no zero of the mean field away from ab = 1 (grid)
    xs = np.linspace(-3, 3, 1201)
    Agrid, Bgrid = np.meshgrid(xs, xs, indexing="ij")
    mask = np.abs(1.0 - Agrid * Bgrid) >= 0.02
    with np.errstate(divide="ignore", invalid="ignore"):
        ma, mb = mean_field(Agrid, Bgrid)
    nrm = np.where(mask, np.hypot(ma, mb), np.inf)
    k = np.unravel_index(np.argmin(nrm), nrm.shape)
    res["grid"] = {"range": 3, "points": int(mask.sum()), "min_norm": float(nrm[k]),
                   "argmin": [float(Agrid[k]), float(Bgrid[k])],
                   "norm_on_diagonal": float(2 * np.sqrt(2) * RHO)}

    # ---- 3. SGD with the literal rule, unconstrained
    runs = []
    for seed, (a0, b0) in enumerate([(0.2, -0.3), (0.0, 0.0), (-0.6, 0.4), (0.5, 0.5), (-0.8, -0.8)]):
        rng = np.random.default_rng(100 + seed)
        a, b = a0, b0
        eta, batch = 0.002, 32
        traj = [[0, a, b]]
        hit = None
        for t in range(1, 200001):
            d1, d2 = sample(rng, batch)
            ga, gb = g_literal(a, b, d1, d2)
            a, b = a - eta * ga.mean(), b - eta * gb.mean()
            if t in (100, 200, 500, 1000, 2000):
                traj.append([t, a, b])
            if not np.isfinite(a + b) or abs(a) > 50 or abs(b) > 50:
                hit = {"t": t, "event": "left the square |a|,|b| <= 50", "a": float(a), "b": float(b)}
                break
            if a * b > 0.99 and hit is None:
                hit = {"t": t, "event": "ab > 0.99", "a": float(a), "b": float(b)}
                break
        runs.append({"start": [a0, b0], "eta": eta, "batch": batch, "traj": traj, "stop": hit})
    res["literal_unconstrained"] = runs
    # predicted number of steps on the diagonal: (1 - a0) / (2 eta rho)
    res["literal_predicted_steps_from_0p5"] = (np.sqrt(0.99) - 0.5) / (2 * 0.002 * RHO)

    # ---- 4. SGD with the split rule, unconstrained
    runs = []
    for seed, (a0, b0) in enumerate([(0.2, -0.3), (0.0, 0.0), (-0.6, 0.4)]):
        rng = np.random.default_rng(200 + seed)
        a, b = a0, b0
        batch = 32
        tail = []
        for t in range(1, 100001):
            eta = 0.05 / (1.0 + t / 100.0) ** 0.75
            d1, d2 = sample(rng, batch)
            which = rng.integers(0, 2, batch)
            ga, gb = g_split(a, b, d1, d2, which)
            a, b = a - eta * ga.mean(), b - eta * gb.mean()
            if t > 90000:
                tail.append((a, b))
        tail = np.array(tail)
        runs.append({"start": [a0, b0], "eta": "0.05 / (1 + t/100)^(3/4)", "T": 100000, "batch": batch,
                     "final": [float(a), float(b)],
                     "final_mean": [float(tail[:, 0].mean()), float(tail[:, 1].mean())],
                     "final_std": [float(tail[:, 0].std()), float(tail[:, 1].std())]})
    res["split_unconstrained"] = runs

    # ---- 5. both rules under the contraction (a, b) = kappa w / sqrt(1 + w^2)
    kappa = 0.9
    phi = lambda w: kappa * w / np.sqrt(1.0 + w * w)
    dphi = lambda w: kappa / (1.0 + w * w) ** 1.5
    # literal rule, constant step: w grows without bound, (a, b) -> (kappa, kappa)
    rng = np.random.default_rng(300)
    w = np.array([0.2, -0.3])
    rec = []
    for t in range(1, 1_000_001):
        a, b = phi(w[0]), phi(w[1])
        d1, d2 = sample(rng, 8)
        ga, gb = g_literal(a, b, d1, d2)
        w = w - 0.5 * np.array([ga.mean() * dphi(w[0]), gb.mean() * dphi(w[1])])
        if t in (1000, 10000, 100000, 1000000):
            rec.append({"t": t, "w": [float(w[0]), float(w[1])], "a": float(phi(w[0])), "b": float(phi(w[1]))})
    # split rule, decreasing step: converges to a = b = rho
    rng = np.random.default_rng(301)
    w = np.array([0.2, -0.3])
    tail = []
    T = 200_000
    for t in range(1, T + 1):
        eta = 0.5 / (1.0 + t / 100.0) ** 0.75
        a, b = phi(w[0]), phi(w[1])
        d1, d2 = sample(rng, 8)
        which = rng.integers(0, 2, 8)
        ga, gb = g_split(a, b, d1, d2, which)
        w = w - eta * np.array([ga.mean() * dphi(w[0]), gb.mean() * dphi(w[1])])
        if t > T - 20000:
            tail.append((phi(w[0]), phi(w[1]), w[0], w[1]))
    tail = np.array(tail)
    res["under_contraction"] = {
        "kappa": kappa, "batch": 8,
        "literal": {"eta": 0.5, "records": rec,
                    "growth_exponent_last_decade": float(np.log10(rec[-1]["w"][0] / rec[-2]["w"][0]))},
        "split": {"eta": "0.5 / (1 + t/100)^(3/4)", "T": T,
                  "final_ab": [float(phi(w[0])), float(phi(w[1]))], "final_w": [float(w[0]), float(w[1])],
                  "tail_mean_ab": [float(tail[:, 0].mean()), float(tail[:, 1].mean())],
                  "tail_std_ab": [float(tail[:, 0].std()), float(tail[:, 1].std())],
                  "tail_mean_w": [float(tail[:, 2].mean()), float(tail[:, 3].mean())]},
        "split_minimiser_w": float(RHO / np.sqrt(kappa ** 2 - RHO ** 2))}
    res["seconds"] = time.time() - t_start
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["under_contraction"], indent=1))
    print("grid", res["grid"], "seconds", round(res["seconds"], 1))


if __name__ == "__main__":
    main()
