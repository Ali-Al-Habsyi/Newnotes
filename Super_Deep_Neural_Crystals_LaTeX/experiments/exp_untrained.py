#!/usr/bin/env python3
"""The criterion of the crystals of exp_learning.py BEFORE training, evaluated like the entries of the table of
the comparison over the bounds: the mean over the test observations and over all 30 splits (final_eval).

For every seed and every bound of the comparison the initial parameters are built exactly as task_train builds
them (same generator, same scale, same scaling of rows), and nothing is trained.

Usage:  python3 exp_untrained.py      (writes results_untrained.json next to this file; a few seconds)
"""
import json, os
import numpy as np
import exp_learning as E

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    cfg, cr = E.CFG, E.CR5
    S, Xte = cr.S(), E.DATA["Xte"]
    rows = []
    for seed in cfg["sweep_seeds"]:
        for kappa in cfg["sweep_kappas"]:
            theta = cr.init(np.random.default_rng([seed, 0]), cfg["tau"])
            E.project(cr, theta[0], theta[1], kappa)
            fe = E.final_eval(cr, theta, S, Xte, cap=cfg["cap"])
            rows.append(dict(seed=seed, kappa=kappa, crit=float(fe["crit"]), nonconverged_masks=int(fe["nonconverged_masks"])))
    crit = [r["crit"] for r in rows]
    R = dict(note="criterion of the initial parameters, mean over the test observations and all 30 splits",
             rows=rows, crit_min=min(crit), crit_max=max(crit), crit_mean=float(np.mean(crit)))
    json.dump(R, open(os.path.join(HERE, "results_untrained.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
